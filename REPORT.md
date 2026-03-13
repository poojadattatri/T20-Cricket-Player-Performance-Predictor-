# T20 Cricket Player Performance Predictor — System Design Report

## Problem Statement

Given 22 confirmed players (two playing XIs), venue, date, and post-toss information, predict per-player batting and bowling performance in a men's international T20 match.

**Predicted targets (primitives):**
- Batting: runs, balls_faced, fours, sixes
- Bowling: wickets, overs_bowled, runs_conceded
- Derived: strike_rate = 100 × runs / balls_faced, economy = 6 × runs_conceded / overs

## Architecture: Two-Stage Context-Engineered Model

### Why Two Stages?

Not every player bats or bowls in a T20. A player picked at #8 may not bat if the top order scores enough. Predicting "0 runs" for them conflates "did not bat" with "batted and scored 0". The two-stage approach cleanly separates these:

```
Stage 1: P(bats), P(bowls)   — Binary classification (BCE loss)
Stage 2: E[runs | bats], ...  — Regression only on rows where opportunity occurred (Huber loss)
Combined: E[runs] = P(bats) × E[runs | bats]
```

### Model Components

| Component | Architecture | Dims | Purpose |
|---|---|---|---|
| **PlayerEncoder** | 2-layer SASRec Transformer | 128d, 4 heads | Encodes last 20 match performances into a player embedding |
| **MatchContextEncoder** | 2-layer MLP | 8 → 64 | Encodes venue, opponent, toss, recency, season |
| **Opportunity Heads** | Linear(192 → 1) × 2 | — | P(bats) and P(bowls) via sigmoid |
| **Performance Heads** | MLP(192 → 128 → k) × 2 | — | E[runs, balls, 4s, 6s \| bats] and E[wkts, overs, RC \| bowls] |

Total parameters: **376,393**

### Input Features Per Historical Match

| Feature Group | Fields |
|---|---|
| Performance (normalized) | runs, balls_faced, fours, sixes, wickets, overs_bowled, runs_conceded, dot_balls |
| Binary flags | did_bat, did_bowl |
| Context IDs (embedded) | venue_id, opponent_id |
| Context scalars | toss_won, toss_bat, recency (days/365), month_sin, month_cos |

### Data Pipeline

1. **Parser** (`data/parser.py`): Ball-by-ball JSON → match_info + player_match_stats parquet
   - Cricket-correct: wides don't count as balls faced, no-ball free-hits handled, run-out credited correctly, bowler gets no wicket credit for run-outs
   - DNB represented as `NaN` (not 0)
   - 18 unit tests validate cricket rules

2. **Dataset** (`training/dataset.py`): Time-safe sequence builder
   - Global date-based train/val/test split (70/15/15)
   - Max 20-match history per player, left-padded with attention masks
   - Normalization stats computed only from training set

3. **Training** (`training/train.py`): Joint two-stage training
   - Role-aware masked losses: batting loss only for batters, bowling loss only for bowlers
   - AdamW optimizer, OneCycleLR scheduler
   - Best model selected by validation loss (early stopping patience = 10)

## Results

### Test Set Performance

| Metric | Rolling Baseline | Transformer | Improvement |
|---|---|---|---|
| **Combined runs MAE** | 11.49 | **10.53** | -8.4% |
| **Combined wickets MAE** | 0.58 | **0.53** | -8.6% |
| Conditional runs MAE (given bat) | 13.02 | 12.56 | -3.5% |
| Conditional wickets MAE (given bowl) | 0.91 | 0.83 | -8.8% |
| Bat opportunity accuracy | 0.777 | **0.780** | +0.4% |
| Bowl opportunity accuracy | 0.856 | **0.872** | +1.9% |

The transformer beats the rolling-average baseline across all metrics. The improvement is most pronounced in combined metrics (which matter for end-to-end predictions) and bowling opportunity detection.

### Interpretation

- **MAE of 10.53 runs**: For a T20 where individual scores range 0–100+, predicting within ~10 runs is reasonable. Cricket is inherently high-variance.
- **Bowl opportunity accuracy 87.2%**: The model learns which players are primary bowlers vs part-timers.
- **Wickets MAE 0.83**: Most bowlers take 0–3 wickets; sub-1 MAE is strong.

## Design Decisions & Trade-offs

### Why Transformer Over Simpler Models?

| Alternative | Drawback |
|---|---|
| Rolling average | No context awareness (ignores venue, opponent, conditions) |
| XGBoost/Linear | Cannot model sequential dependencies across career form |
| LSTM | Positional information lost; transformer attention better for variable-gap sequences |

The transformer's self-attention naturally handles irregular match gaps (a player might play 3 matches in a week during a World Cup, then none for 3 months) through explicit recency features.

### Why Not a Single Regression Head?

Zero-inflated targets. If a player doesn't bat (40% of #7–#11 batters), the model must learn to predict 0 without confusing it with "batted and scored 0". The two-stage separation is cleaner and more interpretable.

### Sequence Length = 20

- **Too short** (5): Loses career context, can't distinguish a bad patch from a bad player
- **Too long** (50): Most T20 players have <30 total international matches; padding dominates
- **20**: Covers ~1–2 years of active play, balances signal vs padding

## Risks & Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| **Data leakage** | Inflated metrics | Time-safe split; all features use only past data; shift(1) in baselines |
| **Small dataset** (~66K player-match rows) | Overfitting | Small model (376K params), dropout 0.1, weight decay 1e-4, early stopping |
| **Cold-start players** (debut/few matches) | Poor predictions | Padded sequences with attention masks; fallback to global priors |
| **Venue sparsity** | Some venues have <5 matches | Learned venue embeddings with UNK fallback for unseen venues |
| **Changing conditions** (pitch, weather) | Not captured | Partially captured via venue + season; explicit weather features would help |
| **Role changes** | A player's role may evolve | Transformer captures recent form; opportunity heads adapt dynamically |
| **Batting order unknown** | Can't predict who bats where | P(bats) head learned from data; could improve with explicit batting position |

## Production Considerations

### Inference Latency

- 22 players × single forward pass = ~5ms on CPU, <1ms on GPU
- Can batch all 22 players in a single forward pass with minor refactoring
- Embeddings can be pre-computed and cached between matches

### Retraining Cadence

- After every international T20 series (roughly monthly)
- Vocabulary (venue/opponent IDs) grows slowly; retrain handles new entries via UNK

### Monitoring

- Track per-match average MAE over time to detect model drift
- Alert if opportunity accuracy drops below baseline threshold
- Log prediction confidence (P(bat), P(bowl)) distribution shifts

## File Structure

```
├── data/parser.py            # Ball-by-ball JSON → structured parquet
├── training/
│   ├── dataset.py            # Time-safe dataset, vocab, normalization
│   ├── baselines.py          # Rolling-average baseline
│   └── train.py              # Training loop with eval
├── models/
│   ├── player_encoder.py     # SASRec transformer + context encoder
│   └── prediction_heads.py   # Two-stage prediction heads
├── pipeline/predictor.py     # Post-toss inference pipeline
├── tests/test_parser.py      # 18 cricket-rule unit tests
├── main.py                   # Demo CLI
└── artifacts/                # Parquet data + model checkpoints
```
