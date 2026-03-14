# T20 Cricket Player Performance Predictor

## Problem

Given 22 players (both XIs), venue, date, and post-toss information, predict **per-player** batting and bowling performance in a men's international T20.

**Outputs:** Batting — runs, balls_faced, fours, sixes. Bowling — wickets, overs_bowled, runs_conceded. Derived: strike rate, economy.

---

## System Design

**Post-toss, over-level predictor:** After the toss, the over-level model produces per-over predictions for each player. When in-play data exists (overs already bowled), predictions condition on that prefix and rollout the rest.

```
Inputs: 22 players, venue, date, toss (winner + bat/field), optional in-play overs
    ↓
Per player: history (last 20 matches) + match context → PlayerEncoder + MatchContextEncoder → global embed
    ↓
Over sequence (actual prefix + simulated rest) → OverContextEncoder → batting/bowling heads
    ↓
Output: Per-player predicted (and actual) totals + over-by-over trajectory
```

**Components:**
- **Data:** Ball-by-ball JSON → match/player/over parquet. Time-based train/val/test split; normalization from training only.
- **Player representation:** Transformer over last 20 matches + MLP for venue/opponent/toss/recency → 192-dim global embedding.
- **Over-level model:** Transformer over over-sequence (8 features/over), conditioned on global embed. Heads predict runs (batting) and runs conceded + wickets (bowling). Rollout: prefix with actual overs when in-play, then fill remaining overs.
- **Inference:** Over-level simulation per player → aggregate to match totals; optional over-by-over comparison with actuals.

---

## Model Architecture

| Component | Role | Output |
|-----------|------|--------|
| **PlayerEncoder** (transformer) | Encode last 20 matches (performance + context per match) | 128-dim history embedding |
| **MatchContextEncoder** (MLP) | Venue, opponent, toss, recency, season | 64-dim context embedding |
| **OverContextEncoder** (transformer) | Sequence of overs (actual + simulated) | Hidden state per over |
| **Batting / Bowling heads** | Per-over runs (and dismissal) / runs conceded + wickets | Match totals via aggregation |

History + context → global embed; over encoder + global embed → per-over representation → heads. In-play: actual overs form the prefix; model rolls out the rest.

---

## Data & Training

- **Parser** (`data/parser.py`): JSON → match_info, player_match_stats, player_over_stats (cricket-correct: wides, no-balls, DNB as NaN).
- **Split:** Time-based (e.g. 70/15/15). Over-level sequences (max 20 overs); vocab for venue, opponent, bowler, batter.
- **Training** (`training/train_over.py`): MSE/Huber for runs, BCE for dismissal/wickets; only on valid bat/bowl positions.
- **Baseline:** Rolling averages (P(opportunity) × E[stat | opportunity]); used in `python main.py --evaluate`.

---

## Results & Prediction Quality

Demo runs are in `results/ind_vs_nz.txt` and `results/ind_vs_eng.txt` (India vs New Zealand, India vs England). Regenerate:

```bash
python main.py --team1 India --team2 "New Zealand" > results/ind_vs_nz.txt
python main.py --team1 India --team2 England > results/ind_vs_eng.txt
```

### How to read the results

- **Batting:** Each row shows an over. The number in the total column is the **model’s predicted** match total for that player at that over. The row labeled **"Actual (dismissed)"** is the **real** score (ground truth). So to evaluate the model: compare the **last predicted** total (the row just before "Actual (dismissed)") with the actual.
- **Bowling:** Rows show **predicted** wickets and runs conceded at each over; the **"Actual"** row at the bottom is the real match total.

### How well the model predicted

**Batting — runs**
- **Last predicted vs actual:** e.g. SV Samson (IND vs ENG): last predicted 119 (over 12), actual 89 → model over-predicted by 30. Abhishek Sharma (IND vs ENG): last predicted 9, actual 9 → exact. Ishan Kishan: last predicted 39, actual 39 → exact. So the model is often close on short innings and can overshoot on set batters (Samson).
- **Trajectory:** Predicted totals update sensibly over overs; in-play conditioning is working. Short stays (e.g. SA Yadav actual 11, Tilak Varma 21) are in a reasonable range; tail/early collapse (e.g. 0) is harder.
- **Where it drifts:** Final predicted total can overshoot (e.g. Samson 119 vs 89) or occasionally undershoot; comparing last predicted to actual gives the real error.

**Bowling — wickets and economy**
- **Wickets:** Predictions in a reasonable range (e.g. JJ Bumrah IND vs NZ: predicted 4, actual 4). Often within 0–1 of actual (e.g. HH Pandya: pred 3 vs actual 2).
- **Runs conceded:** Systematically **over-predicted**. Examples: Bumrah predicted 39, actual 15; Pandya predicted 68, actual 39; S Dube predicted 51, actual 22. Model is conservative on economy (training on high-scoring T20 data / loss weighting).

**Summary**
- **Strengths:** In-play conditioning works; some batting predictions match actual (e.g. 9, 39); wicket counts plausible; trajectory is coherent.
- **Weaknesses:** Batting can overshoot (e.g. 119 vs 89); economy (runs conceded) biased high. Improving calibration on economy and final-innings batting would help.

---

## Design Choices & Risks

- **Two-stage (opportunity × performance)** at match level; over level uses separate batting/bowling heads and masking.
- **Transformers** for history and over sequence give explicit context and trajectory; time-safe split and past-only features limit leakage; cold-start handled via padding and global priors; venue sparsity via embeddings + UNK.

---

## Repo Layout

```
config.py, main.py
data/parser.py
pipeline/{predictor, over_simulation, features}.py
models/{player_encoder, over_encoder, prediction_heads}.py
training/{dataset, over_dataset, train_over, baselines}.py
results/          # ind_vs_nz.txt, ind_vs_eng.txt
artifacts/        # parquet + best_over_model.pt
```
