# T20 Cricket Player Performance Predictor

Predict per-player batting and bowling performance for men's international T20 matches using an over-level transformer model with in-play conditioning.

## Requirements

- **Python**: 3.10+
- **Dependencies**: See `requirements.txt` (PyTorch, pandas, numpy, pyarrow, scikit-learn, tqdm)

## Setup

### 1. Clone and create environment

```bash
cd T20-Cricket-Player-Performance-Predictor-
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Data and artifacts

Ensure the following exist (or run the data pipeline and training first):

- **Parsed data** (in `artifacts/`):
  - `artifacts/match_info.parquet`
  - `artifacts/player_match_stats.parquet`
  - `artifacts/player_over_stats.parquet`

- **Over-level model checkpoint**:
  - `artifacts/checkpoints/best_over_model.pt`

To get ball-by-ball JSONs: go to [Cricsheet Match data](https://cricsheet.org/matches/), download **T20 internationals** (JSON), and extract the files into `t20s_json/`.

To generate parquet data from those JSONs:

```bash
python -c "
from data.parser import parse_directory_to_parquet
from pathlib import Path
parse_directory_to_parquet(Path('t20s_json'), Path('artifacts'))
"
```

To train the over-level model (after data is present):

```bash
python training/train_over.py
```

### 4. Run the demo

Over-by-over in-play predictions for a test match (default: picks a recent test-set match):

```bash
python main.py
```

Optional: restrict to a specific fixture (e.g. India vs New Zealand, or India vs England):

```bash
python main.py --team1 India --team2 "New Zealand"
python main.py --team1 India --team2 England
```

### 5. Run evaluation

Baseline (test set) and over-level validation metrics:

```bash
python main.py --evaluate
```

## Output

- **Demo** (`python main.py`): Prints match details, then over-by-over predicted vs actual for all batters and bowlers as the match progresses.
- **Evaluate** (`python main.py --evaluate`): Prints baseline MAE/accuracy on the test set and over-level validation loss.

## Project layout

```
├── config.py              # Paths, constants (artifacts, checkpoint)
├── data/parser.py         # Ball-by-ball JSON → parquet (match + player stats)
├── pipeline/
│   ├── predictor.py       # Load model, predict_match_over, formatting
│   ├── over_simulation.py # Over-by-over rollout (in-play / pre-match)
│   └── features.py        # Player history and target context tensors
├── models/
│   ├── player_encoder.py  # SASRec-style transformer (player history) + match context MLP
│   ├── over_encoder.py    # Over-level transformer + batting/bowling heads
│   └── prediction_heads.py# Match-level opportunity and performance heads
├── training/
│   ├── dataset.py         # Time-safe train/val/test split, vocab, normalization
│   ├── over_dataset.py    # Over-level sequences for training
│   ├── train_over.py      # Over-level model training
│   └── baselines.py       # Rolling-average baseline
├── main.py                # CLI: demo (over-by-over) or --evaluate
├── results/                # Sample run outputs (ind_vs_nz.txt, ind_vs_eng.txt)
├── artifacts/              # Parquet data + checkpoints
└── REPORT.md               # System design and results
```

To regenerate the sample result files (India vs New Zealand, India vs England):

```bash
python main.py --team1 India --team2 "New Zealand" > results/ind_vs_nz.txt
python main.py --team1 India --team2 England > results/ind_vs_eng.txt
```

See **REPORT.md** for system design, model architecture, and prediction analysis.
