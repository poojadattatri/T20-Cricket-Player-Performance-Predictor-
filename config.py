"""
Project configuration: paths and constants used across pipeline and CLI.
"""

from pathlib import Path

# Artifacts and checkpoints (over-level model only)
ARTIFACTS_DIR = Path("artifacts")
OVER_CHECKPOINT_PATH = ARTIFACTS_DIR / "checkpoints" / "best_over_model.pt"

# T20 innings length (overs)
INNINGS_MAX_OVERS = 20

# T20 rule: maximum overs one bowler can bowl in an innings
MAX_OVERS_PER_BOWLER = 4

# Maximum runs possible in one over (6 balls × 6 runs)
MAX_RUNS_PER_OVER = 36

# Demo mode: when picking a test match, prefer these teams (strong history coverage)
TOP_TEAMS = {
    "India", "Australia", "England", "New Zealand", "South Africa",
    "Pakistan", "West Indies", "Sri Lanka", "Bangladesh", "Afghanistan",
}
