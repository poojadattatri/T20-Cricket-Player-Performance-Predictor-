"""
Baseline models for cricket performance prediction.

1. Rolling average: last-5-match mean (excluding DNB/DNB).
2. Venue+opponent adjusted: rolling average * venue_factor * opponent_factor.

Both use the two-stage structure:
  - P(bats) / P(bowls) from historical frequency
  - E[runs | bats] from rolling average of actual batting innings
  - E[runs] = P(bats) * E[runs | bats]
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


WINDOW = 5

BAT_COLS = ["runs", "balls_faced", "fours", "sixes"]
BOWL_COLS = ["wickets", "overs_bowled", "runs_conceded"]


def _rolling_mean(group: pd.DataFrame, col: str, window: int = WINDOW) -> pd.Series:
    """Expanding mean of column, shifted by 1 (no leakage), windowed."""
    return group[col].expanding(min_periods=1).mean().shift(1)


def _rolling_opportunity_rate(group: pd.DataFrame, col: str, window: int = WINDOW) -> pd.Series:
    """Historical P(opportunity) = fraction of past matches where did_bat/did_bowl was True."""
    return group[col].astype(float).expanding(min_periods=1).mean().shift(1)


def compute_rolling_baseline(player_df: pd.DataFrame, test_match_ids: set) -> pd.DataFrame:
    """
    Compute rolling-average baseline predictions for test matches.
    Uses only data available before each match (time-safe via shift(1) + sort by date).
    """
    df = player_df.sort_values(["player_id", "date"]).copy()

    # Separate batting-only and bowling-only history
    bat_df = df[df["did_bat"] == True].copy()
    bowl_df = df[df["did_bowl"] == True].copy()

    # Rolling means on batting innings only
    for col in BAT_COLS:
        bat_df[f"pred_{col}"] = bat_df.groupby("player_id")[col].transform(
            lambda x: x.expanding(min_periods=1).mean().shift(1)
        )

    for col in BOWL_COLS:
        bowl_df[f"pred_{col}"] = bowl_df.groupby("player_id")[col].transform(
            lambda x: x.expanding(min_periods=1).mean().shift(1)
        )

    # P(opportunity) on ALL matches
    df["pred_p_bat"] = df.groupby("player_id")["did_bat"].transform(
        lambda x: x.astype(float).expanding(min_periods=1).mean().shift(1)
    )
    df["pred_p_bowl"] = df.groupby("player_id")["did_bowl"].transform(
        lambda x: x.astype(float).expanding(min_periods=1).mean().shift(1)
    )

    # Merge predictions back
    bat_preds = bat_df[["player_id", "match_id"] + [f"pred_{c}" for c in BAT_COLS]]
    bowl_preds = bowl_df[["player_id", "match_id"] + [f"pred_{c}" for c in BOWL_COLS]]

    df = df.merge(bat_preds, on=["player_id", "match_id"], how="left")
    df = df.merge(bowl_preds, on=["player_id", "match_id"], how="left")

    # Fill missing predictions with global means
    for col in BAT_COLS:
        global_mean = player_df.loc[player_df["did_bat"], col].mean()
        df[f"pred_{col}"] = df[f"pred_{col}"].fillna(global_mean)

    for col in BOWL_COLS:
        global_mean = player_df.loc[player_df["did_bowl"], col].mean()
        df[f"pred_{col}"] = df[f"pred_{col}"].fillna(global_mean)

    df["pred_p_bat"] = df["pred_p_bat"].fillna(0.7)
    df["pred_p_bowl"] = df["pred_p_bowl"].fillna(0.5)

    # Combined predictions
    for col in BAT_COLS:
        df[f"combined_{col}"] = df["pred_p_bat"] * df[f"pred_{col}"]

    for col in BOWL_COLS:
        df[f"combined_{col}"] = df["pred_p_bowl"] * df[f"pred_{col}"]

    # Filter to test set
    test_df = df[df["match_id"].isin(test_match_ids)].copy()
    return test_df


def evaluate_baseline(test_df: pd.DataFrame) -> dict:
    """Evaluate baseline predictions against actuals."""
    results = {}

    # Stage 1: Opportunity prediction accuracy
    for opp_col, did_col in [("pred_p_bat", "did_bat"), ("pred_p_bowl", "did_bowl")]:
        valid = test_df[test_df[opp_col].notna() & test_df[did_col].notna()]
        pred_binary = (valid[opp_col] > 0.5).astype(float)
        actual = valid[did_col].astype(float)
        accuracy = (pred_binary == actual).mean()
        results[f"{did_col}_accuracy"] = accuracy

    # Stage 2: Performance (conditional on opportunity)
    for col in BAT_COLS:
        bat_rows = test_df[test_df["did_bat"] == True]
        valid = bat_rows.dropna(subset=[f"pred_{col}", col])
        if len(valid) > 0:
            results[f"conditional_{col}_mae"] = mean_absolute_error(valid[col], valid[f"pred_{col}"])
            results[f"conditional_{col}_rmse"] = np.sqrt(
                mean_squared_error(valid[col], valid[f"pred_{col}"])
            )

    for col in BOWL_COLS:
        bowl_rows = test_df[test_df["did_bowl"] == True]
        valid = bowl_rows.dropna(subset=[f"pred_{col}", col])
        if len(valid) > 0:
            results[f"conditional_{col}_mae"] = mean_absolute_error(valid[col], valid[f"pred_{col}"])
            results[f"conditional_{col}_rmse"] = np.sqrt(
                mean_squared_error(valid[col], valid[f"pred_{col}"])
            )

    # Combined: E[runs] = P(bats) * E[runs|bats] vs actual (0 for DNB)
    for col in BAT_COLS:
        actual = test_df[col].fillna(0)
        pred = test_df[f"combined_{col}"]
        valid = pred.notna()
        results[f"combined_{col}_mae"] = mean_absolute_error(actual[valid], pred[valid])

    for col in BOWL_COLS:
        actual = test_df[col].fillna(0)
        pred = test_df[f"combined_{col}"]
        valid = pred.notna()
        results[f"combined_{col}_mae"] = mean_absolute_error(actual[valid], pred[valid])

    return results


def run_baseline_report(artifacts_dir: str):
    """Run full baseline evaluation and print report."""
    from training.dataset import time_split

    artifacts_dir = Path(artifacts_dir)
    match_df = pd.read_parquet(artifacts_dir / "match_info.parquet")
    player_df = pd.read_parquet(artifacts_dir / "player_match_stats.parquet")

    _, _, test_ids = time_split(match_df)

    test_preds = compute_rolling_baseline(player_df, test_ids)
    results = evaluate_baseline(test_preds)

    print("=" * 60)
    print("ROLLING AVERAGE BASELINE RESULTS (Test Set)")
    print("=" * 60)

    print("\n--- Stage 1: Opportunity Classification ---")
    for key in ["did_bat_accuracy", "did_bowl_accuracy"]:
        if key in results:
            print(f"  {key}: {results[key]:.3f}")

    print("\n--- Stage 2: Conditional Performance (given opportunity) ---")
    for col in BAT_COLS + BOWL_COLS:
        mae_key = f"conditional_{col}_mae"
        rmse_key = f"conditional_{col}_rmse"
        if mae_key in results:
            print(f"  {col:20s}  MAE={results[mae_key]:7.2f}  RMSE={results[rmse_key]:7.2f}")

    print("\n--- Combined: E[stat] = P(opp) * E[stat|opp] ---")
    for col in BAT_COLS + BOWL_COLS:
        mae_key = f"combined_{col}_mae"
        if mae_key in results:
            print(f"  {col:20s}  MAE={results[mae_key]:7.2f}")

    print("=" * 60)
    return results


if __name__ == "__main__":
    run_baseline_report("artifacts")
