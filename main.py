"""
Demo CLI: Post-toss T20 player performance prediction.

Usage:
    python main.py                          # Run default demo match
    python main.py --evaluate               # Run evaluation comparison vs baseline
"""

import argparse
import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import pandas as pd

from pipeline.predictor import format_predictions, load_model, predict_match


ARTIFACTS_DIR = Path("artifacts")
CHECKPOINT_PATH = ARTIFACTS_DIR / "checkpoints" / "best_model.pt"


TOP_TEAMS = {
    "India", "Australia", "England", "New Zealand", "South Africa",
    "Pakistan", "West Indies", "Sri Lanka", "Bangladesh", "Afghanistan",
}


def find_teams_and_players(player_df: pd.DataFrame, match_df: pd.DataFrame):
    """Find a recent test-set match featuring top teams with rich player histories."""
    from training.dataset import time_split

    _, _, test_ids = time_split(match_df)
    test_matches = match_df[match_df["match_id"].isin(test_ids)].sort_values("date", ascending=False)

    # Prefer matches between top-tier teams where players have history
    for _, match in test_matches.iterrows():
        mid = match["match_id"]
        team1, team2 = match["team1"], match["team2"]

        if team1 not in TOP_TEAMS or team2 not in TOP_TEAMS:
            continue

        rows = player_df[player_df["match_id"] == mid]
        t1_players = rows[rows["team"] == team1][["player_name", "player_id"]].drop_duplicates()
        t2_players = rows[rows["team"] == team2][["player_name", "player_id"]].drop_duplicates()

        if len(t1_players) != 11 or len(t2_players) != 11:
            continue

        # Check that most players have >=5 historical matches before this date
        prior = player_df[player_df["date"] < match["date"]]
        history_counts = prior.groupby("player_id").size()
        all_pids = set(t1_players["player_id"]) | set(t2_players["player_id"])
        rich = sum(1 for pid in all_pids if history_counts.get(pid, 0) >= 5)
        if rich >= 16:
            return {
                "match_id": mid,
                "team1_name": team1,
                "team2_name": team2,
                "team1_players": [{"name": r["player_name"], "player_id": r["player_id"]} for _, r in t1_players.iterrows()],
                "team2_players": [{"name": r["player_name"], "player_id": r["player_id"]} for _, r in t2_players.iterrows()],
                "venue": match["venue"],
                "date": str(match["date"].date()),
                "toss_winner": match["toss_winner"],
                "toss_decision": match["toss_decision"],
                "actual_winner": match["winner"],
            }

    return None


def run_demo():
    """Run prediction on a recent test match and display results."""
    print("Loading model and data...")
    device = "cpu"
    model, vocab, norm_stats = load_model(str(CHECKPOINT_PATH), device=device)

    match_df = pd.read_parquet(ARTIFACTS_DIR / "match_info.parquet")
    player_df = pd.read_parquet(ARTIFACTS_DIR / "player_match_stats.parquet")

    # Merge venue
    venue_map = match_df.set_index("match_id")["venue"].to_dict()
    player_df["venue"] = player_df["match_id"].map(venue_map)

    print("Finding a test match...")
    match_info = find_teams_and_players(player_df, match_df)
    if match_info is None:
        print("ERROR: Could not find a suitable test match.")
        return

    print(f"\nMatch: {match_info['team1_name']} vs {match_info['team2_name']}")
    print(f"Venue: {match_info['venue']}")
    print(f"Date:  {match_info['date']}")
    print(f"Toss:  {match_info['toss_winner']} won, chose to {match_info['toss_decision']}")
    print(f"Actual winner: {match_info['actual_winner']}")

    predictions = predict_match(
        team1_players=match_info["team1_players"],
        team2_players=match_info["team2_players"],
        venue=match_info["venue"],
        match_date=match_info["date"],
        toss_winner=match_info["toss_winner"],
        toss_decision=match_info["toss_decision"],
        team1_name=match_info["team1_name"],
        team2_name=match_info["team2_name"],
        model=model,
        player_df=player_df,
        vocab=vocab,
        norm_stats=norm_stats,
        device=device,
    )

    output = format_predictions(predictions, match_info["team1_name"], match_info["team2_name"])
    print(output)

    # Compare with actuals for players who batted/bowled
    print("\n" + "=" * 100)
    print("ACTUAL vs PREDICTED (players who batted)")
    print("=" * 100)

    actual_rows = player_df[player_df["match_id"] == match_info["match_id"]]
    print(f"\n  {'Player':<30s} {'Team':<20s} {'Actual':>8s} {'Pred':>8s} {'Error':>8s}")
    print(f"  {'─' * 80}")

    for pred in predictions:
        actual = actual_rows[actual_rows["player_id"] == pred["player_id"]]
        if len(actual) == 0:
            continue
        actual = actual.iloc[0]
        if actual["did_bat"]:
            actual_runs = actual["runs"]
            pred_runs = pred["expected_runs"]
            error = pred_runs - actual_runs
            print(f"  {pred['player_name']:<30s} {pred['team']:<20s} {actual_runs:8.0f} {pred_runs:8.1f} {error:+8.1f}")


def run_evaluation():
    """Run full evaluation comparison: model vs baseline on test set."""
    from training.baselines import run_baseline_report

    print("=" * 60)
    print("BASELINE RESULTS")
    print("=" * 60)
    baseline_results = run_baseline_report(str(ARTIFACTS_DIR))

    print("\n\n")
    print("=" * 60)
    print("TRANSFORMER MODEL RESULTS")
    print("=" * 60)

    # Load test metrics from checkpoint
    metrics_path = ARTIFACTS_DIR / "checkpoints" / "test_metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            test_metrics = json.load(f)

        print(f"\n--- Stage 1: Opportunity Classification ---")
        print(f"  Bat opportunity accuracy:  {test_metrics.get('bat_opp_acc', -1):.3f}")
        print(f"  Bowl opportunity accuracy: {test_metrics.get('bowl_opp_acc', -1):.3f}")

        print(f"\n--- Stage 2: Conditional Performance (given opportunity) ---")
        for key in ["cond_runs_mae", "cond_balls_mae", "cond_fours_mae", "cond_sixes_mae",
                     "cond_wickets_mae", "cond_overs_mae", "cond_runs_conceded_mae"]:
            if key in test_metrics:
                label = key.replace("cond_", "").replace("_mae", "")
                print(f"  {label:20s}  MAE={test_metrics[key]:7.2f}")

        print(f"\n--- Combined: E[stat] = P(opp) * E[stat|opp] ---")
        print(f"  runs                  MAE={test_metrics.get('combined_runs_mae', -1):7.2f}")
        print(f"  wickets               MAE={test_metrics.get('combined_wickets_mae', -1):7.2f}")
    else:
        print("  Test metrics not found. Run training first.")

    # Comparison table
    print("\n\n")
    print("=" * 60)
    print("COMPARISON: BASELINE vs TRANSFORMER")
    print("=" * 60)
    if metrics_path.exists():
        print(f"\n  {'Metric':<35s} {'Baseline':>10s} {'Transformer':>12s} {'Delta':>10s}")
        print(f"  {'─' * 70}")

        # (label, baseline, transformer, higher_is_better)
        comparisons = [
            ("Combined runs MAE", baseline_results.get("combined_runs_mae", -1), test_metrics.get("combined_runs_mae", -1), False),
            ("Combined wickets MAE", baseline_results.get("combined_wickets_mae", -1), test_metrics.get("combined_wickets_mae", -1), False),
            ("Cond. runs MAE", baseline_results.get("conditional_runs_mae", -1), test_metrics.get("cond_runs_mae", -1), False),
            ("Cond. wickets MAE", baseline_results.get("conditional_wickets_mae", -1), test_metrics.get("cond_wickets_mae", -1), False),
            ("Bat opp accuracy", baseline_results.get("did_bat_accuracy", -1), test_metrics.get("bat_opp_acc", -1), True),
            ("Bowl opp accuracy", baseline_results.get("did_bowl_accuracy", -1), test_metrics.get("bowl_opp_acc", -1), True),
        ]

        for label, bl, tr, higher_better in comparisons:
            if bl > 0 and tr > 0:
                delta = tr - bl
                if higher_better:
                    tag = "better" if delta > 0 else "worse" if delta < 0 else "same"
                else:
                    tag = "better" if delta < 0 else "worse" if delta > 0 else "same"
                print(f"  {label:<35s} {bl:10.3f} {tr:12.3f} {delta:+10.3f} ({tag})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="T20 Player Performance Predictor")
    parser.add_argument("--evaluate", action="store_true", help="Run evaluation comparison")
    args = parser.parse_args()

    if args.evaluate:
        run_evaluation()
    else:
        run_demo()
