"""
Demo CLI: Post-toss T20 player performance prediction.

Usage:
    python main.py              # Over-by-over in-play predictions for a test match (all batters)
    python main.py --evaluate   # Run evaluation comparison vs baseline
"""

import argparse
import json
import warnings

warnings.filterwarnings("ignore")

import pandas as pd

from config import ARTIFACTS_DIR, OVER_CHECKPOINT_PATH, TOP_TEAMS
from pipeline.predictor import (
    format_over_by_over,
    load_over_model,
    predict_match_over,
)


def find_teams_and_players(
    player_df: pd.DataFrame,
    match_df: pd.DataFrame,
    team1_filter: str | None = None,
    team2_filter: str | None = None,
):
    """
    Find a recent test-set match featuring top teams with rich player histories.
    If team1_filter and team2_filter are provided, only matches between those two teams (in either order) are considered.
    Returns a dict with match_id, team names, venue, date, toss info, and lists of
    team1_players / team2_players (each item: {"name", "player_id"}), or None if none found.
    """
    from training.dataset import time_split

    _, _, test_ids = time_split(match_df)
    test_matches = match_df[match_df["match_id"].isin(test_ids)].sort_values("date", ascending=False)
    if team1_filter and team2_filter:
        mask = (
            ((test_matches["team1"] == team1_filter) & (test_matches["team2"] == team2_filter))
            | ((test_matches["team1"] == team2_filter) & (test_matches["team2"] == team1_filter))
        )
        test_matches = test_matches[mask]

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


def run_demo(team1_filter: str | None = None, team2_filter: str | None = None):
    """Run over-by-over in-play prediction on a recent test match; show all batters and bowlers."""
    print("Loading model (over-live) and data...")
    device = "cpu"
    over_model, history_encoder, context_encoder, vocab, norm_stats = load_over_model(
        str(OVER_CHECKPOINT_PATH), device=device
    )
    over_df = pd.read_parquet(ARTIFACTS_DIR / "player_over_stats.parquet")
    match_df = pd.read_parquet(ARTIFACTS_DIR / "match_info.parquet")
    player_df = pd.read_parquet(ARTIFACTS_DIR / "player_match_stats.parquet")

    venue_map = match_df.set_index("match_id")["venue"].to_dict()
    player_df["venue"] = player_df["match_id"].map(venue_map)

    print("Finding a test match...")
    match_info = find_teams_and_players(
        player_df, match_df,
        team1_filter=team1_filter,
        team2_filter=team2_filter,
    )
    if match_info is None:
        print("ERROR: Could not find a suitable test match.")
        return

    print(f"\nMatch: {match_info['team1_name']} vs {match_info['team2_name']}")
    print(f"Venue: {match_info['venue']}")
    print(f"Date:  {match_info['date']}")
    print(f"Toss:  {match_info['toss_winner']} won, chose to {match_info['toss_decision']}")
    print(f"Actual winner: {match_info['actual_winner']}")

    predictions = predict_match_over(
        team1_players=match_info["team1_players"],
        team2_players=match_info["team2_players"],
        venue=match_info["venue"],
        match_date=match_info["date"],
        toss_winner=match_info["toss_winner"],
        toss_decision=match_info["toss_decision"],
        team1_name=match_info["team1_name"],
        team2_name=match_info["team2_name"],
        over_model=over_model,
        history_encoder=history_encoder,
        context_encoder=context_encoder,
        match_id=match_info["match_id"],
        over_df=over_df,
        player_df=player_df,
        vocab=vocab,
        norm_stats=norm_stats,
        device=device,
        match_model=None,
        inference_mode="in_play",
        debug_player_id=None,
        debug_all_batters=True,
    )

    output = format_over_by_over(
        predictions, match_info["team1_name"], match_info["team2_name"]
    )
    print(output)


def run_evaluation():
    """Run evaluation: baseline on test set, and over-level model validation metrics if available."""
    from training.baselines import run_baseline_report

    print("=" * 60)
    print("BASELINE RESULTS (test set)")
    print("=" * 60)
    run_baseline_report(str(ARTIFACTS_DIR))

    over_metrics_path = ARTIFACTS_DIR / "checkpoints" / "over_val_metrics.json"
    if over_metrics_path.exists():
        print("\n\n")
        print("=" * 60)
        print("OVER-LEVEL MODEL (validation metrics)")
        print("=" * 60)
        with open(over_metrics_path) as f:
            over_metrics = json.load(f)
        print(f"  Val loss:     {over_metrics.get('loss', -1):.4f}")
        print(f"  Val bat loss: {over_metrics.get('bat_loss', -1):.4f}")
        print(f"  Val bowl loss:{over_metrics.get('bowl_loss', -1):.4f}")
        print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="T20 Player Performance Predictor")
    parser.add_argument("--evaluate", action="store_true", help="Run evaluation: baseline (test set) and over-level val metrics")
    parser.add_argument("--team1", type=str, default=None, help="Filter test match to this team (e.g. India)")
    parser.add_argument("--team2", type=str, default=None, help="Filter test match to other team (e.g. England). Use with --team1.")
    args = parser.parse_args()

    if args.evaluate:
        run_evaluation()
    else:
        run_demo(team1_filter=args.team1, team2_filter=args.team2)
