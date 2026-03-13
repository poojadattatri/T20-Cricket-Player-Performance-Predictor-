"""
Post-toss inference pipeline.

Given 22 players (two playing XIs), venue, date, and toss outcome,
produce per-player predicted batting and bowling performance.

Two-stage: P(opportunity) * E[performance | opportunity]
"""

import math
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch

from models.player_encoder import MatchContextEncoder, PlayerEncoder
from models.prediction_heads import CricketPredictor
from training.dataset import MAX_SEQ_LEN, PERF_COLS


def load_model(checkpoint_path: str, device: str = "cpu"):
    """Load trained model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    vocab = checkpoint["vocab"]
    norm_stats = checkpoint["norm_stats"]

    num_venues = len(vocab["venue_to_id"]) + 1
    num_opponents = len(vocab["opponent_to_id"]) + 1

    encoder = PlayerEncoder(num_venues=num_venues, num_opponents=num_opponents)
    context_encoder = MatchContextEncoder(num_venues=num_venues, num_opponents=num_opponents)
    model = CricketPredictor(encoder, context_encoder)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, vocab, norm_stats


def build_player_history_tensor(
    player_id: str,
    match_date: pd.Timestamp,
    player_df: pd.DataFrame,
    norm_stats: dict,
    vocab: dict,
    max_seq_len: int = MAX_SEQ_LEN,
):
    """Build the history sequence tensor for a single player up to match_date."""
    history = player_df[
        (player_df["player_id"] == player_id) & (player_df["date"] < match_date)
    ].sort_values("date").tail(max_seq_len)

    seq_len = len(history)
    pad_len = max_seq_len - seq_len

    perf_features = np.zeros((max_seq_len, 10), dtype=np.float32)
    context_ids = np.zeros((max_seq_len, 2), dtype=np.int64)
    context_scalars = np.zeros((max_seq_len, 5), dtype=np.float32)

    if seq_len > 0:
        vals = history[
            ["runs", "balls_faced", "fours", "sixes", "wickets", "overs_bowled",
             "runs_conceded", "dot_balls", "did_bat", "did_bowl",
             "toss_won", "toss_bat"]
        ].values
        venues = history["venue"].values
        opponents = history["opponent"].values
        dates = history["date"].values

        for i in range(seq_len):
            offset = pad_len + i
            for j in range(8):
                val = vals[i, j]
                if np.isnan(val):
                    perf_features[offset, j] = 0.0
                else:
                    col = PERF_COLS[j]
                    perf_features[offset, j] = (val - norm_stats[col]["mean"]) / norm_stats[col]["std"]
            perf_features[offset, 8] = float(vals[i, 8])
            perf_features[offset, 9] = float(vals[i, 9])

            context_ids[offset, 0] = vocab["venue_to_id"].get(venues[i], 0) if isinstance(venues[i], str) else 0
            context_ids[offset, 1] = vocab["opponent_to_id"].get(opponents[i], 0)

            context_scalars[offset, 0] = float(vals[i, 10]) if not np.isnan(vals[i, 10]) else 0.0
            context_scalars[offset, 1] = float(vals[i, 11]) if not np.isnan(vals[i, 11]) else 0.0

            if i > 0:
                days_gap = (dates[i] - dates[i - 1]) / np.timedelta64(1, "D")
                context_scalars[offset, 2] = min(days_gap / 365.0, 1.0)
            else:
                context_scalars[offset, 2] = 0.5

            month = pd.Timestamp(dates[i]).month
            context_scalars[offset, 3] = math.sin(2 * math.pi * month / 12)
            context_scalars[offset, 4] = math.cos(2 * math.pi * month / 12)

    mask = np.zeros(max_seq_len, dtype=np.float32)
    mask[pad_len:] = 1.0

    return (
        torch.from_numpy(perf_features).unsqueeze(0),
        torch.from_numpy(context_ids).unsqueeze(0),
        torch.from_numpy(context_scalars).unsqueeze(0),
        torch.from_numpy(mask).unsqueeze(0),
        seq_len,
    )


def build_target_context(
    venue: str,
    opponent: str,
    toss_won: bool,
    toss_decision: str,
    match_date: pd.Timestamp,
    last_match_date: pd.Timestamp | None,
    vocab: dict,
):
    """Build the target match context vector."""
    venue_id = vocab["venue_to_id"].get(venue, 0)
    opponent_id = vocab["opponent_to_id"].get(opponent, 0)
    batting_first = 1.0 if toss_decision == "bat" else 0.0
    recency = 0.5
    if last_match_date is not None:
        recency = min((match_date - last_match_date).days / 365.0, 1.0)

    month = match_date.month
    ctx = np.array([
        float(venue_id), float(opponent_id),
        float(toss_won), float(toss_decision == "bat"),
        batting_first, recency,
        math.sin(2 * math.pi * month / 12),
        math.cos(2 * math.pi * month / 12),
    ], dtype=np.float32)

    return torch.from_numpy(ctx).unsqueeze(0)


def predict_match(
    team1_players: list[dict],
    team2_players: list[dict],
    venue: str,
    match_date: str,
    toss_winner: str,
    toss_decision: str,
    team1_name: str,
    team2_name: str,
    model: CricketPredictor,
    player_df: pd.DataFrame,
    vocab: dict,
    norm_stats: dict,
    device: str = "cpu",
):
    """
    Predict performance for all 22 players.

    Args:
        team1_players: [{"name": "...", "player_id": "..."}]
        team2_players: same format
        venue: ground name
        match_date: "YYYY-MM-DD"
        toss_winner: team name that won toss
        toss_decision: "bat" or "field"
        team1_name, team2_name: team names
        model, player_df, vocab, norm_stats: loaded artifacts

    Returns:
        list of dicts with per-player predictions
    """
    match_date = pd.Timestamp(match_date)
    results = []

    all_players = [
        (p, team1_name, team2_name) for p in team1_players
    ] + [
        (p, team2_name, team1_name) for p in team2_players
    ]

    for player_info, team, opponent in all_players:
        player_id = player_info["player_id"]
        player_name = player_info["name"]

        perf_seq, ctx_ids, ctx_scalars, attn_mask, seq_len = build_player_history_tensor(
            player_id, match_date, player_df, norm_stats, vocab
        )

        toss_won = toss_winner == team

        # Determine batting first
        if toss_won:
            batting_first = toss_decision == "bat"
        else:
            batting_first = toss_decision != "bat"

        # Find last match date for recency
        player_hist = player_df[
            (player_df["player_id"] == player_id) & (player_df["date"] < match_date)
        ]
        last_date = player_hist["date"].max() if len(player_hist) > 0 else None

        target_ctx = build_target_context(
            venue, opponent, toss_won, toss_decision, match_date, last_date, vocab
        )

        # Cold-start fallback: if zero history, use global priors
        if seq_len == 0:
            results.append({
                "player_name": player_name,
                "player_id": player_id,
                "team": team,
                "opponent": opponent,
                "matches_in_history": 0,
                "p_bat": 0.70,
                "p_bowl": 0.45,
                "pred_runs_given_bat": norm_stats.get("runs", {}).get("mean", 15.0),
                "pred_balls_given_bat": norm_stats.get("balls_faced", {}).get("mean", 13.0),
                "pred_fours_given_bat": norm_stats.get("fours", {}).get("mean", 1.5),
                "pred_sixes_given_bat": norm_stats.get("sixes", {}).get("mean", 0.7),
                "pred_sr": 100.0,
                "pred_wickets_given_bowl": norm_stats.get("wickets", {}).get("mean", 0.9),
                "pred_overs_given_bowl": norm_stats.get("overs_bowled", {}).get("mean", 2.5),
                "pred_runs_conceded_given_bowl": norm_stats.get("runs_conceded", {}).get("mean", 20.0),
                "pred_economy": 8.0,
                "expected_runs": round(0.70 * norm_stats.get("runs", {}).get("mean", 15.0), 1),
                "expected_wickets": round(0.45 * norm_stats.get("wickets", {}).get("mean", 0.9), 2),
                "batting_first": batting_first,
            })
            continue

        with torch.no_grad():
            perf_seq = perf_seq.to(device)
            ctx_ids = ctx_ids.to(device)
            ctx_scalars = ctx_scalars.to(device)
            attn_mask = attn_mask.to(device)
            target_ctx = target_ctx.to(device)

            outputs = model(perf_seq, ctx_ids, ctx_scalars, attn_mask, target_ctx)

        p_bat = torch.sigmoid(outputs["p_bat_logit"]).item()
        p_bowl = torch.sigmoid(outputs["p_bowl_logit"]).item()
        bat_pred = outputs["bat_pred"].squeeze(0).cpu().numpy()
        bowl_pred = outputs["bowl_pred"].squeeze(0).cpu().numpy()

        # Clamp predictions to non-negative and replace any NaN with 0
        bat_pred = np.nan_to_num(np.maximum(bat_pred, 0), nan=0.0)
        bowl_pred = np.nan_to_num(np.maximum(bowl_pred, 0), nan=0.0)
        p_bat = 0.5 if np.isnan(p_bat) else p_bat
        p_bowl = 0.5 if np.isnan(p_bowl) else p_bowl

        pred_runs = bat_pred[0]
        pred_balls = bat_pred[1]
        pred_fours = bat_pred[2]
        pred_sixes = bat_pred[3]
        pred_wickets = bowl_pred[0]
        pred_overs = bowl_pred[1]
        pred_runs_conceded = bowl_pred[2]

        # Derived metrics
        pred_sr = 100 * pred_runs / max(pred_balls, 1)
        pred_econ = 6 * pred_runs_conceded / max(pred_overs, 0.1)

        # Combined: E[stat] = P(opp) * E[stat|opp]
        combined_runs = p_bat * pred_runs
        combined_wickets = p_bowl * pred_wickets

        results.append({
            "player_name": player_name,
            "player_id": player_id,
            "team": team,
            "opponent": opponent,
            "matches_in_history": seq_len,
            "p_bat": round(p_bat, 3),
            "p_bowl": round(p_bowl, 3),
            "pred_runs_given_bat": round(pred_runs, 1),
            "pred_balls_given_bat": round(pred_balls, 1),
            "pred_fours_given_bat": round(pred_fours, 1),
            "pred_sixes_given_bat": round(pred_sixes, 1),
            "pred_sr": round(pred_sr, 1),
            "pred_wickets_given_bowl": round(pred_wickets, 2),
            "pred_overs_given_bowl": round(pred_overs, 1),
            "pred_runs_conceded_given_bowl": round(pred_runs_conceded, 1),
            "pred_economy": round(pred_econ, 1),
            "expected_runs": round(combined_runs, 1),
            "expected_wickets": round(combined_wickets, 2),
            "batting_first": batting_first,
        })

    return results


def format_predictions(predictions: list[dict], team1_name: str, team2_name: str) -> str:
    """Format predictions into a readable table."""
    lines = []
    lines.append("=" * 100)
    lines.append("POST-TOSS MATCH PREDICTION")
    lines.append("=" * 100)

    for team_name in [team1_name, team2_name]:
        team_preds = [p for p in predictions if p["team"] == team_name]
        batting_order = "BATTING FIRST" if team_preds[0]["batting_first"] else "BOWLING FIRST"
        opponent = team_preds[0]["opponent"]

        lines.append(f"\n{'─' * 100}")
        lines.append(f"  {team_name} vs {opponent}  ({batting_order})")
        lines.append(f"{'─' * 100}")

        # Batting predictions
        lines.append(f"\n  {'BATTING':60s} P(bat)  Runs  Balls    SR  4s  6s  E[Runs]")
        lines.append(f"  {'─' * 90}")

        for p in team_preds:
            hist_str = f"({p['matches_in_history']} matches)" if p["matches_in_history"] < 10 else ""
            name_str = f"  {p['player_name']:<30s} {hist_str:<28s}"
            lines.append(
                f"{name_str}"
                f"  {p['p_bat']:.2f}"
                f"  {p['pred_runs_given_bat']:5.1f}"
                f"  {p['pred_balls_given_bat']:5.1f}"
                f"  {p['pred_sr']:5.1f}"
                f"  {p['pred_fours_given_bat']:3.1f}"
                f"  {p['pred_sixes_given_bat']:3.1f}"
                f"  {p['expected_runs']:7.1f}"
            )

        # Bowling predictions
        bowlers = [p for p in team_preds if p["p_bowl"] > 0.15]
        if bowlers:
            lines.append(f"\n  {'BOWLING':60s} P(bowl) Wkts  Overs  Econ  RC  E[Wkts]")
            lines.append(f"  {'─' * 90}")

            for p in bowlers:
                name_str = f"  {p['player_name']:<58s}"
                lines.append(
                    f"{name_str}"
                    f"  {p['p_bowl']:.2f}"
                    f"  {p['pred_wickets_given_bowl']:5.2f}"
                    f"  {p['pred_overs_given_bowl']:5.1f}"
                    f"  {p['pred_economy']:5.1f}"
                    f"  {p['pred_runs_conceded_given_bowl']:4.1f}"
                    f"  {p['expected_wickets']:7.2f}"
                )

    lines.append(f"\n{'=' * 100}")
    return "\n".join(lines)
