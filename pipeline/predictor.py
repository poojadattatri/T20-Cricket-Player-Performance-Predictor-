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

from models.over_encoder import OverPerformanceModel
from models.player_encoder import MatchContextEncoder, PlayerEncoder
from models.prediction_heads import CricketPredictor
from pipeline.features import build_player_history_tensor, build_target_context
from pipeline.over_simulation import simulate_innings_with_over_model
from training.dataset import MAX_SEQ_LEN, PERF_COLS


def load_model(checkpoint_path: str, device: str = "cpu"):
    """Load trained match-level model (CricketPredictor) from checkpoint. Returns (model, vocab, norm_stats)."""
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


def load_over_model(checkpoint_path: str, device: str = "cpu"):
    """Load over-level model, history encoder, context encoder from checkpoint. Returns (over_model, history_encoder, context_encoder, vocab, norm_stats)."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    vocab = checkpoint["vocab"]
    norm_stats = checkpoint["norm_stats"]

    num_venues = len(vocab["venue_to_id"]) + 1
    num_opponents = len(vocab["opponent_to_id"]) + 1
    num_bowlers = len(vocab.get("bowler_to_id", {}))
    num_batters = len(vocab.get("batter_to_id", {}))

    history_encoder = PlayerEncoder(num_venues=num_venues, num_opponents=num_opponents)
    context_encoder = MatchContextEncoder(num_venues=num_venues, num_opponents=num_opponents)
    global_dim = history_encoder.d_model + 64
    over_model = OverPerformanceModel(
        over_feature_dim=8,
        over_d_model=64,
        global_embed_dim=global_dim,
        num_bowlers=num_bowlers,
        num_batters=num_batters,
    )

    history_encoder.load_state_dict(checkpoint["history_state_dict"])
    context_encoder.load_state_dict(checkpoint["context_state_dict"])
    over_model.load_state_dict(checkpoint["over_state_dict"])

    history_encoder.to(device).eval()
    context_encoder.to(device).eval()
    over_model.to(device).eval()

    return over_model, history_encoder, context_encoder, vocab, norm_stats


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


def predict_match_over(
    team1_players: list[dict],
    team2_players: list[dict],
    venue: str,
    match_date: str,
    toss_winner: str,
    toss_decision: str,
    team1_name: str,
    team2_name: str,
    over_model: OverPerformanceModel,
    history_encoder: PlayerEncoder,
    context_encoder: MatchContextEncoder,
    match_id: str,
    over_df: pd.DataFrame | None,
    player_df: pd.DataFrame,
    vocab: dict,
    norm_stats: dict,
    device: str = "cpu",
    match_model: CricketPredictor | None = None,
    inference_mode: str = "pre_match",
    debug_player_id: str | None = None,
    debug_all_batters: bool = False,
):
    """
    Predict performance for all 22 players using the over-level model (in_play or pre_match).
    When inference_mode="in_play", uses actual overs already played from over_df for the target match.
    This mirrors the training setup:
      - Use `history_encoder` + `context_encoder` to build a global embedding.
      - Build a simple synthetic over-sequence of length `OVER_MAX_LEN` that
        allows the model to project expected match-level outputs.
      - Aggregate per-over outputs into match-level runs/wickets.
    """
    match_date_ts = pd.Timestamp(match_date)
    results = []

    all_players = [
        (p, team1_name, team2_name) for p in team1_players
    ] + [
        (p, team2_name, team1_name) for p in team2_players
    ]

    for player_info, team, opponent in all_players:
        player_id = player_info["player_id"]
        player_name = player_info["name"]

        sim = simulate_innings_with_over_model(
            player_id=player_id,
            player_name=player_name,
            team=team,
            opponent=opponent,
            venue=venue,
            match_date_ts=match_date_ts,
            toss_winner=toss_winner,
            toss_decision=toss_decision,
            match_id=match_id,
            over_df=over_df if inference_mode == "in_play" else None,
            player_df=player_df,
            norm_stats=norm_stats,
            vocab=vocab,
            over_model=over_model,
            history_encoder=history_encoder,
            context_encoder=context_encoder,
            device=device,
            inference_mode=inference_mode,
            debug_log=(
                (debug_all_batters or (debug_player_id is not None and player_id == debug_player_id))
                and inference_mode != "in_play"  # in over-live we show formatted table instead
            ),
            collect_over_by_over=(inference_mode == "in_play"),
        )

        pred_runs = sim["pred_runs"]
        pred_balls = sim["pred_balls"]
        pred_fours = sim["pred_fours"]
        pred_sixes = sim["pred_sixes"]
        pred_wickets = sim["pred_wickets"]
        pred_overs = sim["pred_overs"]
        pred_runs_conceded = sim["pred_runs_conceded"]
        batting_first = sim["batting_first"]
        matches_in_history = sim["matches_in_history"]

        # Opportunity probabilities:
        # If a match-level model is provided, use its learned logits;
        # otherwise fall back to simple priors.
        if match_model is not None and matches_in_history > 0:
            # Reuse history + context tensors to estimate opportunity probabilities
            perf_seq, ctx_ids, ctx_scalars, attn_mask, _ = build_player_history_tensor(
                player_id, match_date_ts, player_df, norm_stats, vocab
            )
            toss_won = toss_winner == team
            if toss_won:
                batting_first_for_probs = toss_decision == "bat"
            else:
                batting_first_for_probs = toss_decision != "bat"
            player_hist = player_df[
                (player_df["player_id"] == player_id) & (player_df["date"] < match_date_ts)
            ]
            last_date = player_hist["date"].max() if len(player_hist) > 0 else None
            target_ctx = build_target_context(
                venue, opponent, toss_won, toss_decision, match_date_ts, last_date, vocab
            )
            with torch.no_grad():
                perf_seq_t = perf_seq.to(device)
                ctx_ids_t = ctx_ids.to(device)
                ctx_scalars_t = ctx_scalars.to(device)
                attn_mask_t = attn_mask.to(device)
                target_ctx_t = target_ctx.to(device)
                match_outputs = match_model(perf_seq_t, ctx_ids_t, ctx_scalars_t, attn_mask_t, target_ctx_t)
            p_bat_raw = torch.sigmoid(match_outputs["p_bat_logit"]).item()
            p_bowl_raw = torch.sigmoid(match_outputs["p_bowl_logit"]).item()
            p_bat = 0.5 if np.isnan(p_bat_raw) else p_bat_raw
            p_bowl = 0.5 if np.isnan(p_bowl_raw) else p_bowl_raw
        else:
            p_bat = 0.75
            p_bowl = 0.5

        combined_runs = p_bat * pred_runs
        combined_wickets = p_bowl * pred_wickets

        result = {
            "player_name": player_name,
            "player_id": player_id,
            "team": team,
            "opponent": opponent,
            "matches_in_history": matches_in_history,
            "p_bat": round(p_bat, 3),
            "p_bowl": round(p_bowl, 3),
            "pred_runs_given_bat": round(pred_runs, 1),
            "pred_balls_given_bat": round(pred_balls, 1),
            "pred_fours_given_bat": round(pred_fours, 1),
            "pred_sixes_given_bat": round(pred_sixes, 1),
            "pred_sr": round(100 * pred_runs / max(pred_balls, 1), 1),
            "pred_wickets_given_bowl": round(pred_wickets, 2),
            "pred_overs_given_bowl": round(pred_overs, 1),
            "pred_runs_conceded_given_bowl": round(pred_runs_conceded, 1),
            "pred_economy": round(6 * pred_runs_conceded / max(pred_overs, 0.1), 1),
            "expected_runs": round(combined_runs, 1),
            "expected_wickets": round(combined_wickets, 2),
            "batting_first": batting_first,
        }
        if "over_by_over" in sim:
            result["over_by_over"] = sim["over_by_over"]
        results.append(result)

    return results


def format_over_by_over(
    predictions: list[dict], team1_name: str, team2_name: str
) -> str:
    """Format over-by-over predictions for in-play (over-live) mode."""
    lines = []
    lines.append("")
    lines.append("=" * 80)
    lines.append("OVER-BY-OVER PREDICTIONS (as match progressed)")
    lines.append("=" * 80)
    lines.append("")
    lines.append("  Batting: Rows with no note = model's PREDICTED total at that over. Row with 'Actual (dismissed)' = REAL score.")
    lines.append("  Bowling: 'Pred' = model prediction; 'Actual' = real wickets/runs conceded.")
    lines.append("")

    for team_name in [team1_name, team2_name]:
        team_preds = [p for p in predictions if p["team"] == team_name and p.get("over_by_over")]
        if not team_preds:
            continue
        batting_first = team_preds[0]["batting_first"]
        order = "BATTING FIRST" if batting_first else "BOWLING FIRST"
        lines.append("")
        lines.append(f"  {team_name}  ({order})")
        lines.append("  " + "─" * 76)

        batters = [p for p in team_preds if any(e.get("role") == "bat" for e in p["over_by_over"])]
        for p in batters:
            entries = [e for e in p["over_by_over"] if e.get("role") == "bat"]
            if not entries:
                continue
            lines.append("")
            lines.append(f"    Batter: {p['player_name']}")
            lines.append(f"    {'Over':>6}  {'Predicted total (player)':>24}  {'Note':<24}")
            lines.append("    " + "─" * 58)
            for i, e in enumerate(entries):
                ov = e["over"]
                is_last = i == len(entries) - 1
                if e.get("dismissed"):
                    val = int(round(e.get("actual_total", 0)))
                    note = "Actual (dismissed)" if is_last else "dismissed"
                    lines.append(f"    {ov:>6}  {val:>24d}  {note:<24}")
                else:
                    val = int(round(e.get("predicted_match_total", 0)))
                    # Non-dismissed: value is predicted match total, not actual runs
                    note = ""
                    lines.append(f"    {ov:>6}  {val:>24d}  {note:<24}")
            lines.append("")

        bowlers = [p for p in team_preds if any(e.get("role") == "bowl" for e in p["over_by_over"])]
        for p in bowlers:
            entries = [e for e in p["over_by_over"] if e.get("role") == "bowl" and not e.get("actual_final")]
            actual_entry = next(
                (e for e in p["over_by_over"] if e.get("role") == "bowl" and e.get("actual_final")),
                None
            )
            if not entries:
                continue
            lines.append("")
            lines.append(f"    Bowler: {p['player_name']}")
            lines.append(f"    {'Over':>6}  {'Pred wickets':>14}  {'Pred runs conceded':>18}")
            lines.append("    " + "─" * 44)
            for e in entries:
                ov = e["over"]
                w = int(round(e.get("predicted_wickets", 0)))
                rc = int(round(e.get("predicted_runs_conceded", 0)))
                lines.append(f"    {ov:>6}  {w:>14d}  {rc:>18d}")
            if actual_entry is not None:
                aw = int(round(actual_entry.get("actual_wickets", 0)))
                arc = int(round(actual_entry.get("actual_runs_conceded", 0)))
                lines.append("    " + "─" * 44)
                lines.append(f"    {'Actual':>6}  {aw:>14d}  {arc:>18d}")
            lines.append("")

    lines.append("=" * 80)
    return "\n".join(lines)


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
            runs_int = int(round(p["pred_runs_given_bat"]))
            balls_int = int(round(p["pred_balls_given_bat"]))
            fours_int = int(round(p["pred_fours_given_bat"]))
            sixes_int = int(round(p["pred_sixes_given_bat"]))
            lines.append(
                f"{name_str}"
                f"  {p['p_bat']:.2f}"
                f"  {runs_int:5d}"
                f"  {balls_int:5d}"
                f"  {p['pred_sr']:5.1f}"
                f"  {fours_int:3d}"
                f"  {sixes_int:3d}"
                f"  {p['expected_runs']:7.1f}"
            )

        # Bowling predictions
        bowlers = [p for p in team_preds if p["p_bowl"] > 0.15]
        if bowlers:
            lines.append(f"\n  {'BOWLING':60s} P(bowl) Wkts  Overs  Econ  RC  E[Wkts]")
            lines.append(f"  {'─' * 90}")

            for p in bowlers:
                name_str = f"  {p['player_name']:<58s}"
                wkts_int = int(round(p["pred_wickets_given_bowl"]))
                overs_int = int(round(p["pred_overs_given_bowl"]))
                rc_int = int(round(p["pred_runs_conceded_given_bowl"]))
                lines.append(
                    f"{name_str}"
                    f"  {p['p_bowl']:.2f}"
                    f"  {wkts_int:5d}"
                    f"  {overs_int:5d}"
                    f"  {p['pred_economy']:5.1f}"
                    f"  {rc_int:4d}"
                    f"  {p['expected_wickets']:7.2f}"
                )

    lines.append(f"\n{'=' * 100}")
    return "\n".join(lines)
