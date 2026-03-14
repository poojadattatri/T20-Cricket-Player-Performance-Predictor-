"""
Over-by-over innings simulation for in-play and pre-match prediction.
Uses the over-level model to roll out runs/wickets per over.
"""

import pandas as pd
import torch

from config import INNINGS_MAX_OVERS, MAX_OVERS_PER_BOWLER, MAX_RUNS_PER_OVER
from models.over_encoder import OverPerformanceModel
from models.player_encoder import MatchContextEncoder, PlayerEncoder
from pipeline.features import build_player_history_tensor, build_target_context
from training.over_dataset import OVER_MAX_LEN


def simulate_innings_with_over_model(
    player_id: str,
    player_name: str,
    team: str,
    opponent: str,
    venue: str,
    match_date_ts: pd.Timestamp,
    toss_winner: str,
    toss_decision: str,
    match_id: str,
    over_df: pd.DataFrame | None,
    player_df: pd.DataFrame,
    norm_stats: dict,
    vocab: dict,
    over_model: OverPerformanceModel,
    history_encoder: PlayerEncoder,
    context_encoder: MatchContextEncoder,
    device: str,
    inference_mode: str = "pre_match",
    debug_log: bool = False,
    collect_over_by_over: bool = False,
):
    """
    Generative over-by-over simulation using the over-level model.

    inference_mode:
      - "pre_match": do not use any actual overs from the target match.
      - "in_play": use actual overs-so-far (if available) as prefix, then
                   simulate remaining overs.
    """
    perf_seq, ctx_ids, ctx_scalars, attn_mask, seq_len = build_player_history_tensor(
        player_id, match_date_ts, player_df, norm_stats, vocab
    )

    toss_won = toss_winner == team
    batting_first = toss_decision == "bat" if toss_won else toss_decision != "bat"

    player_hist = player_df[
        (player_df["player_id"] == player_id) & (player_df["date"] < match_date_ts)
    ]
    last_date = player_hist["date"].max() if len(player_hist) > 0 else None

    target_ctx = build_target_context(
        venue, opponent, toss_won, toss_decision, match_date_ts, last_date, vocab
    )

    # Cold-start: no history — return global priors
    if seq_len == 0:
        runs_mean = norm_stats.get("runs", {}).get("mean", 15.0)
        wickets_mean = norm_stats.get("wickets", {}).get("mean", 1.0)
        return {
            "pred_runs": runs_mean,
            "pred_balls": max(runs_mean * 1.2, 1.0),
            "pred_fours": max(runs_mean * 0.15, 0.0),
            "pred_sixes": max(runs_mean * 0.07, 0.0),
            "pred_wickets": wickets_mean,
            "pred_overs": max(wickets_mean * 2.5, 0.1),
            "pred_runs_conceded": norm_stats.get("runs_conceded", {}).get("mean", 20.0),
            "batting_first": batting_first,
            "matches_in_history": 0,
        }

    with torch.no_grad():
        perf_seq_t = perf_seq.to(device)
        ctx_ids_t = ctx_ids.to(device)
        ctx_scalars_t = ctx_scalars.to(device)
        attn_mask_t = attn_mask.to(device)
        target_ctx_t = target_ctx.to(device)

        history_embed = history_encoder(perf_seq_t, ctx_ids_t, ctx_scalars_t, attn_mask_t)
        ctx_embed = context_encoder(target_ctx_t)
        global_embed = torch.cat([history_embed, ctx_embed], dim=-1)

        over_seq = torch.zeros(1, OVER_MAX_LEN, 8, dtype=torch.float32, device=device)
        over_mask = torch.zeros(1, OVER_MAX_LEN, dtype=torch.float32, device=device)
        over_bowler_ids = torch.zeros(1, OVER_MAX_LEN, dtype=torch.long, device=device)
        over_batter_ids = torch.zeros(1, OVER_MAX_LEN, dtype=torch.long, device=device)
        bowler_to_id = vocab.get("bowler_to_id", {})
        batter_to_id = vocab.get("batter_to_id", {})

        runs_total = 0.0
        wickets_total = 0.0
        runs_conceded_total = 0.0
        used_bowling_path = False
        over_df_local = over_df.copy() if over_df is not None else None
        if over_df_local is not None:
            over_df_local["match_id"] = over_df_local["match_id"].astype(str)
        seq = None
        seq_bat = None
        seq_bowl = None
        T_bat = 0
        T_bowl = 0
        over_by_over_out = [] if (collect_over_by_over and inference_mode == "in_play") else None
        # In-play: load actual overs for this player in the target match.
        # A player can both bat and bowl, so handle batting and bowling paths independently
        # and accumulate both into over_by_over_out.
        if inference_mode == "in_play" and over_df_local is not None:
            seq = over_df_local[
                (over_df_local["match_id"] == str(match_id))
                & (over_df_local["player_id"] == str(player_id))
            ]
            if len(seq) > 0:
                seq = seq.sort_values(["innings_index", "over_number"]).reset_index(drop=True)
                if seq["is_batting_over"].any():
                    seq_bat = seq[seq["is_batting_over"]].reset_index(drop=True)
                    T_bat = min(len(seq_bat), OVER_MAX_LEN)
                if seq["is_bowling_over"].any():
                    seq_bowl = seq[seq["is_bowling_over"]].reset_index(drop=True)
                    T_bowl = min(len(seq_bowl), OVER_MAX_LEN)

        has_batting_in_play = T_bat > 0
        has_bowling_in_play = T_bowl > 0

        if has_batting_in_play or has_bowling_in_play:
            # If we have batting overs, run the in-play batting path.
            if has_batting_in_play:
                runs_total = _run_batting_per_over(
                    seq_bat, T_bat, over_seq, over_mask, over_bowler_ids, over_batter_ids,
                    over_df, match_id, over_model, global_embed, bowler_to_id, batter_to_id,
                    device, debug_log, player_name, over_by_over_out,
                )
            # If we have bowling overs, run the in-play bowling path as well.
            if has_bowling_in_play:
                wickets_total, runs_conceded_total = _run_bowling_per_over(
                    seq_bowl, T_bowl, over_seq, over_mask, over_bowler_ids, over_batter_ids,
                    over_df, match_id, over_model, global_embed, bowler_to_id, batter_to_id,
                    device, debug_log, player_name, over_by_over_out,
                )
                used_bowling_path = True
        else:
            # No in-play overs available; fall back to single-pass simulation.
            runs_total, wickets_total = _run_single_pass(
                seq, None, 0, over_seq, over_mask, over_bowler_ids, over_batter_ids,
                over_df, match_id, over_model, global_embed, bowler_to_id, batter_to_id,
                inference_mode, over_df_local, device, debug_log, player_name,
            )

    pred_runs = max(runs_total, 0.0)
    pred_wickets = max(wickets_total, 0.0)
    pred_balls = max(pred_runs * 1.2, 1.0)
    pred_fours = max(pred_runs * 0.15, 0.0)
    pred_sixes = max(pred_runs * 0.07, 0.0)
    pred_overs = max(pred_wickets * 2.5, 0.1)
    pred_runs_conceded = (
        max(runs_conceded_total, 0.0)
        if used_bowling_path
        else norm_stats.get("runs_conceded", {}).get("mean", 20.0)
    )

    out = {
        "pred_runs": pred_runs,
        "pred_balls": pred_balls,
        "pred_fours": pred_fours,
        "pred_sixes": pred_sixes,
        "pred_wickets": pred_wickets,
        "pred_overs": pred_overs,
        "pred_runs_conceded": pred_runs_conceded,
        "batting_first": batting_first,
        "matches_in_history": seq_len,
    }
    if over_by_over_out is not None and len(over_by_over_out) > 0:
        out["over_by_over"] = over_by_over_out
    return out


def _run_batting_per_over(
    seq_use, T, over_seq, over_mask, over_bowler_ids, over_batter_ids,
    over_df, match_id, over_model, global_embed, bowler_to_id, batter_to_id,
    device, debug_log, player_name,
    over_by_over_out: list | None = None,
):
    """
    In-play batting: fill over_seq with actual overs 0..k-1, then simulate from over k until dismissal or end.
    Returns cumulative runs (actual so far + simulated).
    """
    runs_total_out = 0.0
    for k in range(T):
        n_seed = k + 1
        pad_len = OVER_MAX_LEN - n_seed
        over_seq.zero_()
        over_mask.zero_()
        over_bowler_ids.zero_()
        over_batter_ids.zero_()
        for i in range(n_seed):
            row = seq_use.iloc[i]
            offset = pad_len + i
            over_seq[0, offset, 0] = float(row["innings_index"])
            over_seq[0, offset, 1] = float(row["over_number"])
            over_seq[0, offset, 2] = float(row.get("runs_in_over", 0.0) or 0.0)
            over_seq[0, offset, 3] = float(row.get("balls_in_over", 0.0) or 0.0)
            over_seq[0, offset, 4] = float(row.get("fours_in_over", 0.0) or 0.0)
            over_seq[0, offset, 5] = float(row.get("sixes_in_over", 0.0) or 0.0)
            over_seq[0, offset, 6] = float(row.get("dismissed_in_over", 0.0) or 0.0)
            over_seq[0, offset, 7] = float(row.get("innings_runs_so_far", 0.0) or 0.0)
            bid = row.get("bowler_id")
            over_bowler_ids[0, offset] = bowler_to_id.get(str(bid), 0) if pd.notna(bid) else 0
        over_mask[0, pad_len : pad_len + n_seed] = 1.0

        actual_runs_so_far = float(seq_use.iloc[: n_seed]["runs_in_over"].sum())
        ov_num = int(seq_use.iloc[k]["over_number"])
        dismissed_in_over = seq_use.iloc[k].get("dismissed_in_over")
        actually_out = pd.notna(dismissed_in_over) and bool(dismissed_in_over)

        if actually_out:
            runs_total_out = actual_runs_so_far
            if over_by_over_out is not None:
                over_by_over_out.append({
                    "role": "bat",
                    "over": ov_num,
                    "actual_total": runs_total_out,
                    "dismissed": True,
                })
            if debug_log:
                print(
                    f"[over-live][{player_name}] after over {ov_num}: "
                    f"actual total = {runs_total_out:.1f} (dismissed)"
                )
            return runs_total_out

        next_innings_over = int(seq_use.iloc[k]["over_number"]) + 1
        simulated_runs = 0.0
        current_T = n_seed
        while current_T < OVER_MAX_LEN:
            # T20: only simulate overs that exist in the innings (1..20)
            if next_innings_over > INNINGS_MAX_OVERS:
                break
            if current_T > 0 and (OVER_MAX_LEN - (current_T + 1)) > 0:
                pad = OVER_MAX_LEN - (current_T + 1)
                active = over_seq[:, -current_T:, :].clone()
                over_seq.zero_()
                over_seq[:, pad : pad + current_T, :] = active
                over_mask.zero_()
                over_mask[:, pad : pad + current_T] = 1.0
                over_bowler_ids[:, pad : pad + current_T] = over_bowler_ids[:, -current_T:].clone()
                over_bowler_ids[:, :pad] = 0
                over_bowler_ids[:, pad + current_T :] = 0
                over_batter_ids[:, pad : pad + current_T] = over_batter_ids[:, -current_T:].clone()
                over_batter_ids[:, :pad] = 0
                over_batter_ids[:, pad + current_T :] = 0
            pad_len = OVER_MAX_LEN - (current_T + 1)
            query_offset = pad_len + current_T
            over_seq[0, query_offset, 0] = 0.0
            over_seq[0, query_offset, 1] = float(current_T + 1)
            over_seq[0, query_offset, 2:] = 0.0
            over_mask[0, query_offset] = 1.0
            if over_df is not None:
                match_overs = over_df[over_df["match_id"].astype(str) == str(match_id)]
                next_rows = match_overs[match_overs["over_number"] == next_innings_over]
                if len(next_rows) > 0:
                    r = next_rows.iloc[0]
                    bid = r.get("bowler_id")
                    aid = r.get("batter_id")
                    over_bowler_ids[0, query_offset] = bowler_to_id.get(str(bid), 0) if pd.notna(bid) else 0
                    over_batter_ids[0, query_offset] = batter_to_id.get(str(aid), 0) if pd.notna(aid) else 0
                next_innings_over += 1

            outputs = over_model(
                over_seq, over_mask, global_embed=global_embed,
                over_bowler_ids=over_bowler_ids, over_batter_ids=over_batter_ids,
            )
            pred_runs_next = min(
                max(float(outputs["runs_over"][0, query_offset]), 0.0), MAX_RUNS_PER_OVER
            )
            dismiss_logit = float(outputs["dismiss_logit_over"][0, query_offset])
            if torch.sigmoid(torch.tensor(dismiss_logit, device=device)).item() > 0.5:
                break
            simulated_runs += pred_runs_next
            over_seq[0, query_offset, 2] = pred_runs_next
            over_seq[0, query_offset, 3] = 6.0
            over_seq[0, query_offset, 4] = max(pred_runs_next * 0.15, 0.0)
            over_seq[0, query_offset, 5] = max(pred_runs_next * 0.07, 0.0)
            over_seq[0, query_offset, 6] = 0.0
            prev_runs = float(over_seq[0, :, 2].sum().item()) - pred_runs_next
            over_seq[0, query_offset, 7] = prev_runs + pred_runs_next
            current_T += 1

        runs_total_out = actual_runs_so_far + simulated_runs
        if over_by_over_out is not None:
            over_by_over_out.append({
                "role": "bat",
                "over": ov_num,
                "predicted_match_total": round(runs_total_out, 1),
            })
        if debug_log:
            print(
                f"[over-live][{player_name}] after over {ov_num}: "
                f"predicted match total = {runs_total_out:.1f}"
            )
    return runs_total_out


def _run_bowling_per_over(
    seq_use, T, over_seq, over_mask, over_bowler_ids, over_batter_ids,
    over_df, match_id, over_model, global_embed, bowler_to_id, batter_to_id,
    device, debug_log, player_name,
    over_by_over_out: list | None = None,
):
    """
    In-play bowling: fill over_seq with actual bowling overs, then simulate remaining (capped by MAX_OVERS_PER_BOWLER).
    Returns (wickets_total, runs_conceded_total).
    """
    wickets_total = 0.0
    runs_conceded_total = 0.0
    for k in range(T):
        n_seed = k + 1
        pad_len = OVER_MAX_LEN - n_seed
        over_seq.zero_()
        over_mask.zero_()
        over_bowler_ids.zero_()
        over_batter_ids.zero_()
        for i in range(n_seed):
            row = seq_use.iloc[i]
            offset = pad_len + i
            over_seq[0, offset, 0] = float(row["innings_index"])
            over_seq[0, offset, 1] = float(row["over_number"])
            over_seq[0, offset, 2] = float(row.get("runs_conceded_in_over", 0.0) or 0.0)
            over_seq[0, offset, 3] = float(row.get("balls_bowled_in_over", 0.0) or 0.0)
            over_seq[0, offset, 4] = float(row.get("wickets_in_over", 0.0) or 0.0)
            over_seq[0, offset, 5] = float(row.get("dot_balls_in_over", 0.0) or 0.0)
            over_seq[0, offset, 6] = 0.0
            over_seq[0, offset, 7] = float(row.get("innings_runs_so_far", 0.0) or 0.0)
            aid = row.get("batter_id")
            over_batter_ids[0, offset] = batter_to_id.get(str(aid), 0) if pd.notna(aid) else 0
        over_mask[0, pad_len : pad_len + n_seed] = 1.0

        actual_wickets_so_far = float(seq_use.iloc[: n_seed]["wickets_in_over"].sum())
        actual_rc_so_far = float(seq_use.iloc[: n_seed]["runs_conceded_in_over"].sum())
        ov_num = int(seq_use.iloc[k]["over_number"])

        next_innings_over = int(seq_use.iloc[k]["over_number"]) + 1
        sim_wickets = 0.0
        sim_rc = 0.0
        current_T = n_seed
        max_bowler_overs = min(OVER_MAX_LEN, n_seed + MAX_OVERS_PER_BOWLER)
        while current_T < max_bowler_overs:
            if current_T > 0 and (OVER_MAX_LEN - (current_T + 1)) > 0:
                pad = OVER_MAX_LEN - (current_T + 1)
                active = over_seq[:, -current_T:, :].clone()
                over_seq.zero_()
                over_seq[:, pad : pad + current_T, :] = active
                over_mask.zero_()
                over_mask[:, pad : pad + current_T] = 1.0
                over_bowler_ids[:, pad : pad + current_T] = over_bowler_ids[:, -current_T:].clone()
                over_bowler_ids[:, :pad] = 0
                over_bowler_ids[:, pad + current_T :] = 0
                over_batter_ids[:, pad : pad + current_T] = over_batter_ids[:, -current_T:].clone()
                over_batter_ids[:, :pad] = 0
                over_batter_ids[:, pad + current_T :] = 0
            pad_len = OVER_MAX_LEN - (current_T + 1)
            query_offset = pad_len + current_T
            over_seq[0, query_offset, 0] = 0.0
            over_seq[0, query_offset, 1] = float(current_T + 1)
            over_seq[0, query_offset, 2:] = 0.0
            over_mask[0, query_offset] = 1.0
            if over_df is not None:
                match_overs = over_df[over_df["match_id"].astype(str) == str(match_id)]
                next_rows = match_overs[match_overs["over_number"] == next_innings_over]
                if len(next_rows) > 0:
                    r = next_rows.iloc[0]
                    bid = r.get("bowler_id")
                    aid = r.get("batter_id")
                    over_bowler_ids[0, query_offset] = bowler_to_id.get(str(bid), 0) if pd.notna(bid) else 0
                    over_batter_ids[0, query_offset] = batter_to_id.get(str(aid), 0) if pd.notna(aid) else 0
                next_innings_over += 1

            outputs = over_model(
                over_seq, over_mask, global_embed=global_embed,
                over_bowler_ids=over_bowler_ids, over_batter_ids=over_batter_ids,
            )
            pred_rc = min(
                max(float(outputs["runs_conceded_over"][0, query_offset]), 0.0),
                MAX_RUNS_PER_OVER,
            )
            pred_wkts = max(float(outputs["wickets_over"][0, query_offset]), 0.0)
            sim_rc += pred_rc
            sim_wickets += pred_wkts
            over_seq[0, query_offset, 2] = pred_rc
            over_seq[0, query_offset, 3] = 6.0
            over_seq[0, query_offset, 4] = pred_wkts
            over_seq[0, query_offset, 5] = 0.0
            over_seq[0, query_offset, 6] = 0.0
            prev_rc = float(over_seq[0, :, 2].sum().item()) - pred_rc
            over_seq[0, query_offset, 7] = prev_rc + pred_rc
            current_T += 1

        wickets_total = actual_wickets_so_far + sim_wickets
        runs_conceded_total = actual_rc_so_far + sim_rc
        if over_by_over_out is not None:
            over_by_over_out.append({
                "role": "bowl",
                "over": ov_num,
                "predicted_wickets": round(wickets_total, 1),
                "predicted_runs_conceded": round(runs_conceded_total, 1),
            })
        if debug_log:
            print(
                f"[over-live][{player_name}] after over {ov_num} (bowl): "
                f"predicted match wickets = {wickets_total:.1f}, "
                f"predicted runs conceded = {runs_conceded_total:.1f}"
            )
    if over_by_over_out is not None and T > 0:
        actual_final_wickets = float(seq_use["wickets_in_over"].sum())
        actual_final_rc = float(seq_use["runs_conceded_in_over"].sum())
        over_by_over_out.append({
            "role": "bowl",
            "actual_final": True,
            "actual_wickets": actual_final_wickets,
            "actual_runs_conceded": actual_final_rc,
        })
    return wickets_total, runs_conceded_total


def _run_single_pass(
    seq, seq_use, T, over_seq, over_mask, over_bowler_ids, over_batter_ids,
    over_df, match_id, over_model, global_embed, bowler_to_id, batter_to_id,
    inference_mode, over_df_local, device, debug_log, player_name,
):
    """
    Pre-match or single-pass simulation: optionally prefix with in-play overs, then roll out OVER_MAX_LEN steps.
    Returns (runs_total, wickets_total) from the over sequence (batting view: runs in col 2, wickets in col 6).
    """
    next_innings_over = 0
    if inference_mode == "in_play" and over_df_local is not None and seq is not None and len(seq) > 0:
        if seq["is_batting_over"].any():
            seq_use = seq[seq["is_batting_over"]].reset_index(drop=True)
        else:
            seq_use = seq[seq["is_bowling_over"]].reset_index(drop=True)
        T = min(len(seq_use), OVER_MAX_LEN)
        if T > 0:
            next_innings_over = int(seq_use.iloc[T - 1]["over_number"]) + 1
            pad_len = OVER_MAX_LEN - T
            for i in range(T):
                row = seq_use.iloc[i]
                offset = pad_len + i
                if seq["is_batting_over"].any():
                    over_seq[0, offset, 0] = float(row["innings_index"])
                    over_seq[0, offset, 1] = float(row["over_number"])
                    over_seq[0, offset, 2] = float(row.get("runs_in_over", 0.0) or 0.0)
                    over_seq[0, offset, 3] = float(row.get("balls_in_over", 0.0) or 0.0)
                    over_seq[0, offset, 4] = float(row.get("fours_in_over", 0.0) or 0.0)
                    over_seq[0, offset, 5] = float(row.get("sixes_in_over", 0.0) or 0.0)
                    over_seq[0, offset, 6] = float(row.get("dismissed_in_over", 0.0) or 0.0)
                    over_seq[0, offset, 7] = float(row.get("innings_runs_so_far", 0.0) or 0.0)
                    bid = row.get("bowler_id")
                    over_bowler_ids[0, offset] = bowler_to_id.get(str(bid), 0) if pd.notna(bid) else 0
                else:
                    over_seq[0, offset, 0] = float(row["innings_index"])
                    over_seq[0, offset, 1] = float(row["over_number"])
                    over_seq[0, offset, 2] = float(row.get("runs_conceded_in_over", 0.0) or 0.0)
                    over_seq[0, offset, 3] = float(row.get("balls_bowled_in_over", 0.0) or 0.0)
                    over_seq[0, offset, 4] = float(row.get("wickets_in_over", 0.0) or 0.0)
                    over_seq[0, offset, 5] = float(row.get("dot_balls_in_over", 0.0) or 0.0)
                    over_seq[0, offset, 6] = 0.0
                    over_seq[0, offset, 7] = float(row.get("innings_runs_so_far", 0.0) or 0.0)
                    bid = row.get("batter_id")
                    over_batter_ids[0, offset] = batter_to_id.get(str(bid), 0) if pd.notna(bid) else 0
                if debug_log:
                    perspective = "BAT" if seq["is_batting_over"].any() else "BOWL"
                    runs = over_seq[0, offset, 2].item()
                    wickets = over_seq[0, offset, 6].item() if perspective == "BAT" else over_seq[0, offset, 4].item()
                    print(
                        f"[over-live][{player_name}] actual over "
                        f"inn={int(over_seq[0, offset, 0].item())} ov={int(over_seq[0, offset, 1].item())} "
                        f"persp={perspective} runs={runs:.1f} wkts={wickets:.1f} "
                        f"innings_runs_so_far={over_seq[0, offset, 7].item():.1f}"
                    )
            over_mask[0, pad_len : pad_len + T] = 1.0

    current_T = int(over_mask.sum().item())
    while current_T < OVER_MAX_LEN:
        pad_len = OVER_MAX_LEN - (current_T + 1)
        if current_T > 0 and pad_len > 0:
            active = over_seq[:, -current_T:, :].clone()
            over_seq.zero_()
            over_seq[:, pad_len : pad_len + current_T, :] = active
            over_mask.zero_()
            over_mask[:, pad_len : pad_len + current_T] = 1.0
            over_bowler_ids[:, pad_len : pad_len + current_T] = over_bowler_ids[:, -current_T:].clone()
            over_bowler_ids[:, :pad_len] = 0
            over_bowler_ids[:, pad_len + current_T :] = 0
            over_batter_ids[:, pad_len : pad_len + current_T] = over_batter_ids[:, -current_T:].clone()
            over_batter_ids[:, :pad_len] = 0
            over_batter_ids[:, pad_len + current_T :] = 0
        query_offset = pad_len + current_T
        over_seq[0, query_offset, 0] = 0.0
        over_seq[0, query_offset, 1] = float(current_T + 1)
        over_seq[0, query_offset, 2:] = 0.0
        over_mask[0, query_offset] = 1.0
        if over_df is not None:
            match_overs = over_df[over_df["match_id"].astype(str) == str(match_id)]
            next_rows = match_overs[match_overs["over_number"] == next_innings_over]
            if len(next_rows) > 0:
                r = next_rows.iloc[0]
                over_bowler_ids[0, query_offset] = bowler_to_id.get(str(r.get("bowler_id")), 0) if pd.notna(r.get("bowler_id")) else 0
                over_batter_ids[0, query_offset] = batter_to_id.get(str(r.get("batter_id")), 0) if pd.notna(r.get("batter_id")) else 0
            next_innings_over += 1

        outputs = over_model(
            over_seq, over_mask, global_embed=global_embed,
            over_bowler_ids=over_bowler_ids, over_batter_ids=over_batter_ids,
        )
        pred_runs_next = min(
            max(float(outputs["runs_over"][0, query_offset]), 0.0), MAX_RUNS_PER_OVER
        )
        pred_wickets_next = max(float(outputs["wickets_over"][0, query_offset]), 0.0)
        over_seq[0, query_offset, 2] = pred_runs_next
        over_seq[0, query_offset, 3] = 6.0
        over_seq[0, query_offset, 4] = max(pred_runs_next * 0.15, 0.0)
        over_seq[0, query_offset, 5] = max(pred_runs_next * 0.07, 0.0)
        over_seq[0, query_offset, 6] = pred_wickets_next
        prev_runs = float(over_seq[0, :, 2].sum().item()) - pred_runs_next
        over_seq[0, query_offset, 7] = prev_runs + pred_runs_next
        if debug_log:
            print(
                f"[over-live][{player_name}] simulated over step={current_T + 1} "
                f"runs={pred_runs_next:.2f} wkts={pred_wickets_next:.2f} "
                f"innings_runs_so_far={over_seq[0, query_offset, 7].item():.2f}"
            )
        current_T += 1

    mask_flat = over_mask[0]
    runs_seq = over_seq[0, :, 2]
    wickets_seq = over_seq[0, :, 6]
    return float((runs_seq * mask_flat).sum().item()), float((wickets_seq * mask_flat).sum().item())
