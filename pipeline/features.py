"""
Feature builders for inference: player history and target match context.
Used by both match-level and over-level prediction.
"""

import math

import numpy as np
import pandas as pd
import torch

from training.dataset import MAX_SEQ_LEN, PERF_COLS


def build_player_history_tensor(
    player_id: str,
    match_date: pd.Timestamp,
    player_df: pd.DataFrame,
    norm_stats: dict,
    vocab: dict,
    max_seq_len: int = MAX_SEQ_LEN,
):
    """
    Build the history sequence tensor for a single player up to match_date.
    Returns (perf_seq, context_ids, context_scalars, attn_mask, seq_len) as used by
    PlayerEncoder and match/over-level prediction. Left-padded to max_seq_len.
    """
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
    """
    Build the target match context vector (venue, opponent, toss, recency, month).
    Returns a (1, 8) tensor suitable for MatchContextEncoder.
    """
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
