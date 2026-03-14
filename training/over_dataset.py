"""
Over-level dataset for per-over performance modelling.

Builds on the existing match-level artifacts but adds a per-player-per-over
sequence within the target match, while reusing PlayerEncoder-style history
inputs for long-term form.
"""

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from training.dataset import (
    MAX_SEQ_LEN,
    CONTEXT_SCALAR_COLS,
    PERF_COLS,
    PERF_DIM,
    build_vocab,
    compute_norm_stats,
    time_split,
)


OVER_MAX_LEN = 20


class OverDataset(Dataset):
    """
    Yields samples combining:
      - Historical match-level sequences (same as CricketDataset).
      - Over-level sequence for the target match for that player.
    """

    def __init__(
        self,
        artifacts_dir: str,
        split: str,
        max_seq_len: int = MAX_SEQ_LEN,
        over_max_len: int = OVER_MAX_LEN,
    ):
        artifacts_path = Path(artifacts_dir)
        match_df = pd.read_parquet(artifacts_path / "match_info.parquet")
        player_df = pd.read_parquet(artifacts_path / "player_match_stats.parquet")
        over_df = pd.read_parquet(artifacts_path / "player_over_stats.parquet")

        # Restrict to last 5 years based on match/over date
        cutoff = pd.Timestamp.today() - pd.Timedelta(days=5 * 365)
        match_df = match_df[match_df["date"] >= cutoff].reset_index(drop=True)
        player_df = player_df[player_df["date"] >= cutoff].reset_index(drop=True)
        over_df = over_df[over_df["date"] >= cutoff].reset_index(drop=True)

        train_ids, val_ids, test_ids = time_split(match_df)
        if split == "train":
            split_ids = train_ids
        elif split == "val":
            split_ids = val_ids
        elif split == "test":
            split_ids = test_ids
        else:
            raise ValueError(f"Unknown split: {split}")

        # Merge venue into player_df for vocab and norm stats
        venue_map = match_df.set_index("match_id")["venue"].to_dict()
        player_df["venue"] = player_df["match_id"].map(venue_map)

        self.vocab = build_vocab(player_df)
        self.norm_stats = compute_norm_stats(player_df, train_ids)
        self.max_seq_len = max_seq_len
        self.over_max_len = over_max_len

        # Pre-index over-level rows by (match_id, player_id)
        over_df = over_df.copy()
        over_df["match_id"] = over_df["match_id"].astype(str)
        self.over_grouped: Dict[Tuple[str, str], pd.DataFrame] = {
            (mid, pid): grp.sort_values(["innings_index", "over_number"])
            for (mid, pid), grp in over_df.groupby(["match_id", "player_id"])
        }

        # Bowler vocab from training batting-over rows (model learns bowler-specific effects, e.g. pace vs spin)
        if "bowler_id" in over_df.columns:
            train_bat = over_df[over_df["match_id"].isin(train_ids) & (over_df["is_batting_over"] == True)]
            bowler_ids = train_bat["bowler_id"].dropna().astype(str).unique()
            self.vocab["bowler_to_id"] = {bid: i + 1 for i, bid in enumerate(sorted(bowler_ids))}
        else:
            self.vocab["bowler_to_id"] = {}

        # Batter vocab from training bowling-over rows (model learns who is batting when bowling)
        if "batter_id" in over_df.columns:
            train_bowl = over_df[over_df["match_id"].isin(train_ids) & (over_df["is_bowling_over"] == True)]
            batter_ids = train_bowl["batter_id"].dropna().astype(str).unique()
            self.vocab["batter_to_id"] = {bid: i + 1 for i, bid in enumerate(sorted(batter_ids))}
        else:
            self.vocab["batter_to_id"] = {}

        # Build samples list: similar to CricketDataset but store target_row and match_id
        player_df = player_df.sort_values(["player_id", "date"]).reset_index(drop=True)
        self.samples = []
        grouped = player_df.groupby("player_id")

        for player_id, group in grouped:
            group = group.sort_values("date").reset_index(drop=True)
            for idx in range(len(group)):
                row = group.iloc[idx]
                if row["match_id"] not in split_ids:
                    continue
                if idx == 0:
                    continue  # need at least one prior match for history

                history = group.iloc[max(0, idx - max_seq_len) : idx]
                self.samples.append((history, row))

    def __len__(self) -> int:
        return len(self.samples)


def _build_history_tensors(
    history_df: pd.DataFrame,
    target_row: pd.Series,
    vocab: dict,
    norm_stats: dict,
    max_seq_len: int,
) -> Dict[str, torch.Tensor]:
    """Reuse the same history encoding as CricketDataset."""
    import math

    seq_len = len(history_df)
    pad_len = max_seq_len - seq_len

    perf_features = np.zeros((max_seq_len, PERF_DIM), dtype=np.float32)
    context_ids = np.zeros((max_seq_len, 2), dtype=np.int64)
    context_scalars = np.zeros((max_seq_len, len(CONTEXT_SCALAR_COLS)), dtype=np.float32)

    hist_vals = history_df[
        [
            "runs",
            "balls_faced",
            "fours",
            "sixes",
            "wickets",
            "overs_bowled",
            "runs_conceded",
            "dot_balls",
            "did_bat",
            "did_bowl",
            "toss_won",
            "toss_bat",
        ]
    ].values
    hist_venues = history_df["venue"].values
    hist_opponents = history_df["opponent"].values
    hist_dates = history_df["date"].values

    for i in range(seq_len):
        offset = pad_len + i
        for j in range(8):
            val = hist_vals[i, j]
            if np.isnan(val):
                perf_features[offset, j] = 0.0
            else:
                col = PERF_COLS[j]
                perf_features[offset, j] = (val - norm_stats[col]["mean"]) / norm_stats[col][
                    "std"
                ]
        perf_features[offset, 8] = float(hist_vals[i, 8])
        perf_features[offset, 9] = float(hist_vals[i, 9])

        context_ids[offset, 0] = (
            vocab["venue_to_id"].get(hist_venues[i], 0) if isinstance(hist_venues[i], str) else 0
        )
        context_ids[offset, 1] = vocab["opponent_to_id"].get(hist_opponents[i], 0)

        context_scalars[offset, 0] = float(hist_vals[i, 10]) if not np.isnan(
            hist_vals[i, 10]
        ) else 0.0
        context_scalars[offset, 1] = float(hist_vals[i, 11]) if not np.isnan(
            hist_vals[i, 11]
        ) else 0.0

        if i > 0:
            days_gap = (hist_dates[i] - hist_dates[i - 1]) / np.timedelta64(1, "D")
            context_scalars[offset, 2] = min(days_gap / 365.0, 1.0)
        else:
            context_scalars[offset, 2] = 0.5

        month = pd.Timestamp(hist_dates[i]).month
        context_scalars[offset, 3] = math.sin(2 * math.pi * month / 12)
        context_scalars[offset, 4] = math.cos(2 * math.pi * month / 12)

    mask = np.zeros(max_seq_len, dtype=np.float32)
    mask[pad_len:] = 1.0

    # Target match context encoding (same as CricketDataset)
    target_venue_id = vocab["venue_to_id"].get(target_row.get("venue", ""), 0)
    target_opponent_id = vocab["opponent_to_id"].get(target_row["opponent"], 0)
    target_month = target_row["date"].month

    if seq_len > 0:
        last_date = hist_dates[-1]
        target_recency = min(
            (target_row["date"] - pd.Timestamp(last_date)).days / 365.0, 1.0
        )
    else:
        target_recency = 0.5

    target_context = np.array(
        [
            float(target_venue_id),
            float(target_opponent_id),
            float(target_row.get("toss_won", 0)),
            float(target_row.get("toss_bat", 0)),
            1.0 if target_row.get("toss_bat", 0) == 1 else 0.0,
            target_recency,
            math.sin(2 * math.pi * target_month / 12),
            math.cos(2 * math.pi * target_month / 12),
        ],
        dtype=np.float32,
    )

    return {
        "perf_seq": torch.from_numpy(perf_features),
        "context_ids": torch.from_numpy(context_ids),
        "context_scalars": torch.from_numpy(context_scalars),
        "attn_mask": torch.from_numpy(mask),
        "target_context": torch.from_numpy(target_context),
    }


def _build_over_sequence(
    over_df: pd.DataFrame,
    match_id: str,
    player_id: str,
    over_max_len: int,
    bowler_to_id: dict | None = None,
    batter_to_id: dict | None = None,
) -> Dict[str, torch.Tensor]:
    """Build per-over sequence tensors for the target match and player."""
    bowler_to_id = bowler_to_id or {}
    batter_to_id = batter_to_id or {}
    key = (str(match_id), str(player_id))
    seq = over_df.get(key)
    if seq is None or len(seq) == 0:
        over_features = np.zeros((over_max_len, 8), dtype=np.float32)
        over_mask = np.zeros(over_max_len, dtype=np.float32)
        over_bowler_ids = np.zeros(over_max_len, dtype=np.int64)
        over_batter_ids = np.zeros(over_max_len, dtype=np.int64)
        return {
            "over_seq": torch.from_numpy(over_features),
            "over_mask": torch.from_numpy(over_mask),
            "over_bowler_ids": torch.from_numpy(over_bowler_ids),
            "over_batter_ids": torch.from_numpy(over_batter_ids),
        }

    seq = seq.sort_values(["innings_index", "over_number"])
    seq_len = min(len(seq), over_max_len)
    pad_len = over_max_len - seq_len

    over_features = np.zeros((over_max_len, 8), dtype=np.float32)
    over_bowler_ids = np.zeros(over_max_len, dtype=np.int64)
    over_batter_ids = np.zeros(over_max_len, dtype=np.int64)
    if seq["is_batting_over"].any():
        seq_use = seq[seq["is_batting_over"]].head(over_max_len)
        for i, (_, row) in enumerate(seq_use.iterrows()):
            offset = pad_len + i
            over_features[offset, 0] = float(row["innings_index"])
            over_features[offset, 1] = float(row["over_number"])
            over_features[offset, 2] = float(row.get("runs_in_over", 0.0) or 0.0)
            over_features[offset, 3] = float(row.get("balls_in_over", 0.0) or 0.0)
            over_features[offset, 4] = float(row.get("fours_in_over", 0.0) or 0.0)
            over_features[offset, 5] = float(row.get("sixes_in_over", 0.0) or 0.0)
            over_features[offset, 6] = float(row.get("dismissed_in_over", 0.0) or 0.0)
            over_features[offset, 7] = float(row.get("innings_runs_so_far", 0.0) or 0.0)
            bid = row.get("bowler_id")
            over_bowler_ids[offset] = bowler_to_id.get(str(bid), 0) if pd.notna(bid) else 0
    else:
        seq_use = seq[seq["is_bowling_over"]].head(over_max_len)
        for i, (_, row) in enumerate(seq_use.iterrows()):
            offset = pad_len + i
            over_features[offset, 0] = float(row["innings_index"])
            over_features[offset, 1] = float(row["over_number"])
            over_features[offset, 2] = float(row.get("runs_conceded_in_over", 0.0) or 0.0)
            over_features[offset, 3] = float(row.get("balls_bowled_in_over", 0.0) or 0.0)
            over_features[offset, 4] = float(row.get("wickets_in_over", 0.0) or 0.0)
            over_features[offset, 5] = float(row.get("dot_balls_in_over", 0.0) or 0.0)
            over_features[offset, 6] = 0.0
            over_features[offset, 7] = float(row.get("innings_runs_so_far", 0.0) or 0.0)
            bid = row.get("batter_id")
            over_batter_ids[offset] = batter_to_id.get(str(bid), 0) if pd.notna(bid) else 0

    over_mask = np.zeros(over_max_len, dtype=np.float32)
    over_mask[pad_len:] = 1.0 if seq_len > 0 else 0.0

    return {
        "over_seq": torch.from_numpy(over_features),
        "over_mask": torch.from_numpy(over_mask),
        "over_bowler_ids": torch.from_numpy(over_bowler_ids),
        "over_batter_ids": torch.from_numpy(over_batter_ids),
    }


class OverSampleView(OverDataset):
    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        history_df, target_row = self.samples[index]

        history_tensors = _build_history_tensors(
            history_df,
            target_row,
            self.vocab,
            self.norm_stats,
            self.max_seq_len,
        )

        over_tensors = _build_over_sequence(
            self.over_grouped,
            target_row["match_id"],
            target_row["player_id"],
            self.over_max_len,
            bowler_to_id=self.vocab.get("bowler_to_id"),
            batter_to_id=self.vocab.get("batter_to_id"),
        )

        bat_targets = np.array(
            [
                target_row["runs"] if not pd.isna(target_row["runs"]) else 0.0,
                target_row["balls_faced"] if not pd.isna(target_row["balls_faced"]) else 0.0,
                target_row["fours"] if not pd.isna(target_row["fours"]) else 0.0,
                target_row["sixes"] if not pd.isna(target_row["sixes"]) else 0.0,
            ],
            dtype=np.float32,
        )

        bowl_targets = np.array(
            [
                target_row["wickets"] if not pd.isna(target_row["wickets"]) else 0.0,
                target_row["overs_bowled"] if not pd.isna(target_row["overs_bowled"]) else 0.0,
                target_row["runs_conceded"]
                if not pd.isna(target_row["runs_conceded"])
                else 0.0,
            ],
            dtype=np.float32,
        )

        did_bat = float(target_row["did_bat"])
        did_bowl = float(target_row["did_bowl"])

        sample = {
            **history_tensors,
            **over_tensors,
            "bat_targets": torch.from_numpy(bat_targets),
            "bowl_targets": torch.from_numpy(bowl_targets),
            "did_bat": torch.tensor(did_bat),
            "did_bowl": torch.tensor(did_bowl),
            "bat_loss_mask": torch.tensor(did_bat),
            "bowl_loss_mask": torch.tensor(did_bowl),
        }
        return sample


def _build_next_over_tensors(
    seq: pd.DataFrame,
    over_max_len: int,
    cut_index: int,
    bowler_to_id: dict | None = None,
    batter_to_id: dict | None = None,
) -> Dict[str, torch.Tensor]:
    """
    Build (prefix, next-over target) tensors for a single player-match over sequence.

    The model will see overs 0..cut_index-1 as context plus a placeholder slot for
    the next over at position cut_index, without any target leakage.
    """
    import numpy as np

    bowler_to_id = bowler_to_id or {}
    batter_to_id = batter_to_id or {}

    # Ensure sorted by innings and over
    seq = seq.sort_values(["innings_index", "over_number"]).reset_index(drop=True)

    # Decide whether to treat this as a batting or bowling sequence
    is_batting_seq = bool(seq["is_batting_over"].any())
    if is_batting_seq:
        seq_use = seq[seq["is_batting_over"]].reset_index(drop=True)
    else:
        seq_use = seq[seq["is_bowling_over"]].reset_index(drop=True)

    if len(seq_use) == 0:
        over_features = np.zeros((over_max_len, 8), dtype=np.float32)
        over_mask = np.zeros(over_max_len, dtype=np.float32)
        over_bowler_ids = np.zeros(over_max_len, dtype=np.int64)
        over_batter_ids = np.zeros(over_max_len, dtype=np.int64)
        return {
            "over_seq": torch.from_numpy(over_features),
            "over_mask": torch.from_numpy(over_mask),
            "over_bowler_ids": torch.from_numpy(over_bowler_ids),
            "over_batter_ids": torch.from_numpy(over_batter_ids),
            "next_runs": torch.tensor(0.0, dtype=torch.float32),
            "next_runs_conceded": torch.tensor(0.0, dtype=torch.float32),
            "next_wickets": torch.tensor(0.0, dtype=torch.float32),
            "is_batting_over": torch.tensor(0.0, dtype=torch.float32),
            "is_bowling_over": torch.tensor(0.0, dtype=torch.float32),
        }

    # Clamp cut_index to valid range: we require at least one future over
    T = min(len(seq_use), over_max_len)
    if cut_index < 0 or cut_index >= T - 1:
        cut_index = max(0, T - 2)

    # Prefix covers 0..cut_index-1, next over is at cut_index
    prefix = seq_use.iloc[:cut_index]
    target = seq_use.iloc[cut_index]

    over_features = np.zeros((over_max_len, 8), dtype=np.float32)
    over_bowler_ids = np.zeros(over_max_len, dtype=np.int64)
    over_batter_ids = np.zeros(over_max_len, dtype=np.int64)

    # Helper to fill one row of features from an over row
    def _fill_batting_row(row, dst, idx):
        dst[idx, 0] = float(row["innings_index"])
        dst[idx, 1] = float(row["over_number"])
        dst[idx, 2] = float(row.get("runs_in_over", 0.0) or 0.0)
        dst[idx, 3] = float(row.get("balls_in_over", 0.0) or 0.0)
        dst[idx, 4] = float(row.get("fours_in_over", 0.0) or 0.0)
        dst[idx, 5] = float(row.get("sixes_in_over", 0.0) or 0.0)
        dst[idx, 6] = float(row.get("dismissed_in_over", 0.0) or 0.0)
        dst[idx, 7] = float(row.get("innings_runs_so_far", 0.0) or 0.0)

    def _fill_bowling_row(row, dst, idx):
        dst[idx, 0] = float(row["innings_index"])
        dst[idx, 1] = float(row["over_number"])
        dst[idx, 2] = float(row.get("runs_conceded_in_over", 0.0) or 0.0)
        dst[idx, 3] = float(row.get("balls_bowled_in_over", 0.0) or 0.0)
        dst[idx, 4] = float(row.get("wickets_in_over", 0.0) or 0.0)
        dst[idx, 5] = float(row.get("dot_balls_in_over", 0.0) or 0.0)
        dst[idx, 6] = 0.0
        dst[idx, 7] = float(row.get("innings_runs_so_far", 0.0) or 0.0)

    seq_len_prefix = min(len(prefix), over_max_len - 1)
    pad_len = over_max_len - (seq_len_prefix + 1)

    # Fill prefix at the end of the sequence window
    if seq_len_prefix > 0:
        if is_batting_seq:
            use_prefix = prefix.tail(seq_len_prefix)
            for i, (_, row) in enumerate(use_prefix.iterrows()):
                offset = pad_len + i
                _fill_batting_row(row, over_features, offset)
                bid = row.get("bowler_id")
                over_bowler_ids[offset] = bowler_to_id.get(str(bid), 0) if pd.notna(bid) else 0
        else:
            use_prefix = prefix.tail(seq_len_prefix)
            for i, (_, row) in enumerate(use_prefix.iterrows()):
                offset = pad_len + i
                _fill_bowling_row(row, over_features, offset)
                bid = row.get("batter_id")
                over_batter_ids[offset] = batter_to_id.get(str(bid), 0) if pd.notna(bid) else 0

    # Placeholder slot for next over (no target leakage)
    query_offset = pad_len + seq_len_prefix
    innings_index = float(target["innings_index"])
    over_number = float(target["over_number"])

    if is_batting_seq:
        runs_so_far = float(prefix["runs_in_over"].sum()) if len(prefix) > 0 else 0.0
        over_features[query_offset, 0] = innings_index
        over_features[query_offset, 1] = over_number
        over_features[query_offset, 2] = 0.0  # unknown future runs
        over_features[query_offset, 3] = 0.0
        over_features[query_offset, 4] = 0.0
        over_features[query_offset, 5] = 0.0
        over_features[query_offset, 6] = 0.0  # unknown dismissal
        over_features[query_offset, 7] = runs_so_far
        bid = target.get("bowler_id")
        over_bowler_ids[query_offset] = bowler_to_id.get(str(bid), 0) if pd.notna(bid) else 0
        next_runs = float(target.get("runs_in_over", 0.0) or 0.0)
        next_runs_conceded = 0.0
        next_wickets = float(target.get("dismissed_in_over", 0.0) or 0.0)
    else:
        runs_so_far = float(prefix["runs_conceded_in_over"].sum()) if len(prefix) > 0 else 0.0
        over_features[query_offset, 0] = innings_index
        over_features[query_offset, 1] = over_number
        over_features[query_offset, 2] = 0.0  # unknown future runs_conceded
        over_features[query_offset, 3] = 0.0
        over_features[query_offset, 4] = 0.0
        over_features[query_offset, 5] = 0.0
        over_features[query_offset, 6] = 0.0
        over_features[query_offset, 7] = runs_so_far
        bid = target.get("batter_id")
        over_batter_ids[query_offset] = batter_to_id.get(str(bid), 0) if pd.notna(bid) else 0
        next_runs = 0.0
        next_runs_conceded = float(target.get("runs_conceded_in_over", 0.0) or 0.0)
        next_wickets = float(target.get("wickets_in_over", 0.0) or 0.0)

    over_mask = np.zeros(over_max_len, dtype=np.float32)
    if seq_len_prefix + 1 > 0:
        over_mask[pad_len : pad_len + seq_len_prefix + 1] = 1.0

    return {
        "over_seq": torch.from_numpy(over_features),
        "over_mask": torch.from_numpy(over_mask),
        "over_bowler_ids": torch.from_numpy(over_bowler_ids),
        "over_batter_ids": torch.from_numpy(over_batter_ids),
        "next_runs": torch.tensor(next_runs, dtype=torch.float32),
        "next_runs_conceded": torch.tensor(next_runs_conceded, dtype=torch.float32),
        "next_wickets": torch.tensor(next_wickets, dtype=torch.float32),
        "is_batting_over": torch.tensor(1.0 if is_batting_seq else 0.0, dtype=torch.float32),
        "is_bowling_over": torch.tensor(0.0 if is_batting_seq else 1.0, dtype=torch.float32),
    }


class NextOverSampleView(OverDataset):
    """
    Dataset for next-over prediction.

    Each sample corresponds to:
      - Player history tensors (same as OverSampleView).
      - Over-prefix sequence for a given cut point t (0..T-2).
      - Target stats for over t+1 (runs / runs_conceded, wickets).
    """

    def __init__(
        self,
        artifacts_dir: str,
        split: str,
        max_seq_len: int = MAX_SEQ_LEN,
        over_max_len: int = OVER_MAX_LEN,
        max_cuts_per_match: int = 5,
    ):
        super().__init__(artifacts_dir, split, max_seq_len=max_seq_len, over_max_len=over_max_len)
        self.max_cuts_per_match = max_cuts_per_match
        self.next_samples: list[tuple[pd.DataFrame, pd.Series, str, int]] = []

        # Expand each (history_df, target_row) into several (history_df, target_row, player_match_key, cut_index)
        for history_df, target_row in self.samples:
            key = (str(target_row["match_id"]), str(target_row["player_id"]))
            seq = self.over_grouped.get(key)
            if seq is None or len(seq) == 0:
                continue

            # Use the same selection logic as _build_over_sequence
            if seq["is_batting_over"].any():
                seq_use = seq[seq["is_batting_over"]].reset_index(drop=True)
            else:
                seq_use = seq[seq["is_bowling_over"]].reset_index(drop=True)

            T = min(len(seq_use), over_max_len)
            if T < 2:
                continue  # need at least one prefix over and one target over

            # Choose cut points; to limit dataset size, subsample if necessary
            cut_indices = list(range(0, T - 1))
            if len(cut_indices) > max_cuts_per_match:
                step = max(1, len(cut_indices) // max_cuts_per_match)
                cut_indices = cut_indices[::step][:max_cuts_per_match]

            for t in cut_indices:
                self.next_samples.append((history_df, target_row, f"{key[0]}::{key[1]}", t))

    def __len__(self) -> int:
        return len(self.next_samples)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        history_df, target_row, key_str, cut_index = self.next_samples[index]
        match_id, player_id = key_str.split("::", 1)

        history_tensors = _build_history_tensors(
            history_df,
            target_row,
            self.vocab,
            self.norm_stats,
            self.max_seq_len,
        )

        seq = self.over_grouped.get((match_id, player_id))
        if seq is None:
            # Fallback to zeros if no over data found (should be rare)
            over_tensors = {
                "over_seq": torch.zeros(self.over_max_len, 8, dtype=torch.float32),
                "over_mask": torch.zeros(self.over_max_len, dtype=torch.float32),
                "over_bowler_ids": torch.zeros(self.over_max_len, dtype=torch.int64),
                "over_batter_ids": torch.zeros(self.over_max_len, dtype=torch.int64),
                "next_runs": torch.tensor(0.0, dtype=torch.float32),
                "next_runs_conceded": torch.tensor(0.0, dtype=torch.float32),
                "next_wickets": torch.tensor(0.0, dtype=torch.float32),
                "is_batting_over": torch.tensor(0.0, dtype=torch.float32),
                "is_bowling_over": torch.tensor(0.0, dtype=torch.float32),
            }
        else:
            over_tensors = _build_next_over_tensors(
                seq,
                self.over_max_len,
                cut_index,
                bowler_to_id=self.vocab.get("bowler_to_id"),
                batter_to_id=self.vocab.get("batter_to_id"),
            )

        sample = {
            **history_tensors,
            "over_seq": over_tensors["over_seq"],
            "over_mask": over_tensors["over_mask"],
            "over_bowler_ids": over_tensors["over_bowler_ids"],
            "over_batter_ids": over_tensors["over_batter_ids"],
            "next_runs": over_tensors["next_runs"],
            "next_runs_conceded": over_tensors["next_runs_conceded"],
            "next_wickets": over_tensors["next_wickets"],
            "is_batting_over": over_tensors["is_batting_over"],
            "is_bowling_over": over_tensors["is_bowling_over"],
        }
        return sample

