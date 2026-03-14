"""
Time-safe dataset builder for the cricket predictor.

Key guarantees:
- Each sample uses ONLY history available before the target match date.
- Train/val/test split is by date globally (no future leakage).
- Sequences padded to max_seq_len=20 with proper attention masks.
- Normalization stats computed ONLY on training set, applied to all.
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

MAX_SEQ_LEN = 20
MIN_HISTORY = 1

# Per-step features: stats (10) that go into the sequence encoder
PERF_COLS = [
    "runs",
    "balls_faced",
    "fours",
    "sixes",
    "wickets",
    "overs_bowled",
    "runs_conceded",
    "dot_balls",
    "did_bat_f",
    "did_bowl_f",
]
PERF_DIM = len(PERF_COLS)

CONTEXT_SCALAR_COLS = ["toss_won", "toss_bat", "recency_days_norm", "month_sin", "month_cos"]
CONTEXT_SCALAR_DIM = len(CONTEXT_SCALAR_COLS)


def build_vocab(player_df: pd.DataFrame):
    """Build vocabulary mappings for venue and opponent (1-based ids; 0 reserved for padding/unknown)."""
    venues = sorted(player_df["venue"].dropna().unique().tolist()) if "venue" in player_df.columns else []
    opponents = sorted(player_df["opponent"].dropna().unique().tolist())

    venue_to_id = {v: i + 1 for i, v in enumerate(venues)}  # 0 = padding/unknown
    opponent_to_id = {o: i + 1 for i, o in enumerate(opponents)}

    return {"venue_to_id": venue_to_id, "opponent_to_id": opponent_to_id}


def compute_norm_stats(player_df: pd.DataFrame, train_match_ids: set):
    """Compute mean and std for performance columns from training data only (no test leakage)."""
    train_mask = player_df["match_id"].isin(train_match_ids)
    train_data = player_df[train_mask]

    stats = {}
    for col in ["runs", "balls_faced", "fours", "sixes", "wickets",
                 "overs_bowled", "runs_conceded", "dot_balls"]:
        vals = train_data[col].dropna()
        stats[col] = {"mean": vals.mean(), "std": max(vals.std(), 1e-6)}

    return stats


def time_split(
    match_df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
):
    """Split matches by date: oldest train_frac as train, next val_frac as val, rest as test. Returns (train_ids, val_ids, test_ids)."""
    sorted_matches = match_df.sort_values("date").reset_index(drop=True)
    n = len(sorted_matches)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    train_ids = set(sorted_matches.iloc[:train_end]["match_id"].tolist())
    val_ids = set(sorted_matches.iloc[train_end:val_end]["match_id"].tolist())
    test_ids = set(sorted_matches.iloc[val_end:]["match_id"].tolist())

    return train_ids, val_ids, test_ids


class CricketDataset(Dataset):
    """
    Yields samples of (history_seq, history_mask, match_context, targets, target_masks)
    for each player-match in the given split.
    """

    def __init__(
        self,
        player_df: pd.DataFrame,
        match_df: pd.DataFrame,
        split_match_ids: set,
        norm_stats: dict,
        vocab: dict,
        max_seq_len: int = MAX_SEQ_LEN,
    ):
        self.max_seq_len = max_seq_len
        self.norm_stats = norm_stats
        self.vocab = vocab

        # Merge venue into player_df
        venue_map = match_df.set_index("match_id")["venue"].to_dict()
        player_df = player_df.copy()
        player_df["venue"] = player_df["match_id"].map(venue_map)

        # Sort each player's matches by date
        player_df = player_df.sort_values(["player_id", "date"]).reset_index(drop=True)

        # Build samples: for each row in the split, gather history
        self.samples = []
        grouped = player_df.groupby("player_id")

        for player_id, group in grouped:
            group = group.sort_values("date").reset_index(drop=True)
            for idx in range(len(group)):
                row = group.iloc[idx]
                if row["match_id"] not in split_match_ids:
                    continue
                if idx < MIN_HISTORY:
                    continue

                history = group.iloc[max(0, idx - max_seq_len) : idx]
                self.samples.append((history, row))

    def __len__(self):
        return len(self.samples)

    def _precompute_sample(self, history_df, target_row):
        """Convert a single (history, target) pair into tensors."""
        ns = self.norm_stats
        seq_len = len(history_df)
        pad_len = self.max_seq_len - seq_len

        perf_features = np.zeros((self.max_seq_len, PERF_DIM), dtype=np.float32)
        context_ids = np.zeros((self.max_seq_len, 2), dtype=np.int64)
        context_scalars = np.zeros((self.max_seq_len, CONTEXT_SCALAR_DIM), dtype=np.float32)

        hist_vals = history_df[["runs", "balls_faced", "fours", "sixes",
                                "wickets", "overs_bowled", "runs_conceded",
                                "dot_balls", "did_bat", "did_bowl",
                                "toss_won", "toss_bat"]].values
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
                    perf_features[offset, j] = (val - ns[col]["mean"]) / ns[col]["std"]
            perf_features[offset, 8] = float(hist_vals[i, 8])
            perf_features[offset, 9] = float(hist_vals[i, 9])

            context_ids[offset, 0] = self.vocab["venue_to_id"].get(hist_venues[i], 0) if isinstance(hist_venues[i], str) else 0
            context_ids[offset, 1] = self.vocab["opponent_to_id"].get(hist_opponents[i], 0)

            context_scalars[offset, 0] = float(hist_vals[i, 10]) if not np.isnan(hist_vals[i, 10]) else 0.0
            context_scalars[offset, 1] = float(hist_vals[i, 11]) if not np.isnan(hist_vals[i, 11]) else 0.0

            if i > 0:
                days_gap = (hist_dates[i] - hist_dates[i - 1]) / np.timedelta64(1, "D")
                context_scalars[offset, 2] = min(days_gap / 365.0, 1.0)
            else:
                context_scalars[offset, 2] = 0.5

            month = pd.Timestamp(hist_dates[i]).month
            context_scalars[offset, 3] = math.sin(2 * math.pi * month / 12)
            context_scalars[offset, 4] = math.cos(2 * math.pi * month / 12)

        mask = np.zeros(self.max_seq_len, dtype=np.float32)
        mask[pad_len:] = 1.0

        target_venue_id = self.vocab["venue_to_id"].get(target_row.get("venue", ""), 0)
        target_opponent_id = self.vocab["opponent_to_id"].get(target_row["opponent"], 0)
        target_month = target_row["date"].month

        if seq_len > 0:
            last_date = hist_dates[-1]
            target_recency = min((target_row["date"] - pd.Timestamp(last_date)).days / 365.0, 1.0)
        else:
            target_recency = 0.5

        target_context = np.array([
            float(target_venue_id), float(target_opponent_id),
            float(target_row.get("toss_won", 0)), float(target_row.get("toss_bat", 0)),
            1.0 if target_row.get("toss_bat", 0) == 1 else 0.0,
            target_recency,
            math.sin(2 * math.pi * target_month / 12),
            math.cos(2 * math.pi * target_month / 12),
        ], dtype=np.float32)

        bat_targets = np.array([
            target_row["runs"] if not pd.isna(target_row["runs"]) else 0.0,
            target_row["balls_faced"] if not pd.isna(target_row["balls_faced"]) else 0.0,
            target_row["fours"] if not pd.isna(target_row["fours"]) else 0.0,
            target_row["sixes"] if not pd.isna(target_row["sixes"]) else 0.0,
        ], dtype=np.float32)

        bowl_targets = np.array([
            target_row["wickets"] if not pd.isna(target_row["wickets"]) else 0.0,
            target_row["overs_bowled"] if not pd.isna(target_row["overs_bowled"]) else 0.0,
            target_row["runs_conceded"] if not pd.isna(target_row["runs_conceded"]) else 0.0,
        ], dtype=np.float32)

        did_bat = float(target_row["did_bat"])
        did_bowl = float(target_row["did_bowl"])

        return {
            "perf_seq": torch.from_numpy(perf_features),
            "context_ids": torch.from_numpy(context_ids),
            "context_scalars": torch.from_numpy(context_scalars),
            "attn_mask": torch.from_numpy(mask),
            "target_context": torch.from_numpy(target_context),
            "bat_targets": torch.from_numpy(bat_targets),
            "bowl_targets": torch.from_numpy(bowl_targets),
            "did_bat": torch.tensor(did_bat),
            "did_bowl": torch.tensor(did_bowl),
            "bat_loss_mask": torch.tensor(did_bat),
            "bowl_loss_mask": torch.tensor(did_bowl),
        }

    def __getitem__(self, index):
        history_df, target_row = self.samples[index]
        return self._precompute_sample(history_df, target_row)


def load_and_prepare(
    artifacts_dir: str,
    max_seq_len: int = MAX_SEQ_LEN,
):
    """Load parquets, split, normalize, return datasets."""
    artifacts_dir = Path(artifacts_dir)
    match_df = pd.read_parquet(artifacts_dir / "match_info.parquet")
    player_df = pd.read_parquet(artifacts_dir / "player_match_stats.parquet")

    # Restrict to last 5 years based on match date
    cutoff = pd.Timestamp.today() - pd.Timedelta(days=5 * 365)
    match_df = match_df[match_df["date"] >= cutoff].reset_index(drop=True)
    player_df = player_df[player_df["date"] >= cutoff].reset_index(drop=True)

    train_ids, val_ids, test_ids = time_split(match_df)

    # Merge venue into player_df before vocab/norm
    venue_map = match_df.set_index("match_id")["venue"].to_dict()
    player_df["venue"] = player_df["match_id"].map(venue_map)

    vocab = build_vocab(player_df)
    norm_stats = compute_norm_stats(player_df, train_ids)

    train_ds = CricketDataset(player_df, match_df, train_ids, norm_stats, vocab, max_seq_len)
    val_ds = CricketDataset(player_df, match_df, val_ids, norm_stats, vocab, max_seq_len)
    test_ds = CricketDataset(player_df, match_df, test_ids, norm_stats, vocab, max_seq_len)

    print(f"Train: {len(train_ds)} samples, Val: {len(val_ds)}, Test: {len(test_ds)}")

    return train_ds, val_ds, test_ds, norm_stats, vocab
