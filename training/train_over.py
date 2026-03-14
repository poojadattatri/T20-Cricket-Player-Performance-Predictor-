"""
Training loop for the over-level performance model.

Uses:
  - OverSampleView / OverDataset for samples.
  - OverPerformanceModel for per-over predictions.
  - Aggregation utilities to turn per-over outputs into match-level expectations.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

# Ensure project root is on sys.path when running as a script
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.over_encoder import OverPerformanceModel
from models.player_encoder import MatchContextEncoder, PlayerEncoder
from training.over_dataset import OverSampleView, NextOverSampleView

import warnings
warnings.filterwarnings("ignore", message=".*mismatched.*src_key_padding_mask.*")


DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def collate_fn(batch):
    """Stack all tensor fields from a list of sample dicts into batched tensors."""
    collated = {}
    for key in batch[0]:
        collated[key] = torch.stack([b[key] for b in batch])
    return collated


def compute_next_over_losses(outputs, batch, huber_delta: float = 10.0):
    """
    Compute loss for next-over prediction.

    Batting samples:
      - Runs: `runs_over` at query position vs next_runs (runs_in_over).
      - Dismissal: `dismiss_logit_over` vs next_wickets (dismissed_in_over 0/1).

    Bowling samples:
      - runs_conceded_over, wickets_over at query vs next_runs_conceded, next_wickets.
    """
    huber = nn.HuberLoss(reduction="none", delta=huber_delta)

    runs_over = outputs["runs_over"]  # (B, T)
    runs_conceded_over = outputs["runs_conceded_over"]  # (B, T)
    wickets_over = outputs["wickets_over"]  # (B, T)
    over_mask = batch["over_mask"]  # (B, T)

    # For each sample, the query position is the last non-padding position
    with torch.no_grad():
        lengths = over_mask.sum(dim=1).long().clamp(min=1)
        query_idx = lengths - 1  # (B,)

    batch_indices = torch.arange(runs_over.size(0), device=runs_over.device)

    pred_runs_next = runs_over[batch_indices, query_idx]
    pred_runs_conceded_next = runs_conceded_over[batch_indices, query_idx]
    pred_wickets_next = wickets_over[batch_indices, query_idx]
    pred_dismiss_logit = outputs["dismiss_logit_over"][batch_indices, query_idx]

    is_batting = batch["is_batting_over"]  # (B,)
    is_bowling = batch["is_bowling_over"]  # (B,)

    target_runs_next = batch["next_runs"]
    target_runs_conceded_next = batch["next_runs_conceded"]
    target_wickets_next = batch["next_wickets"]

    # Batting loss: runs + dismissal (next_wickets = dismissed_in_over 0/1 for batting)
    if is_batting.sum() > 0:
        pred_runs_log = torch.log1p(torch.clamp(pred_runs_next, min=0.0))
        true_runs_log = torch.log1p(torch.clamp(target_runs_next, min=0.0))
        bat_runs_loss = (huber(pred_runs_log, true_runs_log) * is_batting).sum() / max(is_batting.sum(), 1)
        target_dismissed = target_wickets_next.clamp(0.0, 1.0)
        bat_dismiss_loss = (nn.functional.binary_cross_entropy_with_logits(
            pred_dismiss_logit, target_dismissed, reduction="none"
        ) * is_batting).sum() / max(is_batting.sum(), 1)
        bat_loss = bat_runs_loss + bat_dismiss_loss
    else:
        bat_loss = torch.tensor(0.0, device=runs_over.device)

    # Bowling loss (runs_conceded + wickets)
    if is_bowling.sum() > 0:
        pred_rc_log = torch.log1p(torch.clamp(pred_runs_conceded_next, min=0.0))
        true_rc_log = torch.log1p(torch.clamp(target_runs_conceded_next, min=0.0))
        rc_loss_all = huber(pred_rc_log, true_rc_log)

        pred_wkts_log = torch.log1p(torch.clamp(pred_wickets_next, min=0.0))
        true_wkts_log = torch.log1p(torch.clamp(target_wickets_next, min=0.0))
        wkts_loss_all = huber(pred_wkts_log, true_wkts_log)

        bowl_loss_all = rc_loss_all + wkts_loss_all
        bowl_loss = (bowl_loss_all * is_bowling).sum() / max(is_bowling.sum(), 1)
    else:
        bowl_loss = torch.tensor(0.0, device=runs_over.device)

    total = bat_loss + bowl_loss
    return {
        "total": total,
        "bat": bat_loss.item(),
        "bowl": bowl_loss.item(),
    }


def evaluate(model_over, model_history, context_encoder, dataloader, device):
    model_over.eval()
    model_history.eval()
    context_encoder.eval()

    total_loss = 0.0
    bat_loss_sum = 0.0
    bowl_loss_sum = 0.0
    n_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}

            history_embed = model_history(
                batch["perf_seq"],
                batch["context_ids"],
                batch["context_scalars"],
                batch["attn_mask"],
            )
            ctx_embed = context_encoder(batch["target_context"])
            global_embed = torch.cat([history_embed, ctx_embed], dim=-1)

            over_bowler_ids = batch.get("over_bowler_ids")
            over_batter_ids = batch.get("over_batter_ids")
            outputs = model_over(
                batch["over_seq"],
                batch["over_mask"],
                global_embed=global_embed,
                over_bowler_ids=over_bowler_ids,
                over_batter_ids=over_batter_ids,
            )

            losses = compute_next_over_losses(outputs, batch)
            total_loss += losses["total"].item()
            bat_loss_sum += losses["bat"]
            bowl_loss_sum += losses["bowl"]
            n_batches += 1

    if n_batches == 0:
        return {"loss": 0.0, "bat_loss": 0.0, "bowl_loss": 0.0}

    return {
        "loss": total_loss / n_batches,
        "bat_loss": bat_loss_sum / n_batches,
        "bowl_loss": bowl_loss_sum / n_batches,
    }


def train_over(
    artifacts_dir: str = "artifacts",
    epochs: int = 5,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    artifacts_path = Path(artifacts_dir)

    train_ds = NextOverSampleView(artifacts_dir, split="train")
    val_ds = NextOverSampleView(artifacts_dir, split="val")

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0
    )

    # History + context encoders reused from existing dimensions
    vocab = train_ds.vocab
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

    history_encoder.to(DEVICE)
    context_encoder.to(DEVICE)
    over_model.to(DEVICE)

    params = list(history_encoder.parameters()) + list(context_encoder.parameters()) + list(
        over_model.parameters()
    )
    optimizer = Adam(params, lr=lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    best_val = float("inf")
    save_dir = artifacts_path / "checkpoints"
    save_dir.mkdir(exist_ok=True)

    for epoch in range(1, epochs + 1):
        history_encoder.train()
        context_encoder.train()
        over_model.train()

        epoch_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}

            history_embed = history_encoder(
                batch["perf_seq"],
                batch["context_ids"],
                batch["context_scalars"],
                batch["attn_mask"],
            )
            ctx_embed = context_encoder(batch["target_context"])
            global_embed = torch.cat([history_embed, ctx_embed], dim=-1)

            over_bowler_ids = batch.get("over_bowler_ids")
            over_batter_ids = batch.get("over_batter_ids")
            outputs = over_model(
                batch["over_seq"],
                batch["over_mask"],
                global_embed=global_embed,
                over_bowler_ids=over_bowler_ids,
                over_batter_ids=over_batter_ids,
            )

            losses = compute_next_over_losses(outputs, batch)
            loss = losses["total"]

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()

        train_loss = epoch_loss / max(n_batches, 1)
        val_metrics = evaluate(over_model, history_encoder, context_encoder, val_loader, DEVICE)
        val_loss = val_metrics["loss"]

        print(
            f"Epoch {epoch:3d}/{epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_bat_loss={val_metrics['bat_loss']:.4f} | "
            f"val_bowl_loss={val_metrics['bowl_loss']:.4f}"
        )

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "history_state_dict": history_encoder.state_dict(),
                    "context_state_dict": context_encoder.state_dict(),
                    "over_state_dict": over_model.state_dict(),
                    "vocab": vocab,
                    "norm_stats": train_ds.norm_stats,
                    "val_metrics": val_metrics,
                },
                save_dir / "best_over_model.pt",
            )

    # Save final validation metrics
    with open(save_dir / "over_val_metrics.json", "w") as f:
        json.dump(val_metrics, f, indent=2)

    return over_model, history_encoder, context_encoder


if __name__ == "__main__":
    train_over()

