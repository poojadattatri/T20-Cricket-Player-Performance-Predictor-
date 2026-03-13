"""
Training loop for the two-stage cricket predictor.

Joint training: shared encoder, opportunity heads (BCE, all rows),
performance heads (Huber, opportunity rows only).
"""

import json
import os
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=".*mismatched.*src_key_padding_mask.*")
warnings.filterwarnings("ignore", message=".*enable_nested_tensor.*")

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from models.player_encoder import MatchContextEncoder, PlayerEncoder
from models.prediction_heads import CricketPredictor, compute_loss
from training.dataset import load_and_prepare

DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")


def collate_fn(batch):
    """Custom collate that stacks all tensors in the batch dict."""
    collated = {}
    for key in batch[0]:
        collated[key] = torch.stack([b[key] for b in batch])
    return collated


def evaluate(model, dataloader, device):
    """Run evaluation and return loss components + metrics."""
    model.eval()
    total_loss = 0
    components = {"bat_opp": 0, "bowl_opp": 0, "bat_perf": 0, "bowl_perf": 0}
    n_batches = 0

    all_bat_preds, all_bat_targets, all_bat_masks = [], [], []
    all_bowl_preds, all_bowl_targets, all_bowl_masks = [], [], []
    all_p_bat, all_p_bowl, all_did_bat, all_did_bowl = [], [], [], []

    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(
                batch["perf_seq"],
                batch["context_ids"],
                batch["context_scalars"],
                batch["attn_mask"],
                batch["target_context"],
            )
            losses = compute_loss(outputs, batch)
            total_loss += losses["total"].item()
            for k in components:
                components[k] += losses[k]
            n_batches += 1

            all_bat_preds.append(outputs["bat_pred"].cpu())
            all_bat_targets.append(batch["bat_targets"].cpu())
            all_bat_masks.append(batch["bat_loss_mask"].cpu())
            all_bowl_preds.append(outputs["bowl_pred"].cpu())
            all_bowl_targets.append(batch["bowl_targets"].cpu())
            all_bowl_masks.append(batch["bowl_loss_mask"].cpu())
            all_p_bat.append(torch.sigmoid(outputs["p_bat_logit"]).cpu())
            all_p_bowl.append(torch.sigmoid(outputs["p_bowl_logit"]).cpu())
            all_did_bat.append(batch["did_bat"].cpu())
            all_did_bowl.append(batch["did_bowl"].cpu())

    avg_loss = total_loss / max(n_batches, 1)
    for k in components:
        components[k] /= max(n_batches, 1)

    # Compute MAE metrics
    bat_preds = torch.cat(all_bat_preds)
    bat_targets = torch.cat(all_bat_targets)
    bat_masks = torch.cat(all_bat_masks)
    bowl_preds = torch.cat(all_bowl_preds)
    bowl_targets = torch.cat(all_bowl_targets)
    bowl_masks = torch.cat(all_bowl_masks)
    p_bat = torch.cat(all_p_bat)
    p_bowl = torch.cat(all_p_bowl)
    did_bat = torch.cat(all_did_bat)
    did_bowl = torch.cat(all_did_bowl)

    metrics = {"loss": avg_loss, **components}

    # Stage 1 accuracy
    metrics["bat_opp_acc"] = ((p_bat > 0.5).float() == did_bat).float().mean().item()
    metrics["bowl_opp_acc"] = ((p_bowl > 0.5).float() == did_bowl).float().mean().item()

    # Stage 2 conditional MAE
    if bat_masks.sum() > 0:
        bat_valid = bat_masks.bool()
        bat_mae = (bat_preds[bat_valid] - bat_targets[bat_valid]).abs().mean(dim=0)
        metrics["cond_runs_mae"] = bat_mae[0].item()
        metrics["cond_balls_mae"] = bat_mae[1].item()
        metrics["cond_fours_mae"] = bat_mae[2].item()
        metrics["cond_sixes_mae"] = bat_mae[3].item()

    if bowl_masks.sum() > 0:
        bowl_valid = bowl_masks.bool()
        bowl_mae = (bowl_preds[bowl_valid] - bowl_targets[bowl_valid]).abs().mean(dim=0)
        metrics["cond_wickets_mae"] = bowl_mae[0].item()
        metrics["cond_overs_mae"] = bowl_mae[1].item()
        metrics["cond_runs_conceded_mae"] = bowl_mae[2].item()

    # Combined MAE: E[stat] = P(opp) * E[stat|opp]
    combined_runs = p_bat * bat_preds[:, 0]
    actual_runs = did_bat * bat_targets[:, 0]
    metrics["combined_runs_mae"] = (combined_runs - actual_runs).abs().mean().item()

    combined_wkts = p_bowl * bowl_preds[:, 0]
    actual_wkts = did_bowl * bowl_targets[:, 0]
    metrics["combined_wickets_mae"] = (combined_wkts - actual_wkts).abs().mean().item()

    model.train()
    return metrics


def train(
    artifacts_dir: str = "artifacts",
    epochs: int = 50,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    print(f"Device: {DEVICE}")
    print(f"Loading data...")
    train_ds, val_ds, test_ds, norm_stats, vocab = load_and_prepare(artifacts_dir)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0
    )

    num_venues = len(vocab["venue_to_id"]) + 1
    num_opponents = len(vocab["opponent_to_id"]) + 1

    encoder = PlayerEncoder(
        num_venues=num_venues,
        num_opponents=num_opponents,
    )
    context_encoder = MatchContextEncoder(
        num_venues=num_venues,
        num_opponents=num_opponents,
    )
    model = CricketPredictor(encoder, context_encoder).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    optimizer = Adam(model.parameters(), lr=lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")
    best_epoch = 0
    save_dir = Path(artifacts_dir) / "checkpoints"
    save_dir.mkdir(exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0
        n_batches = 0
        t0 = time.time()

        for batch in train_loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            outputs = model(
                batch["perf_seq"],
                batch["context_ids"],
                batch["context_scalars"],
                batch["attn_mask"],
                batch["target_context"],
            )
            losses = compute_loss(outputs, batch)
            loss = losses["total"]

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()
        train_loss = epoch_loss / max(n_batches, 1)
        elapsed = time.time() - t0

        # Validate every 5 epochs or last epoch
        if epoch % 5 == 0 or epoch == epochs:
            val_metrics = evaluate(model, val_loader, DEVICE)
            val_loss = val_metrics["loss"]

            print(
                f"Epoch {epoch:3d}/{epochs} | "
                f"train_loss={train_loss:.4f} | "
                f"val_loss={val_loss:.4f} | "
                f"bat_opp_acc={val_metrics['bat_opp_acc']:.3f} | "
                f"bowl_opp_acc={val_metrics['bowl_opp_acc']:.3f} | "
                f"cond_runs_mae={val_metrics.get('cond_runs_mae', -1):.2f} | "
                f"cond_wkts_mae={val_metrics.get('cond_wickets_mae', -1):.2f} | "
                f"combined_runs_mae={val_metrics['combined_runs_mae']:.2f} | "
                f"{elapsed:.1f}s"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "norm_stats": norm_stats,
                        "vocab": vocab,
                        "epoch": epoch,
                        "val_metrics": val_metrics,
                    },
                    save_dir / "best_model.pt",
                )
        else:
            print(f"Epoch {epoch:3d}/{epochs} | train_loss={train_loss:.4f} | {elapsed:.1f}s")

    print(f"\nBest validation loss at epoch {best_epoch}: {best_val_loss:.4f}")

    # Final test evaluation
    print("\n--- Test Set Evaluation ---")
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0
    )

    checkpoint = torch.load(save_dir / "best_model.pt", map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_metrics = evaluate(model, test_loader, DEVICE)

    print(f"Test loss: {test_metrics['loss']:.4f}")
    print(f"Bat opportunity accuracy: {test_metrics['bat_opp_acc']:.3f}")
    print(f"Bowl opportunity accuracy: {test_metrics['bowl_opp_acc']:.3f}")
    print(f"Conditional runs MAE: {test_metrics.get('cond_runs_mae', -1):.2f}")
    print(f"Conditional wickets MAE: {test_metrics.get('cond_wickets_mae', -1):.2f}")
    print(f"Combined runs MAE: {test_metrics['combined_runs_mae']:.2f}")
    print(f"Combined wickets MAE: {test_metrics['combined_wickets_mae']:.2f}")

    # Save test metrics
    with open(save_dir / "test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)

    return model, test_metrics


if __name__ == "__main__":
    train()
