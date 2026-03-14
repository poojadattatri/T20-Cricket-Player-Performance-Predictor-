"""
Two-stage prediction heads.

Stage 1 (Opportunity): Binary classification - P(bats), P(bowls).
  - BCE loss on ALL rows.

Stage 2 (Performance): Regression - runs/balls/fours/sixes, wickets/overs/runs_conceded.
  - Huber loss on ONLY opportunity rows (masked).
"""

import torch
import torch.nn as nn


class BatOpportunityHead(nn.Module):
    """Predicts P(player bats in this match)."""

    def __init__(self, input_dim: int = 192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class BowlOpportunityHead(nn.Module):
    """Predicts P(player bowls in this match)."""

    def __init__(self, input_dim: int = 192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class BattingHead(nn.Module):
    """Predicts [runs, balls_faced, fours, sixes] conditioned on batting opportunity."""

    def __init__(self, input_dim: int = 192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 4),
        )

    def forward(self, x):
        return self.net(x)


class BowlingHead(nn.Module):
    """Predicts [wickets, overs_bowled, runs_conceded] conditioned on bowling opportunity."""

    def __init__(self, input_dim: int = 192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 3),
        )

    def forward(self, x):
        return self.net(x)


class CricketPredictor(nn.Module):
    """
    Full model combining encoder + context encoder + all 4 heads.
    """

    def __init__(self, encoder, context_encoder):
        super().__init__()
        self.encoder = encoder
        self.context_encoder = context_encoder

        combined_dim = encoder.d_model + 64  # 128 + 64 = 192

        self.bat_opp_head = BatOpportunityHead(combined_dim)
        self.bowl_opp_head = BowlOpportunityHead(combined_dim)
        self.batting_head = BattingHead(combined_dim)
        self.bowling_head = BowlingHead(combined_dim)

    def forward(self, perf_seq, context_ids, context_scalars, attn_mask, target_context):
        player_embed = self.encoder(perf_seq, context_ids, context_scalars, attn_mask)
        context_embed = self.context_encoder(target_context)

        combined = torch.cat([player_embed, context_embed], dim=-1)

        p_bat_logit = self.bat_opp_head(combined)
        p_bowl_logit = self.bowl_opp_head(combined)
        bat_pred = self.batting_head(combined)
        bowl_pred = self.bowling_head(combined)

        return {
            "p_bat_logit": p_bat_logit,
            "p_bowl_logit": p_bowl_logit,
            "bat_pred": bat_pred,
            "bowl_pred": bowl_pred,
        }


def compute_loss(outputs, batch, huber_delta=10.0):
    """
    Compute combined loss across both stages.

    Stage 1: BCE on all rows for opportunity classification.
    Stage 2: Huber loss only on rows where player had opportunity.
    """
    bce = nn.BCEWithLogitsLoss(reduction="mean")
    huber = nn.HuberLoss(reduction="none", delta=huber_delta)

    # Stage 1: Opportunity losses (all rows)
    loss_bat_opp = bce(outputs["p_bat_logit"], batch["did_bat"])
    loss_bowl_opp = bce(outputs["p_bowl_logit"], batch["did_bowl"])

    # Stage 2: Performance losses (masked)
    bat_mask = batch["bat_loss_mask"]  # (B,)
    bowl_mask = batch["bowl_loss_mask"]  # (B,)

    # Batting head loss (log-space to handle long tails)
    if bat_mask.sum() > 0:
        bat_pred = outputs["bat_pred"]
        bat_targets = batch["bat_targets"]
        bat_pred_log = torch.log1p(torch.clamp(bat_pred, min=0.0))
        bat_targets_log = torch.log1p(torch.clamp(bat_targets, min=0.0))
        bat_huber = huber(bat_pred_log, bat_targets_log)  # (B, 4)
        bat_huber = (bat_huber * bat_mask.unsqueeze(-1)).sum() / max(bat_mask.sum() * 4, 1)
    else:
        bat_huber = torch.tensor(0.0, device=bat_mask.device)

    # Bowling head loss (log-space to handle long tails)
    if bowl_mask.sum() > 0:
        bowl_pred = outputs["bowl_pred"]
        bowl_targets = batch["bowl_targets"]
        bowl_pred_log = torch.log1p(torch.clamp(bowl_pred, min=0.0))
        bowl_targets_log = torch.log1p(torch.clamp(bowl_targets, min=0.0))
        bowl_huber = huber(bowl_pred_log, bowl_targets_log)  # (B, 3)
        bowl_huber = (bowl_huber * bowl_mask.unsqueeze(-1)).sum() / max(bowl_mask.sum() * 3, 1)
    else:
        bowl_huber = torch.tensor(0.0, device=bowl_mask.device)

    total_loss = loss_bat_opp + loss_bowl_opp + bat_huber + bowl_huber

    return {
        "total": total_loss,
        "bat_opp": loss_bat_opp.item(),
        "bowl_opp": loss_bowl_opp.item(),
        "bat_perf": bat_huber.item() if isinstance(bat_huber, torch.Tensor) else bat_huber,
        "bowl_perf": bowl_huber.item() if isinstance(bowl_huber, torch.Tensor) else bowl_huber,
    }
