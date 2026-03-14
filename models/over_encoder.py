"""
Over-level performance encoder and heads.

Takes:
  - Player history embedding from PlayerEncoder / MatchContextEncoder.
  - Per-over sequence for the target match.

Outputs per-over predictions:
  - Expected runs (or runs conceded) per over.
  - Probability of dismissal in the over (for batting overs).
"""

from typing import Dict

import torch
import torch.nn as nn


class OverContextEncoder(nn.Module):
    """Transformer-based encoder over per-over features. Optional bowler (batting) and batter (bowling) embeddings."""

    def __init__(
        self,
        over_feature_dim: int = 8,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        ff_dim: int = 128,
        dropout: float = 0.1,
        max_len: int = 20,
        num_bowlers: int = 0,
        num_batters: int = 0,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.num_bowlers = num_bowlers
        self.num_batters = num_batters

        self.input_proj = nn.Linear(over_feature_dim, d_model)
        self.pos_embed = nn.Embedding(max_len, d_model)
        if num_bowlers > 0:
            self.bowler_embed = nn.Embedding(num_bowlers + 1, d_model)  # 0 = padding/unknown
        else:
            self.bowler_embed = None
        if num_batters > 0:
            self.batter_embed = nn.Embedding(num_batters + 1, d_model)  # 0 = padding/unknown
        else:
            self.batter_embed = None

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        over_seq: torch.Tensor,
        over_mask: torch.Tensor,
        over_bowler_ids: torch.Tensor | None = None,
        over_batter_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            over_seq: (B, T_over, F) per-over features.
            over_mask: (B, T_over) 1=real, 0=padding.
            over_bowler_ids: (B, T_over) optional bowler id per slot; 0 = unknown. Used for batting.
            over_batter_ids: (B, T_over) optional batter id per slot; 0 = unknown. Used for bowling.
        Returns:
            over_hidden: (B, T_over, d_model) encoded over representations.
        """
        B, T, _ = over_seq.shape

        x = self.input_proj(over_seq)

        positions = torch.arange(T, device=x.device).unsqueeze(0).expand(B, -1)
        x = x + self.pos_embed(positions)

        if self.bowler_embed is not None and over_bowler_ids is not None:
            ids = over_bowler_ids.clamp(0, self.num_bowlers)
            x = x + self.bowler_embed(ids)
        if self.batter_embed is not None and over_batter_ids is not None:
            ids = over_batter_ids.clamp(0, self.num_batters)
            x = x + self.batter_embed(ids)

        x = self.dropout(x)

        key_padding_mask = (over_mask == 0).bool()

        x = self.transformer(x, src_key_padding_mask=key_padding_mask)
        x = self.layer_norm(x)
        return x


class OverBattingHead(nn.Module):
    """Per-over batting head: predicts runs and dismissal probability."""

    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, over_hidden: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            over_hidden: (B, T_over, D)
        Returns:
            Dictionary with:
              - runs_over: (B, T_over) predicted runs in over (real-valued)
              - dismiss_logit_over: (B, T_over) logit for dismissal in over
        """
        out = self.mlp(over_hidden)  # (B, T_over, 2)
        runs = out[..., 0]
        dismiss_logit = out[..., 1]
        return {"runs_over": runs, "dismiss_logit_over": dismiss_logit}


class OverBowlingHead(nn.Module):
    """Per-over bowling head: predicts runs conceded and wickets."""

    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, over_hidden: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            over_hidden: (B, T_over, D)
        Returns:
            Dictionary with:
              - runs_conceded_over: (B, T_over)
              - wickets_over: (B, T_over)
        """
        out = self.mlp(over_hidden)  # (B, T_over, 2)
        runs_conceded = out[..., 0]
        wickets = out[..., 1]
        return {"runs_conceded_over": runs_conceded, "wickets_over": wickets}


class OverPerformanceModel(nn.Module):
    """
    Full over-level model:
      - Encodes per-over features with OverContextEncoder.
      - Optional bowler embedding for batting (who is bowling; model can learn pace vs spin).
      - Optionally conditions on a global player+match embedding by concatenation.
    """

    def __init__(
        self,
        over_feature_dim: int = 8,
        over_d_model: int = 64,
        global_embed_dim: int = 0,
        num_bowlers: int = 0,
        num_batters: int = 0,
    ):
        super().__init__()
        self.over_encoder = OverContextEncoder(
            over_feature_dim=over_feature_dim,
            d_model=over_d_model,
            num_bowlers=num_bowlers,
            num_batters=num_batters,
        )
        combined_dim = over_d_model + global_embed_dim
        self.batting_head = OverBattingHead(combined_dim)
        self.bowling_head = OverBowlingHead(combined_dim)

    def forward(
        self,
        over_seq: torch.Tensor,
        over_mask: torch.Tensor,
        global_embed: torch.Tensor | None = None,
        over_bowler_ids: torch.Tensor | None = None,
        over_batter_ids: torch.Tensor | None = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            over_seq: (B, T_over, F)
            over_mask: (B, T_over)
            global_embed: (B, G) or None
            over_bowler_ids: (B, T_over) optional; 0 = unknown. Used for batting.
            over_batter_ids: (B, T_over) optional; 0 = unknown. Used for bowling.
        """
        over_hidden = self.over_encoder(
            over_seq, over_mask, over_bowler_ids=over_bowler_ids, over_batter_ids=over_batter_ids
        )  # (B, T_over, D)

        if global_embed is not None:
            B, T, _ = over_hidden.shape
            global_expanded = global_embed.unsqueeze(1).expand(B, T, -1)
            over_hidden = torch.cat([over_hidden, global_expanded], dim=-1)

        bat_out = self.batting_head(over_hidden)
        bowl_out = self.bowling_head(over_hidden)

        return {
            **bat_out,
            **bowl_out,
        }

