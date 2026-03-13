"""
Transformer-based player encoder.

Takes a sequence of match performance vectors and produces a 128-dim player embedding.
Shared across opportunity classification and performance regression heads.
"""

import math

import torch
import torch.nn as nn


class PlayerEncoder(nn.Module):
    """
    SASRec-style transformer encoder for cricket player match histories.

    Input per timestep: perf_features(10) + context_cat_embeds(32) + context_scalars(5) = 47 dims
    projected to d_model=128, then 2-layer transformer with causal masking.
    """

    def __init__(
        self,
        perf_dim: int = 10,
        context_scalar_dim: int = 5,
        num_venues: int = 400,
        num_opponents: int = 120,
        cat_embed_dim: int = 16,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        ff_dim: int = 256,
        max_seq_len: int = 20,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.d_model = d_model
        self.max_seq_len = max_seq_len

        self.venue_embed = nn.Embedding(num_venues + 1, cat_embed_dim, padding_idx=0)
        self.opponent_embed = nn.Embedding(num_opponents + 1, cat_embed_dim, padding_idx=0)

        input_dim = perf_dim + 2 * cat_embed_dim + context_scalar_dim
        self.input_proj = nn.Linear(input_dim, d_model)

        self.pos_embed = nn.Embedding(max_seq_len, d_model)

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

    def forward(self, perf_seq, context_ids, context_scalars, attn_mask):
        """
        Args:
            perf_seq: (B, T, 10) normalized performance features
            context_ids: (B, T, 2) venue_id and opponent_id
            context_scalars: (B, T, 5) scalar context features
            attn_mask: (B, T) 1=real, 0=padding

        Returns:
            player_embed: (B, d_model) last-non-padded hidden state
        """
        B, T = perf_seq.shape[:2]

        venue_emb = self.venue_embed(context_ids[:, :, 0])
        opp_emb = self.opponent_embed(context_ids[:, :, 1])

        x = torch.cat([perf_seq, venue_emb, opp_emb, context_scalars], dim=-1)
        x = self.input_proj(x)

        positions = torch.arange(T, device=x.device).unsqueeze(0).expand(B, -1)
        x = x + self.pos_embed(positions)
        x = self.dropout(x)

        causal_mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)

        key_padding_mask = (attn_mask == 0).bool()

        x = self.transformer(x, mask=causal_mask, src_key_padding_mask=key_padding_mask)
        x = self.layer_norm(x)

        # Extract last non-padded position per sample
        seq_lengths = attn_mask.sum(dim=1).long()  # (B,)
        last_positions = (attn_mask.shape[1] - 1) * torch.ones(B, dtype=torch.long, device=x.device)
        for i in range(B):
            if seq_lengths[i] > 0:
                # Last valid position = pad_len + seq_len - 1
                last_positions[i] = attn_mask.shape[1] - 1  # rightmost valid (since we left-pad)

        player_embed = x[torch.arange(B, device=x.device), last_positions]
        return player_embed


class MatchContextEncoder(nn.Module):
    """
    Encodes the upcoming match context (post-toss) into a 64-dim vector.

    Input: [venue_id, opponent_id, toss_won, toss_bat, batting_first,
            recency_days_norm, month_sin, month_cos] = 8 raw features
    """

    def __init__(
        self,
        num_venues: int = 400,
        num_opponents: int = 120,
        cat_embed_dim: int = 16,
        scalar_dim: int = 6,  # toss_won, toss_bat, batting_first, recency, month_sin, month_cos
        output_dim: int = 64,
    ):
        super().__init__()

        self.venue_embed = nn.Embedding(num_venues + 1, cat_embed_dim, padding_idx=0)
        self.opponent_embed = nn.Embedding(num_opponents + 1, cat_embed_dim, padding_idx=0)

        input_dim = 2 * cat_embed_dim + scalar_dim
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim),
        )

    def forward(self, target_context):
        """
        Args:
            target_context: (B, 8) [venue_id, opponent_id, toss_won, toss_bat,
                                     batting_first, recency, month_sin, month_cos]
        Returns:
            context_embed: (B, 64)
        """
        venue_id = target_context[:, 0].long()
        opponent_id = target_context[:, 1].long()
        scalars = target_context[:, 2:]  # (B, 6)

        venue_emb = self.venue_embed(venue_id)
        opp_emb = self.opponent_embed(opponent_id)

        x = torch.cat([venue_emb, opp_emb, scalars], dim=-1)
        return self.mlp(x)
