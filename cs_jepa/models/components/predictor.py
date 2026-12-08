"""The narrow within-sweep predictor P_omega of V-JEPA.

Given the encoded *visible* tokens plus learnable mask tokens at the masked
positions, it predicts the target encoder's representation at those positions.
It is deliberately narrower than the encoder (embed_dim // 2 = 384 for ViT-B):
that asymmetry is one of the standard defences against representation collapse,
alongside the stop-gradient on the target branch and the EMA target encoder.

Follows the official V-JEPA implementation: an own *frozen* 3D sincos positional
embedding in predictor width, zero-initialised mask tokens, and residual-branch
weight rescaling by 1/sqrt(2 * layer_id).
"""

import math

import numpy as np
import torch
import torch.nn as nn
from timm.models.vision_transformer import Block


def get_3d_sincos_pos_embed(embed_dim, grid_size, grid_depth):
    """3D sinusoidal positional embedding, ``[grid_depth * grid_size**2, embed_dim]``.

    The channel budget is split 2/3 spatial (H, W) and 1/3 temporal (T).
    """
    assert embed_dim % 16 == 0
    embed_dim_spatial = 2 * embed_dim // 3
    embed_dim_temporal = embed_dim // 3

    grid_t, grid_h, grid_w = np.meshgrid(
        np.arange(grid_depth, dtype=np.float32),
        np.arange(grid_size, dtype=np.float32),
        np.arange(grid_size, dtype=np.float32),
        indexing="ij",
    )

    omega = np.arange(embed_dim_spatial // 4, dtype=float)
    omega = 1.0 / 10000 ** (omega / (embed_dim_spatial / 4.0))

    def _sincos(pos, freqs):
        out = np.einsum("m,d->md", pos, freqs)
        return np.concatenate([np.sin(out), np.cos(out)], axis=1)

    emb_h = _sincos(grid_h.flatten(), omega)
    emb_w = _sincos(grid_w.flatten(), omega)

    omega_t = np.arange(embed_dim_temporal // 2, dtype=float)
    omega_t = 1.0 / 10000 ** (omega_t / (embed_dim_temporal / 2.0))
    emb_t = _sincos(grid_t.flatten(), omega_t)

    return np.concatenate([emb_t, emb_h, emb_w], axis=1)


class VisionTransformerPredictor(nn.Module):
    """Predicts target-encoder latents at masked positions from visible context.

    Args:
        embed_dim: encoder width (in and out).
        predictor_embed_dim: internal width, narrower than ``embed_dim``.
        num_patches: total tokens in the grid (``T' * H' * W'``).
        grid_size: spatial grid side ``H'`` (assumed square).
        grid_depth: temporal grid size ``T'``.
        depth, num_heads: transformer size.
    """

    def __init__(
        self,
        embed_dim,
        predictor_embed_dim,
        num_patches,
        grid_size,
        grid_depth,
        depth=12,
        num_heads=12,
        init_std=0.02,
    ):
        super().__init__()
        self.num_patches = num_patches
        self.init_std = init_std

        self.predictor_embed = nn.Linear(embed_dim, predictor_embed_dim, bias=True)

        # Zero-initialised mask token, as in official V-JEPA.
        self.mask_token = nn.Parameter(torch.zeros(1, 1, predictor_embed_dim))

        # The predictor carries its own frozen sincos positional embedding rather
        # than reusing the encoder's, so it can place tokens it never encoded.
        self.predictor_pos_embed = nn.Parameter(
            torch.zeros(1, num_patches, predictor_embed_dim), requires_grad=False)
        pos = get_3d_sincos_pos_embed(predictor_embed_dim, grid_size, grid_depth)
        self.predictor_pos_embed.data.copy_(torch.from_numpy(pos).float().unsqueeze(0))

        self.predictor_blocks = nn.ModuleList([
            Block(dim=predictor_embed_dim, num_heads=num_heads, mlp_ratio=4.0, qkv_bias=True)
            for _ in range(depth)
        ])
        self.predictor_norm = nn.LayerNorm(predictor_embed_dim)
        self.predictor_proj = nn.Linear(predictor_embed_dim, embed_dim, bias=True)

        self.apply(self._init_weights)
        self._rescale_blocks()

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=self.init_std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def _rescale_blocks(self):
        """Scale down residual-branch outputs with depth (official V-JEPA init)."""
        for layer_id, layer in enumerate(self.predictor_blocks):
            layer.attn.proj.weight.data.div_(math.sqrt(2.0 * (layer_id + 1)))
            layer.mlp.fc2.weight.data.div_(math.sqrt(2.0 * (layer_id + 1)))

    def forward(self, context_tokens, context_indices, target_indices):
        """
        Args:
            context_tokens: ``[B, N_ctx, D]`` encoder output for the visible tokens.
            context_indices: ``[B, N_ctx]`` positions of those visible tokens.
            target_indices: ``[B, N_tgt]`` positions to predict.

        Returns:
            ``[B, N_tgt, D]`` predicted target representations.
        """
        b, n_ctx = context_tokens.shape[0], context_tokens.shape[1]

        x = self.predictor_embed(context_tokens)
        pos = self.predictor_pos_embed.expand(b, -1, -1)

        ctx_pos = torch.gather(
            pos, 1, context_indices.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
        x = x + ctx_pos

        # One mask token per target position, distinguished only by its position.
        tgt_pos = torch.gather(
            pos, 1, target_indices.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
        pred_tokens = self.mask_token.expand(b, target_indices.shape[1], -1) + tgt_pos

        x = torch.cat([x, pred_tokens], dim=1)
        for blk in self.predictor_blocks:
            x = blk(x)
        x = self.predictor_norm(x)

        return self.predictor_proj(x[:, n_ctx:])
