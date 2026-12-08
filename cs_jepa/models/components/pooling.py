"""Attentive pooling over a sweep's token sequence.

Paper reference: Methodology -> "Patient Prototype Construction / Pooling".

A single learnable query cross-attends over the token sequence and returns one
vector per sweep. A key-padding mask confines attention to in-cone tokens, so
the pooled representation never averages in the dark region outside the
ultrasound fan.

A learnable attentive pool is used rather than a mean because the query can
weight the anatomically informative tokens; mean-pooling over a sequence that is
mostly speckle would dilute exactly the signal the cross-sweep objective is
meant to isolate.
"""

import torch
import torch.nn as nn


class AttentivePooler(nn.Module):
    """Pools ``[B, N, D]`` tokens into ``[B, D]`` via a single learnable query."""

    def __init__(self, dim, num_heads=12, drop=0.0):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.query, std=0.02)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=drop, batch_first=True)
        self.norm_out = nn.LayerNorm(dim)

    def forward(self, tokens, key_padding_mask=None):
        """
        Args:
            tokens: ``[B, N, D]``.
            key_padding_mask: ``[B, N]`` bool, ``True`` = ignore this token.

        Returns:
            ``[B, D]`` layer-normalised pooled representation.
        """
        q = self.query.expand(tokens.shape[0], -1, -1)
        pooled, _ = self.attn(q, tokens, tokens, key_padding_mask=key_padding_mask)
        return self.norm_out(pooled).squeeze(1)
