"""Cone-aware tube masking for blind-sweep ultrasound.

Paper reference: Methodology -> "Cone-aware Masking".

A 32-frame, 224x224 clip is tokenised into 4x16x16 tubelets, giving a
(T', H', W') = (8, 14, 14) grid = 1568 tokens. The dataloader supplies a binary
*in-cone* mask over those tokens (1 = the token falls inside the ultrasound
fan).

Masking proceeds in two stages:

1. :func:`sample_cone_tube_segment_mask` splits the 8 temporal tokens into 4
   contiguous segments of 2 tokens (= 8 frames each) and, within each segment,
   samples one big and one small axis-aligned block *inside the cone*. The
   blocks are tubed across the segment's temporal tokens, and re-sampled
   independently per segment so the mask varies over time. Context is every
   other in-cone token. Out-of-cone tokens are never targets.

2. :func:`build_cone_tube_segment_mask` turns the resulting variable-length
   per-sample index sets into the rectangular ``[B, K]`` tensors the encoder and
   predictor need. Rows are **padded, never truncated**, so contiguous blocks
   stay intact: short rows are topped up with out-of-cone tokens, and padded
   *target* positions are flagged in ``tgt_valid`` so they contribute nothing to
   the loss.

Padding happens per (sample, temporal segment) at the spatial level, so the
padded mask remains tube-consistent: target and context (padding included) are
constant within a segment and only change at segment boundaries, exactly like
the sampled blocks.
"""

import math
import random

import numpy as np
import torch


def sample_cone_tube_segment_mask(
    cone_mask,                     # [B, N] float/bool, 1 = inside cone. N = T_p * H_p * W_p
    grid_size,                     # (T_p, H_p, W_p)
    num_temporal_segments=4,
    big_scale=(0.20, 0.30),
    small_scale=(0.06, 0.10),
    aspect_ratio=(0.75, 1.5),
    tau_frac=0.3,
    min_context_frac=0.25,
    max_tries=20,
    device="cpu",
):
    """Sample the per-sample context / target token sets.

    Returns:
        ``(ctx_list, tgt_list)``: two lists of ``B`` 1-D LongTensors holding
        token indices into the length-``N`` sequence (token = ``t * H'W' + s``).
        Lengths vary per sample; :func:`build_cone_tube_segment_mask` normalises
        them.
    """
    T_p, H_p, W_p = grid_size
    S = H_p * W_p
    B = cone_mask.shape[0]
    cone_cpu = cone_mask.detach().to("cpu")

    def sample_block(scale, valid_set):
        """Rejection-sample one block; return its in-cone spatial indices.

        The block is *centred on a randomly chosen in-cone token* rather than
        placed uniformly over the whole grid, so blocks land inside the fan
        instead of being biased toward the edges/corners that hang into the
        black region. The `tau_frac` in-cone acceptance test still applies; the
        best-effort candidate is returned if no draw passes within `max_tries`.
        """
        valid_rc = [(i // W_p, i % W_p) for i in valid_set]
        best, best_count = None, -1
        for _ in range(max_tries):
            s = random.uniform(*scale)
            ar = random.uniform(*aspect_ratio)
            area = s * H_p * W_p
            bh = min(H_p, max(1, int(round(math.sqrt(area * ar)))))
            bw = min(W_p, max(1, int(round(math.sqrt(area / ar)))))
            cy, cx = random.choice(valid_rc)          # anchor on a random in-cone token
            h0 = min(max(cy - bh // 2, 0), max(0, H_p - bh))
            w0 = min(max(cx - bw // 2, 0), max(0, W_p - bw))
            block = {h * W_p + w for h in range(h0, h0 + bh) for w in range(w0, w0 + bw)}
            inter = block & valid_set
            if len(inter) >= max(1, int(tau_frac * len(block))):
                return inter
            if len(inter) > best_count:
                best_count, best = len(inter), inter
        return best or set()

    seg_groups = [g.tolist() for g in np.array_split(np.arange(T_p), num_temporal_segments)]

    ctx_list, tgt_list = [], []
    for b in range(B):
        # The cone mask is spatial and tiled over time, so the first S entries
        # describe the whole clip.
        spatial = cone_cpu[b, :S] > 0.5
        valid_set = set(torch.where(spatial)[0].tolist())
        if len(valid_set) < 4:
            valid_set = set(range(S))                 # degenerate cone -> use the whole grid

        # ---- Per-segment big + small target blocks, tubed across the segment ----
        target_tokens = set()
        for grp in seg_groups:
            seg_spatial = sample_block(big_scale, valid_set) | sample_block(small_scale, valid_set)
            for tk in grp:
                base = tk * S
                for s in seg_spatial:
                    target_tokens.add(base + s)

        # ---- Context = every other in-cone token ----
        all_incone = {tk * S + s for tk in range(T_p) for s in valid_set}
        context_tokens = all_incone - target_tokens

        # ---- Context floor: hand random targets back if the context is starved ----
        min_ctx = max(1, int(min_context_frac * len(all_incone)))
        if len(context_tokens) < min_ctx and target_tokens:
            movable = list(target_tokens)
            random.shuffle(movable)
            move = set(movable[: min_ctx - len(context_tokens)])
            target_tokens -= move
            context_tokens |= move

        # ---- Never return an empty context or an empty target ----
        if not context_tokens:
            context_tokens = all_incone - target_tokens
        if not target_tokens:
            cl = sorted(context_tokens)
            target_tokens = set(cl[: max(1, len(cl) // 5)])
            context_tokens = set(cl) - target_tokens

        ctx_list.append(torch.tensor(sorted(context_tokens), dtype=torch.long, device=device))
        tgt_list.append(torch.tensor(sorted(target_tokens), dtype=torch.long, device=device))

    return ctx_list, tgt_list


def _pad_spatial(real, K, pool):
    """Return a length-``K`` index list: the real indices first, then filler.

    ``real`` and ``pool`` must be disjoint. Filler is drawn from ``pool``
    (out-of-cone tokens); if the pool runs dry we repeat entries, which only
    happens for pathologically large cones and never affects the loss because
    padded target positions are masked out.
    """
    need = K - len(real)
    if need <= 0:
        return list(real[:K])
    if len(pool) >= need:
        return list(real) + pool[:need]
    src = pool if pool else list(real)
    reps = [src[j % len(src)] for j in range(need - len(pool))]
    return list(real) + pool + reps


def build_cone_tube_segment_mask(
    cone_mask,
    grid_size,
    num_temporal_segments=4,
    big_scale=(0.20, 0.30),
    small_scale=(0.06, 0.10),
    aspect_ratio=(0.75, 1.5),
    tau_frac=0.3,
    min_context_frac=0.25,
    device="cpu",
):
    """Sample and batch a cone-aware tube mask.

    Args:
        cone_mask: ``[B, N]`` float tensor, 1 = inside the ultrasound cone.
        grid_size: ``(T', H', W')`` token grid.

    Returns:
        ``keep_indices`` ``[B, K_ctx * T']``: visible (context) token indices.
        ``mask_indices`` ``[B, K_tgt * T']``: target token indices to predict.
        ``tgt_valid``    ``[B, K_tgt * T']``: 1.0 for real targets, 0.0 for
            padding. Every loss and diagnostic over targets is weighted by this.
    """
    B = cone_mask.shape[0]
    T_p, H_p, W_p = grid_size
    S = H_p * W_p

    ctx_list, tgt_list = sample_cone_tube_segment_mask(
        cone_mask=cone_mask,
        grid_size=grid_size,
        num_temporal_segments=num_temporal_segments,
        big_scale=big_scale,
        small_scale=small_scale,
        aspect_ratio=aspect_ratio,
        tau_frac=tau_frac,
        min_context_frac=min_context_frac,
        device=device,
    )

    seg_groups = [g.tolist() for g in np.array_split(np.arange(T_p), num_temporal_segments)]
    seg_of_token = {tk: si for si, grp in enumerate(seg_groups) for tk in grp}
    n_seg = len(seg_groups)

    # Recover the per-(sample, segment) spatial sets from the tubed token ids.
    tgt_spatial = [[set() for _ in seg_groups] for _ in range(B)]
    ctx_spatial = [[set() for _ in seg_groups] for _ in range(B)]
    for i in range(B):
        for tok in tgt_list[i].tolist():
            tgt_spatial[i][seg_of_token[tok // S]].add(tok % S)
        for tok in ctx_list[i].tolist():
            ctx_spatial[i][seg_of_token[tok // S]].add(tok % S)

    # One common width per branch across the whole batch (and across segments),
    # so the encoder/predictor see a fixed sequence length.
    k_tgt = max(1, max(len(tgt_spatial[i][s]) for i in range(B) for s in range(n_seg)))
    k_ctx = max(1, max(len(ctx_spatial[i][s]) for i in range(B) for s in range(n_seg)))

    keep_rows, mask_rows, valid_rows = [], [], []
    for i in range(B):
        keep_row, mask_row, valid_row = [], [], []
        for si, grp in enumerate(seg_groups):
            tset, cset = sorted(tgt_spatial[i][si]), sorted(ctx_spatial[i][si])
            # Filler pool: this segment's out-of-cone tokens, shuffled.
            outside = list(set(range(S)) - set(tset) - set(cset))
            if outside:
                perm = torch.randperm(len(outside), device=device).tolist()
                outside = [outside[p] for p in perm]
            n_ctx_pad = max(0, k_ctx - len(cset))
            # Context filler is genuine visible signal (it is simply dark), so it
            # is fed to the encoder as-is. Target filler is disjoint from it and
            # is excluded from the loss via `tgt_valid`.
            cset_padded = _pad_spatial(cset, k_ctx, outside)
            tset_padded = _pad_spatial(tset, k_tgt, outside[n_ctx_pad:])
            seg_valid = [1.0] * len(tset) + [0.0] * (k_tgt - len(tset))
            for tk in grp:                                    # tile across the segment
                base = tk * S
                keep_row.extend(base + s for s in cset_padded)
                mask_row.extend(base + s for s in tset_padded)
                valid_row.extend(seg_valid)
        keep_rows.append(torch.tensor(keep_row, dtype=torch.long, device=device))
        mask_rows.append(torch.tensor(mask_row, dtype=torch.long, device=device))
        valid_rows.append(torch.tensor(valid_row, dtype=torch.float, device=device))

    return torch.stack(keep_rows), torch.stack(mask_rows), torch.stack(valid_rows)
