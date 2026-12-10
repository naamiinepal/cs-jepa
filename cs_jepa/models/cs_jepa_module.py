"""CS-JEPA: cross-sweep latent predictive self-supervision.

Paper reference: Methodology (all subsections).

The module optimises

    L = L_jepa + lambda_tok * L_var^tok + lambda_v * L_var^z + lambda_a * L_align

where

``L_jepa``     smooth-L1 regression, in latent space, of the EMA target
               encoder's representation at cone-aware masked positions, from the
               visible context (standard V-JEPA).
``L_var^tok``  VICReg variance floor on the predicted tokens.
``L_var^z``    VICReg variance floor on the pooled online projections. L_jepa
               does not constrain the pooled space at all, so without this the
               cross-sweep branch could collapse it to a constant and satisfy
               L_align trivially.
``L_align``    smooth-L1 regression of a *patient prototype* -- the mean pooled
               projection of the patient's OTHER sweeps -- from the current
               sweep's visible context.

The intuition behind ``L_align``: one sweep cannot predict another sweep's
speckle, shadowing or probe pose, so the only way to reduce it is to encode what
the sweeps genuinely share, i.e. the patient's anatomy and dynamics. It is a
*refinement* of V-JEPA, not a replacement -- ``lambda_a`` is tuned so that the
cross-sweep gradient stays a minority share (~25%) at the shared fork.

Setting ``cross_sweep_prediction=False`` builds none of the cross-sweep modules
and recovers plain V-JEPA exactly.
"""

import copy
import math

import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from cs_jepa.masking import build_cone_tube_segment_mask
from cs_jepa.models.components.encoder import (
    build_vjepa_encoder,
    freeze_unused_vjepa_branches,
    load_pretrained_encoder_weights,
)
from cs_jepa.models.components.pooling import AttentivePooler
from cs_jepa.models.components.predictor import VisionTransformerPredictor
from cs_jepa.models.components.prototype_bank import PrototypeBank


class CSJEPALitModule(pl.LightningModule):
    """LightningModule implementing the CS-JEPA pretraining objective."""

    def __init__(
        self,
        # ---- Backbone ----
        model_variant: str = "vjepa2_1_vit_base_384",
        vjepa_repo_path: str = None,
        pretrained_ssl_ckpt: str = None,
        # ---- Tokenisation ----
        num_frames: int = 32,
        img_size: int = 224,
        patch_size: int = 16,
        tubelet_size: int = 4,
        ssl_epochs: int = 50,
        # ---- EMA target encoder ----
        ema_start: float = 0.996,
        ema_end: float = 1.0,
        # ---- Cone-aware masking ----
        cone_num_temporal_segments: int = 4,
        cone_big_scale: tuple = (0.20, 0.30),
        cone_small_scale: tuple = (0.06, 0.10),
        cone_aspect_ratio: tuple = (0.75, 1.5),
        cone_tau_frac: float = 0.3,
        cone_min_context_frac: float = 0.25,
        # ---- Within-sweep predictor ----
        predictor_depth: int = 12,
        predictor_embed_dim: int = None,
        # ---- Cross-sweep objective ----
        cross_sweep_prediction: bool = False,
        cross_sweep_z_dim: int = 256,
        cross_sweep_proj_hidden: int = 768,
        cross_sweep_pred_hidden: int = 512,
        cross_sweep_lambda_align: float = 0.0075,
        cross_sweep_lambda_var: float = 1.0,
        cross_sweep_align_start_epoch: int = 5,
        cross_sweep_log_grad_share: bool = True,
        # ---- Loss ----
        reg_coeff: float = 0.1,
        # ---- Optimiser ----
        ssl_lr: float = 5.0e-5,
        weight_decay: float = 0.04,
        final_weight_decay: float = 0.4,
        warmup_epochs: int = 12,
        min_lr: float = 1.0e-6,
        predictor_warmup_epochs: int = 1,
        **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters()

        if model_variant != "vjepa2_1_vit_base_384":
            raise ValueError(
                f"Only 'vjepa2_1_vit_base_384' is supported, got '{model_variant}'.")

        # ------------------------------------------------------------------
        # 1. Context encoder E_theta (online, trained by gradient descent)
        # ------------------------------------------------------------------
        self.backbone = build_vjepa_encoder(
            repo_path=vjepa_repo_path,
            img_size=img_size,
            num_frames=num_frames,
            tubelet_size=tubelet_size,
            patch_size=patch_size,
        )
        self.feature_dim = self.backbone.embed_dim
        num_heads = self.backbone.blocks[0].attn.num_heads

        grid_h = img_size // patch_size
        grid_t = num_frames // tubelet_size
        self.grid_size = (grid_t, grid_h, grid_h)          # (8, 14, 14)
        self.num_patches = grid_t * grid_h * grid_h        # 1568

        # ------------------------------------------------------------------
        # 2. Target encoder E_theta_bar (EMA of the online encoder, no grads)
        # ------------------------------------------------------------------
        self.target_encoder = copy.deepcopy(self.backbone)
        for p in self.target_encoder.parameters():
            p.requires_grad = False
        self.target_encoder.eval()

        # ------------------------------------------------------------------
        # 3. Within-sweep predictor P_omega
        # ------------------------------------------------------------------
        self.predictor = VisionTransformerPredictor(
            embed_dim=self.feature_dim,
            predictor_embed_dim=predictor_embed_dim or (self.feature_dim // 2),
            num_patches=self.num_patches,
            grid_size=grid_h,
            grid_depth=grid_t,
            depth=predictor_depth,
            num_heads=num_heads,
        )

        # ------------------------------------------------------------------
        # 4. Cross-sweep heads (only when the objective is enabled)
        #
        # Online branch:  H_pool -> H_proj -> P_MLP, trained by gradient descent
        #                 and fed the *visible context* tokens of this sweep.
        # Target branch:  EMA copies of H_pool and H_proj, fed the *full* token
        #                 sequence from the EMA encoder, output fully detached.
        #
        # The asymmetry (online sees a masked view + has an extra predictor;
        # target sees everything + is an EMA with stop-gradient) is what keeps
        # the pooled space from collapsing, exactly as in BYOL/V-JEPA.
        # ------------------------------------------------------------------
        self.cross_sweep_prediction = bool(cross_sweep_prediction)
        if self.cross_sweep_prediction:
            z_dim = cross_sweep_z_dim
            self.cs_online_pooler = AttentivePooler(self.feature_dim, num_heads=num_heads)
            self.cs_projector = nn.Sequential(
                nn.Linear(self.feature_dim, cross_sweep_proj_hidden), nn.GELU(),
                nn.Linear(cross_sweep_proj_hidden, z_dim))
            self.cs_predictor = nn.Sequential(
                nn.Linear(z_dim, cross_sweep_pred_hidden), nn.GELU(),
                nn.Linear(cross_sweep_pred_hidden, z_dim))

            self.cs_target_pooler = copy.deepcopy(self.cs_online_pooler)
            self.cs_projector_ema = copy.deepcopy(self.cs_projector)
            for module in (self.cs_target_pooler, self.cs_projector_ema):
                for p in module.parameters():
                    p.requires_grad = False
                module.eval()

            self.prototype_bank = PrototypeBank()

            n_params = sum(p.numel() for m in (self.cs_online_pooler, self.cs_projector,
                                               self.cs_predictor) for p in m.parameters())
            print(f"[INFO] Cross-sweep objective ENABLED (z_dim={z_dim}, "
                  f"lambda_align={cross_sweep_lambda_align}, "
                  f"lambda_var={cross_sweep_lambda_var}, "
                  f"align_start_epoch={cross_sweep_align_start_epoch}, "
                  f"online heads={n_params / 1e6:.2f}M params)")
        else:
            print("[INFO] Cross-sweep objective DISABLED -> plain V-JEPA baseline.")

        # ------------------------------------------------------------------
        # 5. Initialisation from the public V-JEPA 2.1 checkpoint
        # ------------------------------------------------------------------
        if pretrained_ssl_ckpt:
            load_pretrained_encoder_weights(
                pretrained_ssl_ckpt, self.backbone, self.target_encoder)

        freeze_unused_vjepa_branches(self.backbone)
        freeze_unused_vjepa_branches(self.target_encoder)

        self._optimizer_ref = None

    # ======================================================================
    # Module-mode bookkeeping
    # ======================================================================

    def train(self, mode: bool = True):
        """Keep every EMA branch in eval mode.

        Lightning flips the whole module tree to ``train()`` at each epoch
        boundary. The target branches must never run with dropout / drop-path
        active, or their outputs -- which are regression *targets* -- would be
        stochastic.
        """
        super().train(mode)
        self.target_encoder.eval()
        if self.cross_sweep_prediction:
            self.cs_target_pooler.eval()
            self.cs_projector_ema.eval()
        return self

    # ======================================================================
    # Encoder forward
    # ======================================================================

    def forward(self, x, mask_indices=None, use_target=False):
        """Encode a clip.

        Args:
            x: ``[B, C, T, H, W]``.
            mask_indices: ``[B, K]`` token indices to KEEP. V-JEPA *drops* the
                other tokens rather than replacing them with a mask token, so
                the context encoder never sees a placeholder. ``None`` encodes
                the full sequence.
            use_target: encode with the EMA target encoder instead.

        Returns:
            ``[B, K, D]`` (or ``[B, N, D]`` when unmasked).
        """
        encoder = self.target_encoder if use_target else self.backbone
        masks = [mask_indices] if mask_indices is not None else None
        return encoder(x, masks=masks)

    # ======================================================================
    # EMA
    # ======================================================================

    def _ema_momentum(self):
        """Cosine schedule for tau, from ``ema_start`` to ``ema_end``."""
        try:
            max_steps = self.trainer.estimated_stepping_batches
        except (RuntimeError, AttributeError):
            return self.hparams.ema_start
        if not max_steps or max_steps == float("inf") or max_steps <= 0:
            return self.hparams.ema_start
        progress = min(self.global_step / max(1, max_steps), 1.0)
        return self.hparams.ema_start + 0.5 * (
            self.hparams.ema_end - self.hparams.ema_start) * (1.0 - math.cos(math.pi * progress))

    @torch.no_grad()
    def _update_ema(self):
        """theta_bar <- tau * theta_bar + (1 - tau) * theta, for every EMA branch."""
        m = self._ema_momentum()
        pairs = [(self.backbone, self.target_encoder)]
        if self.cross_sweep_prediction:
            # The cross-sweep target branch tracks the same schedule, so the
            # prototype it produces stays consistent with the token targets.
            pairs += [(self.cs_online_pooler, self.cs_target_pooler),
                      (self.cs_projector, self.cs_projector_ema)]
        for online, target in pairs:
            for op, tp in zip(online.parameters(), target.parameters()):
                tp.data.mul_(m).add_((1.0 - m) * op.detach().data)

    # ======================================================================
    # Cross-sweep objective
    # ======================================================================

    def _cross_sweep_losses(self, context_tokens, target_tokens_full, cone_mask,
                            keep_indices, meta, is_train):
        """Compute ``L_align`` and ``L_var^z``.

        Args:
            context_tokens: ``[B, N_ctx, D]`` online encoder output (the shared
                fork with the V-JEPA branch).
            target_tokens_full: ``[B, N, D]`` layer-normed EMA encoder output
                over the *full* sequence (already computed for L_jepa; reused
                here so the target branch is encoded only once).
            cone_mask: ``[B, N]`` in-cone indicator, or None.
            keep_indices: ``[B, N_ctx]`` positions of the visible tokens.
            meta: collated per-sample metadata, or None.
            is_train: prototypes are only written/read during training.

        Returns:
            ``(align_loss, var_z_loss, valid_idx)``.
        """
        # Confine attentive pooling to in-cone tokens. A row that is entirely
        # out-of-cone would make the attention softmax degenerate, so let such
        # rows attend over everything instead.
        if cone_mask is not None:
            kpm_target = cone_mask < 0.5                                    # [B, N]
            kpm_online = torch.gather(cone_mask, 1, keep_indices) < 0.5     # [B, N_ctx]
            kpm_target[kpm_target.all(dim=1)] = False
            kpm_online[kpm_online.all(dim=1)] = False
        else:
            kpm_target = kpm_online = None

        # Online: z_on = H_proj(H_pool(z_ctx)).
        z_online = self.cs_projector(
            self.cs_online_pooler(context_tokens, key_padding_mask=kpm_online))

        # Target: z_tg = sg[H_proj_ema(H_pool_ema(E_ema(x)))].
        with torch.no_grad():
            z_target = self.cs_projector_ema(
                self.cs_target_pooler(target_tokens_full, key_padding_mask=kpm_target))

        # VICReg variance floor over the batch dimension. Needs B > 1; a size-1
        # tail batch would give a NaN unbiased variance, so fall back to a zero
        # that still keeps the pooler and projector in the autograd graph.
        if z_online.shape[0] > 1:
            std_z = torch.sqrt(z_online.var(dim=0) + 1e-4)
            var_z_loss = F.relu(1.0 - std_z).mean()
        else:
            var_z_loss = z_online.sum() * 0.0

        # Run P_MLP on the FULL batch, unconditionally: under DDP a parameter
        # that produces no gradient on some rank stalls the reducer, and only a
        # subset of samples will have a usable prototype.
        z_pred = self.cs_predictor(z_online)

        valid_idx = torch.empty(0, dtype=torch.long, device=z_online.device)
        proto = None
        if meta is not None and is_train:
            # Write before read, so in-batch siblings contribute fresh vectors.
            self.prototype_bank.write(meta, z_target)
            proto, valid_idx = self.prototype_bank.prototypes(meta, device=z_online.device)

        if valid_idx.numel() > 0:
            align_loss = F.smooth_l1_loss(z_pred[valid_idx], proto)
        else:
            # Zero contribution that still keeps P_MLP in the graph.
            align_loss = z_pred.sum() * 0.0

        return align_loss, var_z_loss, valid_idx

    def _log_grad_share(self, loss_jepa, align_term, context_tokens, batch_size):
        """Log the align-vs-V-JEPA gradient share at the shared fork.

        Raw loss magnitudes are misleading: ``L_align`` can be numerically small
        while still doing real work. What shapes the encoder is the *gradient*
        it delivers, so we measure both objectives where they meet -- the
        context-encoder output ``z_ctx`` -- and report

            share = ||d(lambda_a L_align)/dz_ctx||
                    / (||dL_jepa/dz_ctx|| + ||d(lambda_a L_align)/dz_ctx||)

        ``lambda_a`` is tuned so this sits in the 0.2-0.3 range once alignment engages.
        Throttled to every 50 steps because it costs two extra
        backward passes through the fork.
        """
        try:
            g_jepa = torch.autograd.grad(
                loss_jepa, context_tokens, retain_graph=True, allow_unused=True)[0]
            g_align = torch.autograd.grad(
                align_term, context_tokens, retain_graph=True, allow_unused=True)[0]
        except RuntimeError:
            return
        n_jepa = g_jepa.norm().item() if g_jepa is not None else 0.0
        n_align = g_align.norm().item() if g_align is not None else 0.0
        self.log("train/cs_grad_norm_vjepa", n_jepa, on_step=True, batch_size=batch_size)
        self.log("train/cs_grad_norm_align", n_align, on_step=True, batch_size=batch_size)
        self.log("train/cs_align_grad_share", n_align / (n_jepa + n_align + 1e-12),
                 on_step=True, batch_size=batch_size)

    # ======================================================================
    # Training objective
    # ======================================================================

    def ssl_step(self, batch, log_prefix="train"):
        # ---- Unpack: (video, cone_mask) or (video, cone_mask, meta) ----
        meta = None
        if isinstance(batch, (list, tuple)):
            batch = list(batch)
            if batch and isinstance(batch[-1], dict):
                meta = batch[-1]
                batch = batch[:-1]
            x, cone_mask = batch[0], batch[1]
        else:
            raise TypeError(f"Unexpected batch type: {type(batch)}")

        batch_size = x.shape[0]
        is_train = (log_prefix == "train")
        sync = not is_train          # DDP-sync the epoch metrics on validation only
        cone_mask = cone_mask.to(self.device).float()
        self.log(f"{log_prefix}/cone_patch_ratio", cone_mask.mean(),
                 on_step=is_train, batch_size=batch_size)

        # ---- Step 1: cone-aware mask ------------------------------------
        keep_indices, mask_indices, tgt_valid = build_cone_tube_segment_mask(
            cone_mask=cone_mask,
            grid_size=self.grid_size,
            num_temporal_segments=self.hparams.cone_num_temporal_segments,
            big_scale=tuple(self.hparams.cone_big_scale),
            small_scale=tuple(self.hparams.cone_small_scale),
            aspect_ratio=tuple(self.hparams.cone_aspect_ratio),
            tau_frac=self.hparams.cone_tau_frac,
            min_context_frac=self.hparams.cone_min_context_frac,
            device=self.device,
        )

        # ---- Step 2: target encoder (no gradients) ----------------------
        with torch.no_grad():
            h = self.forward(x, mask_indices=None, use_target=True)
            # Layer-norm the targets across the feature dim, as in V-JEPA: it
            # removes the scale degree of freedom that a regression loss would
            # otherwise let the target branch shrink to reduce the loss.
            h = F.layer_norm(h, (h.size(-1),))
            target_tokens = torch.gather(
                h, 1, mask_indices.unsqueeze(-1).expand(-1, -1, h.shape[-1]))

        # ---- Step 3: context encoder (the shared fork, z_ctx) ------------
        context_tokens = self.forward(x, mask_indices=keep_indices)

        # ---- Step 4: predict the masked latents -------------------------
        pred_tokens = self.predictor(context_tokens, keep_indices, mask_indices)

        # ---- Step 5: L_jepa, over the REAL target positions only ---------
        per_token = F.smooth_l1_loss(
            pred_tokens, target_tokens, reduction="none").mean(dim=-1)      # [B, M]
        loss_jepa = (per_token * tgt_valid).sum() / tgt_valid.sum().clamp(min=1.0)

        # ---- Step 6: L_var^tok, variance floor across tokens -------------
        # Masked mean/variance so the out-of-cone padding cannot inflate or
        # deflate the diversity of the predicted tokens.
        weights = tgt_valid.unsqueeze(-1)                                   # [B, M, 1]
        count = weights.sum(dim=1).clamp(min=1.0)                           # [B, 1]
        mean = (pred_tokens * weights).sum(dim=1) / count                   # [B, D]
        var = ((pred_tokens - mean.unsqueeze(1)) ** 2 * weights).sum(dim=1) / count
        var_loss = F.relu(1.0 - torch.sqrt(var + 1e-4)).mean()

        loss = loss_jepa + self.hparams.reg_coeff * var_loss

        # ---- Step 7: cross-sweep objective -------------------------------
        if self.cross_sweep_prediction:
            align_loss, var_z_loss, valid_idx = self._cross_sweep_losses(
                context_tokens, h, cone_mask, keep_indices, meta, is_train)

            # L_align is held off until the bank is populated and matured.
            align_active = self.current_epoch >= self.hparams.cross_sweep_align_start_epoch
            lam_a = self.hparams.cross_sweep_lambda_align
            align_term = lam_a * align_loss if align_active else align_loss
            loss = loss + self.hparams.cross_sweep_lambda_var * var_z_loss + align_term

            self.log(f"{log_prefix}/cs_var_z_loss", var_z_loss,
                     on_step=is_train, on_epoch=True, batch_size=batch_size, sync_dist=sync)
            if align_active and valid_idx.numel() > 0:
                self.log(f"{log_prefix}/cs_align_loss", align_loss,
                         on_step=is_train, on_epoch=True, batch_size=batch_size, sync_dist=sync)
                self.log(f"{log_prefix}/cs_valid_frac", valid_idx.numel() / max(1, batch_size),
                         on_step=is_train, on_epoch=True, batch_size=batch_size, sync_dist=sync)
                if (is_train and self.hparams.cross_sweep_log_grad_share
                        and self.global_step % 50 == 0):
                    self._log_grad_share(loss_jepa, align_term, context_tokens, batch_size)

        # ---- Step 8: collapse diagnostics (validation only) --------------
        if not is_train:
            self._log_collapse_diagnostics(pred_tokens, target_tokens, tgt_valid, batch_size)

        self.log(f"{log_prefix}/ssl_loss", loss, on_step=True, on_epoch=True,
                 prog_bar=True, batch_size=batch_size, sync_dist=sync)
        self.log(f"{log_prefix}/jepa_loss", loss_jepa, on_step=True, on_epoch=True,
                 batch_size=batch_size, sync_dist=sync)
        self.log(f"{log_prefix}/var_reg_loss", var_loss, on_step=True, on_epoch=True,
                 batch_size=batch_size, sync_dist=sync)
        return loss

    @torch.no_grad()
    def _log_collapse_diagnostics(self, pred_tokens, target_tokens, tgt_valid, batch_size):
        """Track the symptoms of representation collapse on the validation set.

        A collapsing model shows: per-dimension feature variance heading to
        zero, a growing fraction of dead dimensions, and off-diagonal cosine
        similarity between *different* samples heading to 1. The centred variant
        removes the common bias, which is the more sensitive of the two.
        """
        valid = tgt_valid.bool()
        vp, vt = pred_tokens[valid], target_tokens[valid]

        self.log("val/pred_feat_var", vp.var(dim=0).mean(), on_epoch=True, batch_size=batch_size)
        self.log("val/target_feat_var", vt.var(dim=0).mean(), on_epoch=True, batch_size=batch_size)
        self.log("val/pred_dead_dims_frac", (vp.var(dim=0) < 1e-4).float().mean(),
                 on_epoch=True, batch_size=batch_size)
        # Fraction of the 1568 tokens that are genuine (unpadded) targets.
        self.log("val/actual_mask_ratio", tgt_valid.sum() / (batch_size * self.num_patches),
                 on_epoch=True, batch_size=batch_size)
        self.log("val/ema_momentum", self._ema_momentum(), on_epoch=True, batch_size=batch_size)

        if batch_size > 1:
            weights = tgt_valid.unsqueeze(-1)
            avg_pred = (pred_tokens * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
            off_diag = ~torch.eye(batch_size, device=self.device, dtype=torch.bool)

            normed = F.normalize(avg_pred, p=2, dim=-1)
            self.log("val/pred_cos_sim", (normed @ normed.t())[off_diag].mean(),
                     on_epoch=True, batch_size=batch_size)

            centred = F.normalize(avg_pred - avg_pred.mean(dim=0, keepdim=True),
                                  p=2, dim=-1, eps=1e-8)
            self.log("val/pred_cos_sim_centered", (centred @ centred.t())[off_diag].mean(),
                     on_epoch=True, batch_size=batch_size)
            self.log("val/pred_batch_var", avg_pred.var(dim=0).mean(),
                     on_epoch=True, batch_size=batch_size)

    def training_step(self, batch, batch_idx):
        return self.ssl_step(batch, log_prefix="train")

    def validation_step(self, batch, batch_idx):
        return self.ssl_step(batch, log_prefix="val")

    # ======================================================================
    # Lightning hooks
    # ======================================================================

    def on_before_zero_grad(self, optimizer):
        """Update the EMA once per *optimiser* step.

        Lightning calls this after ``optimizer.step()`` and before
        ``zero_grad()``, so the EMA tracks the post-update online weights and
        respects gradient accumulation -- as opposed to updating inside every
        micro-batch forward, which would over-update by ``accumulate_grad_batches``.
        """
        self._update_ema()

    def on_train_epoch_start(self):
        # Predictor warm-up is implemented through the LR schedule (encoder
        # groups get LR=0 for the first `predictor_warmup_epochs`) rather than
        # by flipping requires_grad, which would trip DDP's unused-parameter
        # detection mid-run. Log the phase transition for the record.
        warm = self.hparams.predictor_warmup_epochs
        if warm > 0 and self.current_epoch == 0:
            print(f"[INFO] Predictor warm-up: encoder LR=0 for {warm} epoch(s)")
        elif warm > 0 and self.current_epoch == warm:
            print("[INFO] Predictor warm-up complete: encoder LR active")

        # Cosine weight-decay ramp, applied only to the decay param groups.
        if self._optimizer_ref is not None:
            wd = self._weight_decay_for_epoch(self.current_epoch)
            for group in self._optimizer_ref.param_groups:
                if group.get("is_decay", False):
                    group["weight_decay"] = wd
            if self.current_epoch % 10 == 0:
                print(f"[INFO] Epoch {self.current_epoch}: weight_decay = {wd:.6f}")

    def on_save_checkpoint(self, checkpoint):
        # Persist the bank so a resumed run starts with warm prototypes instead
        # of spending an epoch refilling it.
        if self.cross_sweep_prediction:
            checkpoint["prototype_bank"] = self.prototype_bank.state_dict()

    def on_load_checkpoint(self, checkpoint):
        if self.cross_sweep_prediction and "prototype_bank" in checkpoint:
            self.prototype_bank.load_state_dict(checkpoint["prototype_bank"])
            print(f"[INFO] Restored prototype bank: {len(self.prototype_bank)} entries "
                  f"across {self.prototype_bank.num_patients} patients")

    # ======================================================================
    # Optimisation
    # ======================================================================

    def _weight_decay_for_epoch(self, epoch):
        """Cosine ramp from ``weight_decay`` to ``final_weight_decay`` (0.04 -> 0.4)."""
        start, end = self.hparams.weight_decay, self.hparams.final_weight_decay
        if start == end:
            return start
        max_epochs = self.trainer.max_epochs if self.trainer else self.hparams.ssl_epochs
        progress = epoch / max(1, max_epochs)
        return end - 0.5 * (end - start) * (1.0 + math.cos(math.pi * progress))

    def _param_groups(self, lr):
        """Build the optimiser param groups.

        Two axes of splitting:
          * decay / no-decay -- following official V-JEPA, 1-D parameters
            (biases, LayerNorms, positional embeddings, mask tokens) are exempt
            from weight decay.
          * encoder / non-encoder -- encoder groups are tagged so the LR
            schedule can hold them at 0 during the predictor warm-up while the
            freshly initialised heads train at full LR.

        The cross-sweep EMA copies are excluded (they carry no gradient).
        """
        modules = [(self.backbone, True), (self.predictor, False)]
        if self.cross_sweep_prediction:
            modules += [(self.cs_online_pooler, False),
                        (self.cs_projector, False),
                        (self.cs_predictor, False)]

        groups = []
        for module, is_encoder in modules:
            decay, no_decay = [], []
            for name, p in module.named_parameters():
                if not p.requires_grad:
                    continue
                if (p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower()
                        or "token" in name.lower() or "pos_embed" in name.lower()):
                    no_decay.append(p)
                else:
                    decay.append(p)
            groups.append({"params": decay, "lr": lr, "weight_decay": self.hparams.weight_decay,
                           "is_decay": True, "is_encoder": is_encoder})
            groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0,
                           "is_decay": False, "is_encoder": is_encoder})
        return groups

    def configure_optimizers(self):
        lr = self.hparams.ssl_lr
        optimizer = torch.optim.AdamW(
            self._param_groups(lr),
            lr=lr,
            weight_decay=self.hparams.weight_decay,
            betas=(0.9, 0.95),        # official V-JEPA uses beta2 = 0.95
            eps=1e-8,
        )
        self._optimizer_ref = optimizer   # used by the weight-decay schedule

        warmup = self.hparams.warmup_epochs

        def base_lambda(epoch):
            """Linear warm-up, then cosine anneal down to ``min_lr``."""
            if epoch < warmup:
                return (epoch + 1) / warmup
            progress = (epoch - warmup) / max(1, self.trainer.max_epochs - warmup)
            return max(self.hparams.min_lr / lr, 0.5 * (1.0 + math.cos(math.pi * progress)))

        warm_pred = self.hparams.predictor_warmup_epochs

        def encoder_lambda(epoch):
            # LR=0 means no Adam step and no decoupled weight decay either, so
            # the encoder is genuinely frozen while staying visible to DDP.
            return 0.0 if epoch < warm_pred else base_lambda(epoch)

        if warm_pred > 0:
            lambdas = [encoder_lambda if g.get("is_encoder") else base_lambda
                       for g in optimizer.param_groups]
        else:
            lambdas = base_lambda

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambdas)
        return {"optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}
