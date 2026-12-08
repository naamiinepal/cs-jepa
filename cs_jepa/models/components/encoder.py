"""Construction and initialisation of the V-JEPA 2.1 ViT-B video encoder.

The ViT definition itself is *not* vendored here. It is imported from a local
clone of the official V-JEPA 2 repository, so that the architecture used for
continual pretraining is provably the published one. See the README section
"Third-party dependency" for how to obtain it.

We deviate from the released configuration in exactly one respect: the tubelet
depth is 4 rather than 2, so a 32-frame clip tokenises to 8 temporal positions
(1568 tokens at 224x224) instead of 16. The checkpoint's patch-embedding kernel
is interpolated along the temporal axis to match.
"""

import os
import sys

import torch
import torch.nn.functional as F


def build_vjepa_encoder(repo_path, img_size, num_frames, tubelet_size, patch_size=16):
    """Instantiate the (randomly initialised) V-JEPA 2.1 ViT-B encoder.

    Args:
        repo_path: path to a clone of ``facebookresearch/vjepa2``.
        img_size, num_frames, tubelet_size, patch_size: clip tokenisation.

    Returns:
        The encoder module. ``encoder.embed_dim`` is 768 for ViT-B.
    """
    if not os.path.isdir(repo_path):
        raise FileNotFoundError(
            f"V-JEPA repository not found at '{repo_path}'. Clone "
            f"https://github.com/facebookresearch/vjepa2 there, or point "
            f"`paths.vjepa_repo` (pretraining) or `--vjepa_repo` (finetuning) at it.")

    # The V-JEPA repository is not a pip package: put it on the path and import
    # the V-JEPA 2.1 architecture (app/vjepa_2_1/), not the 2.0 one under src/.
    repo_path = os.path.abspath(repo_path)
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)
    from app.vjepa_2_1.models.vision_transformer import vit_base

    encoder = vit_base(
        img_size=(img_size, img_size),
        patch_size=patch_size,
        num_frames=num_frames,
        tubelet_size=tubelet_size,   # 4 -> 16x16x4 tokenisation of 224x224x32 clips
        use_sdpa=True,
        use_rope=True,               # official V-JEPA 2.1 uses RoPE, no learned pos-embed
        interpolate_rope=True,       # handles the 384 -> 224 resolution change
        img_temporal_dim_size=1,     # dual (image + video) patch embed, as released
        n_output_distillation=1,     # matches the official ViT-B config
    )
    return encoder


def _clean_state_dict(sd):
    return {k.replace("module.", "").replace("backbone.", ""): v for k, v in sd.items()}


def load_pretrained_encoder_weights(ckpt_path, *encoders):
    """Load the public V-JEPA 2.1 checkpoint into each given encoder.

    Official V-JEPA 2.1 releases store the weights under ``target_encoder``;
    older releases use ``ema_encoder`` or ``encoder``. Anything else is only
    accepted if it actually looks like a flat state dict, so a mis-specified
    path fails loudly instead of silently loading nothing.

    The checkpoint's ``patch_embed.proj.weight`` is trilinearly interpolated
    when its tubelet depth differs from the model's (2 -> 4 here).

    Loading is non-strict: the online and EMA encoders are structurally
    identical to the released model, but harmless key differences (e.g. buffers)
    should not abort a multi-day run. The missing/unexpected counts are printed
    so a genuine mismatch is visible in the log.
    """
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Pretrained checkpoint not found: {ckpt_path}")

    print(f"[INFO] Loading V-JEPA initialisation from: {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    state_dict = None
    for key in ("target_encoder", "ema_encoder", "encoder", "model"):
        if key in checkpoint and isinstance(checkpoint[key], dict):
            print(f"[INFO] Found '{key}' in checkpoint.")
            state_dict = _clean_state_dict(checkpoint[key])
            break
    if state_dict is None:
        candidate = checkpoint.get("state_dict", checkpoint)
        if isinstance(candidate, dict) and any(
                isinstance(v, torch.Tensor) for v in candidate.values()):
            state_dict = _clean_state_dict(candidate)
        else:
            raise RuntimeError(
                f"No usable weights in {ckpt_path}. Top-level keys: {list(checkpoint.keys())}")

    for encoder in encoders:
        sd = dict(state_dict)
        model_pe = encoder.patch_embed.proj.weight
        ckpt_pe = sd.get("patch_embed.proj.weight")
        if ckpt_pe is not None and ckpt_pe.shape != model_pe.shape:
            print(f"[INFO] Interpolating patch_embed.proj.weight "
                  f"{tuple(ckpt_pe.shape)} -> {tuple(model_pe.shape)}")
            sd["patch_embed.proj.weight"] = F.interpolate(
                ckpt_pe.float(), size=model_pe.shape[2:], mode="trilinear", align_corners=False)

        missing, unexpected = encoder.load_state_dict(sd, strict=False)
        print(f"[INFO] Loaded encoder weights - missing: {len(missing)}, "
              f"unexpected: {len(unexpected)}")


def load_encoder_for_finetuning(ckpt_path, encoder):
    """Load the weights to finetune from into ``encoder``.

    Accepts either a checkpoint written by ``train.py``, from which the EMA
    target encoder is taken (as in the paper), or a public V-JEPA 2.1
    checkpoint, which goes through :func:`load_pretrained_encoder_weights`.
    """
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    prefix = "target_encoder."
    state_dict = {k[len(prefix):]: v for k, v in checkpoint.get("state_dict", {}).items()
                  if k.startswith(prefix)}
    if not state_dict:
        load_pretrained_encoder_weights(ckpt_path, encoder)
        return
    print(f"[INFO] Loading the EMA target encoder from: {ckpt_path}")
    encoder.load_state_dict(state_dict)


def freeze_unused_vjepa_branches(encoder):
    """Disable gradients on encoder branches that never fire for video input.

    Three paths are dead when every batch is a 32-frame clip:
      ``patch_embed_img``  only used when T == img_temporal_dim_size (1)
      ``img_mod_embed``    only added in the image-mode forward
      ``norms_block[:-1]`` with n_output_distillation=1 only the last one fires

    Leaving them trainable makes them permanently-unused parameters, which
    (besides wasting optimiser state) trips DDP's unused-parameter detection.
    """
    if getattr(encoder, "patch_embed_img", None) is not None:
        for p in encoder.patch_embed_img.parameters():
            p.requires_grad_(False)
    if hasattr(encoder, "img_mod_embed"):
        encoder.img_mod_embed.requires_grad_(False)
    if hasattr(encoder, "norms_block") and len(encoder.norms_block) > 1:
        for norm in encoder.norms_block[:-1]:
            for p in norm.parameters():
                p.requires_grad_(False)
