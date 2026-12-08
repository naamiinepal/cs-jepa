"""Dataset for cone-aware masked pretraining on blind-sweep ultrasound.

Each item is one 32-frame clip of one sweep, plus the patient's ultrasound cone
mask pooled onto the token grid. When the cross-sweep objective is enabled the
item additionally carries the metadata the model needs to build leave-one-
sweep-out patient prototypes.

Returned tuple:
    ``(video, cone_mask)``          when ``return_meta=False``  (plain V-JEPA)
    ``(video, cone_mask, meta)``    when ``return_meta=True``   (CS-JEPA)

with shapes ``video [C, T, H, W]``, ``cone_mask [T' * H' * W']`` and
``meta = {"patient_id": str, "sweep_id": str, "clip_uid": str}``.
"""

import functools
import os
import traceback

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from cs_jepa.data.video_io import load_video_file, preprocess_video

REQUIRED_COLUMNS = ("file_path", "patient_id", "sweep_id")


@functools.lru_cache(maxsize=8192)
def _load_pooled_cone_mask(cone_mask_dir, patient_id, img_size, patch_size):
    """Load a patient's ultrasound cone mask, pooled onto the spatial token grid.

    The mask is a ``[img_size, img_size]`` tensor saved at
    ``{cone_mask_dir}/{patient_id}.pt`` (1 = inside the cone). Every clip of a
    patient shares it, hence the cache: one file read per patient rather than
    per sample.

    Falls back to all-ones (no cone restriction) when the file is missing.

    Returns:
        ``[H' * W']`` float tensor, the flattened spatial mask.
    """
    path = os.path.join(cone_mask_dir, f"{patient_id}.pt") if cone_mask_dir else None
    if path and os.path.exists(path):
        mask_2d = torch.load(path, map_location="cpu").float()          # [img_size, img_size]
    else:
        mask_2d = torch.ones((img_size, img_size), dtype=torch.float32)

    # A token is in-cone if more than half of its patch_size x patch_size pixels are.
    pooled = F.avg_pool2d(mask_2d[None, None], kernel_size=patch_size, stride=patch_size)
    return (pooled.squeeze(0).squeeze(0) > 0.5).float().flatten()       # [H' * W']


class SweepClipDataset(Dataset):
    """Clips of blind sweeps, with cone masks and optional cross-sweep metadata.

    Args:
        csv_path: CSV with one row per clip and columns ``file_path``,
            ``patient_id`` and ``sweep_id``.
        cone_mask_dir: directory of per-patient ``{patient_id}.pt`` cone masks.
        num_frames, img_size: clip geometry.
        patch_size, tubelet_size: tokenisation, used to shape the cone mask.
        train: enables random temporal sub-clip sampling.
        clips_per_sweep: keep at most this many clips per (patient, sweep).
        subsample_seed: seed for that subsampling, so it is reproducible.
        return_meta: emit ``{patient_id, sweep_id, clip_uid}`` for the
            cross-sweep objective.
    """

    def __init__(
        self,
        csv_path,
        cone_mask_dir,
        num_frames=32,
        img_size=224,
        patch_size=16,
        tubelet_size=4,
        train=False,
        clips_per_sweep=None,
        subsample_seed=12345,
        return_meta=False,
    ):
        self.df = pd.read_csv(csv_path, dtype={"patient_id": str, "sweep_id": str})
        missing = set(REQUIRED_COLUMNS) - set(self.df.columns)
        if missing:
            raise ValueError(f"{csv_path} is missing columns {sorted(missing)}")

        self.cone_mask_dir = cone_mask_dir
        self.num_frames = num_frames
        self.img_size = img_size
        self.patch_size = patch_size
        self.tubelet_size = tubelet_size
        self.train = train
        self.return_meta = return_meta

        # Keep a fixed, seeded subset of each sweep's clips. Every
        # (patient, sweep) pair survives, so a patient's sweeps stay co-present
        # for the cross-sweep objective.
        if clips_per_sweep is not None:
            self.df = (
                self.df.groupby(["patient_id", "sweep_id"], group_keys=False)
                .apply(lambda g: g.sample(n=min(clips_per_sweep, len(g)),
                                          random_state=subsample_seed))
                .reset_index(drop=True)
            )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        file_path, patient_id = row["file_path"], row["patient_id"]

        try:
            video = preprocess_video(
                load_video_file(file_path), self.num_frames, self.img_size, train=self.train)

            # Spatial cone mask, tiled across the temporal tokens (the probe
            # geometry does not move within a clip).
            spatial = _load_pooled_cone_mask(
                self.cone_mask_dir, patient_id, self.img_size, self.patch_size)
            cone_mask = spatial.repeat(self.num_frames // self.tubelet_size)

            if not self.return_meta:
                return video, cone_mask

            meta = {
                "patient_id": patient_id,       # prototype grouping key
                "sweep_id": row["sweep_id"],    # siblings = the patient's other sweeps
                "clip_uid": file_path,          # this clip's slot in the memory bank
            }
            return video, cone_mask, meta

        except Exception as e:
            # Return None so the collate function drops an unreadable clip
            # instead of crashing a long run.
            tb = traceback.extract_tb(e.__traceback__)[-1]
            print(f"[ERROR] sample idx={idx} file={file_path}: {type(e).__name__}: {e} "
                  f"(at {tb.filename}:{tb.lineno})")
            return None
