"""Extract per-patient ultrasound cone masks for cone-aware masking.

Inside the ultrasound fan the pixels change from frame to frame; the background
outside it stays constant. A pixel is therefore marked as in-cone if it changes
between at least one pair of frames (Algorithm 1 in the paper, "Cone Mask
Extraction by Randomized Pairwise Differencing"):

    M = OR over sampled frame pairs (i, j) of  |V_i - V_j| > eps

with at most ``max_pairs`` (500) unique pairs sampled per video and eps = 1.

The masks of all clips of a patient are combined (logical OR), brought to the
geometry the model sees (padded to square and resized to ``img_size``, exactly
like the frames in ``cs_jepa.data.video_io.preprocess_video``) and saved as
``{out_dir}/{patient_id}.pt``: a ``torch.uint8`` tensor of shape
``[img_size, img_size]`` with 1 inside the cone.

Usage:

    python dataset/extract_cone_masks.py --csv pretrain_train.csv --out_dir cone_masks

The CSV needs the columns ``file_path`` and ``patient_id``. Run it on every CSV
whose patients need a mask (e.g. the train and validation CSVs).
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # repo root, for `cs_jepa`
from cs_jepa.data.video_io import load_video_file, pad_to_square  # noqa: E402


def cone_mask(frames, max_pairs=500, eps=1.0, rng=None):
    """Algorithm 1: union of pixel changes over randomly sampled frame pairs.

    Args:
        frames: ``[N, H, W]`` grayscale video with values in [0, 255].
        max_pairs: maximum number of unique frame pairs to sample.
        eps: a pixel counts as changed when its difference exceeds this.

    Returns:
        ``[H, W]`` bool mask, True inside the cone.
    """
    rng = rng or np.random.default_rng()
    n = len(frames)
    rows, cols = np.triu_indices(n, k=1)                     # all unique pairs i < j
    num_pairs = min(max_pairs, len(rows))
    chosen = rng.choice(len(rows), size=num_pairs, replace=False)

    mask = np.zeros(frames.shape[1:], dtype=bool)
    for k in chosen:
        # float, so the subtraction of uint8 frames cannot underflow
        diff = np.abs(frames[rows[k]].astype(np.float32) - frames[cols[k]].astype(np.float32))
        mask |= diff > eps
    return mask


def to_model_geometry(mask, img_size):
    """Pad to square and resize, as ``preprocess_video`` does with the frames."""
    square = pad_to_square(mask.astype(np.float32))
    resized = cv2.resize(square, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    return resized >= 0.5


def main(args):
    df = pd.read_csv(args.csv, dtype={"patient_id": str})
    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    patients = df.groupby("patient_id")["file_path"]
    for n, (patient_id, paths) in enumerate(patients, start=1):
        out_path = os.path.join(args.out_dir, f"{patient_id}.pt")
        if os.path.exists(out_path) and not args.overwrite:
            continue
        mask = None
        for path in paths:
            frames = np.asarray(load_video_file(path))
            if frames.max() <= 1.0:                          # clips stored in [0, 1]
                frames = frames * 255.0
            m = cone_mask(frames, args.max_pairs, args.eps, rng)
            mask = m if mask is None else (mask | m)
        mask = to_model_geometry(mask, args.img_size)
        torch.save(torch.from_numpy(mask.astype(np.uint8)), out_path)
        if n % 100 == 0 or n == patients.ngroups:
            print(f"{n}/{patients.ngroups} patients done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Extract per-patient ultrasound cone masks.")
    ap.add_argument("--csv", required=True, help="CSV with file_path and patient_id columns")
    ap.add_argument("--out_dir", required=True, help="where {patient_id}.pt masks are written")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--max_pairs", type=int, default=500, help="P_max in Algorithm 1")
    ap.add_argument("--eps", type=float, default=1.0, help="intensity difference threshold")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true", help="recompute existing masks")
    main(ap.parse_args())
