"""Loading and preprocessing of blind-sweep ultrasound clips.

A clip on disk is a ``[T, H, W]`` grayscale array. Two container formats are
supported:

``.npy``  the array itself.
``.pth``  ``torch.save``-d dict with a ``"data"`` key holding the frames.

``preprocess_video`` applies **no spatial augmentation**. During pretraining,
random crops or flips would break the correspondence between a clip and its
ultrasound cone mask, which decides which tokens may be masked. Temporal jitter
(a random contiguous sub-clip during training) is safe and is the only
augmentation used there. ``finetune.py`` adds a random resized crop on top.
"""

import os

import cv2
import numpy as np
import torch

# ImageNet statistics, matching the V-JEPA 2.1 initialisation checkpoint.
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_video_file(file_path):
    """Load a clip from ``.npy`` or ``.pth``. Returns a ``[T, H, W]`` array."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".npy":
        return np.squeeze(np.load(file_path))
    if ext == ".pth":
        data = torch.load(file_path, map_location="cpu", weights_only=False)["data"]
        if isinstance(data, torch.Tensor):
            data = data.numpy()
        return np.squeeze(data)
    raise ValueError(f"Unsupported file extension: {ext}")


def uniform_sample_frames(video, num_frames):
    """Deterministic uniform sampling along axis 0. Used for validation."""
    idx = np.linspace(0, video.shape[0] - 1, num_frames).astype(int)
    return video[idx]


def random_sample_frames(video, num_frames):
    """Random contiguous sub-clip with a random stride. Used for training.

    Picks a stride and start offset so the window fits inside the clip; falls
    back to uniform sampling when the clip is not longer than ``num_frames``.
    """
    total = video.shape[0]
    if total <= num_frames:
        return uniform_sample_frames(video, num_frames)
    stride = np.random.randint(1, total // num_frames + 1)
    start = np.random.randint(0, total - stride * num_frames + 1)
    idx = np.arange(start, start + stride * num_frames, stride)[:num_frames]
    return video[idx]


def _pad_to_square(img):
    h, w = img.shape
    size = max(h, w)
    return np.pad(img, ((0, size - h), (0, size - w)), mode="constant")


def preprocess_video(data, num_frames, img_size, train):
    """Sample frames, resize to ``img_size`` and normalise.

    Args:
        data: ``[T, H, W]`` grayscale array.
        train: random contiguous temporal sampling if True, uniform if False.

    Returns:
        ``[C, T, H, W]`` float tensor with C = 3 (grayscale replicated).
    """
    data = random_sample_frames(data, num_frames) if train \
        else uniform_sample_frames(data, num_frames)

    _, h, w = data.shape
    if h == img_size and w == img_size:
        frames = torch.from_numpy(np.ascontiguousarray(data)).float()
    else:
        resized = [cv2.resize(_pad_to_square(f), (img_size, img_size)) for f in data]
        frames = torch.from_numpy(np.stack(resized, axis=0)).float()

    frames = frames.unsqueeze(1).repeat(1, 3, 1, 1)          # [T, 3, H, W]
    if frames.max() > 1.0:
        frames = frames / 255.0
    frames = (frames - _MEAN) / _STD
    return frames.permute(1, 0, 2, 3)                        # [C, T, H, W]
