"""LightningDataModule for CS-JEPA pretraining."""

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, default_collate

from cs_jepa.data.sweep_dataset import SweepClipDataset


def _make_collate_fn(num_frames, img_size, patch_size, tubelet_size):
    """Collate that tolerates unreadable clips.

    ``SweepClipDataset`` returns ``None`` for a clip it could not read. Those are
    dropped here. In the (pathological) case where an entire batch failed we
    still have to hand the trainer a well-formed batch, so we emit a single
    noise clip with an all-ones cone mask and no metadata; it contributes one
    step of meaningless gradient rather than crashing a multi-day run.
    """
    n_tokens = (num_frames // tubelet_size) * (img_size // patch_size) ** 2

    def collate(batch):
        batch = [x for x in batch if x is not None]
        if not batch:
            return (torch.randn(1, 3, num_frames, img_size, img_size),
                    torch.ones(1, n_tokens, dtype=torch.float32))
        return default_collate(batch)

    return collate


class SweepDataModule(pl.LightningDataModule):
    """Serves blind-sweep clips for self-supervised pretraining.

    Train and validation come from two disjoint CSVs of unlabelled sweeps.
    There is no test split: pretraining has no labels, and downstream
    evaluation (`finetune.py`) consumes the exported EMA encoder.
    """

    def __init__(
        self,
        train_csv: str,
        val_csv: str,
        cone_mask_dir: str,
        num_frames: int = 32,
        img_size: int = 224,
        patch_size: int = 16,
        tubelet_size: int = 4,
        clips_per_sweep: int = None,
        subsample_seed: int = 12345,
        cross_sweep_prediction: bool = False,
        batch_size: int = 16,
        num_workers: int = 8,
        pin_memory: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.train_dataset = None
        self.val_dataset = None
        self.collate_fn = _make_collate_fn(num_frames, img_size, patch_size, tubelet_size)

    def setup(self, stage=None):
        if stage not in ("fit", None):
            return

        common = dict(
            cone_mask_dir=self.hparams.cone_mask_dir,
            num_frames=self.hparams.num_frames,
            img_size=self.hparams.img_size,
            patch_size=self.hparams.patch_size,
            tubelet_size=self.hparams.tubelet_size,
            clips_per_sweep=self.hparams.clips_per_sweep,
            subsample_seed=self.hparams.subsample_seed,
            # Metadata is only emitted for the cross-sweep objective; with
            # cross_sweep=false the batch is exactly the plain V-JEPA one.
            return_meta=self.hparams.cross_sweep_prediction,
        )
        self.train_dataset = SweepClipDataset(self.hparams.train_csv, train=True, **common)
        self.val_dataset = SweepClipDataset(self.hparams.val_csv, train=False, **common)

    def train_dataloader(self):
        # shuffle=True matters: a CSV grouped by sweep would otherwise give
        # batches of clips from the *same* sweep, making the VICReg variance
        # terms meaningless. Shuffling also means a patient's sibling sweeps
        # rarely co-occur in a batch, which is why prototypes are read from a
        # persistent memory bank rather than computed in-batch.
        return DataLoader(
            self.train_dataset,
            batch_size=self.hparams.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            prefetch_factor=1 if self.hparams.num_workers > 0 else None,
            persistent_workers=self.hparams.num_workers > 0,
            collate_fn=self.collate_fn,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.hparams.batch_size,
            shuffle=False,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            prefetch_factor=1 if self.hparams.num_workers > 0 else None,
            persistent_workers=self.hparams.num_workers > 0,
            collate_fn=self.collate_fn,
        )
