"""Downstream adaptation of a pretrained encoder with an attentive probe.

This is the downstream recipe of the paper (Downstream Adaptation, and
Implementation Details -> Supervised finetuning):

  * The pretrained encoder is frozen except for its last 4 transformer blocks
    and its final layer norm.
  * An attentive probe is trained on top. A single learnable query
    cross-attends over all patch tokens of the sweep, followed by a two-layer
    MLP with a residual connection and a linear output layer.
  * Predictions are made per sweep and aggregated per patient: a majority vote
    for classification (ties broken by the highest summed softmax probability),
    and the mean for regression.

Classification is trained with class-weighted cross-entropy. Regression is
trained with an L1 loss on standardised targets. The epoch with the best
patient-level validation score (macro-F1, or MAE) is evaluated on the test set.

Usage:

    # binary classification
    python finetune.py --checkpoint path/to/last.ckpt --task classification \\
        --num_classes 2 --train_csv train.csv --val_csv val.csv --test_csv test.csv

    # regression
    python finetune.py --checkpoint path/to/last.ckpt --task regression \\
        --train_csv train.csv --val_csv val.csv --test_csv test.csv

Each CSV has one row per clip, with columns ``file_path``, ``patient_id`` and
``label``. The label is an integer class index for classification, or a number
for regression.

``--checkpoint`` takes either a checkpoint written by ``train.py`` (its EMA
target encoder is used) or the public V-JEPA 2.1 checkpoint.
"""

import argparse
import json
import math
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import RandomResizedCrop
from torchvision.transforms.functional import resized_crop

from cs_jepa.data.video_io import load_video_file, preprocess_video
from cs_jepa.models.components.encoder import build_vjepa_encoder, load_encoder_for_finetuning


# ==========================================================================
# Data
# ==========================================================================

class LabelledClipDataset(Dataset):
    """Returns ``(video [C, T, H, W], label, patient_id)`` for each CSV row."""

    def __init__(self, df, task, train, num_frames=32, img_size=224):
        self.df = df.reset_index(drop=True)
        self.task = task
        self.train = train
        self.num_frames = num_frames
        self.img_size = img_size

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        video = preprocess_video(load_video_file(row["file_path"]),
                                 self.num_frames, self.img_size, train=self.train)
        if self.train:
            # Random resized crop, the only spatial augmentation. No flip: a
            # mirrored fan is not a benign view of the same scan.
            i, j, h, w = RandomResizedCrop.get_params(video, scale=(0.8, 1.0), ratio=(0.9, 1.1))
            video = resized_crop(video, i, j, h, w, [self.img_size, self.img_size], antialias=True)
        if self.task == "classification":
            label = torch.tensor(int(row["label"]), dtype=torch.long)
        else:
            label = torch.tensor(float(row["label"]), dtype=torch.float32)
        return video, label, str(row["patient_id"])


def read_csv(path):
    df = pd.read_csv(path, dtype={"patient_id": str})
    missing = {"file_path", "patient_id", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}")
    return df.dropna(subset=["label"])


def subsample_patients(df, fraction, task, seed):
    """Keep ``fraction`` of the patients, stratified, with all of their clips.

    A patient is either fully in or fully out, so no patient is split. For
    classification the strata are the patients' labels; for regression they
    are quantile bins of the patients' mean label, so the subset still covers
    the full range of the target.
    """
    if fraction >= 1.0:
        return df
    per_patient = df.groupby("patient_id")["label"]
    if task == "classification":
        strata = per_patient.agg(lambda s: s.mode().iloc[0])
    else:
        strata = pd.qcut(per_patient.mean(), q=5, labels=False, duplicates="drop")
    rng = np.random.default_rng(seed)
    keep = []
    for _, patients in strata.groupby(strata):
        k = max(1, round(len(patients) * fraction))
        keep.extend(rng.choice(patients.index.to_numpy(), size=k, replace=False))
    return df[df["patient_id"].isin(keep)]


# ==========================================================================
# Model
# ==========================================================================

class AttentiveProbe(nn.Module):
    """A learnable query token cross-attends over all patch tokens."""

    def __init__(self, dim, num_outputs, num_heads=12, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.query, std=0.02)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, dim))
        self.norm_out = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_outputs)

    def forward(self, tokens):                               # [B, N, D] -> [B, num_outputs]
        q = self.query.expand(tokens.shape[0], -1, -1)
        pooled, _ = self.attn(q, tokens, tokens)
        x = pooled + self.mlp(self.norm(pooled))
        return self.head(self.norm_out(x).squeeze(1))


class ProbedEncoder(nn.Module):
    """Pretrained encoder (last ``unfreeze_blocks`` blocks trainable) + attentive probe."""

    def __init__(self, encoder, num_outputs, unfreeze_blocks=4, num_heads=12, dropout=0.0):
        super().__init__()
        self.encoder = encoder
        for p in encoder.parameters():
            p.requires_grad_(False)
        # The last k blocks and the final layer norm are finetuned.
        unfrozen = list(encoder.blocks[-unfreeze_blocks:]) + [encoder.norms_block[-1]]
        self.encoder_params = [p for m in unfrozen for p in m.parameters()]
        for p in self.encoder_params:
            p.requires_grad_(True)
        self.probe = AttentiveProbe(encoder.embed_dim, num_outputs,
                                    num_heads=num_heads, dropout=dropout)

    def train(self, mode=True):
        # The encoder stays in eval mode (no dropout / drop-path) even while
        # its unfrozen blocks are being updated.
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, video):
        tokens = self.encoder(video)
        if isinstance(tokens, list):                         # V-JEPA 2.1 may return one per norm
            tokens = tokens[-1]
        return self.probe(tokens)

    def trainable_state(self):
        return {n: p.detach().cpu().clone() for n, p in self.named_parameters() if p.requires_grad}


# ==========================================================================
# Evaluation
# ==========================================================================

def aggregate_by_patient(patient_ids, preds, probs, labels, task):
    """Combine sweep-level predictions into one prediction per patient.

    Classification: majority vote over the patient's sweeps, ties broken by
    the highest summed class probability. Regression: mean of the sweeps.
    """
    df = pd.DataFrame({"patient_id": patient_ids, "pred": preds, "label": labels})
    agg_pred, agg_true = [], []
    for pid, g in df.groupby("patient_id", sort=False):
        agg_true.append(g["label"].mode().iloc[0] if task == "classification"
                        else g["label"].mean())
        if task == "regression":
            agg_pred.append(g["pred"].mean())
            continue
        votes = np.bincount(g["pred"], minlength=probs.shape[1])
        tied = np.flatnonzero(votes == votes.max())
        summed = probs[g.index].sum(axis=0)
        agg_pred.append(tied[np.argmax(summed[tied])])
    return np.array(agg_pred), np.array(agg_true)


@torch.no_grad()
def evaluate(model, loader, task, device, target_mean=0.0, target_std=1.0):
    model.eval()
    preds, probs, labels, pids = [], [], [], []
    for video, label, pid in loader:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(video.to(device, non_blocking=True)).float()
        if task == "classification":
            p = out.softmax(-1).cpu().numpy()
            probs.append(p)
            preds.append(p.argmax(1))
        else:
            preds.append(out.squeeze(-1).cpu().numpy() * target_std + target_mean)
        labels.append(label.numpy())
        pids.extend(pid)
    preds, labels = np.concatenate(preds), np.concatenate(labels)
    probs = np.concatenate(probs) if probs else None
    patient_pred, patient_true = aggregate_by_patient(pids, preds, probs, labels, task)

    if task == "classification":
        return {"clip_macro_f1": f1_score(labels, preds, average="macro"),
                "patient_macro_f1": f1_score(patient_true, patient_pred, average="macro")}
    return {"clip_mae": float(np.abs(preds - labels).mean()),
            "patient_mae": float(np.abs(patient_pred - patient_true).mean())}


# ==========================================================================
# Training
# ==========================================================================

def main(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- Data ----
    train_df = subsample_patients(read_csv(args.train_csv), args.label_fraction,
                                  args.task, args.split_seed)
    val_df, test_df = read_csv(args.val_csv), read_csv(args.test_csv)
    print(f"train: {len(train_df)} clips / {train_df['patient_id'].nunique()} patients "
          f"({args.label_fraction:.0%} of labelled patients)")

    def loader(df, train):
        return DataLoader(LabelledClipDataset(df, args.task, train), batch_size=args.batch_size,
                          shuffle=train, drop_last=train, num_workers=args.num_workers,
                          persistent_workers=args.num_workers > 0)

    train_loader, val_loader, test_loader = loader(train_df, True), loader(val_df, False), \
        loader(test_df, False)

    # ---- Loss ----
    target_mean, target_std = 0.0, 1.0
    if args.task == "classification":
        counts = np.bincount(train_df["label"].astype(int), minlength=args.num_classes)
        class_weights = counts.sum() / (args.num_classes * np.clip(counts, 1, None))
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
        num_outputs = args.num_classes
    else:
        target_mean = float(train_df["label"].mean())
        target_std = float(train_df["label"].std()) + 1e-6
        criterion = lambda out, y: F.l1_loss(out.squeeze(-1), (y - target_mean) / target_std)
        num_outputs = 1

    # ---- Model ----
    encoder = build_vjepa_encoder(args.vjepa_repo, img_size=224, num_frames=32, tubelet_size=4)
    load_encoder_for_finetuning(args.checkpoint, encoder)
    model = ProbedEncoder(encoder, num_outputs, unfreeze_blocks=args.unfreeze_blocks,
                          num_heads=args.num_heads, dropout=args.dropout).to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters: {n_trainable / 1e6:.2f}M")

    # ---- Optimiser: separate LRs for the unfrozen encoder blocks and the probe ----
    optimizer = torch.optim.AdamW(
        [{"params": model.encoder_params, "lr": args.encoder_lr},
         {"params": model.probe.parameters(), "lr": args.probe_lr}],
        betas=(0.9, 0.999), weight_decay=args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(1, int(args.warmup_frac * total_steps))

    def lr_factor(step):                                     # linear warm-up, then cosine
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

    # ---- Model selection on the patient-level validation score ----
    monitor = "patient_macro_f1" if args.task == "classification" else "patient_mae"
    higher_is_better = args.task == "classification"
    best_score, best_epoch, best_state = None, -1, None

    for epoch in range(args.epochs):
        model.train()
        running = 0.0
        for video, label, _ in train_loader:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                out = model(video.to(device, non_blocking=True)).float()
            loss = criterion(out, label.to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], args.grad_clip)
            optimizer.step()
            scheduler.step()
            running += loss.item()

        val = evaluate(model, val_loader, args.task, device, target_mean, target_std)
        score = val[monitor]
        improved = best_score is None or (score > best_score if higher_is_better
                                          else score < best_score)
        if improved:
            best_score, best_epoch, best_state = score, epoch, model.trainable_state()
        print(f"epoch {epoch}: train_loss={running / len(train_loader):.4f}  "
              f"val {monitor}={score:.4f}" + ("  (best)" if improved else ""))
        if epoch - best_epoch >= args.patience:
            print(f"early stopping: no improvement for {args.patience} epochs")
            break

    # ---- Test the best epoch ----
    model.load_state_dict(best_state, strict=False)
    test = evaluate(model, test_loader, args.task, device, target_mean, target_std)
    print(f"test (epoch {best_epoch}): " + "  ".join(f"{k}={v:.4f}" for k, v in test.items()))

    torch.save({"trainable_state": best_state, "args": vars(args),
                "target_mean": target_mean, "target_std": target_std},
               os.path.join(args.out_dir, "finetuned.pt"))
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump({"best_epoch": best_epoch, f"val_{monitor}": best_score,
                   **{f"test_{k}": v for k, v in test.items()}}, f, indent=2)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    # ---- Inputs / outputs ----
    ap.add_argument("--checkpoint", required=True,
                    help="checkpoint written by train.py, or the public V-JEPA 2.1 checkpoint")
    ap.add_argument("--vjepa_repo", default="third_party/vjepa2",
                    help="local clone of facebookresearch/vjepa2")
    ap.add_argument("--train_csv", required=True)
    ap.add_argument("--val_csv", required=True)
    ap.add_argument("--test_csv", required=True)
    ap.add_argument("--out_dir", default="outputs/finetune")
    # ---- Task ----
    ap.add_argument("--task", choices=["classification", "regression"], required=True)
    ap.add_argument("--num_classes", type=int, default=2)
    ap.add_argument("--label_fraction", type=float, default=1.0,
                    help="fraction of training patients to use (label-efficiency experiments)")
    ap.add_argument("--split_seed", type=int, default=0,
                    help="seed for --label_fraction, independent of --seed")
    # ---- Partial finetuning + attentive probe ----
    ap.add_argument("--unfreeze_blocks", type=int, default=4)
    ap.add_argument("--num_heads", type=int, default=12)
    ap.add_argument("--dropout", type=float, default=0.0)
    # ---- Optimisation ----
    ap.add_argument("--encoder_lr", type=float, default=1e-5)
    ap.add_argument("--probe_lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--warmup_frac", type=float, default=0.05)
    ap.add_argument("--grad_clip", type=float, default=3.0)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=12)
    # ---- Runtime ----
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


if __name__ == "__main__":
    main(parse_args())
