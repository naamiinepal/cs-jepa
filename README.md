# CS-JEPA: Cross-Sweep Latent Predictive Self-Supervision

Code for *"CS-JEPA: Cross-Sweep Latent Predictive Self-Supervision for
Label-Efficient and Domain-Robust Blind Sweep Obstetric Ultrasound"* (AAAI 2027,
AI for Social Impact track).

In a blind-sweep ultrasound examination, the probe is moved along several
predefined trajectories. Each sweep images the same fetus from a different path.
CS-JEPA extends V-JEPA with a second, **cross-sweep** objective that uses this
structure. Each sweep is trained to predict a **patient prototype** built from
the patient's *other* sweeps. One sweep cannot predict another sweep's speckle,
shadowing or probe pose. To reduce the loss, the encoder has to keep what the
sweeps share, namely the patient's anatomy and dynamics.

![CS-JEPA overview](assets/method.png)

*CS-JEPA overview. (a) An operator acquires m sweep videos of a pregnant
patient, where m depends on the blind-sweep protocol. (b) The masking operation
that separates context and target tokens. (c) The CS-JEPA architecture. Besides
predicting the latents of the masked blocks, the model predicts a patient-level
prototype from the context of a sweep that is left out of the prototype's
construction.*

The repository has two entry points:

| Script | Stage |
|---|---|
| `train.py` | Self-supervised pretraining (CS-JEPA, or the V-JEPA baseline) |
| `finetune.py` | Downstream adaptation: partial finetuning with an attentive probe |

---

## 1. Layout

```
train.py                          pretraining entry point (Hydra)
finetune.py                       downstream adaptation entry point
assets/method.png                 method overview (Figure 1 of the paper)
configs/
  train.yaml                      root config
  experiment/cs_jepa.yaml         the pretraining recipe of the paper; start here
  model/cs_jepa.yaml              architecture defaults
  data/sweeps.yaml                data paths, CSV format, clip geometry
  callbacks/, logger/, trainer/, paths/, extras/, hydra/
cs_jepa/
  models/
    cs_jepa_module.py             LightningModule: both objectives, EMA, schedules
    components/
      encoder.py                  V-JEPA 2.1 ViT-B construction and weight loading
      predictor.py                within-sweep predictor
      pooling.py                  attentive pooler
      prototype_bank.py           memory bank and leave-one-sweep-out prototypes
  masking/cone.py                 cone-aware, temporally segmented tube masking
  data/
    datamodule.py                 dataloaders
    sweep_dataset.py              clips, cone masks and cross-sweep metadata
    video_io.py                   clip loading and preprocessing
  utils/                          Hydra and logging plumbing
dataset/
  README.md                       the datasets used in the paper
  extract_cone_masks.py           per-patient ultrasound cone masks
```

---

## 2. Key loss terms

```
L = L_jepa  +  λ_tok · L_var^tok  +  λ_v · L_var^z  +  λ_a · L_align
```

| Term | Meaning | Config key | Value |
|---|---|---|---|
| `L_jepa` | Within-sweep masked latent prediction. Smooth-ℓ1 regression of the EMA target encoder's representation at cone-aware masked positions, from the visible context. | — | — |
| `L_var^tok` | VICReg variance floor on the predicted tokens | `model.reg_coeff` | 0.1 |
| `L_var^z` | VICReg variance floor on the pooled online projections | `model.cross_sweep_lambda_var` | 1.0 |
| `L_align` | Cross-sweep: smooth-ℓ1 regression of the leave-one-sweep-out patient prototype from the current sweep's visible context | `model.cross_sweep_lambda_align` | 0.0075 |

`λ_a` is chosen by its **gradient share** at the context-encoder output, the
point where the two objectives meet, rather than by the loss value. It is tuned
so that the cross-sweep objective carries 20–30% of the gradient there. The run
logs this share as `train/cs_align_grad_share`.

`L_align` is disabled for the first 5 epochs, so the prototype memory bank can
fill up and mature before it is used as a target.

---

## 3. Setup

### Environment

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Install the PyTorch build that matches your CUDA version first.

### V-JEPA 2 repository

The ViT-B encoder is imported from the official V-JEPA 2 repository, not copied
into this one:

```bash
git clone https://github.com/facebookresearch/vjepa2 third_party/vjepa2
```

Only `app/vjepa_2_1/models/vision_transformer.py` is used. To use a clone
somewhere else, pass `paths.vjepa_repo=...` to `train.py` or `--vjepa_repo ...`
to `finetune.py`.

### Initialisation weights

Pretraining does not start from scratch. Both encoders are initialised from the
public **V-JEPA 2.1 ViT-B** checkpoint released with the V-JEPA 2 repository
(`vjepa2_1_vitb_dist_vitG_384.pt`). Place it in `weights/`, or set
`paths.weights_dir`.

Tokenisation follows the released model except for the tubelet depth, which is
**4** instead of 2. A 32-frame 224 × 224 clip therefore becomes
8 × 14 × 14 = 1568 tokens. The checkpoint's patch-embedding kernel is
interpolated along time to match.

### Data format

The datasets used in the paper are described in [`dataset/`](dataset/README.md);
they are not distributed with this repository. Data is described by CSV files with one row per clip. Each clip is a `.npy`
file holding a `[T, H, W]` grayscale array (or a `.pth` file holding
`{"data": array}`).

**Pretraining** (`data.train_csv`, `data.val_csv`):

| Column | Meaning |
|---|---|
| `file_path` | path to the clip |
| `patient_id` | the patient; a patient's sweeps form its prototype |
| `sweep_id` | which of the patient's sweeps the clip belongs to |

Each patient's ultrasound cone mask is read from
`{data.cone_mask_dir}/{patient_id}.pt`. It is a `[224, 224]` tensor with 1 inside
the cone. Generate the masks with
[`dataset/extract_cone_masks.py`](dataset/README.md#cone-mask-extraction). If a
mask is missing, the code uses all-ones, which turns off cone-awareness for that
patient. The `train/cone_patch_ratio` metric shows whether masks are being
found.

**Finetuning** (`--train_csv`, `--val_csv`, `--test_csv`):

| Column | Meaning |
|---|---|
| `file_path` | path to the clip |
| `patient_id` | the patient; predictions are aggregated per patient |
| `label` | class index (classification) or number (regression) |

---

## 4. Pretraining

```bash
# CS-JEPA
python train.py experiment=cs_jepa \
    paths.data_dir=/path/to/data \
    paths.weights_dir=/path/to/weights

# V-JEPA baseline: same recipe without the cross-sweep objective
python train.py experiment=cs_jepa cross_sweep=false

# resume (restores weights, optimiser state and the prototype bank)
python train.py experiment=cs_jepa ckpt_path=/path/to/last.ckpt

# also log to Weights & Biases
python train.py experiment=cs_jepa logger=tensorboard_wandb
```

`paths.data_dir` should contain `pretrain_train.csv`, `pretrain_val.csv` and
`cone_masks/`; each path can also be set separately (`data.train_csv=...`).
Any other value in `configs/` can be overridden on the command line in the same
way.

`cross_sweep=false` is a real baseline, not just a zero weight. The pooler,
projector, cross-sweep predictor and their EMA copies are never built, and the
dataloader emits no cross-sweep metadata.

| Setting | Value | Key |
|---|---|---|
| Backbone | V-JEPA 2.1 ViT-B/16 (RoPE), from the public weights | `model.pretrained_ssl_ckpt` |
| Input | 32 × 224 × 224, tubelet 4 × 16 × 16 | `data.num_frames`, `data.tubelet_size` |
| Clips per sweep video | 3 | `data.clips_per_sweep` |
| Epochs | 50 | `ssl_epochs` |
| Batch size | 16 × 8 accumulation = 128 effective | `data.batch_size`, `trainer.accumulate_grad_batches` |
| Optimiser | AdamW, β = (0.9, 0.95) | — |
| Learning rate | 5e-5, 12-epoch linear warm-up, cosine to 1e-6 | `model.ssl_lr`, `model.warmup_epochs`, `model.min_lr` |
| Weight decay | 0.04 → 0.4 (cosine) | `model.weight_decay`, `model.final_weight_decay` |
| EMA momentum | 0.996 → 1.0 (cosine) | `model.ema_start`, `model.ema_end` |
| Encoder frozen | first epoch, so the new heads warm up | `model.predictor_warmup_epochs` |
| Within-sweep predictor | 12 blocks, width 384 | `model.predictor_depth` |
| Cross-sweep projector | 768 → 768 → 256 | `model.cross_sweep_proj_hidden`, `model.cross_sweep_z_dim` |
| Cross-sweep predictor | 256 → 512 → 256, GELU | `model.cross_sweep_pred_hidden` |
| Masking | 4 temporal segments; per segment one large (20–30% of the grid) and one small (6–10%) block inside the cone | `model.cone_*` |
| Precision | bf16 mixed, gradient clipping 3.0 | `trainer.*` |

Checkpoints are written to `outputs/<run>/checkpoints/`. They contain the
online `backbone`, the EMA `target_encoder`, the predictors, the cross-sweep
heads and the prototype bank. **Downstream adaptation uses the EMA
`target_encoder`.**

Useful metrics during pretraining:

| Metric | What it shows |
|---|---|
| `train/jepa_loss`, `train/cs_align_loss` | the two objectives (`cs_align_loss` appears once alignment starts) |
| `train/cs_align_grad_share` | the cross-sweep share of the gradient at the shared fork |
| `train/cs_valid_frac` | fraction of the batch with a usable prototype |
| `val/pred_feat_var`, `val/pred_dead_dims_frac`, `val/pred_cos_sim_centered` | collapse diagnostics |

### Before sharing your own checkpoints

If you train CS-JEPA on your own data, the checkpoints written by `train.py`
contain more than model weights:

* the prototype bank, which lists the `patient_id` and file path of every
  training clip;
* the run configuration, which includes the absolute paths of the data, weights
  and output folders on your machine.

To ensure the privacy of your data, before sharing trained weights, export only
the EMA target encoder, which is all `finetune.py` needs:

```python
import torch
ckpt = torch.load("last.ckpt", map_location="cpu", weights_only=False)
encoder = {k: v for k, v in ckpt["state_dict"].items() if k.startswith("target_encoder.")}
torch.save({"state_dict": encoder}, "cs_jepa_encoder.pt")
```

`finetune.py --checkpoint cs_jepa_encoder.pt` loads the exported file directly.

---

## 5. Downstream adaptation

```bash
# classification
python finetune.py --checkpoint outputs/<run>/checkpoints/last.ckpt \
    --task classification --num_classes 2 \
    --train_csv train.csv --val_csv val.csv --test_csv test.csv

# regression
python finetune.py --checkpoint outputs/<run>/checkpoints/last.ckpt \
    --task regression \
    --train_csv train.csv --val_csv val.csv --test_csv test.csv

# train on 10% of the labelled patients
python finetune.py ... --label_fraction 0.1
```

The encoder is frozen except for its **last 4 transformer blocks and final layer
norm**. An attentive probe is trained on top: a single learnable query
cross-attends over all patch tokens, followed by a two-layer MLP with a residual
connection and a linear output layer. Predictions are made per sweep and
combined per patient. Classification uses a majority vote, with ties broken by
the highest summed softmax probability. Regression uses the mean.
`--checkpoint` also accepts the public V-JEPA 2.1 checkpoint, so the V-JEPA
initialisation can be finetuned with the same recipe.

| Setting | Value | Flag |
|---|---|---|
| Trainable encoder part | last 4 blocks + final layer norm | `--unfreeze_blocks` |
| Probe | 12 heads, MLP ratio 4, no dropout | `--num_heads`, `--dropout` |
| Learning rate | encoder 1e-5, probe 1e-3; 5% linear warm-up, then cosine | `--encoder_lr`, `--probe_lr`, `--warmup_frac` |
| Optimiser | AdamW, β = (0.9, 0.999), weight decay 0.05 | `--weight_decay` |
| Batch size | 16 | `--batch_size` |
| Epochs | 30, early stopping with patience 12 | `--epochs`, `--patience` |
| Loss | class-weighted cross-entropy / L1 on standardised targets | `--task` |
| Model selection | best patient-level validation macro-F1 / MAE | — |

The script writes `metrics.json` and the finetuned weights (`finetuned.pt`) to
`--out_dir`.

---

## 6. Implementation notes

* **The encoder freeze in the first pretraining epoch is done through the
  learning-rate schedule.** Encoder parameter groups get LR = 0, rather than
  `requires_grad = False`. Changing `requires_grad` mid-run trips DDP's
  unused-parameter check. LR = 0 means no Adam step and no decoupled weight
  decay, so the encoder really is frozen.
* **The EMA is updated in `on_before_zero_grad`**, once per optimiser step.
  Updating inside the forward would over-update by `accumulate_grad_batches`.
* **Prototype freshness.** Every sweep is encoded once per epoch, so the bank is
  full after epoch 0, and any entry read later is at most one epoch old. With the
  slow EMA schedule the target branch barely moves in one epoch.
* **Padded target positions never enter a loss.** Mask rows are padded rather
  than truncated so contiguous blocks stay intact, and `tgt_valid` weights every
  target-side loss.
* **Pretraining data must be shuffled.** Otherwise a batch would hold several
  clips of the same sweep, and the variance terms would be meaningless.

---

## 7. Acknowledgements

This work builds on the official V-JEPA 2 code
(https://github.com/facebookresearch/vjepa2). The encoder definition is imported
from that repository at runtime, and pretraining starts from its public
V-JEPA 2.1 ViT-B weights. Please also cite the upstream papers:

```bibtex
@article{assran2025vjepa2,
  title={V-JEPA~2: Self-Supervised Video Models Enable Understanding, Prediction and Planning},
  author={Assran, Mahmoud and Bardes, Adrien and Fan, David and Garrido, Quentin and Howes, Russell and
Komeili, Mojtaba and Muckley, Matthew and Rizvi, Ammar and Roberts, Claire and Sinha, Koustuv and Zholus, Artem and
Arnaud, Sergio and Gejji, Abha and Martin, Ada and Robert Hogan, Francois and Dugas, Daniel and
Bojanowski, Piotr and Khalidov, Vasil and Labatut, Patrick and Massa, Francisco and Szafraniec, Marc and
Krishnakumar, Kapil and Li, Yong and Ma, Xiaodong and Chandar, Sarath and Meier, Franziska and LeCun, Yann and
Rabbat, Michael and Ballas, Nicolas},
  journal={arXiv preprint arXiv:2506.09985},
  year={2025}
}

@article{murlabadia2026vjepa2_1,
  title={V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning},
  author={Mur-Labadia, Lorenzo and Muckley, Matthew and Bar, Amir and Assran, Mahmoud and
Sinha, Koustuv and Rabbat, Michael and LeCun, Yann and Ballas, Nicolas and Bardes, Adrien},
  journal={arXiv preprint arXiv:2603.14482},
  year={2026}
}
```

---

## License

The code in this repository is released under the [MIT License](LICENSE).
The V-JEPA 2 code it imports and the V-JEPA 2.1 weights it starts from are
covered by their own licenses; see the V-JEPA 2 repository.
