# Datasets

The datasets used in the paper are **not distributed** with this repository.
This page describes them, and the cone-mask extraction used for cone-aware
masking. To run the code on your own data, see "Data format" in the
[main README](../README.md).

FP: fetal presentation, GA: gestational age, PL: placenta location,
MP: multiple pregnancy.

## Pretraining

CS-JEPA is pretrained on unlabelled blind-sweep videos from the **FAMLI2**
dataset [1], collected in the **USA and Zambia**: **7,705 studies, 42,290
videos**. The median number of sweeps per study is 6. There is no data leakage
from the pretraining set to the labelled evaluation sets.

## Labelled evaluation sets

| Dataset | Tasks | Protocol | Population | Ultrasound devices | Studies |
|---|---|---|---|---|---|
| *In-domain* | | | | | |
| D1 (FAMLI2) | FP, GA, PL | 6-sweep | USA, Zambia | SonoSite M-Turbo, GE Voluson S, GE Voluson V830, GE LOGIQ e, GE LOGIQ C3 Premium, Clarius C3 HD | 1,000 train per task; test: 388 GA, 545 FP/PL |
| *Cross-domain* | | | | | |
| D2 | FP | 9-sweep† | Nepal | Philips Affiniti 70G, Mindray DC-80, Mindray DC-70, Philips Affiniti 50G | 429 test (zero-shot) |
| D3 | MP, GA | 8-sweep† | Uganda, Nigeria, Pakistan, Nepal, Kenya | Leltek | MP: 303 / 101 / 102 train / val / test\* (multiple: 78 / 21 / 21); GA: 100 test (zero-shot) |

† Sweep trajectories reversed compared to D1.
\* For MP training stability, 25 multiple- and 103 singleton-pregnancy studies
from D1 are added to the D3 train/val splits, giving 399 / 133 / 102 studies.
The merged set remains imbalanced at roughly 3:1 singleton to multiple.

D1 is the in-domain dataset. D2 and D3 are separate private cross-domain
datasets that differ from D1 in population, ultrasound device and acquisition
protocol:

* **D2** is used for zero-shot fetal presentation: models are trained on D1 only
  and never see D2 labels.
* **D3** is used for few-shot multiple-pregnancy classification (trained on
  D1 + D3), and for zero-shot gestational age estimation (trained on D1).

### D1 (FAMLI2): studies by task, class and split

| Task | Class | Train | Val | Test |
|---|---|---:|---:|---:|
| Gestational age | 3rd trimester | 554 | 130 | 199 |
| | 2nd trimester | 440 | 121 | 185 |
| | 1st trimester | 6 | 0 | 4 |
| | **Total** | **1,000** | **251** | **388** |
| Placenta location | Anterior | 561 | 180 | 288 |
| | Posterior | 439 | 164 | 257 |
| | **Total** | **1,000** | **344** | **545** |
| Fetal presentation | Cephalic | 714 | 255 | 388 |
| | Non-cephalic | 286 | 89 | 157 |
| | **Total** | **1,000** | **344** | **545** |

### D2: fetal presentation (test only)

| Class | Studies |
|---|---:|
| Cephalic | 334 |
| Non-cephalic | 95 |
| **Total** | **429** |

### D3: multiple pregnancy

| Configuration | Train | Val | Test | Multiple | Singleton | Total |
|---|---:|---:|---:|---:|---:|---:|
| Original | 303 | 101 | 102 | 100 | 406 | 506 |
| Augmented with D1 | 399 | 133 | 102 | 125 | 509 | 634 |

## Cone mask extraction

Cone-aware masking needs a binary mask marking which part of the image lies
inside the ultrasound fan. It is obtained from the pixel data alone: inside the
fan the pixels change from frame to frame, while the background outside it
stays constant. A pixel is marked as in-cone if its intensity changes by more
than ε = 1 between at least one of up to 500 randomly sampled frame pairs
(Algorithm 1 in the paper, randomized pairwise differencing).

![Cone mask extraction](cone_mask.png)

*Left: raw frames with the ultrasound cone and dark background. Right: the
extracted cone (red outline).*

[`extract_cone_masks.py`](extract_cone_masks.py) implements this. It computes
a mask for every clip, combines the clips of each patient, and saves the result
in the format the training code reads: `{out_dir}/{patient_id}.pt`, a
`[224, 224]` `uint8` tensor with 1 inside the cone, padded and resized exactly
like the frames.

```bash
python dataset/extract_cone_masks.py --csv /path/to/data/pretrain_train.csv \
    --out_dir /path/to/data/cone_masks
python dataset/extract_cone_masks.py --csv /path/to/data/pretrain_val.csv \
    --out_dir /path/to/data/cone_masks
```

## References

[1] T. Pokaprakarn et al., "AI Estimation of Gestational Age from Blind
Ultrasound Sweeps in Low-Resource Settings," *NEJM Evidence*, 1(5), 2022.
https://doi.org/10.1056/EVIDoa2100058
