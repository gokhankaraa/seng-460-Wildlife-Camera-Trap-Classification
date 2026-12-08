# SENG 460 — Wildlife Camera-Trap Classification

Course Kaggle competition (private, invite-only): classify camera-trap images
from Snapshot Serengeti into 6 classes.

| | |
|---|---|
| Classes | `empty`, `gazellegrants`, `gazellethomsons`, `hartebeest`, `impala`, `wildebeest` |
| Train | 6,000 images (1,000 per class), longest side 384 px |
| Test | 1,800 images (300 per class), **from cameras never seen in training** |
| Metric | Macro-averaged F1 |
| Submission | `id,label` with the class name as label |
| Leaderboard | Public ≈30% of test, private ≈70%; different cameras |
| Limits | 5 submissions/day, 2 final submissions, team size ≤ 3 |

## Rules that shape the approach

- Only publicly available pretrained weights may be used as external resources.
  Other Snapshot Serengeti / Snapshot Safari images or labels are not allowed.
- Hand-labeling the test set is not allowed.
- Competition data must not be redistributed: `data/` is git-ignored and this
  repository must stay private until the competition ends.

## Setup

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

Put the competition files under `data/raw/`:

```
data/raw/
├── train/                 # 6,000 jpg (from the Kaggle zip: train/train)
├── test/                  # 1,800 jpg (from the Kaggle zip: train/test)
├── train.csv              # id,label (from the course page)
└── sample_submission.csv
```

The Kaggle zip contains the same images twice (`train/` and `test/` top-level
folders are identical); only one copy is needed.

## Data findings (`python -m src.eda`)

- All images are 384×288. Each has a ~16 px banner at the bottom with the
  camera brand and timestamp; we crop 20 px (`BANNER_CROP_PX`) so the model
  cannot use brand/date as a shortcut.
- Night (flash-lit, dark) images: 4.9% of train vs 11.6% of test, so strong
  brightness/contrast augmentation matters.
- Animals are often small and far away; keep full resolution.
- The same camera scene appears in many training images, so validation must
  be grouped by camera (see below).

## Validation

Camera IDs are not available, so `src/make_folds.py` builds pseudo-camera
groups: KMeans (k=400) on a scene descriptor (32×24 colour thumbnail +
DINOv2 embedding), then `StratifiedGroupKFold` (5 folds).

To check the split we compare, for every image, the similarity to its nearest
training image (quantiles 10/25/50/75/90%):

| | |
|---|---|
| test → train | 0.673 · 0.751 · 0.816 · 0.858 · 0.885 |
| val → train fold, grouped (ours) | 0.660 · 0.747 · 0.809 · 0.850 · 0.881 |
| val → train fold, random KFold | 0.702 · 0.779 · 0.835 · 0.879 · 0.917 |

Random KFold leaves validation images closer to training data than the test
set is, which would make CV optimistic; the grouped split matches the test
setting closely.

## Pipeline

```bash
python -m src.eda          # optional: data report -> outputs/eda/
python -m src.features     # DINOv2 embeddings -> data/features/
python -m src.make_folds   # pseudo-camera folds -> data/folds.csv
python -m src.baseline     # linear probe -> submissions/lr_*.csv
```

## Results (grouped 5-fold CV, macro F1)

| Model | CV | Balanced assign | Public LB |
|---|---|---|---|
| DINOv2 ViT-B/14 frozen + LogReg (C=3) | 0.880 | 0.871 | — |

Main confusions: `gazellegrants` → `impala` (148) and `gazellegrants` ↔
`gazellethomsons`; `empty` is easy (982/1000).

## Layout

```
src/
├── config.py     # paths, class list, device selection
├── dataset.py    # image loading (banner crop) and torch Dataset
├── eda.py        # image sizes, night ratio, sample grid -> outputs/eda/
├── features.py   # frozen backbone embeddings
├── make_folds.py # pseudo-camera grouped CV folds
├── baseline.py   # logistic regression on frozen embeddings
└── postprocess.py # balanced assignment, submission writer
```
