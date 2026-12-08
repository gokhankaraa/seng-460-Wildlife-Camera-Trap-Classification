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
  be grouped by camera (see step 3).

## Layout

```
src/
├── config.py     # paths, class list, device selection
└── eda.py        # image sizes, night ratio, sample grid -> outputs/eda/
```
