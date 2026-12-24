# Wildlife Camera-Trap Classification (SENG 460)

Image classification for camera-trap photos from the Serengeti, built for the
SENG 460 course competition on Kaggle. A model looks at a camera-trap image and
decides which of six classes it shows: one of five antelope species, or an
empty frame.

The hard part is **generalisation to new cameras**: every test image comes from
a camera that never appears in training, so a model that memorises backgrounds
scores well on a naive validation split and badly on the leaderboard. Most of
the work here goes into a validation scheme that reflects that setting.

## The task

| | |
|---|---|
| Classes | `empty`, `gazellegrants`, `gazellethomsons`, `hartebeest`, `impala`, `wildebeest` |
| Train | 6,000 images, 1,000 per class, 384×288 px |
| Test | 1,800 images, 300 per class, from cameras unseen in training |
| Metric | Macro-averaged F1 |
| Submission | CSV with `id,label`, the label being the class name |
| Leaderboard | Public ≈30% / private ≈70% of test, split by camera |

Competition rules that shaped the approach:

- Only publicly available pretrained weights may be used as external resources;
  other Snapshot Serengeti / Snapshot Safari images or labels are not allowed.
- Test images may not be hand-labelled.
- Competition data may not be redistributed, so **no data is included in this
  repository** (`data/` is git-ignored).

## Approach

```
image ─► crop banner ─► DINOv2 ViT-B/14 (frozen) ─► 768-d embedding ─► logistic regression ─► class
                              │
                              └─► + scene thumbnail ─► KMeans pseudo-cameras ─► grouped 5-fold CV
```

### 1. What the data looks like

`python -m src.eda`

- Every image has a ~16 px banner at the bottom with the camera brand and a
  timestamp. It is cropped off (20 px, `BANNER_CROP_PX`) so the model cannot
  use brand or date as a shortcut for the species.
- Night shots (flash-lit, dark) are 4.9% of train but 11.6% of test.
- Animals are often small and far away, so images are kept at full resolution.
- The same camera scene recurs across many training images.

### 2. Validation that mimics unseen cameras

`python -m src.make_folds`

File names are anonymised, so camera IDs are unknown. Each image is described
by its scene (a 32×24 colour thumbnail concatenated with its DINOv2
embedding); train images are clustered with KMeans (k=400) into pseudo-camera
groups and split with `StratifiedGroupKFold` (5 folds, ~200 images per class
per fold).

To check that the split is realistic, compare how close each held-out image is
to its nearest training image (cosine similarity, quantiles 10/25/50/75/90%):

| | 10% | 25% | 50% | 75% | 90% |
|---|---|---|---|---|---|
| test → all train | 0.673 | 0.751 | 0.816 | 0.858 | 0.885 |
| validation → train fold, **grouped (used)** | 0.660 | 0.747 | 0.809 | 0.850 | 0.881 |
| validation → train fold, random KFold | 0.702 | 0.779 | 0.835 | 0.879 | 0.917 |

A random split leaves validation images closer to the training data than the
test set is, which makes the CV score optimistic. The grouped split matches the
test distribution closely.

Agglomerative clustering was tried first and dropped: average linkage chained
similar scenes into one cluster holding most of the data.

### 3. Baseline: linear probe on frozen features

`python -m src.features && python -m src.baseline`

DINOv2 ViT-B/14 (public weights, Apache 2.0) embeds each image at 252×336 with
horizontal-flip averaging. A logistic regression is trained on the embeddings.

`src/postprocess.py` also provides a **balanced assignment**: since the rules
state the test set has 300 images per class, labels can be assigned with the
Hungarian algorithm so that every class receives exactly that many
predictions. Each validation fold is balanced too, so its effect can be
measured in CV.

## Results

Grouped 5-fold CV, macro F1:

| Model | C | CV macro F1 | with balanced assignment |
|---|---|---|---|
| DINOv2 ViT-B/14 frozen + logistic regression | 0.3 | 0.866 | 0.861 |
| | 1 | 0.875 | 0.867 |
| | **3** | **0.880** | 0.871 |
| | 10 | 0.876 | 0.867 |

Balanced assignment does not help this model: its predictions are already
close to balanced (271–329 per class on test).

Out-of-fold confusion matrix for C=3 (rows: true class, columns: predicted):

| | empty | g. grants | g. thomsons | hartebeest | impala | wildebeest |
|---|---|---|---|---|---|---|
| **empty** | **982** | 2 | 6 | 2 | 1 | 7 |
| **gazellegrants** | 36 | **700** | 75 | 35 | 148 | 6 |
| **gazellethomsons** | 45 | 75 | **855** | 13 | 6 | 6 |
| **hartebeest** | 27 | 20 | 13 | **901** | 17 | 22 |
| **impala** | 34 | 53 | 7 | 11 | **890** | 5 |
| **wildebeest** | 21 | 0 | 5 | 9 | 3 | **962** |

Grant's gazelle is the weak class, confused mostly with impala and Thomson's
gazelle. Empty frames and wildebeest are recognised reliably.

## Reproducing

Tested with Python 3.14 on an Apple M5 (MPS); CPU and CUDA also work.

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Download the competition data (the Kaggle competition is invite-only) and
place it like this:

```
data/raw/
├── train/                 # 6,000 jpg  (zip path: train/train)
├── test/                  # 1,800 jpg  (zip path: train/test)
├── train.csv              # id,label
└── sample_submission.csv
```

The Kaggle zip contains the images twice (its `train/` and `test/` top-level
folders are identical); one copy is enough.

Then run the pipeline:

```bash
.venv/bin/python -m src.eda          # optional data report     -> outputs/eda/
.venv/bin/python -m src.features     # DINOv2 embeddings        -> data/features/
.venv/bin/python -m src.make_folds   # pseudo-camera CV folds   -> data/folds.csv
.venv/bin/python -m src.baseline     # CV scores + submissions  -> submissions/
```

Pretrained weights are downloaded once into `models/hf_cache/`. Feature
extraction is the slow step (about 10–15 minutes on an Apple M5); everything
else takes seconds to a minute.

## Project structure

```
src/
├── config.py       # paths, class list, constants, device selection
├── dataset.py      # image loading with banner crop, torch Dataset
├── eda.py          # image sizes, night ratio, sample grid
├── features.py     # frozen-backbone embedding extraction (timm)
├── make_folds.py   # pseudo-camera groups and grouped CV folds
├── baseline.py     # logistic regression on embeddings, CV and submissions
└── postprocess.py  # balanced assignment, submission writer
```

## Next steps

Ideas not implemented yet, in order of expected gain:

1. Fine-tune a pretrained backbone end to end at full resolution, with strong
   brightness augmentation for night shots and label smoothing.
2. Compare more public backbones as frozen features (DINOv2 ViT-L, ConvNeXt,
   EVA) before choosing one to fine-tune.
3. Test-time augmentation and an ensemble of fold models.
4. Pseudo-labelling confident test predictions to adapt to the new cameras.
5. Removing likely mislabelled training images using out-of-fold predictions.

## Data and citation

The images are a subset of **Snapshot Serengeti**, distributed by
[LILA BC](https://lila.science/datasets/snapshot-serengeti) under the
[Community Data License Agreement – Permissive 1.0](https://cdla.dev/permissive-1-0/),
subsampled, resized and renamed for the competition.

> Swanson AB, Kosmala M, Lintott CJ, Simpson RJ, Smith A, Packer C (2015).
> Snapshot Serengeti, high-frequency annotated camera trap images of 40
> mammalian species in an African savanna. *Scientific Data* 2: 150026.
> doi:10.1038/sdata.2015.26
