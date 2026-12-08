"""Build scene-grouped CV folds that mimic the "unseen camera" test setting.

File names were anonymised, so camera IDs are unknown. We describe each image
by its scene (tiny colour thumbnail + DINOv2 embedding), cluster train images
with KMeans into pseudo-camera groups, and split with StratifiedGroupKFold so
similar scenes never sit on both sides of a split.

Check: for each test image we take its similarity to the nearest train image.
A good split gives validation images the same distribution of "nearest
similarity to their training fold". Random KFold puts validation images
closer to train than test is, so its CV score is optimistic.

Usage: python -m src.make_folds [--k 400]
Requires: python -m src.features (DINOv2 embeddings).
"""

import argparse

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from tqdm import tqdm

from src.config import (
    FEATURES_DIR,
    FOLDS_CSV,
    N_FOLDS,
    SAMPLE_SUB_CSV,
    SEED,
    TEST_IMG_DIR,
    TRAIN_CSV,
    TRAIN_IMG_DIR,
)
from src.dataset import load_image

THUMB_SIZE = (32, 24)
EMBEDDING = "vit_base_patch14_dinov2"
QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9]


def thumbnails(ids, img_dir):
    """Tiny colour thumbnails, per-image standardised: captures scene layout."""
    out = []
    for i in tqdm(ids, desc=f"thumbs {img_dir.name}", leave=False):
        a = np.asarray(load_image(img_dir / f"{i}.jpg").resize(THUMB_SIZE, Image.BILINEAR), dtype=np.float32)
        a = (a - a.mean()) / (a.std() + 1e-6)
        out.append(a.ravel())
    x = np.stack(out)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def scene_descriptor(train_ids, test_ids):
    """Concatenated thumbnail + DINOv2 embedding for train then test rows."""
    cache = FEATURES_DIR / "thumb_all.npy"
    if cache.exists():
        thumb = np.load(cache)
    else:
        thumb = np.concatenate([thumbnails(train_ids, TRAIN_IMG_DIR), thumbnails(test_ids, TEST_IMG_DIR)])
        np.save(cache, thumb)
    emb = np.concatenate([np.load(FEATURES_DIR / f"{EMBEDDING}_{s}.npy") for s in ("train", "test")])
    x = np.hstack([thumb, emb])
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def nearest_train_similarity(x_train, folds):
    """For each train image: similarity to its nearest image in the other folds."""
    out = np.empty(len(x_train))
    for f in np.unique(folds):
        v = folds == f
        out[v] = (x_train[v] @ x_train[~v].T).max(axis=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=400, help="number of pseudo-camera groups")
    args = ap.parse_args()

    train = pd.read_csv(TRAIN_CSV)
    test = pd.read_csv(SAMPLE_SUB_CSV)[["id"]]
    x = scene_descriptor(train["id"], test["id"])
    x_train, x_test = x[: len(train)], x[len(train):]

    train["camera_group"] = KMeans(args.k, n_init=3, random_state=SEED).fit_predict(x_train)
    train["fold"] = -1
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for fold, (_, val_idx) in enumerate(sgkf.split(train, train["label"], train["camera_group"])):
        train.loc[val_idx, "fold"] = fold

    random_folds = np.empty(len(train), int)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for fold, (_, val_idx) in enumerate(skf.split(train, train["label"])):
        random_folds[val_idx] = fold

    print(f"Nearest-train similarity quantiles {QUANTILES}")
    print("  test -> train      ", np.round(np.quantile((x_test @ x_train.T).max(axis=1), QUANTILES), 3))
    print("  val  (grouped)     ", np.round(np.quantile(nearest_train_similarity(x_train, train["fold"].to_numpy()), QUANTILES), 3))
    print("  val  (random kfold)", np.round(np.quantile(nearest_train_similarity(x_train, random_folds), QUANTILES), 3))

    print(pd.crosstab(train["fold"], train["label"]))
    train.to_csv(FOLDS_CSV, index=False)
    print(f"Saved {FOLDS_CSV}")


if __name__ == "__main__":
    main()
