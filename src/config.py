"""Shared paths, class list and device selection."""

import os
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
TRAIN_IMG_DIR = RAW_DIR / "train"
TEST_IMG_DIR = RAW_DIR / "test"
TRAIN_CSV = RAW_DIR / "train.csv"
SAMPLE_SUB_CSV = RAW_DIR / "sample_submission.csv"

FEATURES_DIR = DATA_DIR / "features"
FOLDS_CSV = DATA_DIR / "folds.csv"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
SUBMISSIONS_DIR = ROOT / "submissions"

# Keep downloaded pretrained weights inside the (git-ignored) project folder.
os.environ.setdefault("HF_HOME", str(MODELS_DIR / "hf_cache"))

CLASSES = [
    "empty",
    "gazellegrants",
    "gazellethomsons",
    "hartebeest",
    "impala",
    "wildebeest",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES = len(CLASSES)
N_FOLDS = 5
SEED = 42


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

# Every image has a ~16 px camera banner (brand + timestamp) at the bottom.
# Cropping it stops the model from learning camera/date shortcuts.
IMG_HEIGHT, IMG_WIDTH = 288, 384
BANNER_CROP_PX = 20
