"""Prediction post-processing and submission helpers."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src.config import CLASSES, SAMPLE_SUB_CSV


def balanced_assign(probs: np.ndarray, counts=None) -> np.ndarray:
    """Assign labels so each class gets a fixed number of predictions.

    The rules state the test set has 300 images per class. Solving the
    assignment that maximises total log-probability under that constraint
    fixes systematic over-prediction of some classes (Hungarian algorithm).
    """
    n, c = probs.shape
    if counts is None:
        counts = np.full(c, n // c)
        counts[: n - counts.sum()] += 1
    slots = np.repeat(np.arange(c), counts)
    cost = -np.log(np.clip(probs, 1e-9, 1.0))[:, slots]
    rows, cols = linear_sum_assignment(cost)
    pred = np.empty(n, dtype=int)
    pred[rows] = slots[cols]
    return pred


def write_submission(pred_idx: np.ndarray, path: Path) -> pd.DataFrame:
    sub = pd.read_csv(SAMPLE_SUB_CSV)[["id"]]
    assert len(sub) == len(pred_idx)
    sub["label"] = np.asarray(CLASSES)[pred_idx]
    path.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(path, index=False)
    return sub
