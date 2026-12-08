"""Linear-probe baseline: logistic regression on frozen embeddings.

Usage: python -m src.baseline --features vit_base_patch14_dinov2
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score

from src.config import CLASS_TO_IDX, CLASSES, FEATURES_DIR, FOLDS_CSV, OUTPUTS_DIR, SUBMISSIONS_DIR
from src.postprocess import balanced_assign, write_submission

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)


def fit(x, y, c):
    return LogisticRegression(C=c, max_iter=3000).fit(x, y)


def cross_validate(x, y, folds, c):
    oof = np.zeros((len(y), len(CLASSES)))
    for f in np.unique(folds):
        tr, va = folds != f, folds == f
        oof[va] = fit(x[tr], y[tr], c).predict_proba(x[va])
    return oof


def scores(oof, y, folds):
    argmax = f1_score(y, oof.argmax(1), average="macro")
    balanced = np.mean([
        f1_score(y[folds == f], balanced_assign(oof[folds == f]), average="macro") for f in np.unique(folds)
    ])
    per_fold = [f1_score(y[folds == f], oof[folds == f].argmax(1), average="macro") for f in np.unique(folds)]
    return argmax, balanced, per_fold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="vit_base_patch14_dinov2")
    ap.add_argument("--cs", type=float, nargs="+", default=[0.3, 1, 3, 10])
    args = ap.parse_args()

    df = pd.read_csv(FOLDS_CSV)
    y = df["label"].map(CLASS_TO_IDX).to_numpy()
    folds = df["fold"].to_numpy()
    x = np.load(FEATURES_DIR / f"{args.features}_train.npy")
    x_test = np.load(FEATURES_DIR / f"{args.features}_test.npy")

    best = None
    for c in args.cs:
        oof = cross_validate(x, y, folds, c)
        f1, f1_bal, per_fold = scores(oof, y, folds)
        print(f"C={c:<5} macro F1 {f1:.4f} | balanced-assign {f1_bal:.4f} | folds {np.round(per_fold, 3)}")
        if best is None or f1 > best[1]:
            best = (c, f1, oof)

    c, _, oof = best
    print(f"\nBest C={c}. Confusion matrix (rows=true, cols=pred):")
    print(pd.DataFrame(confusion_matrix(y, oof.argmax(1)), index=CLASSES, columns=CLASSES))

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUTS_DIR / f"oof_lr_{args.features}.npy", oof)
    test_probs = fit(x, y, c).predict_proba(x_test)
    np.save(OUTPUTS_DIR / f"test_lr_{args.features}.npy", test_probs)

    for name, pred in [("argmax", test_probs.argmax(1)), ("balanced", balanced_assign(test_probs))]:
        path = SUBMISSIONS_DIR / f"lr_{args.features}_{name}.csv"
        sub = write_submission(pred, path)
        print(f"{path.name}: {sub['label'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
