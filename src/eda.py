"""Quick exploratory analysis: image sizes, night (IR) ratio, sample grid.

Usage: python -m src.eda
"""

from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.config import CLASSES, OUTPUTS_DIR, SAMPLE_SUB_CSV, SEED, TEST_IMG_DIR, TRAIN_CSV, TRAIN_IMG_DIR

OUT = OUTPUTS_DIR / "eda"


def image_stats(path):
    """Return (width, height, is_night). Night shots are flash-lit and dark overall."""
    with Image.open(path) as im:
        w, h = im.size
        small = np.asarray(im.convert("L").resize((64, 48)), dtype=np.float32)
    return w, h, small.mean() < 60


def collect(df, img_dir):
    rows = [image_stats(img_dir / f"{i}.jpg") for i in tqdm(df["id"], desc=img_dir.name)]
    out = df.copy()
    out[["width", "height", "night"]] = pd.DataFrame(rows, index=df.index)
    return out


def sample_grid(train, per_class=6):
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(len(CLASSES), per_class, figsize=(per_class * 3, len(CLASSES) * 2.3))
    for r, cls in enumerate(CLASSES):
        ids = train.loc[train["label"] == cls, "id"].to_numpy()
        for c, img_id in enumerate(rng.choice(ids, per_class, replace=False)):
            ax = axes[r, c]
            ax.imshow(Image.open(TRAIN_IMG_DIR / f"{img_id}.jpg"))
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(cls, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "samples.jpg", dpi=80)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train = collect(pd.read_csv(TRAIN_CSV), TRAIN_IMG_DIR)
    test = collect(pd.read_csv(SAMPLE_SUB_CSV)[["id"]], TEST_IMG_DIR)

    print("\nTrain label counts:\n", train["label"].value_counts().to_string())
    for name, df in [("train", train), ("test", test)]:
        sizes = Counter(zip(df["width"], df["height"]))
        print(f"\n{name}: most common sizes {sizes.most_common(5)}")
        print(f"{name}: night (dark) ratio {df['night'].mean():.3f}")
    print("\nNight ratio per class (train):")
    print(train.groupby("label")["night"].mean().round(3).to_string())

    sample_grid(train)
    train.to_csv(OUT / "train_stats.csv", index=False)
    test.to_csv(OUT / "test_stats.csv", index=False)
    print(f"\nSaved figures and stats to {OUT}")


if __name__ == "__main__":
    main()
