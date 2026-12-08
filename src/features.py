"""Extract frozen embeddings from a pretrained timm backbone.

Saves data/features/<name>_{train,test}.npy (L2-normalised, row order = CSV order).
Embeddings are used to group images by camera (make_folds.py) and for the
linear-probe baseline (baseline.py).

Usage: python -m src.features --model vit_base_patch14_dinov2.lvd142m --size 252 336
"""

import argparse

from src.config import FEATURES_DIR, SAMPLE_SUB_CSV, TEST_IMG_DIR, TRAIN_CSV, TRAIN_IMG_DIR, get_device  # noqa: I001 (sets HF_HOME first)

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms as T
from tqdm import tqdm

from src.dataset import CameraTrapDataset


def build_model(name: str, size):
    model = timm.create_model(name, pretrained=True, num_classes=0, img_size=tuple(size))
    cfg = model.pretrained_cfg
    tf = T.Compose([
        T.Resize(tuple(size), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(cfg["mean"], cfg["std"]),
    ])
    return model, tf


@torch.no_grad()
def embed(model, loader, device, hflip_tta: bool):
    out = []
    for x, _ in tqdm(loader, leave=False):
        x = x.to(device)
        f = model(x)
        if hflip_tta:
            f = f + model(torch.flip(x, dims=[3]))
        out.append(F.normalize(f.float(), dim=1).cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="vit_base_patch14_dinov2.lvd142m")
    ap.add_argument("--size", type=int, nargs=2, default=[252, 336], help="height width")
    ap.add_argument("--name", default=None, help="output file prefix (default: model name)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--no-tta", action="store_true")
    args = ap.parse_args()

    device = get_device()
    model, tf = build_model(args.model, args.size)
    model.eval().to(device)
    name = args.name or args.model.split(".")[0]
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)

    for split, csv, img_dir in [("train", TRAIN_CSV, TRAIN_IMG_DIR), ("test", SAMPLE_SUB_CSV, TEST_IMG_DIR)]:
        ids = pd.read_csv(csv)["id"]
        loader = DataLoader(CameraTrapDataset(ids, img_dir, transform=tf), batch_size=args.batch_size, num_workers=4)
        feats = embed(model, loader, device, hflip_tta=not args.no_tta)
        np.save(FEATURES_DIR / f"{name}_{split}.npy", feats)
        print(f"{split}: {feats.shape} -> {FEATURES_DIR / f'{name}_{split}.npy'}")


if __name__ == "__main__":
    main()
