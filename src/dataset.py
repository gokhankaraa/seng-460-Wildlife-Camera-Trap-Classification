"""Image dataset shared by feature extraction, training and inference."""

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from src.config import BANNER_CROP_PX


def load_image(path: Path, crop_banner: bool = True) -> Image.Image:
    img = Image.open(path).convert("RGB")
    if crop_banner and BANNER_CROP_PX > 0:
        w, h = img.size
        img = img.crop((0, 0, w, h - BANNER_CROP_PX))
    return img


class CameraTrapDataset(Dataset):
    def __init__(self, ids, img_dir: Path, labels=None, transform=None, crop_banner: bool = True):
        self.ids = list(ids)
        self.img_dir = Path(img_dir)
        self.labels = None if labels is None else list(labels)
        self.transform = transform
        self.crop_banner = crop_banner

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img = load_image(self.img_dir / f"{self.ids[i]}.jpg", self.crop_banner)
        if self.transform is not None:
            img = self.transform(img)
        label = -1 if self.labels is None else self.labels[i]
        return img, torch.tensor(label, dtype=torch.long)
