"""Manifest loading, image Dataset, transforms and DataLoaders."""
from __future__ import annotations

import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from .config import MANIFEST, MEAN, PROJECT, STD, TrainConfig
from .losses import class_weights

Image.MAX_IMAGE_PIXELS = None


class ManifestDataset(Dataset):
    def __init__(self, paths, targets, transform, decode_size: int):
        self.paths, self.targets, self.transform, self.decode_size = paths, targets, transform, decode_size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            # JPEG draft mode decodes large phone photos at 1/2..1/8 scale: much faster, same content
            im.draft("RGB", (self.decode_size, self.decode_size))
            im = ImageOps.exif_transpose(im).convert("RGB")
        return self.transform(im), self.targets[i]


def build_transforms(img_size: int, aug: str):
    """Returns (train_transform, eval_transform)."""
    norm = [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    evaluate = transforms.Compose([
        transforms.Resize(int(round(img_size * 1.14))),  # shorter side; aspect ratio kept
        transforms.CenterCrop(img_size), *norm])
    if aug == "none":
        return evaluate, evaluate
    if aug == "light":
        train = [transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
                 transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
                 transforms.RandomRotation(15),
                 transforms.ColorJitter(0.2, 0.2, 0.15, 0.02), *norm]
    elif aug == "strong":
        train = [transforms.RandomResizedCrop(img_size, scale=(0.4, 1.0)),
                 transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
                 transforms.RandomRotation(30),
                 transforms.ColorJitter(0.3, 0.3, 0.25, 0.03),
                 transforms.RandomApply([transforms.GaussianBlur(5, (0.1, 1.5))], p=0.2),
                 *norm, transforms.RandomErasing(p=0.25, scale=(0.02, 0.15))]
    else:
        raise ValueError(aug)
    # hue jitter stays small on purpose: yellowing / browning are disease symptoms
    return transforms.Compose(train), evaluate


def read_manifest(crop: str | None = None) -> pd.DataFrame:
    m = pd.read_csv(MANIFEST, keep_default_na=False)
    m = m[m.action == "keep"]
    return m[m.crop == crop] if crop else m


def load_split(crop: str, split: str, smoke: bool = False):
    """Returns (absolute paths, integer targets, sorted class list) for one crop and split."""
    m = read_manifest(crop)
    classes = sorted(m.label.unique())
    sub = m[m.split == split]
    if smoke:
        sub = sub.groupby("label").head(8)
    paths = [str(PROJECT / p) for p in sub.final_path]
    targets = [classes.index(lab) for lab in sub.label]
    return paths, targets, classes


def make_loaders(cfg: TrainConfig, device: torch.device):
    """Train and val DataLoaders for a resolved config. Returns (train_dl, val_dl, classes, train_targets)."""
    tr_paths, tr_y, classes = load_split(cfg.crop, "train", cfg.smoke)
    va_paths, va_y, _ = load_split(cfg.crop, "val", cfg.smoke)
    train_tf, eval_tf = build_transforms(cfg.img_size, cfg.aug)
    decode = int(cfg.img_size * 1.5)
    train_ds = ManifestDataset(tr_paths, tr_y, train_tf, decode)
    val_ds = ManifestDataset(va_paths, va_y, eval_tf, decode)

    sampler = None
    if cfg.sampler == "balanced":
        w = class_weights(tr_y, len(classes)).numpy()[tr_y]
        sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), len(tr_y), replacement=True,
                                        generator=torch.Generator().manual_seed(cfg.seed))
    kw = dict(num_workers=cfg.workers, pin_memory=device.type == "cuda", persistent_workers=cfg.workers > 0)
    train_dl = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=sampler is None, sampler=sampler,
                          drop_last=len(train_ds) > cfg.batch_size,
                          generator=torch.Generator().manual_seed(cfg.seed), **kw)
    val_dl = DataLoader(val_ds, batch_size=cfg.batch_size * 2, shuffle=False, **kw)
    return train_dl, val_dl, classes, tr_y


def eval_loader(crop: str, split: str, img_size: int, workers: int = 4, batch_size: int = 64):
    paths, y, classes = load_split(crop, split)
    _, eval_tf = build_transforms(img_size, "none")
    ds = ManifestDataset(paths, y, eval_tf, int(img_size * 1.5))
    return DataLoader(ds, batch_size=batch_size, num_workers=workers), classes


def denormalize(x: torch.Tensor) -> torch.Tensor:
    """(C,H,W) normalised tensor -> (H,W,C) in [0,1], for showing images."""
    mean, std = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)
    return (x * std + mean).clamp(0, 1).permute(1, 2, 0)
