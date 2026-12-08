"""Datasets and transforms.

Split files are written once by scripts/prepare_splits.py and then read here, so
every experiment uses exactly the same images.

  data/splits/plantvillage.csv  one row per leaf image; the same split holds for
                                the color, grayscale and segmented versions
  data/splits/plantdoc.csv      field images; split is "fewshot" or "test"
"""
from __future__ import annotations

import csv

import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision import transforms as T

from .utils import DATA_ROOT, SPLIT_DIR

ImageFile.LOAD_TRUNCATED_IMAGES = True  # a few PlantDoc files are truncated

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_SIZE = 224

PV_VARIANTS = ("color", "grayscale", "segmented")


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def eval_transform(grayscale: bool = False, norm=(IMAGENET_MEAN, IMAGENET_STD)):
    # Squash to 224x224 instead of center-cropping: field photos are not
    # square and a center crop can cut away the diseased leaf.
    # grayscale=True turns field photos gray (3 equal channels, like the
    # PlantVillage grayscale copies) for testing the grayscale-trained model.
    # norm: (mean, std) of the backbone's pre-training (model.norm_stats).
    return T.Compose([
        *([T.Grayscale(num_output_channels=3)] if grayscale else []),
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(*norm),
    ])


def train_transform(aug: str = "basic", norm=(IMAGENET_MEAN, IMAGENET_STD)):
    if aug == "basic":
        ops = [
            T.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
            T.RandomHorizontalFlip(),
        ]
    elif aug == "strong":
        # Aimed at the lab->field differences: framing/scale, lighting,
        # colour cast, focus, orientation.
        ops = [
            T.RandomResizedCrop(IMG_SIZE, scale=(0.3, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(30),
            T.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.4, hue=0.05),
            T.RandomApply([T.GaussianBlur(9, sigma=(0.1, 3.0))], p=0.3),
            T.RandomGrayscale(p=0.05),
        ]
    else:
        raise ValueError(f"unknown aug: {aug}")
    return T.Compose(ops + [T.ToTensor(), T.Normalize(*norm)])


class ImageListDataset(Dataset):
    """(relative path, label) pairs -> (tensor, label, index)."""

    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        rel_path, label = self.items[i]
        img = Image.open(DATA_ROOT / rel_path).convert("RGB")
        return self.transform(img), label, i

    @property
    def labels(self):
        return [label for _, label in self.items]


def plantvillage_items(split: str, variant: str = "color", split_file: str = "plantvillage.csv"):
    """split_file="plantvillage_leaf.csv" uses the split where all photos of one
    physical leaf share a split (scripts/prepare_leaf_split.py)."""
    assert variant in PV_VARIANTS, variant
    rows = read_csv(SPLIT_DIR / split_file)
    return [(r[f"path_{variant}"], int(r["label"])) for r in rows
            if r["split"] == split and r[f"path_{variant}"]]


def plantdoc_items(split: str = "test", shots: int | None = None, seed: int = 0):
    """split="test": held-out field images used for every evaluation.
    split="fewshot": `shots` images per class drawn from the 20-image pool.
    Which images are drawn depends on `seed`, so repeating a run with other
    seeds also varies the few-shot sample; for one seed the sets are nested
    (the 5-shot set is inside the 10-shot set)."""
    rows = read_csv(SPLIT_DIR / "plantdoc.csv")
    rows = [r for r in rows if r["split"] == split]
    if shots is not None:
        # Seed-dependent choice of pool ranks (0..19); the same in every class.
        perm = torch.randperm(20, generator=torch.Generator().manual_seed(seed)).tolist()
        chosen = set(perm[:shots])
        rows = [r for r in rows if int(r["fewshot_rank"]) in chosen]
    return [(r["path"], int(r["label"])) for r in rows]


def make_loader(items, transform, batch_size, shuffle, num_workers):
    return torch.utils.data.DataLoader(
        ImageListDataset(items, transform),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
