"""
data.py — Dataset loading and synthetic demo-data generation.

Two modes are supported:

1. REAL DATA MODE
   Point --data-dir to a folder organized as:
       data/
         healthy/*.jpg
         aeromonas_hydrophila/*.jpg     (e.g. hemorrhagic septicemia, fin/skin lesions)
         saprolegnia/*.jpg              (fungal, cotton-like growths)
         ich_white_spot/*.jpg           (Ichthyophthirius multifiliis)
         ... one subfolder per class
   This is the standard torchvision.datasets.ImageFolder layout, so any
   Kaggle fish-disease dataset that follows this convention works directly.

2. SYNTHETIC DEMO MODE (--demo)
   No real images are required. We procedurally generate simple images of a
   fish-like ellipse on a water-colored background, and optionally paint on
   lesion-like artifacts (dark blotches, white spots, red streaks) that stand
   in for real disease symptoms. This lets the full pipeline (training,
   evaluation, Grad-CAM) run end-to-end for development and demonstration
   purposes before real images are available. Accuracy on synthetic data is
   NOT meaningful biologically — it only validates that the code runs.
"""

import os
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import Dataset
from torchvision import transforms, datasets

IMAGE_SIZE = 224

# Class definitions used for the synthetic demo. Real datasets can define
# any class set, as long as it's reflected in the folder names.
DEMO_CLASSES = [
    "healthy",
    "aeromonas_hydrophila",   # hemorrhagic septicemia: red streaks / skin hemorrhage
    "saprolegnia",            # fungal: white/gray cottony patches
    "ich_white_spot",         # parasitic: small discrete white spots
]


def get_transforms(train: bool):
    if train:
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                  std=[0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                              std=[0.229, 0.224, 0.225]),
    ])


def _draw_fish(draw: ImageDraw.ImageDraw, w: int, h: int, body_color):
    """Draw a very simple fish silhouette (ellipse body + triangular tail)."""
    cx, cy = w // 2, h // 2
    body_w, body_h = int(w * 0.55), int(h * 0.30)
    draw.ellipse(
        [cx - body_w // 2, cy - body_h // 2, cx + body_w // 2, cy + body_h // 2],
        fill=body_color,
    )
    tail = [
        (cx - body_w // 2, cy),
        (cx - body_w // 2 - int(w * 0.12), cy - int(h * 0.10)),
        (cx - body_w // 2 - int(w * 0.12), cy + int(h * 0.10)),
    ]
    draw.polygon(tail, fill=body_color)
    # eye
    eye_x, eye_y = cx + body_w // 4, cy - body_h // 6
    draw.ellipse([eye_x - 4, eye_y - 4, eye_x + 4, eye_y + 4], fill=(20, 20, 20))
    return cx, cy, body_w, body_h


def _synthetic_image(label: str, rng: random.Random) -> Image.Image:
    w, h = IMAGE_SIZE, IMAGE_SIZE
    water = (rng.randint(20, 60), rng.randint(90, 140), rng.randint(120, 170))
    img = Image.new("RGB", (w, h), water)
    draw = ImageDraw.Draw(img)

    body_color = (rng.randint(140, 190), rng.randint(150, 190), rng.randint(160, 200))
    cx, cy, bw, bh = _draw_fish(draw, w, h, body_color)

    if label == "healthy":
        pass  # no lesions

    elif label == "aeromonas_hydrophila":
        # hemorrhagic streaks / reddened patches on the body and fin base
        for _ in range(rng.randint(3, 6)):
            x = cx + rng.randint(-bw // 3, bw // 3)
            y = cy + rng.randint(-bh // 3, bh // 3)
            r = rng.randint(4, 10)
            draw.ellipse([x - r, y - r, x + r, y + r],
                         fill=(rng.randint(150, 210), rng.randint(0, 30), rng.randint(0, 30)))

    elif label == "saprolegnia":
        # cottony white-gray fungal patches
        for _ in range(rng.randint(2, 4)):
            x = cx + rng.randint(-bw // 3, bw // 3)
            y = cy + rng.randint(-bh // 3, bh // 3)
            r = rng.randint(8, 16)
            draw.ellipse([x - r, y - r, x + r, y + r],
                         fill=(230, 230, 225))

    elif label == "ich_white_spot":
        # many small discrete white dots
        for _ in range(rng.randint(15, 30)):
            x = cx + rng.randint(-bw // 2, bw // 2)
            y = cy + rng.randint(-bh // 2, bh // 2)
            r = rng.randint(1, 3)
            draw.ellipse([x - r, y - r, x + r, y + r], fill=(245, 245, 245))

    return img


class SyntheticFishDataset(Dataset):
    """Procedurally generated demo dataset. See module docstring."""

    def __init__(self, n_per_class: int = 150, train: bool = True, seed: int = 42):
        self.classes = DEMO_CLASSES
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.n_per_class = n_per_class
        self.train = train
        # separate seed offset so train/val/test don't overlap exactly
        self.seed = seed + (0 if train else 10_000)
        self.transform = get_transforms(train)
        self.samples = [
            (label, i) for label in self.classes for i in range(n_per_class)
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        label, i = self.samples[idx]
        rng = random.Random(self.seed + hash(label) % 10_000 + i)
        img = _synthetic_image(label, rng)
        img = self.transform(img)
        return img, self.class_to_idx[label]


def build_datasets(data_dir: str = None, demo: bool = False, demo_n: int = 150):
    """
    Returns (train_ds, val_ds, class_names).

    If demo=True, ignores data_dir and generates synthetic data.
    Otherwise expects data_dir in ImageFolder layout and does an 80/20 split.
    """
    if demo or data_dir is None:
        train_ds = SyntheticFishDataset(n_per_class=demo_n, train=True)
        val_ds = SyntheticFishDataset(n_per_class=max(20, demo_n // 5), train=False)
        return train_ds, val_ds, train_ds.classes

    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Data directory {data_dir} not found. Use --demo to run without real data."
        )

    full_train = datasets.ImageFolder(data_dir, transform=get_transforms(train=True))
    full_val = datasets.ImageFolder(data_dir, transform=get_transforms(train=False))

    n = len(full_train)
    idx = list(range(n))
    random.Random(42).shuffle(idx)
    split = int(0.8 * n)
    train_idx, val_idx = idx[:split], idx[split:]

    train_ds = torch.utils.data.Subset(full_train, train_idx)
    val_ds = torch.utils.data.Subset(full_val, val_idx)
    return train_ds, val_ds, full_train.classes
