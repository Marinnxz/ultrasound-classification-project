"""
dataset.py — Step 3 of the pipeline.

Reads splits.json and returns PyTorch DataLoaders for any level/organ.

Usage:
    from dataset import get_dataloaders

    # Level 1 — organ classifier
    loaders, meta = get_dataloaders("splits.json", level=1)

    # Level 2 — liver subtype classifier
    loaders, meta = get_dataloaders("splits.json", level=2, organ="Liver")

    # loaders["train"], loaders["val"], loaders["test"]
    # meta["class_to_idx"], meta["idx_to_class"], meta["num_classes"]
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ── Ultrasound-specific augmentations ─────────────────────────────────────

class RayleighNoise(A.ImageOnlyTransform):
    """Speckle noise inside the ultrasound cone."""
    def __init__(self, scale_range=(0.02, 0.07), p=0.5):
        super().__init__(p=p)
        self.scale_range = scale_range

    def apply(self, img, **params):
        scale = random.uniform(*self.scale_range)
        noise = np.random.rayleigh(scale, img.shape[:2]).astype(np.float32)
        out   = img.astype(np.float32) / 255.0
        out  += noise[..., None]
        return np.clip(out * 255, 0, 255).astype(np.uint8)

    def get_transform_init_args_names(self):
        return ("scale_range",)


class RibShadow(A.ImageOnlyTransform):
    """Simulates vertical shadow bands from rib interference."""
    def __init__(self, num_shadows=(1, 2), p=0.3):
        super().__init__(p=p)
        self.num_shadows = num_shadows

    def apply(self, img, **params):
        h, w  = img.shape[:2]
        out   = img.astype(np.float32)
        n     = random.randint(*self.num_shadows)
        for _ in range(n):
            x        = random.randint(int(w * 0.15), int(w * 0.85))
            width    = random.randint(4, 18)
            strength = random.uniform(0.25, 0.65)
            fade     = np.linspace(0, 1, h)[:, None]
            shadow   = np.zeros((h, w), dtype=np.float32)
            shadow[:, max(0, x - width): x + width] = strength
            shadow  *= fade
            out     -= shadow[..., None] * 255
        return np.clip(out, 0, 255).astype(np.uint8)

    def get_transform_init_args_names(self):
        return ("num_shadows",)


# ── Transform pipelines ────────────────────────────────────────────────────

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


def get_transforms(mode: str, img_size: int = 224, use_clahe: bool = True):
    """
    mode: 'train' | 'val' | 'test'
    CLAHE is applied before normalization — reduces machine-level
    brightness/contrast variation.
    """
    clahe_step = [A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0)] if use_clahe else []

    if mode == "train":
        return A.Compose([
            A.Resize(img_size, img_size),
            *clahe_step,
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=12, p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.15,
                                       contrast_limit=0.15, p=0.5),
            # Domain robustness — simulates different machines/operators
            A.MultiplicativeNoise(multiplier=(0.85, 1.15), p=0.3),
            RayleighNoise(scale_range=(0.01, 0.05), p=0.4),
            RibShadow(num_shadows=(1, 2), p=0.25),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Resize(img_size, img_size),
            *clahe_step,
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ])


# ── Dataset ────────────────────────────────────────────────────────────────

class UltrasoundDataset(Dataset):
    """
    Reads a list of [path, label_idx] pairs from splits.json.
    Converts grayscale images to 3-channel RGB (required for ImageNet backbones).
    """

    def __init__(self, samples: list, transform=None):
        """
        samples : list of [path_str, label_idx]  (directly from splits.json)
        """
        self.samples   = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]

        # Load as RGB — handles both grayscale and already-RGB images
        img = np.array(Image.open(path).convert("RGB"))

        if self.transform:
            img = self.transform(image=img)["image"]

        return img, int(label)


# ── Weighted sampler ───────────────────────────────────────────────────────

def make_weighted_sampler(samples: list) -> WeightedRandomSampler:
    """
    Inverse-frequency sampling — each class seen equally per epoch.
    Critical for your imbalanced liver classes.
    """
    from collections import Counter
    counts  = Counter(label for _, label in samples)
    weights = [1.0 / counts[label] for _, label in samples]
    return WeightedRandomSampler(
        weights,
        num_samples=len(weights),
        replacement=True
    )


# ── DataLoader factory ─────────────────────────────────────────────────────

def get_dataloaders(
    splits_path: str,
    level: int,
    organ: str = None,
    img_size: int = 224,
    batch_size: int = 16,
    num_workers: int = 0,
    use_clahe: bool = True,
    use_weighted_sampler: bool = True,
    pin_memory: bool = True,
) -> tuple[dict, dict]:
    """
    Returns (loaders, meta).

    loaders = {
        "train": DataLoader,
        "val":   DataLoader,
        "test":  DataLoader,
    }
    meta = {
        "num_classes":   int,
        "class_to_idx":  dict,
        "idx_to_class":  dict,
        "split_counts":  {"train": N, "val": N, "test": N},
    }

    Args:
        level  : 1 for organ classifier, 2 for subtype classifier
        organ  : required when level=2 (e.g. "Liver", "Kidney")
    """
    with open(splits_path) as f:
        splits = json.load(f)

    # ── Select the right split section ────────────────────────────────────
    if level == 1:
        section = splits["level1"]
    elif level == 2:
        if organ is None:
            raise ValueError("organ= is required for level=2")
        if organ not in splits["level2"]:
            available = list(splits["level2"].keys())
            raise ValueError(f"Organ '{organ}' not in splits. Available: {available}")
        section = splits["level2"][organ]
        if section.get("skipped"):
            raise ValueError(
                f"Level 2 for '{organ}' was skipped during splitting: "
                f"{section.get('reason')}"
            )
    else:
        raise ValueError("level must be 1 or 2")

    train_samples = section["train"]
    val_samples   = section["val"]
    test_samples  = section["test"]

    # ── Datasets ──────────────────────────────────────────────────────────
    train_ds = UltrasoundDataset(
        train_samples,
        transform=get_transforms("train", img_size, use_clahe)
    )
    val_ds = UltrasoundDataset(
        val_samples,
        transform=get_transforms("val", img_size, use_clahe)
    )
    test_ds = UltrasoundDataset(
        test_samples,
        transform=get_transforms("test", img_size, use_clahe)
    )

    # ── Samplers ──────────────────────────────────────────────────────────
    sampler = make_weighted_sampler(train_samples) if use_weighted_sampler else None

    # ── DataLoaders ───────────────────────────────────────────────────────
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,   # avoids BatchNorm issues with batch of 1
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    loaders = {
        "train": train_loader,
        "val":   val_loader,
        "test":  test_loader,
    }

    meta = {
        "num_classes":  len(section["class_to_idx"]),
        "class_to_idx": section["class_to_idx"],
        "idx_to_class": section["idx_to_class"],
        "split_counts": {
            "train": len(train_samples),
            "val":   len(val_samples),
            "test":  len(test_samples),
        },
    }

    return loaders, meta


# ── Quick sanity check ─────────────────────────────────────────────────────

def check_dataloaders(splits_path: str):
    """
    Loads one batch from every DataLoader and prints shapes.
    Run this before training to catch path/transform errors early.
    """
    print("\n  Sanity check — loading one batch from each split...\n")

    with open(splits_path) as f:
        splits = json.load(f)

    checks = [("Level 1", 1, None)]
    for organ, info in splits["level2"].items():
        if not info.get("skipped"):
            checks.append((f"Level 2 — {organ}", 2, organ))

    for label, level, organ in checks:
        try:
            loaders, meta = get_dataloaders(
                splits_path, level=level, organ=organ,
                batch_size=4, num_workers=0
            )
            imgs, labels = next(iter(loaders["train"]))
            print(f"  ✓  {label:<25}  "
                  f"batch shape: {list(imgs.shape)}  "
                  f"classes: {meta['num_classes']}  "
                  f"train size: {meta['split_counts']['train']}")
        except Exception as e:
            print(f"  ✗  {label:<25}  ERROR: {e}")

    print()


# ── CLI ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Step 3: verify dataloaders")
    parser.add_argument("--splits", required=True, help="Path to splits.json")
    args = parser.parse_args()

    check_dataloaders(args.splits)