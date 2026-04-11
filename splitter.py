"""
splitter.py — Step 2 of the pipeline.

Reads registry.json and produces splits.json — train/val/test paths
for every Level 1 class and every Level 2 model.

Rules:
  - Level 1: ALL images under each organ folder (including subfolders)
             pooled into one class per organ. Tiny subclasses still
             contribute images here — they just won't have their own
             Level 2 model.
  - Level 2: Only subclasses with >= min_samples images get their own
             class. Others are silently excluded from Level 2 training
             (but their images still appear in Level 1).
  - Split:   Stratified 70/15/15. For classes with very few samples,
             guarantees at least 1 image in val and 1 in test.

Run:
  python splitter.py --registry registry.json
  python splitter.py --registry registry.json --min_samples 80 --seed 42
"""

import json
import random
import argparse
from pathlib import Path
from collections import defaultdict


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}


# ── helpers ────────────────────────────────────────────────────────────────

def is_image(p: Path) -> bool:
    return p.suffix.lower() in IMAGE_EXTENSIONS


def collect_images_recursive(folder: Path) -> list[str]:
    """All images inside folder and all its subfolders."""
    return [str(p) for p in folder.rglob("*") if p.is_file() and is_image(p)]


def collect_images_direct(folder: Path) -> list[str]:
    """Only images directly inside folder (no recursion)."""
    return [str(p) for p in folder.iterdir() if p.is_file() and is_image(p)]


def stratified_split(paths: list[str], train_frac: float, val_frac: float,
                     seed: int) -> tuple[list, list, list]:
    """
    Splits a list of image paths into train / val / test.
    Guarantees at least 1 sample in val and test for tiny classes.
    """
    rng = random.Random(seed)
    items = paths.copy()
    rng.shuffle(items)
    n = len(items)

    if n < 3:
        # Too tiny to split — put everything in train
        return items, [], []

    n_test = max(1, int(n * (1 - train_frac - val_frac)))
    n_val  = max(1, int(n * val_frac))
    n_train = n - n_val - n_test

    if n_train < 1:
        n_train = 1
        n_val   = max(1, (n - n_train) // 2)
        n_test  = n - n_train - n_val

    return items[:n_train], items[n_train:n_train + n_val], items[n_train + n_val:]


# ── main split logic ───────────────────────────────────────────────────────

def build_splits(registry: dict,
                 min_samples: int = 80,
                 train_frac: float = 0.70,
                 val_frac: float = 0.15,
                 seed: int = 42) -> dict:
    """
    Returns the splits dict:

    {
      "config": { ... },
      "level1": {
        "class_to_idx": { "Liver": 0, "Kidney": 1, ... },
        "train": [ ["path/img.png", 0], ... ],
        "val":   [ ... ],
        "test":  [ ... ]
      },
      "level2": {
        "Liver": {
          "class_to_idx": { "Lseg1,3_156_cropped": 0, ... },
          "dropped": ["Lseg5,6_10_cropped", "Lseg6_37_cropped"],
          "train": [ ["path/img.png", 0], ... ],
          "val":   [ ... ],
          "test":  [ ... ]
        },
        "Kidney": { ... }
      }
    }
    """
    organs = registry["organs"]

    splits = {
        "config": {
            "min_samples_level2": min_samples,
            "train_frac": train_frac,
            "val_frac": val_frac,
            "test_frac": round(1 - train_frac - val_frac, 4),
            "seed": seed,
        },
        "level1": {},
        "level2": {},
    }

    # ── LEVEL 1 ────────────────────────────────────────────────────────────
    # One class per organ. Pool ALL images recursively (includes tiny subclasses).

    l1_by_class: dict[str, list[str]] = {}

    for organ_name, info in sorted(organs.items()):
        if info["has_subclasses"]:
            # Pull images from every subfolder listed in registry
            all_paths = []
            for cls_info in info["level2_classes"].values():
                all_paths += collect_images_direct(Path(cls_info["path"]))

            # Also grab any images sitting directly in the organ folder
            # (edge case: some images not in any subfolder)
            organ_root = Path(list(info["level2_classes"].values())[0]["path"]).parent
            all_paths += collect_images_direct(organ_root)

            # For organs with tiny subclasses that were excluded from Level 2,
            # we still need their images at Level 1.
            # Easiest: just collect everything recursively from the organ folder.
            all_paths = collect_images_recursive(organ_root)
        else:
            all_paths = collect_images_direct(Path(info["path"]))

        l1_by_class[organ_name] = all_paths

    # Build class_to_idx sorted alphabetically for reproducibility
    l1_classes = sorted(l1_by_class.keys())
    l1_class_to_idx = {c: i for i, c in enumerate(l1_classes)}

    l1_train, l1_val, l1_test = [], [], []

    for cls in l1_classes:
        paths = l1_by_class[cls]
        idx = l1_class_to_idx[cls]
        tr, va, te = stratified_split(paths, train_frac, val_frac, seed)
        l1_train += [[p, idx] for p in tr]
        l1_val   += [[p, idx] for p in va]
        l1_test  += [[p, idx] for p in te]

    splits["level1"] = {
        "class_to_idx": l1_class_to_idx,
        "idx_to_class": {str(v): k for k, v in l1_class_to_idx.items()},
        "train": l1_train,
        "val":   l1_val,
        "test":  l1_test,
    }

    # ── LEVEL 2 ────────────────────────────────────────────────────────────
    # One model per organ that has subclasses.
    # Drop subclasses below min_samples threshold.

    for organ_name, info in sorted(organs.items()):
        if not info["has_subclasses"]:
            continue

        kept    = {}
        dropped = []

        for cls_name, cls_info in info["level2_classes"].items():
            if cls_info["n_images"] >= min_samples:
                kept[cls_name] = cls_info
            else:
                dropped.append(cls_name)

        if len(kept) < 2:
            # After dropping, fewer than 2 classes remain — skip Level 2
            splits["level2"][organ_name] = {
                "skipped": True,
                "reason": f"Fewer than 2 classes remain after min_samples={min_samples} filter",
                "dropped": dropped,
            }
            continue

        l2_classes = sorted(kept.keys())
        l2_class_to_idx = {c: i for i, c in enumerate(l2_classes)}

        l2_train, l2_val, l2_test = [], [], []

        for cls_name in l2_classes:
            paths = collect_images_direct(Path(kept[cls_name]["path"]))
            idx = l2_class_to_idx[cls_name]
            tr, va, te = stratified_split(paths, train_frac, val_frac, seed)
            l2_train += [[p, idx] for p in tr]
            l2_val   += [[p, idx] for p in va]
            l2_test  += [[p, idx] for p in te]

        splits["level2"][organ_name] = {
            "skipped": False,
            "class_to_idx": l2_class_to_idx,
            "idx_to_class": {str(v): k for k, v in l2_class_to_idx.items()},
            "dropped": dropped,
            "train": l2_train,
            "val":   l2_val,
            "test":  l2_test,
        }

    return splits


# ── print summary ──────────────────────────────────────────────────────────

def print_splits(splits: dict):
    cfg = splits["config"]
    print(f"\n{'═'*55}")
    print(f"  Splits  —  {cfg['train_frac']}/{cfg['val_frac']}/{cfg['test_frac']}  "
          f"(seed {cfg['seed']})")
    print(f"{'═'*55}")

    # Level 1
    l1 = splits["level1"]
    print(f"\n  LEVEL 1 — organ classifier")
    print(f"  {'Class':<30} {'idx':>4}  train / val / test")
    print(f"  {'─'*52}")

    # Count per class
    def count_by_class(pairs, idx_to_class):
        counts = defaultdict(int)
        for _, idx in pairs:
            counts[idx] += 1
        return counts

    tr_c = count_by_class(l1["train"], l1["idx_to_class"])
    va_c = count_by_class(l1["val"],   l1["idx_to_class"])
    te_c = count_by_class(l1["test"],  l1["idx_to_class"])

    for cls, idx in sorted(l1["class_to_idx"].items(), key=lambda x: x[1]):
        print(f"  {cls:<30} {idx:>4}  "
              f"{tr_c[idx]:>5} / {va_c[idx]:>4} / {te_c[idx]:>4}")

    print(f"  {'─'*52}")
    print(f"  {'TOTAL':<30}       "
          f"{len(l1['train']):>5} / {len(l1['val']):>4} / {len(l1['test']):>4}")

    # Level 2
    print(f"\n  LEVEL 2 — subtype classifiers")
    for organ, info in sorted(splits["level2"].items()):
        if info.get("skipped"):
            print(f"\n  {organ} — SKIPPED ({info['reason']})")
            continue

        print(f"\n  {organ}  (dropped: {info['dropped'] or 'none'})")
        print(f"  {'Class':<30} {'idx':>4}  train / val / test")
        print(f"  {'─'*52}")

        tr_c = count_by_class(info["train"], info["idx_to_class"])
        va_c = count_by_class(info["val"],   info["idx_to_class"])
        te_c = count_by_class(info["test"],  info["idx_to_class"])

        for cls, idx in sorted(info["class_to_idx"].items(), key=lambda x: x[1]):
            print(f"  {cls:<30} {idx:>4}  "
                  f"{tr_c[idx]:>5} / {va_c[idx]:>4} / {te_c[idx]:>4}")

        print(f"  {'─'*52}")
        print(f"  {'TOTAL':<30}       "
              f"{len(info['train']):>5} / {len(info['val']):>4} / {len(info['test']):>4}")

    print(f"\n{'═'*55}\n")


# ── save / load ────────────────────────────────────────────────────────────

def save_splits(splits: dict, out_path: str):
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(splits, f, indent=2)
    print(f"  Splits saved → {out}")


def load_splits(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


# ── CLI ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 2: build train/val/test splits")
    parser.add_argument("--registry",    required=True, help="Path to registry.json")
    parser.add_argument("--out",         default="splits.json")
    parser.add_argument("--min_samples", type=int,   default=80,
                        help="Min images for a Level 2 class (default: 80)")
    parser.add_argument("--train_frac",  type=float, default=0.70)
    parser.add_argument("--val_frac",    type=float, default=0.15)
    parser.add_argument("--seed",        type=int,   default=42)
    args = parser.parse_args()

    from scanner import load_registry
    registry = load_registry(args.registry)

    splits = build_splits(
        registry,
        min_samples=args.min_samples,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        seed=args.seed,
    )

    print_splits(splits)
    save_splits(splits, args.out)
