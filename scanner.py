"""
scanner.py — Step 1 of the pipeline.

Walks raw_data/ and produces registry.json — the source of truth
for every other step.

Auto-detects two folder layouts:
  NESTED  raw_data/liver/Lseg4a/*.png   → Level 1 class=liver, Level 2 class=Lseg4a
  FLAT    raw_data/aorta/*.png          → Level 1 class=aorta, no Level 2

Run:
  python scanner.py --data_root data/raw_data
  python scanner.py --data_root data/raw_data --out registry.json
"""

import os
import json
import argparse
from pathlib import Path
from collections import defaultdict


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif"}


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def collect_images(folder: Path) -> list[Path]:
    """All images directly inside folder (non-recursive)."""
    return [p for p in folder.iterdir() if p.is_file() and is_image(p)]


def scan(data_root: str) -> dict:
    """
    Walks data_root and returns the registry dict.

    Registry structure:
    {
      "data_root": "data/raw_data",
      "organs": {
        "liver": {
          "has_subclasses": true,
          "level2_classes": {
            "Lseg4a": {
              "path": "data/raw_data/liver/Lseg4a",
              "n_images": 87
            },
            ...
          },
          "total_images": 643
        },
        "aorta": {
          "has_subclasses": false,
          "level2_classes": {},
          "path": "data/raw_data/aorta",
          "total_images": 210
        }
      }
    }
    """
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"data_root not found: {root}")

    registry = {
        "data_root": str(root),
        "organs": {}
    }

    # Each direct subfolder of data_root is an organ
    organ_dirs = sorted([d for d in root.iterdir() if d.is_dir()])

    if not organ_dirs:
        raise RuntimeError(f"No subfolders found in {root}. "
                           "Expected at least one organ folder.")

    for organ_dir in organ_dirs:
        organ_name = organ_dir.name

        # Look for subfolders inside this organ folder
        subfolders = sorted([d for d in organ_dir.iterdir() if d.is_dir()])

        # Images sitting directly in the organ folder
        direct_images = collect_images(organ_dir)

        if subfolders:
            # NESTED layout — subfolders are Level 2 classes
            level2 = {}
            total = 0

            for sub in subfolders:
                imgs = collect_images(sub)

                # Also check one more level deep (e.g. raw_data/liver/group/Lseg4a/)
                deep_subfolders = sorted([d for d in sub.iterdir() if d.is_dir()])
                if deep_subfolders and not imgs:
                    # Sub is a grouping folder, not a class — go one level deeper
                    for deep in deep_subfolders:
                        deep_imgs = collect_images(deep)
                        if deep_imgs:
                            level2[deep.name] = {
                                "path": str(deep),
                                "n_images": len(deep_imgs)
                            }
                            total += len(deep_imgs)
                else:
                    if imgs:
                        level2[sub.name] = {
                            "path": str(sub),
                            "n_images": len(imgs)
                        }
                        total += len(imgs)

            # Direct images in the organ folder also count for Level 1
            total += len(direct_images)

            # Only mark as having subclasses if we found at least 2
            has_subclasses = len(level2) >= 2

            registry["organs"][organ_name] = {
                "has_subclasses": has_subclasses,
                "level2_classes": level2 if has_subclasses else {},
                "total_images": total,
            }

            if not has_subclasses and level2:
                # Only 1 subfolder found — treat as flat
                registry["organs"][organ_name]["path"] = str(organ_dir)

        else:
            # FLAT layout — images directly inside organ folder
            registry["organs"][organ_name] = {
                "has_subclasses": False,
                "level2_classes": {},
                "path": str(organ_dir),
                "total_images": len(direct_images),
            }

    return registry


def print_registry(registry: dict):
    """Human-readable summary — useful to verify before training."""
    print(f"\n{'═'*55}")
    print(f"  Registry — {registry['data_root']}")
    print(f"{'═'*55}")

    organs = registry["organs"]
    total_images = sum(o["total_images"] for o in organs.values())

    for organ, info in sorted(organs.items()):
        marker = "+" if info["has_subclasses"] else "·"
        print(f"\n  {marker} {organ:<20}  {info['total_images']:>5} images")

        if info["has_subclasses"]:
            for cls, cinfo in sorted(info["level2_classes"].items()):
                n = cinfo["n_images"]
                bar = "▪" * min(20, max(1, int(20 * n / 300)))
                flag = "  ⚠ tiny" if n < 60 else ""
                print(f"      {cls:<22} {n:>4}  {bar}{flag}")

    print(f"\n{'─'*55}")
    print(f"  Total organs : {len(organs)}")
    print(f"  With Level 2 : {sum(1 for o in organs.values() if o['has_subclasses'])}")
    print(f"  Total images : {total_images}")
    print(f"{'═'*55}\n")


def save_registry(registry: dict, out_path: str):
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(registry, f, indent=2)
    print(f"  Registry saved → {out}")


def load_registry(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


# ── CLI ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 1: scan raw_data folder")
    parser.add_argument("--data_root", required=True,
                        help="Path to your raw_data folder")
    parser.add_argument("--out", default="registry.json",
                        help="Output path for registry.json (default: registry.json)")
    args = parser.parse_args()

    print(f"\nScanning: {args.data_root} ...")
    registry = scan(args.data_root)
    print_registry(registry)
    save_registry(registry, args.out)