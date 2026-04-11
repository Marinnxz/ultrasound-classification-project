import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

"""
trainer.py — Step 5 of the pipeline.

Handles the full training loop for one model (Level 1 or any Level 2).
Every run saves:
  experiments/<run_name>/
    best_model.pth          — best checkpoint by val accuracy
    metrics.csv             — epoch-by-epoch loss + accuracy
    config.json             — exact settings used
    loss_curve.png          — auto-generated for report

Usage:
    from trainer import train

    train(
        run_name  = "level1_organ",
        level     = 1,
        splits_path = "splits.json",
    )
"""

import json
import csv
import time
import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

from dataset import get_dataloaders
from model import build_model, FocalLoss, compute_class_weights


# ── Default config ─────────────────────────────────────────────────────────
# Override any key by passing config={...} to train()

DEFAULTS = {
    "epochs":           60,
    "lr":               3e-4,
    "weight_decay":     1e-3,
    "batch_size":       16,
    "img_size":         224,
    "dropout":          0.4,
    "focal_gamma":      2.0,
    "label_smoothing":  0.10,
    "use_clahe":        True,
    "early_stop":       15,     # stop if val_acc doesn't improve for N epochs
    "target_val_acc":   0.99,   # stop early once val_acc reaches this
    "num_workers":      0,      # keep 0 on Windows
}


# ── Metrics tracker ────────────────────────────────────────────────────────

class RunTracker:
    """Creates experiment folder, writes CSV, saves best model."""

    def __init__(self, run_name: str, config: dict, experiments_dir="experiments"):
        self.run_name  = run_name
        self.run_dir   = Path(experiments_dir) / run_name
        self.run_dir.mkdir(parents=True, exist_ok=True)

        # Save config
        with open(self.run_dir / "config.json", "w") as f:
            json.dump(config, f, indent=2, default=str)

        # Open metrics CSV
        self.csv_path = self.run_dir / "metrics.csv"
        self._csv_f   = open(self.csv_path, "w", newline="")
        self._writer  = csv.writer(self._csv_f)
        self._writer.writerow(["epoch", "train_loss", "val_loss",
                                "train_acc", "val_acc", "lr", "epoch_sec"])

        self.history      = {"train_loss": [], "val_loss": [],
                             "train_acc":  [], "val_acc":  []}
        self.best_val_acc = 0.0
        self.best_epoch   = 0
        self._t_start     = time.time()
        self._total_epochs = config.get("epochs", 60)

        print(f"\n  Run: {run_name}")
        print(f"  Dir: {self.run_dir}")
        print(f"  Started: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}")
        if not HAS_TQDM:
            print("  (pip install tqdm for batch progress bars)")
        print()

    def log(self, epoch, train_loss, val_loss, train_acc, val_acc, lr, secs):
        self._writer.writerow([epoch, f"{train_loss:.6f}", f"{val_loss:.6f}",
                                f"{train_acc:.4f}", f"{val_acc:.4f}",
                                f"{lr:.2e}", f"{secs:.1f}"])
        self._csv_f.flush()

        for k, v in [("train_loss", train_loss), ("val_loss", val_loss),
                     ("train_acc",  train_acc),  ("val_acc",  val_acc)]:
            self.history[k].append(v)

        marker = ""
        if val_acc > self.best_val_acc:
            self.best_val_acc = val_acc
            self.best_epoch   = epoch
            marker = "  ✓ best"

        # ETA: average seconds per epoch so far × remaining epochs
        elapsed_total = time.time() - self._t_start
        avg_secs      = elapsed_total / epoch
        remaining     = self._total_epochs - epoch
        eta_secs      = avg_secs * remaining
        if eta_secs >= 3600:
            eta_str = f"{eta_secs/3600:.1f}h"
        elif eta_secs >= 60:
            eta_str = f"{eta_secs/60:.0f}m"
        else:
            eta_str = f"{eta_secs:.0f}s"

        finish_at = datetime.datetime.now() + datetime.timedelta(seconds=eta_secs)
        finish_str = finish_at.strftime("%H:%M")

        print(f"  ep {epoch:>3}/{self._total_epochs} | "
              f"loss {train_loss:.4f}/{val_loss:.4f} | "
              f"acc {train_acc*100:.1f}%/{val_acc*100:.1f}% | "
              f"lr {lr:.1e} | {secs:.0f}s/ep | "
              f"ETA {eta_str} ({finish_str}){marker}")

    def save_model(self, model, epoch, val_acc, meta):
        if val_acc >= self.best_val_acc:
            torch.save({
                "epoch":           epoch,
                "val_acc":         val_acc,
                "model_state":     model.state_dict(),
                "class_to_idx":    meta["class_to_idx"],
                "idx_to_class":    meta["idx_to_class"],
                "num_classes":     meta["num_classes"],
            }, self.run_dir / "best_model.pth")

    def save_curve(self):
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            epochs = range(1, len(self.history["train_loss"]) + 1)
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
            fig.suptitle(self.run_name, fontsize=12)

            ax1.plot(epochs, self.history["train_loss"], label="train", color="#1D9E75")
            ax1.plot(epochs, self.history["val_loss"],   label="val",   color="#D85A30")
            ax1.set_title("Loss")
            ax1.set_xlabel("Epoch")
            ax1.legend(); ax1.grid(alpha=0.3)

            tr = [a * 100 for a in self.history["train_acc"]]
            va = [a * 100 for a in self.history["val_acc"]]
            ax2.plot(epochs, tr, label="train", color="#1D9E75")
            ax2.plot(epochs, va, label="val",   color="#D85A30")
            ax2.axhline(max(va), color="#D85A30", linestyle="--", alpha=0.5,
                        label=f"best {max(va):.1f}%")
            ax2.set_title("Accuracy (%)")
            ax2.set_xlabel("Epoch")
            ax2.legend(); ax2.grid(alpha=0.3)

            plt.tight_layout()
            path = self.run_dir / "loss_curve.png"
            plt.savefig(path, dpi=150, bbox_inches="tight")
            plt.close()
            print(f"\n  Loss curve → {path}")
        except ImportError:
            print("  (matplotlib not found — skipping loss curve)")

    def close(self, total_secs):
        self._csv_f.close()
        self.save_curve()
        print(f"\n  Done. Best val acc: {self.best_val_acc*100:.2f}%  "
              f"(epoch {self.best_epoch})  "
              f"total: {total_secs/60:.1f} min")
        print(f"  Artifacts → {self.run_dir}\n")


# ── One epoch ─────────────────────────────────────────────────────────────

def _run_epoch(model, loader, criterion, optimizer, device, training: bool,
               desc: str = ""):
    model.train() if training else model.eval()
    total_loss = correct = total = 0

    if HAS_TQDM:
        bar = tqdm(loader, desc=desc, leave=False,
                   bar_format="    {l_bar}{bar:25}{r_bar}")
    else:
        bar = loader

    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for imgs, labels in bar:
            imgs, labels = imgs.to(device), labels.to(device)

            if training:
                optimizer.zero_grad()

            logits = model(imgs)
            loss   = criterion(logits, labels)

            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            correct    += (logits.argmax(1) == labels).sum().item()
            total      += imgs.size(0)

            if HAS_TQDM:
                bar.set_postfix(loss=f"{loss.item():.4f}",
                                acc=f"{correct/total*100:.1f}%")

    return total_loss / total, correct / total


# ── Main train function ────────────────────────────────────────────────────

def train(run_name: str,
          level: int,
          splits_path: str = "splits.json",
          organ: str = None,
          config: dict = None,
          experiments_dir: str = "experiments"):
    """
    Train one model and save all artifacts.

    Args:
        run_name     : unique name, e.g. "level1_organ" or "level2_liver"
        level        : 1 or 2
        splits_path  : path to splits.json
        organ        : required when level=2, e.g. "Liver", "Kidney"
        config       : dict of hyperparameter overrides (see DEFAULTS)
        experiments_dir : where to save results
    """

    # Merge config
    cfg = {**DEFAULTS, **(config or {})}
    cfg["run_name"]    = run_name
    cfg["level"]       = level
    cfg["organ"]       = organ
    cfg["splits_path"] = splits_path

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg["device"] = str(device)
    print(f"\n  Device: {device}")

    # ── Data ──────────────────────────────────────────────────────────────
    loaders, meta = get_dataloaders(
        splits_path,
        level=level,
        organ=organ,
        img_size=cfg["img_size"],
        batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"],
        use_clahe=cfg["use_clahe"],
    )

    print(f"  Classes ({meta['num_classes']}): {list(meta['class_to_idx'].keys())}")
    counts = meta["split_counts"]
    print(f"  Split — train: {counts['train']}  val: {counts['val']}  test: {counts['test']}")

    # ── Model ─────────────────────────────────────────────────────────────
    model = build_model(
        num_classes=meta["num_classes"],
        dropout=cfg["dropout"],
    ).to(device)

    # ── Loss ──────────────────────────────────────────────────────────────
    weights   = compute_class_weights(
        loaders["train"].dataset.samples,
        meta["num_classes"],
        device=str(device),
    )
    criterion = FocalLoss(
        gamma=cfg["focal_gamma"],
        label_smoothing=cfg["label_smoothing"],
        weight=weights,
    )
    val_criterion = nn.CrossEntropyLoss()   # unweighted for clean val reporting

    # ── Optimizer + scheduler ─────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg["epochs"], eta_min=1e-6)

    # ── Tracker ───────────────────────────────────────────────────────────
    tracker    = RunTracker(run_name, cfg, experiments_dir)
    no_improve = 0
    t_start    = time.time()

    # ── Loop ──────────────────────────────────────────────────────────────
    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()

        train_loss, train_acc = _run_epoch(
            model, loaders["train"], criterion, optimizer, device,
            training=True, desc=f"ep {epoch:>3} train")
        val_loss, val_acc = _run_epoch(
            model, loaders["val"], val_criterion, None, device,
            training=False, desc=f"ep {epoch:>3} val  ")

        lr = optimizer.param_groups[0]["lr"]
        tracker.log(epoch, train_loss, val_loss, train_acc, val_acc, lr,
                    time.time() - t0)
        tracker.save_model(model, epoch, val_acc, meta)

        scheduler.step()

        # Stop if val accuracy hits the target threshold
        if val_acc >= cfg["target_val_acc"]:
            print(f"\n  Target val acc {cfg['target_val_acc']*100:.0f}% "
                  f"reached at epoch {epoch} — stopping.")
            break

        # Early stopping — no improvement for N epochs
        if epoch == tracker.best_epoch:
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg["early_stop"]:
                print(f"\n  Early stop at epoch {epoch} "
                      f"(no improvement for {cfg['early_stop']} epochs)")
                break

    tracker.close(time.time() - t_start)
    return tracker.best_val_acc


# ── CLI ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Step 5: train one model")
    parser.add_argument("--run_name",   required=True)
    parser.add_argument("--level",      type=int, required=True, choices=[1, 2])
    parser.add_argument("--splits",     default="splits.json")
    parser.add_argument("--organ",      default=None,
                        help="Required for level 2, e.g. Liver or Kidney")
    parser.add_argument("--epochs",     type=int,   default=None)
    parser.add_argument("--lr",         type=float, default=None)
    parser.add_argument("--batch_size", type=int,   default=None)
    parser.add_argument("--dropout",       type=float, default=None)
    parser.add_argument("--target_val_acc", type=float, default=None,
                        help="Stop when val acc reaches this (default 0.99)")
    args = parser.parse_args()

    # Build config overrides from CLI args
    overrides = {k: v for k, v in vars(args).items()
                 if k in DEFAULTS and v is not None}

    train(
        run_name=args.run_name,
        level=args.level,
        splits_path=args.splits,
        organ=args.organ,
        config=overrides,
    )