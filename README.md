# Ultrasound Hierarchical Classification

A deep learning pipeline for classifying abdominal ultrasound images using a two-level hierarchical approach. Built as a capstone project.

---

## Overview

Ultrasound images are organized by anatomical structure. This pipeline first identifies the **organ** (Level 1), then classifies the specific **view or segment** within that organ (Level 2). Each level trains a separate model, and Level 2 models are only built for organs that have meaningful subclasses.

**Level 1 — Organ classifier (9 classes)**
`Ao` · `CBD` · `GB` · `Kidney` · `LAo` · `LIVC` · `Liver` · `PANC` · `Spleen`

**Level 2 — Subtype classifiers**
- Kidney: `LKlong` · `LKtran` · `RKlong` · `RKtran`
- Liver: `Lseg1,3` · `Lseg2` · `Lseg4,6` · `Lseg4a` · `Lseg4b` · `Lseg7,8` · `Lseg7,8I`

---

## Dataset

- **Total images:** 2,518 real ultrasound scans
- **Format:** Grayscale PNG, cropped to the ultrasound cone
- **Structure:** Mixed — some organs have subclass folders, some are flat

```
hierarchy_data/
├── Ao_108_cropped/          ← flat (images directly inside)
├── CBD_104_cropped/
├── Kidney/
│   ├── LKlong_130_cropped/  ← nested (subclasses)
│   ├── LKtran_110_cropped/
│   ├── RKlong_128_cropped/
│   └── RKtran_127_cropped/
├── Liver/
│   ├── Lseg1,3_156_cropped/
│   ├── Lseg2_146_cropped/
│   └── ...
└── ...
```

The pipeline auto-detects flat vs nested layouts — no manual configuration needed when adding new data.

---

## Model Architecture

- **Backbone:** EfficientNet-B2 (ImageNet pretrained, ~8M parameters)
- **Attention:** CBAM (Convolutional Block Attention Module) after the last feature block
- **Head:** BatchNorm → Dropout → Linear
- **Loss:** Focal Loss with label smoothing + inverse-frequency class weights
- **Optimizer:** AdamW with Cosine Annealing LR schedule
- **Augmentation:** CLAHE normalization, Rayleigh noise, rib shadow simulation, flip, rotation, brightness/contrast

The same architecture is used for both Level 1 and Level 2. Only the output layer size changes.

---

## Results

| Model | Test Acc | Val Acc | Macro F1 | ECE | Best Epoch |
|-------|----------|---------|----------|-----|------------|
| Level 1 — Organ | — | 99.2% | — | — | 34 |
| Level 2 — Kidney | — | — | — | — | — |
| Level 2 — Liver | — | — | — | — | — |

*Test results will be updated after final evaluation.*

---

## Pipeline Structure

Everything runs from a single Jupyter notebook — no separate `.py` files needed.

```
ultrasound_pipeline.ipynb
│
├── Cell 1   Configuration (data path, hyperparameters, retrain control)
├── Cell 2   All library code embedded (scanner, splitter, dataset, model, trainer)
├── Cell 3   Scan data folder → build stratified splits → verify dataloaders
├── Cell 4   Training queue preview (shows skip / train / retrain status)
├── Cell 5   Train all models with auto-skip and resume support
├── Cell 6   Evaluate on test set → all report figures
├── Cell 7   Summary table → summary.csv + all_metrics.json
├── Cell 8   Display figures inline
└── Cell 9   List all saved files
```

**Auto-generated outputs per model:**

```
experiments/<run_name>/
├── best_model.pth           ← best checkpoint by val accuracy
├── metrics.csv              ← epoch-by-epoch loss, accuracy, lr
├── loss_curve.png           ← train/val loss and accuracy plot
└── config.json              ← exact hyperparameters used

report/<run_name>/
├── classification_report.txt  ← precision, recall, F1 per class
├── confusion_matrix.png        ← normalized confusion matrix
├── per_class_metrics.png       ← precision/recall/F1 bar chart
├── confidence_distribution.png ← correct vs wrong confidence
├── loss_curve.png              ← copy of training curve
└── metrics.json                ← all metrics in one file

report/
├── summary.csv              ← one row per model, all metrics
└── all_metrics.json         ← full results for all models
```

---

## Setup

**Requirements:**
```bash
pip install torch torchvision albumentations scikit-learn matplotlib tqdm pillow opencv-python
```

**Python version:** 3.12  
**GPU:** Recommended (CUDA). CPU training works but is significantly slower.

**Windows note:** `num_workers` is set to `0` in the config to avoid multiprocessing issues. This is already the default.

---

## Usage

1. Open `ultrasound_pipeline.ipynb` in Jupyter
2. Edit **Cell 1** only — set `DATA_ROOT` to your data folder path
3. Run all cells (`Kernel → Restart & Run All`)
4. Go to sleep — models train sequentially and save automatically

**To retrain a specific model** (e.g. after adjusting hyperparameters):
```python
# In Cell 1
FORCE_RETRAIN = ["level2_liver"]
```
Then re-run Cell 4 (preview) and Cell 5 (train). The other models are untouched.

**To resume after a crash:**
Just re-run. Models with existing checkpoints are skipped automatically.

---

## Key Design Decisions

**Why hierarchical?** Liver segments and kidney views are visually similar to each other but distinct from other organs. A single flat classifier would waste capacity trying to separate both levels simultaneously. The hierarchy lets each model specialize.

**Why EfficientNet-B2 over ResNet18?** Better feature richness at similar compute cost. The compound scaling handles ultrasound's spatial-frequency tradeoffs better than ResNet's fixed-depth scaling.

**Why Focal Loss?** Several classes have 80–180 images while others have 250+. Focal Loss down-weights easy well-classified examples so the model focuses on the harder minority classes rather than over-optimizing for the majority.

**Why CLAHE?** Ultrasound gain and brightness vary significantly between machines and operators. CLAHE normalizes local contrast inside the acoustic cone before training and inference, reducing machine-level domain shift without any machine metadata.

**Why drop Lseg5,6 and Lseg6 from Level 2?** With 10 and 37 images respectively, there is not enough data for a reliable train/val/test split. These images still contribute to the Liver class in Level 1.

---

## Acknowledgements

Dataset collected from clinical ultrasound examinations. Model architecture based on EfficientNet-B2 (Tan & Le, 2019) with CBAM attention (Woo et al., 2018).

---

## Author

Capstone project — Faculty of [Your Faculty], [Your University], 2026.
