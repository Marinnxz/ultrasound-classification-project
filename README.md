# ultrasound-classification-project
# Ultrasound Image Classification & Validation

## Project Overview
This project focuses on developing a robust deep learning system for:

1. **20-class ultrasound image classification**
2. **Automated validation of image usability**
3. **Robustness testing on low-quality or out-of-distribution ultrasound images**

The current baseline model is based on **ResNet18**.

---

## Objectives
- Build a reliable classifier for 20 ultrasound classes
- Improve robustness under small-data conditions
- Develop validation logic for:
  - noisy images
  - poor-quality scans
  - none-class / reject cases

---

## Current Status
### Completed
- Baseline **ResNet18 20-class classifier**
- Training / validation / test pipeline
- Confusion matrix visualization
- Wrong-prediction visualization
- Unlabeled validation inference and folder-based sorting

### In Progress
- GitHub collaboration setup
- Metadata CSV unification
- Ultrasound-specific data augmentation
- Validation threshold / rejection logic

---

## Dataset Constraint
The dataset is relatively small:
- approximately **40–240 images per class**

This creates a risk of:
- overfitting
- unstable performance in low-sample classes
- sensitivity to domain shift

---

## Planned Augmentation
To improve generalization, the team plans to implement:

- rib shadow simulation
- speckle / probe noise simulation
- mild blur
- mild elastic deformation
- brightness / contrast variation

---

## Repository Structure
```text
src/         -> training and inference scripts
notebooks/   -> experiments and visualization
data/        -> metadata and sample images only
docs/        -> reports and notes
outputs/     -> generated results (ignored in Git)
experiments/ -> experiment tracking
