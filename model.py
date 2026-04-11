import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

"""
model.py — Step 4 of the pipeline.

Builds the classifier used for both Level 1 and Level 2 models.
The number of output classes is passed in — same architecture works for all.

Components:
  - EfficientNet-B2 backbone (ImageNet pretrained)
  - CBAM attention after the last feature block
  - Dropout + Linear classifier head
  - FocalLoss with label smoothing
  - Class weights for imbalanced training

Usage:
    from model import build_model, FocalLoss, compute_class_weights

    model = build_model(num_classes=9)
    criterion = FocalLoss(num_classes=9, gamma=2.0, label_smoothing=0.1)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from collections import Counter


# ── CBAM ──────────────────────────────────────────────────────────────────

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(mid, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return x * self.sigmoid(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv    = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        mx, _ = x.max(dim=1, keepdim=True)
        return x * self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention()

    def forward(self, x):
        return self.spatial(self.channel(x))


# ── Model ──────────────────────────────────────────────────────────────────

class UltrasoundClassifier(nn.Module):
    """
    EfficientNet-B2 + CBAM + classifier head.

    Args:
        num_classes : number of output classes (set per level/organ)
        dropout     : dropout before final linear (0.4 default, raise for tiny data)
        pretrained  : use ImageNet weights
    """

    def __init__(self, num_classes: int, dropout: float = 0.4, pretrained: bool = True):
        super().__init__()

        weights = tvm.EfficientNet_B2_Weights.IMAGENET1K_V1 if pretrained else None
        base    = tvm.efficientnet_b2(weights=weights)

        self.features = base.features          # output: (B, 1408, H, W)
        self.pool     = nn.AdaptiveAvgPool2d(1)
        self.cbam     = CBAM(1408)

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.BatchNorm1d(1408),
            nn.Dropout(p=dropout),
            nn.Linear(1408, num_classes),
        )

    def forward(self, x):
        x = self.features(x)   # (B, 1408, 7, 7)
        x = self.cbam(x)       # attention
        x = self.pool(x)       # (B, 1408, 1, 1)
        x = self.classifier(x) # (B, num_classes)
        return x


def build_model(num_classes: int, dropout: float = 0.4,
                pretrained: bool = True) -> UltrasoundClassifier:
    return UltrasoundClassifier(num_classes=num_classes,
                                dropout=dropout,
                                pretrained=pretrained)


# ── Focal Loss ─────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Focal loss + label smoothing + optional per-class weights.

    focal_gamma     : 0 = standard CE, 2.0 = default, higher = focus more on hard examples
    label_smoothing : 0.1 recommended for noisy ultrasound labels
    weight          : per-class tensor from compute_class_weights()
    """

    def __init__(self, gamma: float = 2.0, label_smoothing: float = 0.1,
                 weight: torch.Tensor = None):
        super().__init__()
        self.gamma          = gamma
        self.label_smoothing = label_smoothing
        self.weight         = weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.size(1)

        # Smooth targets
        with torch.no_grad():
            smooth = torch.full_like(logits, self.label_smoothing / (num_classes - 1))
            smooth.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)

        log_p = F.log_softmax(logits, dim=1)
        p     = log_p.exp()

        # Focal weight: down-weight easy (high confidence correct) examples
        pt            = (p * smooth).sum(dim=1)
        focal_weight  = (1 - pt) ** self.gamma

        loss = -(smooth * log_p).sum(dim=1) * focal_weight

        if self.weight is not None:
            loss = loss * self.weight[targets]

        return loss.mean()


# ── Class weights ──────────────────────────────────────────────────────────

def compute_class_weights(samples: list, num_classes: int,
                          device: str = "cpu") -> torch.Tensor:
    """
    Inverse-frequency class weights for FocalLoss.

    samples : list of [path, label_idx] from splits.json
    Returns : tensor of shape (num_classes,)
    """
    counts  = Counter(int(label) for _, label in samples)
    weights = torch.zeros(num_classes)

    for idx in range(num_classes):
        weights[idx] = 1.0 / (counts.get(idx, 1))

    # Normalize so weights sum to num_classes
    weights = weights / weights.sum() * num_classes
    return weights.to(device)


# ── Sanity check ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    for num_classes, label in [(9, "Level 1"), (4, "Level 2 Kidney"), (7, "Level 2 Liver")]:
        model  = build_model(num_classes=num_classes)
        dummy  = torch.randn(2, 3, 224, 224)
        output = model(dummy)
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  ✓  {label:<20}  output: {list(output.shape)}  "
              f"params: {params/1e6:.1f}M")

    print()
    print("  FocalLoss check:")
    criterion = FocalLoss(gamma=2.0, label_smoothing=0.1)
    logits  = torch.randn(8, 9)
    targets = torch.randint(0, 9, (8,))
    loss    = criterion(logits, targets)
    print(f"  ✓  loss value: {loss.item():.4f}")