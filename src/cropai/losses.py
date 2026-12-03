"""Loss functions, including the class-imbalance options."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def class_weights(targets, n_classes: int) -> torch.Tensor:
    """'Balanced' weights: N / (K * n_c). Rare classes get larger weights."""
    counts = np.bincount(targets, minlength=n_classes).astype(float)
    return torch.tensor(counts.sum() / (n_classes * np.maximum(counts, 1)), dtype=torch.float32)


class FocalLoss(nn.Module):
    """Class-weighted focal loss (Lin et al., 2017): down-weights easy, well-classified images."""

    def __init__(self, weight: torch.Tensor | None = None, gamma: float = 2.0, label_smoothing: float = 0.0):
        super().__init__()
        self.register_buffer("weight", weight)
        self.gamma, self.ls = gamma, label_smoothing

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, reduction="none", label_smoothing=self.ls)
        pt = torch.exp(-F.cross_entropy(logits, target, reduction="none"))
        loss = (1 - pt) ** self.gamma * ce
        if self.weight is not None:
            w = self.weight[target]
            return (loss * w).sum() / w.sum()
        return loss.mean()


def build_loss(kind: str, train_targets, n_classes: int, label_smoothing: float = 0.0) -> nn.Module:
    if kind == "ce":
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    if kind == "weighted_ce":
        return nn.CrossEntropyLoss(weight=class_weights(train_targets, n_classes), label_smoothing=label_smoothing)
    if kind == "focal":
        return FocalLoss(weight=class_weights(train_targets, n_classes), label_smoothing=label_smoothing)
    raise ValueError(kind)
