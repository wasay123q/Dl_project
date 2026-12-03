"""The three architectures compared in the project."""
from __future__ import annotations

import torch.nn as nn
from torchvision import models


def conv_block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2))


class CustomCNN(nn.Module):
    """Baseline trained from scratch: 5 VGG-style blocks (32-64-128-256-256 channels),
    global average pooling, dropout, linear classifier. About 2.4M parameters."""

    def __init__(self, num_classes: int, dropout: float = 0.3):
        super().__init__()
        chans = [3, 32, 64, 128, 256, 256]
        self.features = nn.Sequential(*[conv_block(a, b) for a, b in zip(chans, chans[1:])])
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout),
                                        nn.Linear(chans[-1], num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(name: str, num_classes: int, pretrained: bool = True):
    """Returns (model, backbone, head). The head is the part that is new for our classes."""
    if name == "cnn":
        m = CustomCNN(num_classes)
    elif name == "mobilenet_v3":
        w = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        m = models.mobilenet_v3_large(weights=w)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
    elif name == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.efficientnet_b0(weights=w)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    else:
        raise ValueError(name)
    return m, m.features, m.classifier


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
