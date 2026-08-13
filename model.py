"""
model.py — Two architectures, mirroring the "two methods" structure of the
Monte Carlo decay project (baseline vs. more sophisticated method).

1. SimpleCNN      — a small from-scratch CNN. Establishes a baseline and
                     shows how far raw pixels + a shallow net get you.
2. TransferModel  — MobileNetV2 pretrained on ImageNet, fine-tuned on the
                     fish-disease classes. This is the approach actually used
                     in published aquaculture disease-detection literature,
                     since labeled fish-disease datasets are typically small
                     (hundreds to low thousands of images per class), which
                     favors transfer learning over training from scratch.
"""

import torch
import torch.nn as nn
from torchvision import models


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),                                    # 224 -> 112
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),                                    # 112 -> 56
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),                                    # 56 -> 28
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d((7, 7)),                        # -> 7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


class TransferModel(nn.Module):
    """MobileNetV2 backbone with a replaced classification head.

    Exposes `self.backbone.features` so a Grad-CAM hook can be attached to
    the last convolutional block (see gradcam.py).
    """

    def __init__(self, num_classes: int, freeze_backbone: bool = True):
        super().__init__()
        self.backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)

        if freeze_backbone:
            for param in self.backbone.features.parameters():
                param.requires_grad = False

        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x):
        return self.backbone(x)

    def unfreeze_last_n_blocks(self, n: int = 2):
        """Optional fine-tuning step: unfreeze the last n feature blocks
        after the classification head has already converged, to squeeze out
        extra accuracy (a classic transfer-learning two-stage recipe)."""
        blocks = list(self.backbone.features.children())
        for block in blocks[-n:]:
            for param in block.parameters():
                param.requires_grad = True


def build_model(name: str, num_classes: int):
    if name == "simple_cnn":
        return SimpleCNN(num_classes)
    elif name == "transfer":
        return TransferModel(num_classes)
    else:
        raise ValueError(f"Unknown model name: {name}")
