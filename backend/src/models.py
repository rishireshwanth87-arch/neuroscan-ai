"""Model definitions and fine-tuning controls for NeuroScan AI."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

from .config import CLASSES


class SimpleCNN(nn.Module):
    """Compact 4-block CNN baseline for 224x224 MRI classification."""

    def __init__(self, num_classes: int = len(CLASSES), dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2),
            ),
            nn.Sequential(
                nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2),
            ),
            nn.Sequential(
                nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2),
            ),
            nn.Sequential(
                nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2),
            ),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    @property
    def gradcam_target_layer(self) -> nn.Module:
        return self.features[3][2]  # Final ReLU/Conv block before AdaptiveAvgPool

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_resnet18(
    num_classes: int = len(CLASSES),
    pretrained: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    """Build ResNet18 transfer-learning model with custom classification head."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def get_target_layer(model: nn.Module, arch: str, layer: str = "layer4") -> nn.Module:
    """Return the Grad-CAM target layer for the given architecture and stage."""
    if arch == "simple_cnn":
        if layer == "layer3":
            return model.features[2][0]
        if layer == "layer4":
            return model.features[3][0]
        raise ValueError(f"Unsupported layer '{layer}' for simple_cnn. Use 'layer3' or 'layer4'.")
    if arch == "resnet18":
        if layer == "layer3":
            return model.layer3[-1]
        if layer == "layer4":
            return model.layer4[-1]
        raise ValueError(f"Unsupported layer '{layer}' for resnet18. Use 'layer3' or 'layer4'.")
    raise ValueError(f"Unsupported architecture: {arch}")


def build_model(arch: str, num_classes: int = len(CLASSES), pretrained: bool = True) -> nn.Module:
    """Factory for supported NeuroScan architectures."""
    if arch == "simple_cnn":
        return SimpleCNN(num_classes=num_classes)
    if arch == "resnet18":
        return build_resnet18(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"Unsupported architecture: {arch}")


def set_resnet_trainable_stage(model: nn.Module, stage: str) -> None:
    """Configure frozen vs fine-tuned layers for 2-stage ResNet18 transfer learning."""
    if stage == "head":
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith("fc.")
    elif stage == "finetune":
        # Unfreeze layer3, layer4, and fc while keeping early edges frozen for 4 GB VRAM efficiency & stability
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith(("layer3.", "layer4.", "fc."))
    elif stage == "all":
        for param in model.parameters():
            param.requires_grad = True
    else:
        raise ValueError(f"Unknown stage: {stage}")
