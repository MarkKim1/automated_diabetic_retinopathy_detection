"""
Model definitions for DR classification.
Model 1: Baseline CNN (from scratch)
Model 2: ResNet-50 (transfer learning)
Model 3: DenseNet-121 (transfer learning)
"""

import torch
import torch.nn as nn
import torchvision.models as models


class BaselineCNN(nn.Module):
    """
    4-block CNN built from scratch.
    Conv2d → BatchNorm → ReLU → MaxPool, repeated 4 times.
    """

    def __init__(self, num_classes=5, dropout=0.5):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1: 3 → 32
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 2: 32 → 64
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 3: 64 → 128
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 4: 128 → 256
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def get_resnet50(num_classes=5, pretrained=True):
    """ResNet-50 with pretrained ImageNet weights, modified final layer."""
    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    model = models.resnet50(weights=weights)
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.fc.in_features, num_classes),
    )
    return model


def get_densenet121(num_classes=5, pretrained=True):
    """DenseNet-121 with pretrained ImageNet weights, modified classifier."""
    weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
    model = models.densenet121(weights=weights)
    model.classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.classifier.in_features, num_classes),
    )
    return model


def freeze_backbone(model):
    """Freeze all parameters except the final classifier layer."""
    for param in model.parameters():
        param.requires_grad = False
    # Unfreeze classifier
    if hasattr(model, 'fc'):
        for param in model.fc.parameters():
            param.requires_grad = True
    elif hasattr(model, 'classifier'):
        for param in model.classifier.parameters():
            param.requires_grad = True


def unfreeze_all(model):
    """Unfreeze all parameters for fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True
