"""Pretrained CNN architectures (ShuffleNet and ResNet-18) for binary RP classification."""
from __future__ import annotations

from torch import nn
from torchvision import models


def build_model(model_name: str) -> nn.Module:
    """Load an ImageNet-pretrained CNN and replace the final head for 2-class OSA prediction.

    Note: torchvision provides ShuffleNetV2 x1.0 (`shufflenet_v2_x1_0`), which serves as
    the modern PyTorch equivalent of the original ShuffleNet v1 architecture in the paper.
    """
    name = model_name.lower()
    if name == "shufflenet":
        model = models.shufflenet_v2_x1_0(weights=models.ShuffleNet_V2_X1_0_Weights.DEFAULT)
        model.fc = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(model.fc.in_features, 2))
        return model
    if name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(model.fc.in_features, 2))
        return model
    raise ValueError(f"Unsupported model '{model_name}'. Choose 'shufflenet' or 'resnet18'.")
