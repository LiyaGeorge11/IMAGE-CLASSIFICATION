"""ResNet18 adapted for 32x32 CIFAR with a feature tap before the classifier."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


class CifarResNet18(nn.Module):
    feature_dim: int = 512

    def __init__(self, num_classes: int = 10, pretrained: bool = True):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = resnet18(weights=weights)
        # Adapt stem for 32x32 inputs: 7x7/2 + maxpool throws away too much.
        net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        net.maxpool = nn.Identity()
        net.fc = nn.Linear(self.feature_dim, num_classes)
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def forward_with_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = self.net
        x = n.conv1(x); x = n.bn1(x); x = n.relu(x); x = n.maxpool(x)
        x = n.layer1(x); x = n.layer2(x); x = n.layer3(x); x = n.layer4(x)
        x = n.avgpool(x)
        feats = torch.flatten(x, 1)
        logits = n.fc(feats)
        return logits, feats
