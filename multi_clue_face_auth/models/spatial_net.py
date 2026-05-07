"""
Spatial branch: torchvision EfficientNet or Xception (see HongguLiu/Deepfake-Detection).
Outputs (B, out_dim) features for fusion or classification heads.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn as nn
import torchvision.models as models

from .xception_net import XceptionBackbone


def _get_torchvision_efficientnet(backbone: str, pretrained: bool = True):
    """Return EfficientNet backbone without classifier. pretrained=False for from-scratch (e.g. non-RGB inputs)."""
    if backbone == "efficientnet_b4":
        from torchvision.models import EfficientNet_B4_Weights
        weights = EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.efficientnet_b4(weights=weights)
    else:
        from torchvision.models import EfficientNet_B0_Weights
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.efficientnet_b0(weights=weights)
    in_features = m.classifier[1].in_features
    m.classifier = nn.Identity()
    m.out_dim = in_features
    return m


class SpatialNet(nn.Module):
    """
    Spatial feature extractor.
    backbone: efficientnet_b0, efficientnet_b4, xception.
    xception_pretrained_path: path to Cadene xception-b5690688.pth when backbone=xception.
    forward returns (B, out_dim) feature vectors.
    """

    def __init__(
        self,
        backbone: str = "efficientnet_b0",
        xception_pretrained_path: Optional[Union[str, Path]] = None,
    ) -> None:
        super().__init__()
        if backbone == "xception":
            self.backbone = XceptionBackbone(pretrained_path=xception_pretrained_path)
            self.out_dim = self.backbone.out_dim
        else:
            self.backbone = _get_torchvision_efficientnet(backbone)
            self.out_dim = self.backbone.out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

