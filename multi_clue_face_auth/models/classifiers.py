"""
Classifier wrappers: SpatialClassifier, FreqClassifier, create_spatial_model.
Shared by training and evaluation.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn as nn

from .freq_net import FreqNet
from .f3_fad import FadFreqNet
from .f3_fad_lfs_net import FadLfsFreqNet
from .spatial_net import SpatialNet


class SpatialClassifier(nn.Module):
    """RGB branch: SpatialNet (EfficientNet/Xception) + dropout + linear classifier.

    xception_pretrained_path: used only when backbone=xception (Cadene ImageNet weights).
    """

    def __init__(
        self,
        backbone: str,
        num_classes: int,
        dropout: float = 0.3,
        xception_pretrained_path: Optional[Union[str, Path]] = None,
    ) -> None:
        super().__init__()
        self.feat = SpatialNet(backbone, xception_pretrained_path=xception_pretrained_path)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.feat.out_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.feat(x))


class FreqClassifier(nn.Module):
    """Frequency branch: dct = block-DCT map + FreqNet; f3_fad = FAD + Xception; f3_fad_lfs = dual-path FAD+LFS Xception."""

    def __init__(
        self,
        backbone: str,
        num_classes: int,
        in_channels: int = 3,
        dropout: float = 0.3,
        pretrained: bool = True,
        use_f3_fad: bool = False,
        freq_mode: str = "dct",
        image_size: int = 224,
        fad_grid_size: int = 112,
        fad_xception_pretrained: Optional[Union[str, Path]] = None,
        lfs_window_size: int = 10,
        lfs_m: int = 6,
    ) -> None:
        super().__init__()
        mode = freq_mode
        if mode == "dct" and use_f3_fad:
            mode = "f3_fad"
        self.freq_mode = mode
        if mode == "f3_fad_lfs":
            self.feat = FadLfsFreqNet(
                image_size=image_size,
                fad_grid_size=fad_grid_size,
                lfs_window_size=lfs_window_size,
                lfs_m=lfs_m,
                xception_pretrained_path=fad_xception_pretrained,
            )
        elif mode == "f3_fad":
            self.feat = FadFreqNet(
                image_size=image_size,
                fad_grid_size=fad_grid_size,
                xception_pretrained_path=fad_xception_pretrained,
            )
        else:
            self.feat = FreqNet(backbone, in_channels=in_channels, pretrained=pretrained)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.feat.out_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.feat(x))


def create_spatial_model(num_classes: int = 2, dropout: float = 0.3, variant: str = "b0") -> nn.Module:
    """EfficientNet classifier head only (b0/b4); use SpatialClassifier for Xception."""
    import torchvision.models as models

    if variant == "b4":
        from torchvision.models import EfficientNet_B4_Weights
        model = models.efficientnet_b4(weights=EfficientNet_B4_Weights.IMAGENET1K_V1)
    else:
        from torchvision.models import EfficientNet_B0_Weights
        model = models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model
