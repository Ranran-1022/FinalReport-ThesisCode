"""
FAD branch from F3-Net (ECCV 2020): full-image 2D DCT → learnable band filters → IDCT → multi-channel input to CNN.
Aligned with F3Net-main/models.py: three bands (low/mid/high), 9 output channels (3×RGB), sigma via tanh.

Input matches the spatial branch: RGB tensor with ImageNet normalization. FAD runs after denormalizing to [0,1].
Full-image DCT uses fad_grid_size (default 112), then upsamples to image_size to avoid huge DCT cost at 224³.

Optional frequency Xception init from Cadene xception-b5690688.pth (same as f3net_paper F3Net._init_xcep_fad):
load 3-channel weights, then expand first conv to 9 channels.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_nn

from ..utils.xception_pretrained import get_xcep_state_dict
from .xception_net import XceptionBackbone


def _dct_matrix(size: int) -> torch.Tensor:
    m = [
        [
            (np.sqrt(1.0 / size) if i == 0 else np.sqrt(2.0 / size)) * np.cos((j + 0.5) * np.pi * i / size)
            for j in range(size)
        ]
        for i in range(size)
    ]
    return torch.tensor(m, dtype=torch.float32)


def _generate_filter(start: float, end: float, size: int) -> list[list[float]]:
    return [[0.0 if i + j > end or i + j < start else 1.0 for j in range(size)] for i in range(size)]


def _norm_sigma(x: torch.Tensor) -> torch.Tensor:
    return torch.tanh(x)


class _FreqFilter(nn.Module):
    """Multiplicative mask in DCT domain + learnable residual (F3Net-main style)."""

    def __init__(self, size: int, band_start: float, band_end: float, use_learnable: bool = True, norm: bool = False):
        super().__init__()
        self.use_learnable = use_learnable
        self.norm = norm
        base = torch.tensor(_generate_filter(band_start, band_end, size), dtype=torch.float32)
        self.register_buffer("base", base)
        if use_learnable:
            self.learnable = nn.Parameter(torch.randn(size, size))
            nn.init.normal_(self.learnable, 0.0, 0.1)
        if norm:
            ft_num = float(torch.sum(base))
            self.register_buffer("ft_num", torch.tensor(ft_num))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_learnable:
            filt = self.base + _norm_sigma(self.learnable)
        else:
            filt = self.base
        if self.norm:
            return x * filt / self.ft_num
        return x * filt


class FADHead(nn.Module):
    """
    Frequency-aware decomposition: DCT → three band filters → IDCT → 9 channels (3 bands × 3 RGB).
    """

    def __init__(self, size: int) -> None:
        super().__init__()
        self.size = size
        D = _dct_matrix(size)
        self.register_buffer("_D", D)
        self.register_buffer("_DT", D.t())
        # Same radial-frequency intuition as F3Net-main: i+j approximates radial frequency
        low_f = _FreqFilter(size, 0, size // 2.82)
        mid_f = _FreqFilter(size, size // 2.82, size // 2)
        high_f = _FreqFilter(size, size // 2, size * 2)
        self.filters = nn.ModuleList([low_f, mid_f, high_f])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        assert h == w == self.size and c == 3, f"FADHead expects B×3×{self.size}×{self.size}, got {x.shape}"
        d, dt = self._D, self._DT
        xf = x.reshape(b * c, h, w)
        t = torch.matmul(torch.matmul(d, xf), dt)
        x_freq = t.view(b, c, h, w)
        bands: list[torch.Tensor] = []
        for flt in self.filters:
            x_pass = flt(x_freq)
            xp = x_pass.reshape(b * c, h, w)
            y = torch.matmul(torch.matmul(dt, xp), d)
            bands.append(y.view(b, c, h, w))
        return torch.cat(bands, dim=1)


def _fad_conv1_from_3ch(conv1_weight: torch.Tensor) -> nn.Conv2d:
    """Expand 3×32×3×3 conv1 to 9×32×3×3 by splitting weights across three groups (f3net_paper._init_xcep_fad)."""
    new = nn.Conv2d(9, 32, kernel_size=3, stride=2, padding=0, bias=False)
    with torch.no_grad():
        w = conv1_weight
        for i in range(3):
            new.weight.data[:, i * 3 : (i + 1) * 3, :, :] = w / 3.0
    return new


class FadFreqNet(nn.Module):
    """
    FAD head + Xception backbone (first conv 9 channels from splitting 3-channel pretrained weights; F3Net init_xcep_FAD).
    Outputs global-pooled features (B, 2048).

    If xception_pretrained_path exists, load ImageNet 3-channel Xception then expand conv1;
    otherwise random-init backbone then apply the 9-channel split.
    """

    def __init__(
        self,
        image_size: int = 224,
        fad_grid_size: int = 112,
        xception_pretrained_path: Optional[Union[str, Path]] = None,
    ) -> None:
        super().__init__()
        self.image_size = int(image_size)
        self.fad_grid_size = int(fad_grid_size)
        self.fad = FADHead(self.fad_grid_size)
        self.backbone = XceptionBackbone()
        loaded_pretrained = False
        if xception_pretrained_path is not None:
            p = Path(xception_pretrained_path).expanduser()
            if p.is_file():
                state_dict = get_xcep_state_dict(p)
                self.backbone.load_state_dict(state_dict, strict=False)
                loaded_pretrained = True
            else:
                print(f"[FadFreqNet] warning: fad_xception_pretrained path missing, skip load: {p}")
        conv1_w = self.backbone.conv1.weight.data
        self.backbone.conv1 = _fad_conv1_from_3ch(conv1_w)
        self.out_dim = self.backbone.out_dim
        self._loaded_xception_pretrained = loaded_pretrained
        # Match spatial ToTensor+Normalize; FAD on physical [0,1] RGB is more stable
        self.register_buffer(
            "imagenet_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: ImageNet-normalized RGB
        x01 = x * self.imagenet_std + self.imagenet_mean
        x01 = x01.clamp(0.0, 1.0)
        g = self.fad_grid_size
        if x01.shape[-1] != g or x01.shape[-2] != g:
            x01 = F_nn.interpolate(x01, size=(g, g), mode="bilinear", align_corners=False)
        x_fad = self.fad(x01)
        if x_fad.shape[-1] != self.image_size or x_fad.shape[-2] != self.image_size:
            x_fad = F_nn.interpolate(
                x_fad, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False
            )
        return self.backbone(x_fad)
