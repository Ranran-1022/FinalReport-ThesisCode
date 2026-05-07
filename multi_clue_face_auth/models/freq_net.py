from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

from .spatial_net import _get_torchvision_efficientnet
from .xception_net import XceptionBackbone


def _adapt_resnet_conv1(resnet: nn.Module, in_channels: int) -> None:
    """将 conv1 改为 in_channels 通道。3ch 用原权重，1ch 用 RGB 平均，4ch 用前 3ch 权重+第 4ch 零初始化。"""
    conv1: nn.Conv2d = resnet.conv1  # type: ignore
    new_conv = nn.Conv2d(
        in_channels=in_channels,
        out_channels=conv1.out_channels,
        kernel_size=conv1.kernel_size,
        stride=conv1.stride,
        padding=conv1.padding,
        bias=conv1.bias is not None,
    )
    with torch.no_grad():
        if in_channels == 3 and conv1.weight.shape[1] == 3:
            new_conv.weight.copy_(conv1.weight)
            if new_conv.bias is not None:
                new_conv.bias.copy_(conv1.bias)
        elif in_channels == 1 and conv1.weight.shape[1] == 3:
            new_conv.weight.copy_(conv1.weight.mean(dim=1, keepdim=True))
            if new_conv.bias is not None:
                nn.init.zeros_(new_conv.bias)
        elif in_channels == 4:
            new_conv.weight[:, :3].copy_(conv1.weight)
            nn.init.zeros_(new_conv.weight[:, 3:4])
            if new_conv.bias is not None:
                new_conv.bias.copy_(conv1.bias)
        else:
            nn.init.kaiming_normal_(new_conv.weight, mode="fan_out", nonlinearity="relu")
            if new_conv.bias is not None:
                nn.init.zeros_(new_conv.bias)
    resnet.conv1 = new_conv  # type: ignore


def _get_resnet(backbone: str, pretrained: bool = True):
    """返回 ResNet，pretrained=False 时从零训练（频域与 ImageNet 分布差异大）。"""
    weights = None if not pretrained else (
        models.ResNet18_Weights.IMAGENET1K_V1 if backbone == "resnet18"
        else models.ResNet34_Weights.IMAGENET1K_V1
    )
    if backbone == "resnet18":
        return models.resnet18(weights=weights)
    if backbone == "resnet34":
        return models.resnet34(weights=weights)
    raise ValueError(f"FreqNet supports resnet18/resnet34, got {backbone}")


class FreqNet(nn.Module):
    """
    频域 backbone：输入为 DCT/频域表示（3ch block、4ch block_highpass 或 1ch gray）。
    支持 efficientnet_b0/b4、xception（3ch）、resnet18/34（1ch/4ch 需适配）。
    """
    def __init__(self, backbone: str = "resnet18", in_channels: int = 1, pretrained: bool = True) -> None:
        super().__init__()
        self._adapter_4to3 = None
        if backbone in ("efficientnet_b0", "efficientnet_b4"):
            if in_channels == 4:
                self._adapter_4to3 = nn.Conv2d(4, 3, 1)
                in_channels = 3
            elif in_channels != 3:
                raise ValueError("EfficientNet 需要 3 或 4 通道输入（block 或 block_highpass）")
            net = _get_torchvision_efficientnet(backbone, pretrained=pretrained)
            self.backbone = net
            self.out_dim = net.out_dim
        elif backbone == "xception":
            if in_channels == 4:
                self._adapter_4to3 = nn.Conv2d(4, 3, 1)
                in_channels = 3
            elif in_channels != 3:
                raise ValueError("Xception 需要 3 或 4 通道输入")
            net = XceptionBackbone()
            self.backbone = net
            self.out_dim = net.out_dim
        else:
            net = _get_resnet(backbone, pretrained=pretrained)
            _adapt_resnet_conv1(net, in_channels)
            self.backbone = net
            self.out_dim = net.fc.in_features
            net.fc = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._adapter_4to3 is not None:
            x = self._adapter_4to3(x)
        return self.backbone(x)

