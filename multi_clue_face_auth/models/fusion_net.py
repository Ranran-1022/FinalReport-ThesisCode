from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn as nn

from .freq_net import FreqNet
from .f3_fad import FadFreqNet
from .spatial_net import SpatialNet


class AttentionFusionNet(nn.Module):
    """
    Semantic-enhanced dual-stream fusion with self-attention over [spatial, freq] tokens.

    - Use fs and ff as two tokens for self-attention (true cross-modal interaction; single-token would collapse to identity).
    - Optional semantic scalar (e.g. CLIP score) concatenated before MLP head.
    """

    def __init__(
        self,
        spatial_backbone: str = "efficientnet_b0",
        freq_backbone: str = "resnet18",
        freq_in_channels: int = 1,
        embed_dim: int = 256,
        num_heads: int = 4,
        num_classes: int = 2,
        use_semantic: bool = False,
        freq_pretrained: bool = True,
        use_f3_fad: bool = False,
        image_size: int = 224,
        fad_grid_size: int = 112,
        fad_xception_pretrained: Optional[Union[str, Path]] = None,
    ) -> None:
        super().__init__()
        self.use_semantic = use_semantic

        self.spatial = SpatialNet(spatial_backbone)
        if use_f3_fad:
            self.freq = FadFreqNet(
                image_size=image_size,
                fad_grid_size=fad_grid_size,
                xception_pretrained_path=fad_xception_pretrained,
            )
        else:
            self.freq = FreqNet(freq_backbone, in_channels=freq_in_channels, pretrained=freq_pretrained)

        self.proj_s = nn.Linear(self.spatial.out_dim, embed_dim)
        self.proj_f = nn.Linear(self.freq.out_dim, embed_dim)

        # Self-attention on two tokens [fs, ff] (sequence length 2)
        self.self_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)

        in_dim = embed_dim * 3 + (1 if use_semantic else 0)  # fs, attn_fused, ff
        self.head = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x_spatial: torch.Tensor, x_freq: torch.Tensor, semantic: torch.Tensor | None = None) -> torch.Tensor:
        fs = self.proj_s(self.spatial(x_spatial))  # (B, D)
        ff = self.proj_f(self.freq(x_freq))        # (B, D)

        # Stack fs, ff as two tokens for cross-modal self-attention
        tokens = torch.stack([fs, ff], dim=1)  # (B, 2, D)
        attn_out, _ = self.self_attn(tokens, tokens, tokens, need_weights=False)  # (B, 2, D)
        attn_out = self.norm(attn_out)
        attn_fused = attn_out.mean(dim=1)  # (B, D) fused representation

        z = torch.cat([fs, attn_fused, ff], dim=1)
        if self.use_semantic:
            if semantic is None:
                semantic = torch.zeros((z.shape[0], 1), device=z.device, dtype=z.dtype)
            if semantic.ndim == 1:
                semantic = semantic.unsqueeze(1)
            z = torch.cat([z, semantic.to(dtype=z.dtype, device=z.device)], dim=1)

        return self.head(z)


class AttentionFusionHead(nn.Module):
    """
    Fusion head only: pooled features (B, D_s), (B, D_f) from shared SpatialClassifier/FreqClassifier encoders,
    avoiding a second full backbone inside AttentionFusionNet (which would double spatial+frequency forwards).
    """

    def __init__(
        self,
        spatial_dim: int,
        freq_dim: int,
        embed_dim: int = 256,
        num_heads: int = 4,
        num_classes: int = 2,
        use_semantic: bool = False,
    ) -> None:
        super().__init__()
        self.use_semantic = use_semantic
        self.proj_s = nn.Linear(spatial_dim, embed_dim)
        self.proj_f = nn.Linear(freq_dim, embed_dim)
        self.self_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        in_dim = embed_dim * 3 + (1 if use_semantic else 0)
        self.head = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, feat_spatial: torch.Tensor, feat_freq: torch.Tensor, semantic: torch.Tensor | None = None) -> torch.Tensor:
        fs = self.proj_s(feat_spatial)
        ff = self.proj_f(feat_freq)
        tokens = torch.stack([fs, ff], dim=1)
        attn_out, _ = self.self_attn(tokens, tokens, tokens, need_weights=False)
        attn_out = self.norm(attn_out)
        attn_fused = attn_out.mean(dim=1)
        z = torch.cat([fs, attn_fused, ff], dim=1)
        if self.use_semantic:
            if semantic is None:
                semantic = torch.zeros((z.shape[0], 1), device=z.device, dtype=z.dtype)
            if semantic.ndim == 1:
                semantic = semantic.unsqueeze(1)
            z = torch.cat([z, semantic.to(dtype=z.dtype, device=z.device)], dim=1)
        return self.head(z)


class FusionBridge(nn.Module):
    """forward(x_s,x_f) matches training: one feat forward each encoder, then FusionHead (eval / multi-branch)."""

    def __init__(
        self,
        spatial_classifier: nn.Module,
        freq_classifier: nn.Module,
        fusion_head: AttentionFusionHead,
    ) -> None:
        super().__init__()
        self.spatial_classifier = spatial_classifier
        self.freq_classifier = freq_classifier
        self.fusion_head = fusion_head

    def forward(self, x_spatial: torch.Tensor, x_freq: torch.Tensor, semantic: torch.Tensor | None = None) -> torch.Tensor:
        fs = self.spatial_classifier.feat(x_spatial)
        ff = self.freq_classifier.feat(x_freq)
        return self.fusion_head(fs, ff, semantic)


class WeightedFusionNet(nn.Module):
    """Weighted fusion: alpha * spatial + (1-alpha) * frequency (ablation)."""

    def __init__(
        self,
        spatial_backbone: str = "efficientnet_b0",
        freq_backbone: str = "resnet18",
        freq_in_channels: int = 3,
        embed_dim: int = 256,
        num_classes: int = 2,
        alpha: float = 0.5,
        freq_pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.spatial = SpatialNet(spatial_backbone)
        self.freq = FreqNet(freq_backbone, in_channels=freq_in_channels, pretrained=freq_pretrained)
        self.proj_s = nn.Linear(self.spatial.out_dim, embed_dim)
        self.proj_f = nn.Linear(self.freq.out_dim, embed_dim)
        self.head = nn.Sequential(
            nn.Linear(embed_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x_spatial: torch.Tensor, x_freq: torch.Tensor, semantic: torch.Tensor | None = None) -> torch.Tensor:
        fs = self.proj_s(self.spatial(x_spatial))
        ff = self.proj_f(self.freq(x_freq))
        fused = self.alpha * fs + (1 - self.alpha) * ff
        return self.head(fused)


class VotingFusionNet(nn.Module):
    """Majority vote over spatial, frequency, and attention logits (ablation)."""

    def __init__(
        self,
        spatial_backbone: str = "efficientnet_b0",
        freq_backbone: str = "resnet18",
        freq_in_channels: int = 3,
        embed_dim: int = 256,
        num_heads: int = 4,
        num_classes: int = 2,
        freq_pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.spatial = SpatialNet(spatial_backbone)
        self.freq = FreqNet(freq_backbone, in_channels=freq_in_channels, pretrained=freq_pretrained)
        self.proj_s = nn.Linear(self.spatial.out_dim, embed_dim)
        self.proj_f = nn.Linear(self.freq.out_dim, embed_dim)
        self.self_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        self.head_s = nn.Linear(embed_dim, num_classes)
        self.head_f = nn.Linear(embed_dim, num_classes)
        self.head_a = nn.Sequential(
            nn.Linear(embed_dim * 3, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x_spatial: torch.Tensor, x_freq: torch.Tensor, semantic: torch.Tensor | None = None) -> torch.Tensor:
        fs = self.proj_s(self.spatial(x_spatial))
        ff = self.proj_f(self.freq(x_freq))
        tokens = torch.stack([fs, ff], dim=1)
        attn_out, _ = self.self_attn(tokens, tokens, tokens, need_weights=False)
        attn_fused = self.norm(attn_out).mean(dim=1)
        logits_s = self.head_s(fs)
        logits_f = self.head_f(ff)
        logits_a = self.head_a(torch.cat([fs, attn_fused, ff], dim=1))
        # Majority vote on three argmax predictions
        pred_s = logits_s.argmax(dim=1)
        pred_f = logits_f.argmax(dim=1)
        pred_a = logits_a.argmax(dim=1)
        vote = pred_s + pred_f + pred_a
        pred = (vote >= 2).long()
        # Return differentiable logits for loss: use attention branch as primary output
        return logits_a
