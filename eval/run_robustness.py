"""
Robustness evaluation: AUC under JPEG recompression and Gaussian blur on the test set.

Apply degradations at inference on the existing c23 extracts (no extra c40 download).

Disturbance presets:
  - jpeg: qualities 90/70/50 (approximate heavier compression)
  - blur: Gaussian sigma 1/2/3 (motion / defocus-like)
  - composite: JPEG then blur

Examples (three-branch):
  python -m eval.run_robustness \\
    --ckpt checkpoints-fusion-from-freq/Deepfakes/multi_f3_fad/multi_three_branches_best.pt \\
    --fake-technique Deepfakes

Spatial-only:
  python -m eval.run_robustness \\
    --mode spatial \\
    --ckpt checkpoints/Deepfakes/spatial/spatial_efficientnet_b0_best.pt \\
    --fake-technique Deepfakes
"""
from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.paths import FF_FRAMES_OFFICIAL_TYPE_ROOT
from datasets.faceforensics_dataset import create_default_transforms
from multi_clue_face_auth.data.dataloaders import (
    get_fad_xception_pretrained_path,
    get_freq_backbone,
    get_freq_in_channels,
    get_freq_mode,
    get_freq_pretrained,
    get_lfs_params,
    resolve_fad_grid_size,
    uses_f3_fad,
)
from multi_clue_face_auth.data.transforms import create_freq_transform
from multi_clue_face_auth.models.classifiers import (
    FreqClassifier,
    SpatialClassifier,
    create_spatial_model,
)
from multi_clue_face_auth.models.fusion_net import AttentionFusionHead, FusionBridge

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


# --- Disturbance helpers -------------------------------------------------

def _jpeg_compress(img: np.ndarray, quality: int) -> np.ndarray:
    """In-memory JPEG encode/decode. img: H×W×3 uint8 RGB."""
    pil = Image.fromarray(img)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return np.array(Image.open(buf).convert("RGB"))


def _gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur. img: H×W×3 uint8 RGB."""
    ksize = int(6 * sigma + 1) | 1  # odd kernel size
    blurred = cv2.GaussianBlur(img, (ksize, ksize), sigma)
    return blurred


DISTURBANCES = {
    "clean (baseline)": lambda x: x,
    "JPEG Q=90 (mild)": lambda x: _jpeg_compress(x, 90),
    "JPEG Q=70 (medium)": lambda x: _jpeg_compress(x, 70),
    "JPEG Q=50 (heavy)": lambda x: _jpeg_compress(x, 50),
    "Gaussian sigma=1 (mild)": lambda x: _gaussian_blur(x, 1.0),
    "Gaussian sigma=2 (medium)": lambda x: _gaussian_blur(x, 2.0),
    "Gaussian sigma=3 (heavy)": lambda x: _gaussian_blur(x, 3.0),
    "JPEG70 + Gaussian1 (combo)": lambda x: _gaussian_blur(_jpeg_compress(x, 70), 1.0),
}


# --- Collect test paths ---------------------------------------------------

def _collect_test_samples(frames_root: Path, fake_technique: str):
    samples = []
    real_dir = frames_root / "test" / "real"
    if real_dir.is_dir():
        for p in sorted(real_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and p.stat().st_size > 0:
                samples.append((p, 0))
    if fake_technique.lower() == "all":
        fake_root = frames_root / "test" / "fake"
        for subdir in sorted(fake_root.iterdir()):
            if subdir.is_dir() and subdir.name != "Other":
                for p in sorted(subdir.iterdir()):
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and p.stat().st_size > 0:
                        samples.append((p, 1))
    else:
        fake_dir = frames_root / "test" / "fake" / fake_technique
        if not fake_dir.is_dir():
            raise FileNotFoundError(f"fake directory not found: {fake_dir}")
        for p in sorted(fake_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and p.stat().st_size > 0:
                samples.append((p, 1))
    return samples


# --- Single-image inference -----------------------------------------------

@torch.no_grad()
def _infer_one_spatial(model, img_rgb: np.ndarray, val_tf, device) -> float:
    """Fake-class probability in [0, 1]."""
    t = val_tf(img_rgb).unsqueeze(0).to(device)
    prob = F.softmax(model(t), dim=1)[0, 1].item()
    return prob


@torch.no_grad()
def _infer_one_multi(fusion_model, img_rgb: np.ndarray, val_tf, freq_tf, device, use_f3):
    """Returns (prob_spatial, prob_freq, prob_fusion)."""
    x_s = val_tf(img_rgb).unsqueeze(0).to(device)
    x_f = x_s if use_f3 else freq_tf(img_rgb).unsqueeze(0).to(device)
    pm = F.softmax(fusion_model(x_s, x_f), dim=1)[0, 1].item()
    fs = fusion_model.spatial_classifier.feat(x_s)
    ps = F.softmax(fusion_model.spatial_classifier.head(fs), dim=1)[0, 1].item()
    ff = fusion_model.freq_classifier.feat(x_f)
    pf = F.softmax(fusion_model.freq_classifier.head(ff), dim=1)[0, 1].item()
    return ps, pf, pm


def _compute_auc(scores, labels) -> float:
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(labels, scores)


# --- Core evaluation ------------------------------------------------------

def eval_robustness_spatial(model, samples, val_tf, device, disturb_fn) -> float:
    scores, labels = [], []
    for path, label in samples:
        img = np.array(Image.open(path).convert("RGB"))
        img = disturb_fn(img)
        scores.append(_infer_one_spatial(model, img, val_tf, device))
        labels.append(label)
    return _compute_auc(scores, labels)


def eval_robustness_multi(fusion_model, samples, val_tf, freq_tf, device, use_f3, disturb_fn):
    s_scores, f_scores, m_scores, labels = [], [], [], []
    for path, label in samples:
        img = np.array(Image.open(path).convert("RGB"))
        img = disturb_fn(img)
        ps, pf, pm = _infer_one_multi(fusion_model, img, val_tf, freq_tf, device, use_f3)
        s_scores.append(ps); f_scores.append(pf); m_scores.append(pm)
        labels.append(label)
    return (
        _compute_auc(s_scores, labels),
        _compute_auc(f_scores, labels),
        _compute_auc(m_scores, labels),
    )


# --- Model loading --------------------------------------------------------

def load_spatial_model(ckpt, cfg, args, device):
    backbone = args.backbone or cfg.get("model", {}).get("backbone", "efficientnet_b0")
    dropout = float(cfg.get("model", {}).get("dropout", 0.3))
    state = ckpt.get("model_state") or ckpt.get("model") or ckpt
    if backbone == "xception":
        xcep_pt = cfg.get("model", {}).get("xception_pretrained")
        if xcep_pt:
            xcep_pt = PROJECT_ROOT / xcep_pt if not Path(xcep_pt).is_absolute() else Path(xcep_pt)
        model = SpatialClassifier(backbone="xception", num_classes=2, dropout=dropout,
                                  xception_pretrained_path=xcep_pt).to(device)
    else:
        variant = backbone.replace("efficientnet_", "") if "efficientnet" in backbone else "b0"
        variant = variant if variant in ("b0", "b4") else "b0"
        model = create_spatial_model(num_classes=2, dropout=dropout, variant=variant).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, backbone


def load_fusion_model(ckpt, cfg, device):
    backbone = cfg.get("model", {}).get("backbone", "efficientnet_b0")
    freq_backbone = get_freq_backbone(cfg)
    freq_pretrained = get_freq_pretrained(cfg)
    num_classes = int(cfg.get("model", {}).get("num_classes", 2))
    dropout = float(cfg.get("model", {}).get("dropout", 0.3))
    freq_in_ch = get_freq_in_channels(cfg)
    img_sz = int(cfg.get("train", {}).get("image_size", 224))
    use_f3 = uses_f3_fad(cfg)
    fad_g = resolve_fad_grid_size(cfg, ckpt.get("freq"))
    fad_xcep = get_fad_xception_pretrained_path(cfg) if use_f3 else None
    lfs_w, lfs_m = get_lfs_params(cfg)

    spatial_model = SpatialClassifier(backbone=backbone, num_classes=num_classes, dropout=dropout).to(device)
    freq_model = FreqClassifier(
        backbone=freq_backbone, num_classes=num_classes, in_channels=freq_in_ch,
        dropout=dropout, pretrained=freq_pretrained, use_f3_fad=False,
        freq_mode=get_freq_mode(cfg), image_size=img_sz, fad_grid_size=fad_g,
        fad_xception_pretrained=fad_xcep, lfs_window_size=lfs_w, lfs_m=lfs_m,
    ).to(device)
    fusion_head = AttentionFusionHead(
        spatial_dim=spatial_model.feat.out_dim, freq_dim=freq_model.feat.out_dim,
        embed_dim=256, num_heads=4, num_classes=num_classes,
    ).to(device)
    spatial_model.load_state_dict(ckpt["spatial"], strict=True)
    freq_model.load_state_dict(ckpt["freq"], strict=False)
    fusion_head.load_state_dict(ckpt["fusion"], strict=False)
    fusion_model = FusionBridge(spatial_model, freq_model, fusion_head).to(device)
    fusion_model.eval()
    return fusion_model, img_sz, use_f3


# --- CLI ------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Robustness: AUC vs JPEG/blur degradations")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--mode", choices=["spatial", "multi"], default="multi")
    parser.add_argument("--fake-technique", default="Deepfakes")
    parser.add_argument("--data-root", type=Path, default=FF_FRAMES_OFFICIAL_TYPE_ROOT)
    parser.add_argument("--backbone", default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--disturb", choices=["all", "jpeg", "blur"], default="all",
                        help="Disturbance subset: all | jpeg-only | blur-only")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ckpt.get("cfg", {})

    samples = _collect_test_samples(args.data_root, args.fake_technique)
    print(f"\n[robustness] mode={args.mode} | fake_technique={args.fake_technique} | n_samples={len(samples)}")
    print(f"checkpoint: {args.ckpt.name}\n")

    disturb_items = [
        (name, fn) for name, fn in DISTURBANCES.items()
        if args.disturb == "all"
        or (args.disturb == "jpeg" and ("JPEG" in name or "baseline" in name))
        or (args.disturb == "blur" and ("Gaussian" in name or "baseline" in name))
    ]

    if args.mode == "spatial":
        model, backbone = load_spatial_model(ckpt, cfg, args, device)
        img_sz = int(cfg.get("train", {}).get("image_size", 224))
        _, val_tf = create_default_transforms(image_size=img_sz)

        print(f"{'condition':<25} {'AUC':>8}  {'vs.baseline':>12}")
        print("-" * 50)
        baseline_auc = None
        for name, disturb_fn in disturb_items:
            auc = eval_robustness_spatial(model, samples, val_tf, device, disturb_fn)
            if baseline_auc is None:
                baseline_auc = auc
                delta = ""
            else:
                delta = f"{auc - baseline_auc:+.4f}"
            print(f"  {name:<23} {auc:>8.4f}  {delta:>12}")

    else:  # multi
        fusion_model, img_sz, use_f3 = load_fusion_model(ckpt, cfg, device)
        _, val_tf = create_default_transforms(image_size=img_sz)
        freq_tf = None if use_f3 else create_freq_transform(image_size=img_sz)

        print(f"{'condition':<25} {'spatial':>9} {'frequency':>9} {'fusion':>9}  {'fusion_dlt':>12}")
        print("-" * 70)
        baseline_m = None
        for name, disturb_fn in disturb_items:
            auc_s, auc_f, auc_m = eval_robustness_multi(
                fusion_model, samples, val_tf, freq_tf, device, use_f3, disturb_fn
            )
            if baseline_m is None:
                baseline_m = auc_m
                delta = ""
            else:
                delta = f"{auc_m - baseline_m:+.4f}"
            print(f"  {name:<23} {auc_s:>9.4f} {auc_f:>9.4f} {auc_m:>9.4f}  {delta:>12}")

    print()


if __name__ == "__main__":
    main()
