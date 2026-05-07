"""
Perturbed evaluation: JPEG compression and Gaussian blur for three-branch robustness.

Examples:
  python -m eval.run_perturbation --ckpt checkpoints/Deepfakes/multi_f3_fad/multi_three_branches_best.pt
  python -m eval.run_perturbation --perturbation jpeg --jpeg-quality 75
  python -m eval.run_perturbation --perturbation blur --blur-kernel 5
  python -m eval.run_perturbation --all   # clean + jpeg + blur
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from multi_clue_face_auth.data.dataloaders import (
    build_test_loader_multi,
    get_freq_backbone,
    get_fad_xception_pretrained_path,
    get_freq_in_channels,
    get_freq_mode,
    get_freq_pretrained,
    get_lfs_params,
    resolve_fad_grid_size,
    uses_f3_fad,
)
from multi_clue_face_auth.models.classifiers import FreqClassifier, SpatialClassifier
from multi_clue_face_auth.models.fusion_net import AttentionFusionHead, FusionBridge
from multi_clue_face_auth.training.eval_utils import evaluate_full_metrics, eval_branch_from_multi_loader
from multi_clue_face_auth.utils.metrics import print_metrics_table


def _eval_multi_on_loader(
    ckpt: dict,
    cfg: dict,
    loader,
    device: torch.device,
) -> List[Tuple[str, float, float, float, float, float, float]]:
    backbone = cfg.get("model", {}).get("backbone", "efficientnet_b0")
    freq_backbone = get_freq_backbone(cfg)
    freq_pretrained = get_freq_pretrained(cfg)
    num_classes = int(cfg.get("model", {}).get("num_classes", 2))
    dropout = float(cfg.get("model", {}).get("dropout", 0.3))
    freq_in_ch = get_freq_in_channels(cfg)
    img_sz = int(cfg.get("train", {}).get("image_size", 224))
    fad_g = resolve_fad_grid_size(cfg, ckpt.get("freq"))
    use_f3 = uses_f3_fad(cfg)
    fad_xcep = get_fad_xception_pretrained_path(cfg) if use_f3 else None
    lfs_w, lfs_m = get_lfs_params(cfg)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.0], device=device))

    spatial_model = SpatialClassifier(backbone=backbone, num_classes=num_classes, dropout=dropout).to(device)
    freq_model = FreqClassifier(
        backbone=freq_backbone,
        num_classes=num_classes,
        in_channels=freq_in_ch,
        dropout=dropout,
        pretrained=freq_pretrained,
        use_f3_fad=False,
        freq_mode=get_freq_mode(cfg),
        image_size=img_sz,
        fad_grid_size=fad_g,
        fad_xception_pretrained=fad_xcep,
        lfs_window_size=lfs_w,
        lfs_m=lfs_m,
    ).to(device)
    fusion_head = AttentionFusionHead(
        spatial_dim=spatial_model.feat.out_dim,
        freq_dim=freq_model.feat.out_dim,
        embed_dim=256,
        num_heads=4,
        num_classes=num_classes,
    ).to(device)
    spatial_model.load_state_dict(ckpt["spatial"], strict=True)
    freq_model.load_state_dict(ckpt["freq"], strict=False)
    fusion_head.load_state_dict(ckpt["fusion"], strict=False)
    fusion_eval = FusionBridge(spatial_model, freq_model, fusion_head).to(device)

    acc_s, prec_s, rec_s, f1_s, loss_s, auc_s = eval_branch_from_multi_loader(
        spatial_model, loader, device, criterion, use_spatial=True,
    )
    acc_f, prec_f, rec_f, f1_f, loss_f, auc_f = eval_branch_from_multi_loader(
        freq_model, loader, device, criterion, use_spatial=False, freq_from_spatial=use_f3,
    )
    acc_m, prec_m, rec_m, f1_m, loss_m, auc_m = evaluate_full_metrics(
        fusion_eval, loader, device, criterion, is_multi_input=True, fusion_freq_from_spatial=use_f3,
    )
    return [
        ("image_only", acc_s, prec_s, rec_s, f1_s, loss_s, auc_s),
        ("frequency_only", acc_f, prec_f, rec_f, f1_f, loss_f, auc_f),
        ("multi_clue", acc_m, prec_m, rec_m, f1_m, loss_m, auc_m),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Perturbed eval: three-branch robustness under JPEG/blur")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=PROJECT_ROOT / "checkpoints" / "Deepfakes" / "multi_f3_fad" / "multi_three_branches_best.pt",
    )
    parser.add_argument("--perturbation", type=str, default="none", choices=["none", "jpeg", "blur"])
    parser.add_argument("--jpeg-quality", type=int, default=75, help="JPEG quality (1-100)")
    parser.add_argument("--blur-kernel", type=int, default=5)
    parser.add_argument("--blur-sigma", type=float, default=2.0)
    parser.add_argument("--all", action="store_true", help="Run clean + jpeg + blur")
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--fake-technique", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = dict(ckpt.get("cfg") or {})
    if args.data_root:
        cfg.setdefault("data", {})["data_root"] = args.data_root
    if args.fake_technique:
        cfg.setdefault("data", {})["fake_technique"] = args.fake_technique
    if not cfg.get("data"):
        cfg.setdefault("data", {})["data_root"] = "official_type"
        cfg["data"]["fake_technique"] = args.fake_technique or "Deepfakes"
    if not cfg.get("train"):
        cfg.setdefault("train", {})["batch_size"] = 32
    if not cfg.get("model"):
        cfg.setdefault("model", {})["backbone"] = "efficientnet_b0"

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    scenarios = []
    if args.all:
        scenarios = [
            ("clean", None),
            ("JPEG(Q=75)", "jpeg"),
            ("GaussianBlur(k=5)", "blur"),
        ]
    else:
        label = {"none": "clean", "jpeg": f"JPEG(Q={args.jpeg_quality})", "blur": f"GaussianBlur(k={args.blur_kernel})"}[args.perturbation]
        scenarios = [(label, args.perturbation if args.perturbation != "none" else None)]

    print("\n=== Perturbed evaluation ===\n")
    for label, pert in scenarios:
        loader = build_test_loader_multi(
            cfg,
            perturbation=pert or "none",
            jpeg_quality=args.jpeg_quality,
            blur_kernel=args.blur_kernel,
            blur_sigma=args.blur_sigma,
        )
        rows = _eval_multi_on_loader(ckpt, cfg, loader, device)
        print(f"--- {label} ---")
        print_metrics_table(rows)
        print()


if __name__ == "__main__":
    main()
