"""
Evaluation script: multi-branch comparison vs spatial-only vs frequency-only.

--mode multi prints image_only, frequency_only, multi_clue metrics (acc, precision, recall, F1, loss, AUC).

Examples:
  python -m eval --ckpt checkpoints/Deepfakes/multi_f3_fad/multi_three_branches_best.pt
  python -m eval --data-root official_type --fake-technique Deepfakes

  python -m eval --mode spatial --ckpt checkpoints/spatial_best.pt

  python -m eval --mode freq --ckpt checkpoints/Deepfakes/freq_f3_fad/freq_best.pt
  python -m eval --mode freq --data-root official_type --fake-technique Deepfakes

  python -m eval --ckpt checkpoints/Deepfakes/multi_f3_fad/multi_three_branches_best.pt --save-csv
  python -m eval ... --save-csv results/my_table.csv
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from multi_clue_face_auth.data.dataloaders import (
    build_test_loader_freq,
    build_test_loader_image,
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
from multi_clue_face_auth.models.classifiers import FreqClassifier, SpatialClassifier, create_spatial_model
from multi_clue_face_auth.models.fusion_net import AttentionFusionHead, FusionBridge
from multi_clue_face_auth.training.eval_utils import evaluate_full_metrics, eval_branch_from_multi_loader
from multi_clue_face_auth.utils.metrics import MetricsRow, print_metrics_table, write_eval_metrics_csv

try:
    from .explain import get_reason
except ImportError:
    # Running eval/run.py as a script: no package context for relative import
    from eval.explain import get_reason


def _run_multi_mode(
    ckpt: dict,
    cfg: dict,
    device: torch.device,
    test_loader=None,
    explain_n: int = 0,
) -> List[MetricsRow]:
    """Three-branch test evaluation: image_only, frequency_only, multi_clue."""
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
    # strict=False: older ckpts lack imagenet_mean/std buffers; other keys match when shapes align
    freq_model.load_state_dict(ckpt["freq"], strict=False)
    fusion_head.load_state_dict(ckpt["fusion"], strict=False)
    fusion_eval = FusionBridge(spatial_model, freq_model, fusion_head).to(device)

    if test_loader is None:
        test_loader = build_test_loader_multi(cfg)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.0], device=device))

    acc_s, prec_s, rec_s, f1_s, loss_s, auc_s = eval_branch_from_multi_loader(
        spatial_model, test_loader, device, criterion, use_spatial=True,
    )
    acc_f, prec_f, rec_f, f1_f, loss_f, auc_f = eval_branch_from_multi_loader(
        freq_model, test_loader, device, criterion, use_spatial=False, freq_from_spatial=use_f3,
    )
    acc_m, prec_m, rec_m, f1_m, loss_m, auc_m = evaluate_full_metrics(
        fusion_eval, test_loader, device, criterion, is_multi_input=True, fusion_freq_from_spatial=use_f3,
    )

    rows: List[MetricsRow] = [
        ("image_only", acc_s, prec_s, rec_s, f1_s, loss_s, auc_s),
        ("frequency_only", acc_f, prec_f, rec_f, f1_f, loss_f, auc_f),
        ("multi_clue", acc_m, prec_m, rec_m, f1_m, loss_m, auc_m),
    ]
    print("\n--- Test set results (three-branch comparison) ---")
    print_metrics_table(rows)
    if "val_auc_multi" in ckpt:
        print(f"(Best val multi_clue AUC during training: {ckpt['val_auc_multi']:.4f})")

    if explain_n > 0:
        print(f"\n--- Short rationales for first {explain_n} samples ---")
        spatial_model.eval()
        freq_model.eval()
        fusion_eval.eval()
        n = 0
        with torch.no_grad():
            for x_s, x_f, y in test_loader:
                x_s = x_s.to(device)
                if use_f3:
                    x_freq = x_s
                else:
                    x_f = x_f.to(device)
                    x_freq = x_f
                ls = spatial_model(x_s)
                lf = freq_model(x_freq)
                lm = fusion_eval(x_s, x_freq)
                for i in range(x_s.size(0)):
                    if n >= explain_n:
                        break
                    reason = get_reason(ls, lf, lm, i)
                    gt = "fake" if y[i].item() == 1 else "real"
                    print(f"  sample {n + 1} (label={gt}): {reason}")
                    n += 1
                if n >= explain_n:
                    break
    return rows


def _run_spatial_mode(ckpt: dict, cfg: dict, device: torch.device, test_loader=None) -> List[MetricsRow]:
    """Spatial-only evaluation."""
    backbone = cfg.get("model", {}).get("backbone", "efficientnet_b0")
    model_name = backbone.replace("efficientnet_", "") if "efficientnet" in backbone else backbone
    if model_name not in ("b0", "b4", "xception"):
        model_name = "b0"

    if model_name == "xception":
        model = SpatialClassifier(backbone="xception", num_classes=2, dropout=0.3).to(device)
        state = ckpt.get("model_state") or ckpt.get("model")
    else:
        variant = model_name if model_name in ("b0", "b4") else "b0"
        model = create_spatial_model(num_classes=2, dropout=0.3, variant=variant).to(device)
        state = ckpt.get("model_state") or ckpt.get("model")
    if state is None:
        state = ckpt
    model.load_state_dict(state, strict=True)
    model.eval()

    if test_loader is None:
        test_loader = build_test_loader_image(cfg)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.0], device=device))
    acc, prec, rec, f1, loss, auc = evaluate_full_metrics(model, test_loader, device, criterion, is_multi_input=False)
    rows: List[MetricsRow] = [("image_only", acc, prec, rec, f1, loss, auc)]
    print("\n--- Test set results (image_only) ---")
    print_metrics_table(rows)
    return rows


def _run_freq_mode(ckpt: dict, cfg: dict, device: torch.device, test_loader=None) -> List[MetricsRow]:
    """Frequency-only evaluation."""
    freq_backbone = get_freq_backbone(cfg)
    freq_pretrained = get_freq_pretrained(cfg)
    freq_in_ch = get_freq_in_channels(cfg)
    img_sz = int(cfg.get("train", {}).get("image_size", 224))
    use_f3 = uses_f3_fad(cfg)
    state = ckpt.get("model") or ckpt.get("freq")
    if state is None:
        state = ckpt
    fad_g = resolve_fad_grid_size(cfg, state if isinstance(state, dict) else None)
    fad_xcep = get_fad_xception_pretrained_path(cfg) if use_f3 else None
    lfs_w, lfs_m = get_lfs_params(cfg)
    model = FreqClassifier(
        backbone=freq_backbone,
        num_classes=2,
        in_channels=freq_in_ch,
        dropout=0.3,
        pretrained=freq_pretrained,
        use_f3_fad=False,
        freq_mode=get_freq_mode(cfg),
        image_size=img_sz,
        fad_grid_size=fad_g,
        fad_xception_pretrained=fad_xcep,
        lfs_window_size=lfs_w,
        lfs_m=lfs_m,
    ).to(device)
    model.load_state_dict(state, strict=False)
    model.eval()

    if test_loader is None:
        test_loader = build_test_loader_image(cfg) if use_f3 else build_test_loader_freq(cfg)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 1.0], device=device))
    acc, prec, rec, f1, loss, auc = evaluate_full_metrics(model, test_loader, device, criterion, is_multi_input=False)
    rows: List[MetricsRow] = [("frequency_only", acc, prec, rec, f1, loss, auc)]
    print("\n--- Test set results (frequency_only) ---")
    print_metrics_table(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate checkpoint: multi=three-branch table, spatial=RGB only, freq=frequency only",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="multi",
        choices=["multi", "spatial", "freq"],
        help="multi=three-branch, spatial=RGB only, freq=frequency only",
    )
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=None,
        help="Checkpoint path; defaults differ per mode (multi_three_branches_best.pt / spatial_* / freq_best.pt)",
    )
    parser.add_argument("--data-root", type=str, default=None, help="Override cfg data_root")
    parser.add_argument(
        "--flat-fake",
        action="store_true",
        help="Flat test/fake/*.jpg protocols (e.g. Celeb-DF): unset fake_technique to override ckpt all/Deepfakes "
        "and avoid wrong subdirectory merging.",
    )
    parser.add_argument("--fake-technique", type=str, default=None, help="Override cfg fake_technique")
    parser.add_argument("--model", type=str, default="b0", choices=["b0", "b4", "xception"], help="Spatial backbone")
    parser.add_argument("--explain", type=int, default=0, help="multi mode: print short rationales for first N samples (0=off)")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        metavar="N",
        help="Override train.batch_size for evaluation (e.g. 8 or 4 if OOM).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        metavar="N",
        help="Override data.num_workers (e.g. 0 to reduce multiprocessing memory).",
    )
    parser.add_argument(
        "--save-csv",
        nargs="?",
        const="__auto__",
        default=None,
        metavar="PATH",
        help="Write test metrics CSV (acc/precision/recall/F1/loss/AUC + protocol meta); "
        "omit path for results/eval_<ckpt_stem>_<timestamp>.csv",
    )
    args = parser.parse_args()

    # Default checkpoint paths
    if args.ckpt is None:
        if args.mode == "multi":
            args.ckpt = (
                PROJECT_ROOT / "checkpoints" / "Deepfakes" / "multi_f3_fad" / "multi_three_branches_best.pt"
            )
        elif args.mode == "freq":
            args.ckpt = (
                PROJECT_ROOT / "checkpoints" / "Deepfakes" / "freq_f3_fad" / "freq_best.pt"
            )
        else:
            bb = "xception" if args.model == "xception" else f"efficientnet_{args.model}"
            args.ckpt = PROJECT_ROOT / "checkpoints" / "_official_flat" / "spatial" / f"spatial_{bb}_best.pt"

    ckpt_path = Path(args.ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}\n"
            f"Train first, e.g.: python -m multi_clue_face_auth.train "
            f"--config multi_clue_face_auth/configs/train_multi_type.yaml --mode multi\n"
            f"(default save layout: checkpoints/<manipulation>/multi_f3_fad/)"
        )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("cfg")
    if cfg is None:
        cfg = {}
    cfg = dict(cfg)
    if args.data_root is not None:
        # Match get_frames_root: set both frames_root and data_root when overriding
        d = cfg.setdefault("data", {})
        d["data_root"] = args.data_root
        d["frames_root"] = args.data_root
    if args.flat_fake:
        cfg.setdefault("data", {})["fake_technique"] = None
    elif args.fake_technique is not None:
        cfg.setdefault("data", {})["fake_technique"] = args.fake_technique

    # spatial/freq may lack cfg in ckpt — fill minimal fields from CLI
    if args.mode in ("spatial", "freq"):
        if not cfg.get("data"):
            cfg.setdefault("data", {})["data_root"] = args.data_root or "official_type"
            cfg["data"]["fake_technique"] = args.fake_technique
        if not cfg.get("train"):
            cfg.setdefault("train", {})["batch_size"] = 32
            cfg["train"]["image_size"] = 224
        if not cfg.get("model"):
            backbone = "xception" if args.model == "xception" else f"efficientnet_{args.model}"
            cfg.setdefault("model", {})["backbone"] = backbone

    # official_type has fake/<manipulation>/; default Deepfakes if unset (same as run_perturbation)
    dr = cfg.get("data", {}).get("data_root") or cfg.get("data", {}).get("frames_root")
    if (dr == "official_type" or dr == "type") and cfg.get("data", {}).get("fake_technique") is None:
        cfg.setdefault("data", {})["fake_technique"] = "Deepfakes"

    if args.batch_size is not None:
        cfg.setdefault("train", {})["batch_size"] = int(args.batch_size)
    if args.num_workers is not None:
        cfg.setdefault("data", {})["num_workers"] = int(args.num_workers)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    data_root = cfg.get("data", {}).get("data_root") or cfg.get("data", {}).get("frames_root") or "(unset)"
    fake_technique = cfg.get("data", {}).get("fake_technique") or "(unset)"

    if args.mode == "multi":
        test_loader = build_test_loader_multi(cfg)
    elif args.mode == "freq":
        # f3_fad / f3_fad_lfs: RGB test loader like training (FAD inside model); dct path uses build_test_loader_freq
        test_loader = (
            build_test_loader_image(cfg) if uses_f3_fad(cfg) else build_test_loader_freq(cfg)
        )
    else:
        test_loader = build_test_loader_image(cfg)
    n_test = len(test_loader.dataset)
    backbone = cfg.get("model", {}).get("backbone", "efficientnet_b0")

    print(
        f"[Test] mode={args.mode} | data_root={data_root} | fake_technique={fake_technique} | "
        f"n_test={n_test} | ckpt={ckpt_path.name} | backbone={backbone}"
    )

    if args.mode == "multi":
        rows = _run_multi_mode(ckpt, cfg, device, test_loader=test_loader, explain_n=args.explain)
    elif args.mode == "freq":
        rows = _run_freq_mode(ckpt, cfg, device, test_loader=test_loader)
    else:
        rows = _run_spatial_mode(ckpt, cfg, device, test_loader=test_loader)

    if args.save_csv is not None:
        val_auc = ""
        if args.mode == "multi" and ckpt.get("val_auc_multi") is not None:
            val_auc = f"{float(ckpt['val_auc_multi']):.6f}"
        meta = {
            "eval_mode": args.mode,
            "data_root": str(data_root),
            "fake_technique": str(fake_technique),
            "n_test": n_test,
            "ckpt_path": str(ckpt_path.resolve()),
            "backbone": str(backbone),
            "freq_mode": get_freq_mode(cfg) if cfg.get("freq") else "",
            "val_auc_multi_train_best": val_auc,
        }
        if args.save_csv == "__auto__":
            # Keep spatial CSVs under results/spatial/ for clarity
            subdir = "spatial" if args.mode == "spatial" else ("freq" if args.mode == "freq" else "")
            results_dir = PROJECT_ROOT / "results" / subdir if subdir else PROJECT_ROOT / "results"
            results_dir.mkdir(parents=True, exist_ok=True)
            out = results_dir / f"eval_{ckpt_path.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        else:
            out = Path(args.save_csv)
        write_eval_metrics_csv(out, rows, meta)
        print(f"\n[CSV] saved: {out.resolve()}")


if __name__ == "__main__":
    main()
