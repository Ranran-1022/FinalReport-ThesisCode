"""
Training entry for multi-cue face anti-spoofing / deepfake detection.

Examples:
  python -m multi_clue_face_auth.train --config multi_clue_face_auth/configs/train_multi_type.yaml --mode multi
  python -m multi_clue_face_auth.train --config multi_clue_face_auth/configs/train_multi_type.yaml --mode spatial
  python -m multi_clue_face_auth.train --config multi_clue_face_auth/configs/train_multi_type.yaml --mode freq
  python -m multi_clue_face_auth.train --config ... --mode spatial --fake-technique NeuralTextures  # override YAML manipulation
  python -m multi_clue_face_auth.train --config ... --mode spatial --backbone xception  # override model.backbone
  python -m multi_clue_face_auth.train --config ... --mode spatial --frames-root /path/to/FF++_extracted_frames_official_type_32f
  python -m multi_clue_face_auth.train --config ... --mode multi --fake-technique Deepfakes --freq-init-ckpt checkpoints/FaceSwap/freq_f3_fad/freq_best.pt
  python -m multi_clue_face_auth.train --config ... --mode multi --spatial-init-ckpt checkpoints/Deepfakes/spatial/spatial_efficientnet_b0_best.pt

Default save layout (ckpt_layout=by_technique): checkpoints/{data.fake_technique}/multi_f3_fad/ etc.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Before importing torch: OMP_NUM_THREADS=0 triggers libgomp/OpenMP warnings on some hosts
_omp = os.environ.get("OMP_NUM_THREADS", "").strip()
if not _omp or _omp == "0":
    os.environ["OMP_NUM_THREADS"] = str(max(1, (os.cpu_count() or 4)))

from multi_clue_face_auth.training.runners import run_freq_only, run_multi_three_branches, run_spatial_only
from multi_clue_face_auth.utils.config import load_yaml
from multi_clue_face_auth.utils.seed import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-cue face authentication: spatial / frequency / fusion; balanced 1:1 data supported")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument(
        "--mode",
        type=str,
        default="multi",
        choices=["spatial", "freq", "multi"],
        help="spatial=RGB only, freq=frequency only, multi=three-branch fusion",
    )
    parser.add_argument(
        "--fake-technique",
        type=str,
        default=None,
        metavar="NAME",
        help="Override data.fake_technique (e.g. Deepfakes, NeuralTextures); omit to use YAML only",
    )
    parser.add_argument(
        "--freq-init-ckpt",
        type=str,
        default=None,
        metavar="PATH",
        help="Override train.freq_init_ckpt (freq_best.pt). Empty string '' disables frequency init",
    )
    parser.add_argument(
        "--spatial-init-ckpt",
        type=str,
        default=None,
        metavar="PATH",
        help="Override train.spatial_init_ckpt (spatial_*_best.pt). Empty string '' disables spatial init",
    )
    parser.add_argument(
        "--frames-root",
        type=str,
        default=None,
        metavar="PATH",
        help="Override data.frames_root (overrides data.data_root); e.g. switch to 32-frame extract root",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default=None,
        metavar="NAME",
        help="Override model.backbone (efficientnet_b0, efficientnet_b4, xception); applies to spatial/multi/freq",
    )
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    if args.fake_technique is not None and str(args.fake_technique).strip():
        cfg.setdefault("data", {})["fake_technique"] = str(args.fake_technique).strip()
    if args.freq_init_ckpt is not None:
        cfg.setdefault("train", {})
        if str(args.freq_init_ckpt).strip() == "":
            cfg["train"]["freq_init_ckpt"] = None
        else:
            cfg["train"]["freq_init_ckpt"] = str(args.freq_init_ckpt).strip()
    if args.spatial_init_ckpt is not None:
        cfg.setdefault("train", {})
        if str(args.spatial_init_ckpt).strip() == "":
            cfg["train"]["spatial_init_ckpt"] = None
        else:
            cfg["train"]["spatial_init_ckpt"] = str(args.spatial_init_ckpt).strip()
    if args.frames_root is not None and str(args.frames_root).strip():
        cfg.setdefault("data", {})["frames_root"] = str(args.frames_root).strip()
    if args.backbone is not None and str(args.backbone).strip():
        cfg.setdefault("model", {})["backbone"] = str(args.backbone).strip()
    seed_everything(int(cfg.get("seed", 42)))
    if args.mode == "multi":
        run_multi_three_branches(cfg)
    elif args.mode == "spatial":
        run_spatial_only(cfg)
    else:
        run_freq_only(cfg)


if __name__ == "__main__":
    main()
