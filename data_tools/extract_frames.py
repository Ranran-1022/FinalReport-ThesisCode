r"""
Offline frame extraction from FaceForensics++_C23 videos with official identity splits.

Pipeline: FF++ videos -> splits (720/140/140) -> N frames/video -> face crop -> 224×224.
Splits are identity-disjoint across train/val/test to limit leakage.

Frames:
  Default 32 frames/video (common DeepfakeBench-style setup).
  Legacy 6-frame extracts can live under a separate folder for ablations.

Resolution:
  224×224 matches torchvision EfficientNet pretraining (256/299 is common for Xception-only setups).

Two-step workflow (32 f/v, per-manipulation folders):
  # Step 1: extract → flat split/real, split/fake
  python data_tools/extract_frames.py
  # Step 2: reorganize → split/fake/<Manipulation>/...
  python data_tools/reorganize_to_official_type.py \
    --input-dir  /root/autodl-tmp/FF++_extracted_frames_official_32f \
    --output-dir /root/autodl-tmp/FF++_extracted_frames_official_type_32f

Legacy 6-frame replay:
  python data_tools/extract_frames.py \
    --frames-per-video 6 \
    --output-dir /root/autodl-tmp/FF++_extracted_frames_official

Requires: pip install facenet-pytorch
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

# Paths from config.paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from config.paths import (
    FF_FRAMES_OFFICIAL_ROOT,
    FF_FRAMES_ROOT,
    FF_FRAMES_FULLFRAME_ROOT,
    FF_FRAMES_32F_ROOT,
    FF_FRAMES_32F_TYPE_ROOT,
    FF_VIDEO_ROOT,
)

DEFAULT_FF_ROOT = FF_VIDEO_ROOT
DEFAULT_OUTPUT_DIR = FF_FRAMES_32F_ROOT   # flat layout; run reorganize_to_official_type.py for per-manipulation tree

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
SEED = 42
FACE_SIZE = 224  # face crop size; EfficientNet-native (Xception pipelines often use 256/299)


# Shared MTCNN instance (avoid per-frame construction cost)
_MTCNN = None


def _get_mtcnn():
    global _MTCNN
    if _MTCNN is None:
        try:
            import torch
            from facenet_pytorch import MTCNN
            device = "cuda" if torch.cuda.is_available() else "cpu"
            _MTCNN = MTCNN(keep_all=False, device=device)
            print(f"[MTCNN] device: {device}")
        except ImportError:
            _MTCNN = False  # fall back to center crop without facenet-pytorch
    return _MTCNN if _MTCNN is not False else None


def _crop_face_and_resize(frame_bgr: np.ndarray, face_size: int = FACE_SIZE, margin: float = 0.1) -> np.ndarray:
    """
    Face detect + crop + resize; center-crop whole frame if no face found.
    frame_bgr: BGR uint8
    margin: relative bbox expansion (0.1 → +10% each side)
    """
    mtcnn = _get_mtcnn()
    if mtcnn is None:
        h, w = frame_bgr.shape[:2]
        s = min(h, w)
        y0, x0 = (h - s) // 2, (w - s) // 2
        crop = frame_bgr[y0 : y0 + s, x0 : x0 + s]
        return cv2.resize(crop, (face_size, face_size))

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    boxes, _ = mtcnn.detect(rgb)

    if boxes is not None and len(boxes) > 0:
        x1, y1, x2, y2 = boxes[0].astype(int)
        h, w = frame_bgr.shape[:2]
        # expand bbox by margin
        bw, bh = x2 - x1, y2 - y1
        pad_w = int(bw * margin)
        pad_h = int(bh * margin)
        x1 = max(0, x1 - pad_w)
        y1 = max(0, y1 - pad_h)
        x2 = min(w, x2 + pad_w)
        y2 = min(h, y2 + pad_h)
        face = frame_bgr[y1:y2, x1:x2]
    else:
        # no face box: center crop
        h, w = frame_bgr.shape[:2]
        s = min(h, w)
        y0, x0 = (h - s) // 2, (w - s) // 2
        face = frame_bgr[y0 : y0 + s, x0 : x0 + s]

    if face.size == 0:
        h, w = frame_bgr.shape[:2]
        s = min(h, w)
        y0, x0 = (h - s) // 2, (w - s) // 2
        face = frame_bgr[y0 : y0 + s, x0 : x0 + s]

    return cv2.resize(face, (face_size, face_size))


def _get_frame_indices(total_frames: int, num_frames: int) -> list[int]:
    """
    Evenly spaced frame indices.
    If total_frames <= num_frames, return all frames.
    """
    if total_frames <= 0:
        return []
    if total_frames <= num_frames:
        return list(range(total_frames))
    # uniform spacing
    step = total_frames / (num_frames + 1)
    return [int((i + 1) * step) for i in range(num_frames)]


def _read_frames(video_path: Path, num_frames: int = 6) -> list[np.ndarray]:
    """
    Sample num_frames frames uniformly; list of BGR arrays.
    Returns [] on failure / insufficient frames.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0:
        cap.release()
        return []
    indices = _get_frame_indices(n, num_frames)
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append(frame)
    cap.release()
    return frames


def _path_to_stem(rel_path: str) -> str:
    """Flatten CSV File Path to a unique stem (no extension)."""
    return Path(rel_path).as_posix().replace("/", "_").replace("\\", "_").rsplit(".", 1)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frames from FF++ videos into split folders")
    parser.add_argument("--ff-root", type=Path, default=DEFAULT_FF_ROOT, help="FaceForensics++ root (C23)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output root for extracted frames (defaults depend on --official-splits / face crop)",
    )
    parser.add_argument("--frames-per-video", type=int, default=32, help="Frames per video (default 32)")
    parser.add_argument("--face-size", type=int, default=FACE_SIZE, help="Square face crop size")
    parser.add_argument("--no-face-crop", action="store_true", help="Resize full frame only (Xicor9-style)")
    parser.add_argument(
        "--random-splits",
        action="store_true",
        help="Random 80/10/10 split instead of official splits",
    )
    parser.add_argument(
        "--custom-splits",
        action="store_true",
        help="Use custom split JSONs (e.g. generate_custom_splits.py)",
    )
    parser.add_argument("--train-ratio", type=float, default=TRAIN_RATIO)
    parser.add_argument("--val-ratio", type=float, default=VAL_RATIO)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    ff_root = Path(args.ff_root)
    use_official = not args.random_splits
    if args.output_dir is not None:
        output_dir = Path(args.output_dir)
    elif args.no_face_crop:
        output_dir = FF_FRAMES_FULLFRAME_ROOT
    elif use_official:
        output_dir = FF_FRAMES_32F_ROOT   # flat; reorganize_to_official_type.py adds manipulation subdirs
    else:
        output_dir = DEFAULT_OUTPUT_DIR

    csv_path = ff_root / "csv" / "FF++_Metadata.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"CSV not found: {csv_path}\n"
            f"Expected videos under: {FF_VIDEO_ROOT}\n"
            f"Pass --ff-root if your C23 tree lives elsewhere."
        )

    df = pd.read_csv(csv_path)
    paths = [ff_root / fp for fp in df["File Path"].astype(str)]
    labels = (df["Label"].astype(str) == "FAKE").astype(int)
    file_paths = df["File Path"].astype(str).tolist()

    indices = [i for i, p in enumerate(paths) if p.is_file()]
    if not indices:
        raise RuntimeError(f"No video files resolved under {ff_root}; check --ff-root vs CSV File Path entries")

    if use_official:
        from data_tools.ffpp_splits_loader import (
            get_split_for_video,
            load_custom_splits,
            load_official_splits,
        )

        if args.custom_splits:
            train_pairs, val_pairs, test_pairs, train_ids, val_ids, test_ids = load_custom_splits()
        else:
            train_pairs, val_pairs, test_pairs, train_ids, val_ids, test_ids = load_official_splits()
        split_map = {}
        for i in indices:
            rel = file_paths[i]
            sp = get_split_for_video(
                rel, train_pairs, val_pairs, test_pairs, train_ids, val_ids, test_ids
            )
            if sp is None:
                continue
            split_map.setdefault(sp, []).append(i)
        splits = {
            "train": split_map.get("train", []),
            "val": split_map.get("val", []),
            "test": split_map.get("test", []),
        }
        unmatched = len(indices) - sum(len(v) for v in splits.values())
        if unmatched > 0:
            print(f"  [note] skipped {unmatched} videos that did not match official splits (path format?)")
    else:
        rng = np.random.default_rng(args.seed)
        rng.shuffle(indices)
        n = len(indices)
        n_train = int(n * args.train_ratio)
        n_val = int(n * args.val_ratio)
        splits = {
            "train": indices[:n_train],
            "val": indices[n_train : n_train + n_val],
            "test": indices[n_train + n_val :],
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, idx_list in splits.items():
        (output_dir / split_name / "real").mkdir(parents=True, exist_ok=True)
        (output_dir / split_name / "fake").mkdir(parents=True, exist_ok=True)

    todo = [(split_name, i) for split_name, idx_list in splits.items() for i in idx_list]
    total_ok = 0
    total_fail = 0
    do_face_crop = not args.no_face_crop
    n_frames = args.frames_per_video
    print(f"{len(todo)} videos to process, {n_frames} frames each → {output_dir}")
    split_desc = (
        "custom splits JSON" if (use_official and args.custom_splits)
        else "FF++ official 720/140/140" if use_official
        else "random 80/10/10 per video list"
    )
    print(f"split policy: {split_desc} (identity-disjoint when official)")
    print(f"pipeline: uniform {n_frames} frames → {'MTCNN crop' if do_face_crop else 'full-frame resize'} → {args.face_size}x{args.face_size}")

    for split_name, i in tqdm(todo, desc="extract frames", unit="video"):
        vpath = paths[i]
        label = int(labels.iloc[i])
        subdir = "fake" if label == 1 else "real"
        stem = _path_to_stem(df["File Path"].iloc[i])

        frames = _read_frames(vpath, num_frames=n_frames)
        if not frames:
            total_fail += n_frames
            continue

        for fi, frame in enumerate(frames):
            out_path = output_dir / split_name / subdir / f"{stem}_f{fi}.jpg"
            if out_path.is_file():
                total_ok += 1
                continue
            if do_face_crop:
                frame = _crop_face_and_resize(frame, face_size=args.face_size)
            else:
                frame = cv2.resize(frame, (args.face_size, args.face_size))
            cv2.imwrite(str(out_path), frame)
            total_ok += 1

        total_fail += n_frames - len(frames)

    n_train_v = len(splits["train"])
    n_val_v = len(splits["val"])
    n_test_v = len(splits["test"])
    print(f"\nDone: wrote {total_ok} frames, missed/failed slots {total_fail}")
    print(f"output: {output_dir}")
    print(f"videos per split train/val/test: {n_train_v} / {n_val_v} / {n_test_v}")
    print(f"(~{n_frames} frames/video ⇒ ~{total_ok} image files)")


if __name__ == "__main__":
    main()
