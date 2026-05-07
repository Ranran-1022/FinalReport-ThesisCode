r"""
Offline Celeb-DF-V2 frame extraction (Li et al., CVPR 2020).

Dataset pointers:
  Real clips under Celeb-real/ (+ optional YouTube-real/)
  Fake clips under Celeb-synthesis/
  Official test list: List_of_testing_videos.txt (~518 entries)

Default workflow (cross-dataset eval):
  Train on FF++, evaluate on Celeb test list → writes test/real and test/fake only.

In-dataset training:
  Random 70/10/20 video-level split via --full-split.

Layout (default):
  Celeb-DF-v2_frames/test/{real,fake}/

Layout (--full-split):
  Celeb-DF-v2_frames/{train,val,test}/{real,fake}/

Examples:
  python data_tools/extract_celeb_frames.py
  python data_tools/extract_celeb_frames.py --full-split
  python data_tools/extract_celeb_frames.py \
    --celeb-root /root/autodl-tmp/Celeb-DF-v2 \
    --output-dir /root/autodl-tmp/Celeb-DF-v2_frames \
    --frames-per-video 32 --face-size 224

Requires: pip install facenet-pytorch
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config.paths import CELEB_VIDEO_ROOT, CELEB_FRAMES_ROOT

FACE_SIZE = 224
FRAMES_PER_VIDEO = 32
SEED = 42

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
            _MTCNN = False
    return _MTCNN if _MTCNN is not False else None


def _crop_face_and_resize(frame_bgr: np.ndarray, face_size: int = FACE_SIZE, margin: float = 0.1) -> np.ndarray:
    """MTCNN crop + resize; center crop if detection fails."""
    mtcnn = _get_mtcnn()
    if mtcnn is None:
        h, w = frame_bgr.shape[:2]
        s = min(h, w)
        y0, x0 = (h - s) // 2, (w - s) // 2
        return cv2.resize(frame_bgr[y0:y0 + s, x0:x0 + s], (face_size, face_size))

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    boxes, _ = mtcnn.detect(rgb)
    h, w = frame_bgr.shape[:2]

    if boxes is not None and len(boxes) > 0:
        x1, y1, x2, y2 = boxes[0].astype(int)
        bw, bh = x2 - x1, y2 - y1
        pw, ph = int(bw * margin), int(bh * margin)
        x1, y1 = max(0, x1 - pw), max(0, y1 - ph)
        x2, y2 = min(w, x2 + pw), min(h, y2 + ph)
        face = frame_bgr[y1:y2, x1:x2]
    else:
        s = min(h, w)
        y0, x0 = (h - s) // 2, (w - s) // 2
        face = frame_bgr[y0:y0 + s, x0:x0 + s]

    if face.size == 0:
        s = min(h, w)
        y0, x0 = (h - s) // 2, (w - s) // 2
        face = frame_bgr[y0:y0 + s, x0:x0 + s]

    return cv2.resize(face, (face_size, face_size))


def _get_frame_indices(total_frames: int, num_frames: int) -> list[int]:
    """Uniform temporal sampling (same recipe as FF++ extraction)."""
    if total_frames <= 0:
        return []
    if total_frames <= num_frames:
        return list(range(total_frames))
    step = total_frames / (num_frames + 1)
    return [int((i + 1) * step) for i in range(num_frames)]


def _read_frames(video_path: Path, num_frames: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0:
        cap.release()
        return []
    frames = []
    for idx in _get_frame_indices(n, num_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append(frame)
    cap.release()
    return frames


def _load_official_test_list(celeb_root: Path) -> tuple[set[str], set[str]]:
    """
    Parse List_of_testing_videos.txt → (real_set, fake_set).
    Each line: <label> <relative_path> with label 0=real, 1=fake.
    """
    test_file = celeb_root / "List_of_testing_videos.txt"
    if not test_file.is_file():
        raise FileNotFoundError(
            f"official test list missing: {test_file}\n"
            "Fix --celeb-root or pass --full-split for random partitioning."
        )
    real_set, fake_set = set(), set()
    for line in test_file.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        label, rel_path = int(parts[0]), parts[1]
        if label == 0:
            real_set.add(rel_path)
        else:
            fake_set.add(rel_path)
    return real_set, fake_set


def _collect_all_videos(celeb_root: Path) -> list[tuple[Path, int]]:
    """Enumerate videos under Celeb-real / YouTube-real / Celeb-synthesis."""
    samples = []
    video_exts = {".mp4", ".avi", ".mov"}
    for subdir, label in [("Celeb-real", 0), ("YouTube-real", 0), ("Celeb-synthesis", 1)]:
        d = celeb_root / subdir
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in video_exts and p.stat().st_size > 0:
                samples.append((p, label))
    return samples


def _process_videos(
    video_list: list[tuple[Path, int]],
    split_name: str,
    output_dir: Path,
    num_frames: int,
    face_size: int,
) -> tuple[int, int]:
    ok_total, fail_total = 0, 0
    (output_dir / split_name / "real").mkdir(parents=True, exist_ok=True)
    (output_dir / split_name / "fake").mkdir(parents=True, exist_ok=True)

    for vpath, label in tqdm(video_list, desc=f"[{split_name}] extract", unit="video"):
        subdir = "fake" if label == 1 else "real"
        stem = vpath.stem
        frames = _read_frames(vpath, num_frames)
        if not frames:
            fail_total += num_frames
            continue
        for fi, frame in enumerate(frames):
            out_path = output_dir / split_name / subdir / f"{stem}_f{fi}.jpg"
            if out_path.is_file():
                ok_total += 1
                continue
            face = _crop_face_and_resize(frame, face_size=face_size)
            cv2.imwrite(str(out_path), face)
            ok_total += 1
        fail_total += num_frames - len(frames)
    return ok_total, fail_total


def main():
    parser = argparse.ArgumentParser(description="Celeb-DF-V2 offline frame extraction")
    parser.add_argument("--celeb-root", type=Path, default=CELEB_VIDEO_ROOT,
                        help="Celeb-DF-v2 dataset root")
    parser.add_argument("--output-dir", type=Path, default=CELEB_FRAMES_ROOT,
                        help="Frame output directory")
    parser.add_argument("--frames-per-video", type=int, default=FRAMES_PER_VIDEO,
                        help=f"Frames per clip (default {FRAMES_PER_VIDEO})")
    parser.add_argument("--face-size", type=int, default=FACE_SIZE,
                        help=f"Square crop size (default {FACE_SIZE})")
    parser.add_argument("--full-split", action="store_true",
                        help="Random train/val/test over all videos (default: official test list only)")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    celeb_root = Path(args.celeb_root)
    output_dir = Path(args.output_dir)

    if not celeb_root.is_dir():
        raise FileNotFoundError(
            f"Celeb-DF root not found: {celeb_root}\n"
            f"Set --celeb-root to the dataset directory."
        )

    print(f"Celeb-DF-v2 root: {celeb_root}")
    print(f"output: {output_dir}")
    print(f"{args.frames_per_video} frames/video, face {args.face_size}x{args.face_size}")

    if args.full_split:
        print("\n[mode] random train/val/test split (video-level)")
        all_videos = _collect_all_videos(celeb_root)
        if not all_videos:
            raise RuntimeError(f"no videos found under {celeb_root}")

        rng = np.random.default_rng(args.seed)
        indices = list(range(len(all_videos)))
        rng.shuffle(indices)
        n = len(indices)
        n_train = int(n * args.train_ratio)
        n_val   = int(n * args.val_ratio)
        splits = {
            "train": [all_videos[i] for i in indices[:n_train]],
            "val":   [all_videos[i] for i in indices[n_train:n_train + n_val]],
            "test":  [all_videos[i] for i in indices[n_train + n_val:]],
        }
        n_real = sum(1 for _, lbl in all_videos if lbl == 0)
        n_fake = sum(1 for _, lbl in all_videos if lbl == 1)
        print(f"all videos: {len(all_videos)} (real {n_real}, fake {n_fake})")
        print(f"sizes: train {len(splits['train'])} / val {len(splits['val'])} / test {len(splits['test'])}")

        total_ok = total_fail = 0
        for split_name, vlist in splits.items():
            ok, fail = _process_videos(vlist, split_name, output_dir, args.frames_per_video, args.face_size)
            total_ok += ok; total_fail += fail
    else:
        print("\n[mode] official test list → test/real + test/fake")
        real_set, fake_set = _load_official_test_list(celeb_root)
        print(f"official list: {len(real_set)} real entries, {len(fake_set)} fake entries")

        all_videos = _collect_all_videos(celeb_root)
        video_map = {
            # keys like "Celeb-real/id0_0000.mp4"
            f"{p.parent.name}/{p.name}": (p, lbl)
            for p, lbl in all_videos
        }

        test_list: list[tuple[Path, int]] = []
        missing = []
        for rel in sorted(real_set | fake_set):
            if rel in video_map:
                test_list.append(video_map[rel])
            else:
                missing.append(rel)

        if missing:
            print(f"  [warn] {len(missing)} list entries missing on disk (example: {missing[0]})")
        print(f"videos to extract: {len(test_list)}")

        total_ok, total_fail = _process_videos(
            test_list, "test", output_dir, args.frames_per_video, args.face_size
        )

    print(f"\nDone: {total_ok} frames written, {total_fail} missed slots")
    print(f"output: {output_dir}")
    print("\nNotes:")
    print("  Cross-dataset eval: use default test/ folder")
    print("  Train on Celeb: use --full-split train/val/test/")


if __name__ == "__main__":
    main()
