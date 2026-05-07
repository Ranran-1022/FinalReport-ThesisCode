r"""
Batch extractor: FF++ (c23) + Celeb-DF-V2 in one command.

1) FF++ → FF++_extracted_frames_official_32f/ (flat)
2) Celeb official test list → Celeb-DF-v2_frames/test/

Then run reorganize_to_official_type.py --32f to shard FF++ fakes per manipulation.

MTCNN uses CUDA when available (~4× faster than CPU on typical boxes).

Rough runtime (order-of-magnitude):
  FF++ ~160k frames: ~1.3h GPU / ~5.8h CPU
  Celeb test ~17k frames: ~0.1h GPU / ~0.6h GPU

Examples:
  python data_tools/extract_all_frames.py
  python data_tools/extract_all_frames.py --skip-celeb
  python data_tools/extract_all_frames.py --skip-ffpp --celeb-full-split
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _print_section(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def run_ffpp(args) -> None:
    """FF++ extraction via data_tools.extract_frames helpers."""
    import data_tools.extract_frames as ef
    from config.paths import FF_FRAMES_32F_ROOT, FF_VIDEO_ROOT

    ff_root = Path(args.ff_root) if args.ff_root else FF_VIDEO_ROOT
    output_dir = Path(args.ffpp_output) if args.ffpp_output else FF_FRAMES_32F_ROOT

    _print_section(f"FF++ frames → {output_dir}")
    print(f"videos: {ff_root}")
    print(f"{args.frames_per_video} frames/video | face {args.face_size}x{args.face_size}")

    import pandas as pd
    import numpy as np
    from tqdm import tqdm
    from data_tools.ffpp_splits_loader import (
        get_split_for_video, load_official_splits,
    )

    csv_path = ff_root / "csv" / "FF++_Metadata.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV missing: {csv_path}\nexpected videos under {ff_root}")

    df = pd.read_csv(csv_path)
    paths = [ff_root / fp for fp in df["File Path"].astype(str)]
    labels = (df["Label"].astype(str) == "FAKE").astype(int)
    file_paths = df["File Path"].astype(str).tolist()
    indices = [i for i, p in enumerate(paths) if p.is_file()]

    train_pairs, val_pairs, test_pairs, train_ids, val_ids, test_ids = load_official_splits()
    split_map: dict[str, list[int]] = {}
    for i in indices:
        sp = get_split_for_video(
            file_paths[i], train_pairs, val_pairs, test_pairs, train_ids, val_ids, test_ids
        )
        if sp:
            split_map.setdefault(sp, []).append(i)

    unmatched = len(indices) - sum(len(v) for v in split_map.values())
    if unmatched:
        print(f"  [note] skipped {unmatched} videos with no official-split match")

    for split_name in ("train", "val", "test"):
        (output_dir / split_name / "real").mkdir(parents=True, exist_ok=True)
        (output_dir / split_name / "fake").mkdir(parents=True, exist_ok=True)

    todo = [(sp, i) for sp, idx_list in split_map.items() for i in idx_list]
    print(f"{len(todo)} videos (official 720/140/140)")

    ok = fail = 0
    for split_name, i in tqdm(todo, desc="FF++ extract", unit="video"):
        vpath = paths[i]
        subdir = "fake" if int(labels.iloc[i]) else "real"
        stem = ef._path_to_stem(df["File Path"].iloc[i])
        frames = ef._read_frames(vpath, num_frames=args.frames_per_video)
        if not frames:
            fail += args.frames_per_video
            continue
        for fi, frame in enumerate(frames):
            out = output_dir / split_name / subdir / f"{stem}_f{fi}.jpg"
            if out.is_file():
                ok += 1
                continue
            face = ef._crop_face_and_resize(frame, face_size=args.face_size)
            import cv2
            cv2.imwrite(str(out), face)
            ok += 1
        fail += args.frames_per_video - len(frames)

    print(f"\nFF++ done: {ok} frames ok, {fail} missed slots")
    print(f"output: {output_dir}")
    print("next: python data_tools/reorganize_to_official_type.py --32f --symlink")


def run_celeb(args) -> None:
    """Celeb-DF extraction via extract_celeb_frames helpers."""
    import data_tools.extract_celeb_frames as ec
    from config.paths import CELEB_VIDEO_ROOT, CELEB_FRAMES_ROOT

    celeb_root = Path(args.celeb_root) if args.celeb_root else CELEB_VIDEO_ROOT
    output_dir = Path(args.celeb_output) if args.celeb_output else CELEB_FRAMES_ROOT

    _print_section(f"Celeb-DF-V2 frames → {output_dir}")
    print(f"videos: {celeb_root}")
    mode = "random train/val/test" if args.celeb_full_split else "official test list"
    print(f"mode: {mode}")
    print(f"{args.frames_per_video} frames/video | face {args.face_size}x{args.face_size}")

    import numpy as np

    if args.celeb_full_split:
        all_videos = ec._collect_all_videos(celeb_root)
        rng = np.random.default_rng(42)
        indices = list(range(len(all_videos)))
        rng.shuffle(indices)
        n = len(indices)
        n_train = int(n * 0.7)
        n_val   = int(n * 0.1)
        splits = {
            "train": [all_videos[i] for i in indices[:n_train]],
            "val":   [all_videos[i] for i in indices[n_train:n_train + n_val]],
            "test":  [all_videos[i] for i in indices[n_train + n_val:]],
        }
        n_real = sum(1 for _, lbl in all_videos if lbl == 0)
        n_fake = sum(1 for _, lbl in all_videos if lbl == 1)
        print(f"all videos {len(all_videos)} (real={n_real}, fake={n_fake})")
        ok = fail = 0
        for split_name, vlist in splits.items():
            o, f = ec._process_videos(vlist, split_name, output_dir, args.frames_per_video, args.face_size)
            ok += o; fail += f
    else:
        real_set, fake_set = ec._load_official_test_list(celeb_root)
        all_videos = ec._collect_all_videos(celeb_root)
        video_map = {f"{p.parent.name}/{p.name}": (p, lbl) for p, lbl in all_videos}
        test_list = [video_map[r] for r in sorted(real_set | fake_set) if r in video_map]
        missing = len(real_set | fake_set) - len(test_list)
        if missing:
            print(f"  [warn] {missing} list entries missing on disk")
        print(f"official test videos to extract: {len(test_list)} (list real={len(real_set)}, fake={len(fake_set)})")
        ok, fail = ec._process_videos(test_list, "test", output_dir, args.frames_per_video, args.face_size)

    print(f"\nCeleb-DF done: {ok} frames ok, {fail} missed slots")
    print(f"output: {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract FF++ + Celeb-DF-V2 frames (MTCNN uses GPU when available)"
    )
    parser.add_argument("--skip-ffpp", action="store_true", help="Skip FF++")
    parser.add_argument("--skip-celeb", action="store_true", help="Skip Celeb-DF-V2")
    parser.add_argument("--celeb-full-split", action="store_true",
                        help="Random Celeb train/val/test (default: official test list)")
    parser.add_argument("--ff-root", default=None, help="FF++ video root")
    parser.add_argument("--celeb-root", default=None, help="Celeb-DF-v2 root")
    parser.add_argument("--ffpp-output", default=None, help="FF++ flat output dir")
    parser.add_argument("--celeb-output", default=None, help="Celeb output dir")
    parser.add_argument("--frames-per-video", type=int, default=32, help="Frames per video (default 32)")
    parser.add_argument("--face-size", type=int, default=224, help="Square face size (default 224)")
    args = parser.parse_args()

    if args.skip_ffpp and args.skip_celeb:
        print("both --skip-ffpp and --skip-celeb: nothing to do.")
        return

    # Warm up MTCNN once (prints device)
    import data_tools.extract_frames as ef
    ef._get_mtcnn()

    if not args.skip_ffpp:
        run_ffpp(args)

    if not args.skip_celeb:
        run_celeb(args)

    _print_section("All done")
    if not args.skip_ffpp:
        print("FF++ next: python data_tools/reorganize_to_official_type.py --32f --symlink")
    if not args.skip_celeb:
        print("Celeb frames ready for cross-dataset eval (see eval/)")


if __name__ == "__main__":
    main()
