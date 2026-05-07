"""
Convert flat FF++ extracts (split/real/, split/fake/*.jpg) into official_type layout
(split/fake/<Manipulation>/*.jpg) by parsing filename prefixes.

extract_frames.py writes flat fake folders; this script shards fake frames per method.

Examples:
  python data_tools/reorganize_to_official_type.py          # legacy 6-frame defaults from paths.py
  python data_tools/reorganize_to_official_type.py --32f    # 32-frame shortcut

  python data_tools/reorganize_to_official_type.py \\
    --input-dir  /root/autodl-tmp/FF++_extracted_frames_official_32f \\
    --output-dir /root/autodl-tmp/FF++_extracted_frames_official_type_32f
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from config.paths import (
    FF_FRAMES_OFFICIAL_ROOT,
    FF_FRAMES_OFFICIAL_TYPE_ROOT,
    FF_FRAMES_32F_ROOT,
    FF_FRAMES_32F_TYPE_ROOT,
)

FAKE_TECHNIQUES = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FaceShifter", "Other")


def _technique_from_stem(stem: str) -> str:
    """Infer manipulation name from filename stem, e.g. Deepfakes_original_071_054 -> Deepfakes."""
    for tech in FAKE_TECHNIQUES:
        if stem.startswith(tech + "_") or stem == tech:
            return tech
    if "_" in stem:
        return stem.split("_", 1)[0] if stem.split("_", 1)[0] else "Other"
    return "Other"


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _copy_or_link(src_file: Path, dst_file: Path, symlink: bool) -> None:
    """Copy or symlink; skip if destination exists and is newer/equal."""
    if dst_file.exists():
        if symlink or dst_file.stat().st_mtime >= src_file.stat().st_mtime:
            return
    if symlink:
        dst_file.symlink_to(src_file.resolve())
    else:
        shutil.copy2(src_file, dst_file)


def reorganize(src: Path, dst: Path, symlink: bool) -> None:
    """flat → type directory transform."""
    from tqdm import tqdm

    if not src.is_dir():
        raise FileNotFoundError(
            f"input directory missing: {src}\n"
            "run: python data_tools/extract_frames.py"
        )

    stats: dict[str, int] = {"real": 0, "fake": 0, "skip": 0}

    for split in ("train", "val", "test"):
        real_src = src / split / "real"
        real_dst = dst / split / "real"
        if real_src.is_dir():
            real_dst.mkdir(parents=True, exist_ok=True)
            files = [p for p in real_src.iterdir()
                     if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
            for p in tqdm(files, desc=f"[{split}/real]", unit="frame", leave=False):
                out = real_dst / p.name
                if out.exists():
                    stats["skip"] += 1
                else:
                    _copy_or_link(p, out, symlink)
                    stats["real"] += 1

        fake_src = src / split / "fake"
        if not fake_src.is_dir():
            continue
        files = [p for p in fake_src.iterdir()
                 if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        for p in tqdm(files, desc=f"[{split}/fake]", unit="frame", leave=False):
            tech = _technique_from_stem(p.stem)
            fake_dst = dst / split / "fake" / tech
            fake_dst.mkdir(parents=True, exist_ok=True)
            out = fake_dst / p.name
            if out.exists():
                stats["skip"] += 1
            else:
                _copy_or_link(p, out, symlink)
                stats["fake"] += 1

    print(f"\nreorganized → {dst}")
    print(f"  new real frames: {stats['real']}")
    print(f"  new fake frames: {stats['fake']} (per-manipulation subdirs)")
    print(f"  skipped existing: {stats['skip']}")
    print("  layout: split/real/*.jpg | split/fake/{Deepfakes,...}/*.jpg")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Shard flat fake folders into per-manipulation official_type layout"
    )
    parser.add_argument(
        "--32f", dest="use_32f", action="store_true",
        help="Shortcut: FF++_extracted_frames_official_32f → official_type_32f",
    )
    parser.add_argument(
        "--input-dir", type=Path, default=None,
        help="Flat input root (defaults depend on --32f)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Type-layout output root",
    )
    parser.add_argument(
        "--symlink", action="store_true",
        help="Symlink instead of copy (saves disk; Linux-friendly)",
    )
    args = parser.parse_args()

    if args.use_32f:
        default_src = FF_FRAMES_32F_ROOT
        default_dst = FF_FRAMES_32F_TYPE_ROOT
    else:
        default_src = FF_FRAMES_OFFICIAL_ROOT
        default_dst = FF_FRAMES_OFFICIAL_TYPE_ROOT

    src = Path(args.input_dir) if args.input_dir else default_src
    dst = Path(args.output_dir) if args.output_dir else default_dst

    mode = "symlink" if args.symlink else "copy"
    print(f"input (flat): {src}")
    print(f"output (type): {dst}")
    print(f"mode: {mode}")

    reorganize(src, dst, args.symlink)


if __name__ == "__main__":
    main()
