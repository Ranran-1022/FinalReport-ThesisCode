"""
Emit train.txt / val.txt / test.txt paths from an extracted-frame tree.

Layouts:
1) Flat fake: frames_root/{train,val,test}/{real,fake}/*.jpg
2) Per-manipulation: .../fake/{Deepfakes,...}/*.jpg — use --type_structure

Example:
  python data_tools/make_splits_from_extracted.py [--frames_root PATH] [--type_structure]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from config.paths import FF_FRAMES_OFFICIAL_ROOT, FF_FRAMES_OFFICIAL_TYPE_ROOT, FF_FRAMES_ROOT

FAKE_TECHNIQUES = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "Other")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--frames_root",
        type=str,
        default=None,
        help="Extracted frames root (default: official flat or official_type)",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="multi_clue_face_auth/data/splits",
        help="Directory for train.txt / val.txt / test.txt",
    )
    parser.add_argument(
        "--type_structure",
        action="store_true",
        help="Per-manipulation fake subdirs → write out_dir/<Technique>/*.txt",
    )
    args = parser.parse_args()

    if args.frames_root is None:
        root = Path(FF_FRAMES_OFFICIAL_TYPE_ROOT if args.type_structure else FF_FRAMES_OFFICIAL_ROOT)
    else:
        root = Path(args.frames_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.type_structure:
        fake_base = root / "train" / "fake"
        if not fake_base.is_dir():
            print("train/fake not found; pass --frames_root pointing at official_type extract")
            return
        techniques = [d.name for d in fake_base.iterdir() if d.is_dir() and d.name in FAKE_TECHNIQUES]
        if not techniques:
            techniques = [d.name for d in fake_base.iterdir() if d.is_dir()]
        for tech in techniques:
            tech_dir = out_dir / tech
            tech_dir.mkdir(parents=True, exist_ok=True)
            for split in ("train", "val", "test"):
                lines = []
                real_dir = root / split / "real"
                if real_dir.is_dir():
                    for p in sorted(real_dir.iterdir()):
                        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                            lines.append(f"{split}/real/{p.name} 0\n")
                fake_dir = root / split / "fake" / tech
                if fake_dir.is_dir():
                    for p in sorted(fake_dir.iterdir()):
                        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                            lines.append(f"{split}/fake/{tech}/{p.name} 1\n")
                out_file = tech_dir / f"{split}.txt"
                with out_file.open("w", encoding="utf-8") as f:
                    f.writelines(lines)
                print(f"{out_file}: {len(lines)} lines")
        print(f"wrote per-technique lists under {out_dir}")
        return

    for split in ("train", "val", "test"):
        lines = []
        for label_name, label in [("real", 0), ("fake", 1)]:
            d = root / split / label_name
            if not d.is_dir():
                continue
            for p in sorted(d.iterdir()):
                if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
                    rel = f"{split}/{label_name}/{p.name}"
                    lines.append(f"{rel} {label}\n")
        out_file = out_dir / f"{split}.txt"
        with out_file.open("w", encoding="utf-8") as f:
            f.writelines(lines)
        print(f"{out_file}: {len(lines)} lines")

    print(f"lists written to {out_dir}")


if __name__ == "__main__":
    main()
