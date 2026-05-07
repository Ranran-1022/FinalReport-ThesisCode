"""
Create train/val/test txt lists from a flat real/ + fake/ folder layout.

Example:
  python data_tools/make_splits.py --data_root "/path/with/real_and_fake" --out_dir "/path/out"
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np


def collect_images(root: Path) -> List[Tuple[str, int]]:
    items: List[Tuple[str, int]] = []
    for label_name, label in [("real", 0), ("fake", 1)]:
        cls_dir = root / label_name
        if not cls_dir.exists():
            continue
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"):
            for p in cls_dir.rglob(ext):
                rel = p.relative_to(root).as_posix()
                items.append((rel, label))
    return items


def split_indices(n: int, val_ratio: float, test_ratio: float, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)
    n_train = n - n_val - n_test
    train_idx = idx[:n_train]
    val_idx = idx[n_train : n_train + n_val]
    test_idx = idx[n_train + n_val :]
    return train_idx, val_idx, test_idx


def write_split(path: Path, items: List[Tuple[str, int]], indices: np.ndarray) -> None:
    with path.open("w", encoding="utf-8") as f:
        for i in indices:
            rel, label = items[int(i)]
            f.write(f"{rel} {label}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create train/val/test splits from real/fake folder structure.")
    parser.add_argument("--data_root", type=str, required=True, help="Root directory containing real/ and fake/ subdirs")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for txt splits")
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    items = collect_images(root)
    if not items:
        raise SystemExit(f"No images found under {root}. Expecting real/ and fake/ subfolders.")

    n = len(items)
    train_idx, val_idx, test_idx = split_indices(n, args.val_ratio, args.test_ratio, args.seed)

    write_split(out_dir / "train.txt", items, train_idx)
    write_split(out_dir / "val.txt", items, val_idx)
    write_split(out_dir / "test.txt", items, test_idx)

    print(f"Total {n} images -> train {len(train_idx)}, val {len(val_idx)}, test {len(test_idx)}")
    print(f"Splits saved to {out_dir}")


if __name__ == "__main__":
    main()
