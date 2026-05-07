"""
Official FaceForensics++ splits (720 train / 140 val / 140 test).

Splits are **identity-disjoint** across train/val/test to reduce leakage.
Forgery clips inherit the split of their source real identity pair.

Source: https://github.com/ondyari/FaceForensics/blob/master/dataset/splits/
"""
from __future__ import annotations

import json
from pathlib import Path

SPLITS_DIR = Path(__file__).resolve().parent / "ffpp_official_splits"
SPLITS_URL = "https://raw.githubusercontent.com/ondyari/FaceForensics/master/dataset/splits/{}.json"


def _load_json_from_url(name: str) -> list:
    """Download split JSON from GitHub raw."""
    import urllib.request

    url = SPLITS_URL.format(name)
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.loads(resp.read().decode())


def load_custom_splits() -> tuple[
    set[tuple[str, str]], set[tuple[str, str]], set[tuple[str, str]],
    set[str], set[str], set[str],
]:
    """
    Load custom_train/val/test.json from ffpp_official_splits (e.g. Kaggle-aligned lists).
    Produce via generate_custom_splits.py.
    """
    train_pairs, val_pairs, test_pairs = set(), set(), set()
    for name, dest in [("custom_train", train_pairs), ("custom_val", val_pairs), ("custom_test", test_pairs)]:
        path = SPLITS_DIR / f"{name}.json"
        if not path.is_file():
            raise FileNotFoundError(
                f"missing {path}\n"
                f"run: python data_tools/generate_custom_splits.py"
            )
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for pair in data:
            if len(pair) >= 2:
                dest.add((_norm_id(pair[0]), _norm_id(pair[1])))

    train_ids = {x for p in train_pairs for x in p}
    val_ids = {x for p in val_pairs for x in p}
    test_ids = {x for p in test_pairs for x in p}
    return train_pairs, val_pairs, test_pairs, train_ids, val_ids, test_ids


def load_official_splits() -> tuple[
    set[tuple[str, str]], set[tuple[str, str]], set[tuple[str, str]],
    set[str], set[str], set[str],
]:
    """
    Load official train/val/test identity pairs.
    Returns (train_pairs, val_pairs, test_pairs, train_ids, val_ids, test_ids).
    pairs encode fake clips id1_id2; ids are unique identities appearing in pairs (for REAL clips).
    """
    train_pairs, val_pairs, test_pairs = set(), set(), set()

    for name, dest in [("train", train_pairs), ("val", val_pairs), ("test", test_pairs)]:
        local_path = SPLITS_DIR / f"{name}.json"
        if local_path.is_file():
            with open(local_path, encoding="utf-8") as f:
                data = json.load(f)
        else:
            try:
                data = _load_json_from_url(name)
                SPLITS_DIR.mkdir(parents=True, exist_ok=True)
                with open(local_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=1)
            except Exception as e:
                raise FileNotFoundError(
                    f"cannot load official split {name}.json\n"
                    f"download manually to {local_path}\n"
                    f"URL: {SPLITS_URL.format(name)}\n"
                    f"error: {e}"
                ) from e

        for pair in data:
            if len(pair) >= 2:
                dest.add((_norm_id(pair[0]), _norm_id(pair[1])))

    train_ids = {x for p in train_pairs for x in p}
    val_ids = {x for p in val_pairs for x in p}
    test_ids = {x for p in test_pairs for x in p}

    return train_pairs, val_pairs, test_pairs, train_ids, val_ids, test_ids


def _norm_id(s: str) -> str:
    """Zero-pad numeric IDs to width 3 for matching official lists ("71" -> "071")."""
    s = str(s).strip()
    return s.zfill(3) if s.isdigit() else s


def _extract_id_from_path(rel_path: str) -> tuple[str | None, str | None]:
    """
    Parse CSV File Path into (real_id, fake_pair).
    REAL: (id, None), e.g. "071" -> ("071", None)
    FAKE: (None, (id1, id2)), e.g. "071_054" -> (None, ("071", "054"))
    Supports FF++ naming plus FaceForensics 2.0 / DeepFakeDetection variants.
    Returns (None, None) when parsing fails.
    """
    stem = Path(rel_path).stem
    # FaceForensics 2.0: take segment before "__"
    if "__" in stem:
        stem = stem.split("__")[0]
    # Some FF++ variants use original_XXX
    if stem.startswith("original_"):
        stem = stem[9:]
    # Strip method prefix to recover id pair
    for prefix in ("Deepfakes_", "Face2Face_", "FaceSwap_", "NeuralTextures_", "FaceShifter_"):
        if stem.startswith(prefix):
            stem = stem[len(prefix) :]
            break
    if "_" in stem:
        parts = stem.split("_", 1)
        if len(parts[0]) <= 4 and len(parts[1]) <= 4:
            return (None, (_norm_id(parts[0]), _norm_id(parts[1])))
    else:
        if stem and len(stem) <= 4 and stem.isdigit():
            return (_norm_id(stem), None)
    return (None, None)


def get_split_for_video(
    rel_path: str,
    train_pairs, val_pairs, test_pairs,
    train_ids, val_ids, test_ids,
) -> str | None:
    """
    Map CSV File Path to "train" | "val" | "test" or None if unmatched.
    """
    real_id, fake_pair = _extract_id_from_path(rel_path)
    if fake_pair is not None:
        if fake_pair in train_pairs:
            return "train"
        if fake_pair in val_pairs:
            return "val"
        if fake_pair in test_pairs:
            return "test"
    elif real_id is not None:
        if real_id in train_ids:
            return "train"
        if real_id in val_ids:
            return "val"
        if real_id in test_ids:
            return "test"
    return None
