from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Literal

import yaml

TrainMode = Literal["spatial", "freq", "multi"]


def _freq_mode(cfg: Dict[str, Any]) -> str:
    return str((cfg.get("freq") or {}).get("mode", "dct"))


def training_technique_subdir(cfg: Dict[str, Any]) -> str:
    """
    Subdirectory under checkpoints keyed by data.fake_technique.
    Uses _official_flat when fake_technique is unset (e.g. some flat official splits).
    """
    ft = (cfg.get("data") or {}).get("fake_technique")
    if ft is not None and str(ft).strip():
        return str(ft).strip()
    return "_official_flat"


def training_variant_subdir(cfg: Dict[str, Any], mode: TrainMode) -> str:
    """
    Experiment variant under each technique: multi_f3_fad, freq_dct, spatial, etc.
    """
    m = mode.lower()
    if m == "spatial":
        return "spatial"
    fm = _freq_mode(cfg)
    if m == "freq":
        return f"freq_{fm}"
    if m == "multi":
        return f"multi_{fm}"
    return m


def resolve_train_ckpt_dir(cfg: Dict[str, Any], mode: TrainMode) -> Path:
    """
    Resolve directory where training saves weights.

    - ckpt_layout=flat: use train.ckpt_dir (default checkpoints), legacy flat layout.
    - ckpt_layout=by_technique (default): {ckpt_root}/{technique}/{variant}/
      e.g. checkpoints/Deepfakes/multi_f3_fad/
    - ckpt_layout=explicit: use train.ckpt_dir only for custom paths.
    """
    train = cfg.get("train") or {}
    layout = str(train.get("ckpt_layout", "by_technique")).lower().strip()
    if layout == "explicit":
        return ensure_dir(Path(train.get("ckpt_dir", "checkpoints")))
    if layout == "flat":
        return ensure_dir(Path(train.get("ckpt_dir", "checkpoints")))
    # by_technique
    root = Path(train.get("ckpt_root", "checkpoints"))
    tech = training_technique_subdir(cfg)
    variant = training_variant_subdir(cfg, mode)
    return ensure_dir(root / tech / variant)


def load_yaml(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        return {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a dict, got: {type(cfg)}")
    return cfg


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
