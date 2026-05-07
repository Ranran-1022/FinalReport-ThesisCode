"""
Matches f3net_paper.models.get_xcep_state_dict: load Cadene Xception ImageNet weights (xception-b5690688.pth).
Used for optional FadFreqNet pretraining, aligned with F3-Net _init_xcep_fad.
"""
from __future__ import annotations

from pathlib import Path
from typing import Union

import torch


def get_xcep_state_dict(pretrained_path: Union[str, Path], map_location: Union[str, torch.device] = "cpu"):
    path = Path(pretrained_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Xception pretrained weights not found: {path}\n"
            "Download http://data.lip6.fr/cadene/pretrainedmodels/xception-b5690688.pth "
            "into f3net_paper/pretrained/ or set model.fad_xception_pretrained in your YAML."
        )
    try:
        state_dict = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        state_dict = torch.load(path, map_location=map_location)
    if any(k.startswith("module.") for k in state_dict):
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    for name, weights in list(state_dict.items()):
        if "pointwise" in name:
            state_dict[name] = weights.unsqueeze(-1).unsqueeze(-1)
    return {k: v for k, v in state_dict.items() if "fc" not in k and "last_linear" not in k}
