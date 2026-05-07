"""
Evaluation package: three-branch comparison (image_only, frequency_only, multi_clue).

Examples:
  python -m eval
  python -m eval --mode multi --ckpt checkpoints/Deepfakes/multi_f3_fad/multi_three_branches_best.pt
  python -m eval --mode spatial --ckpt checkpoints/_official_flat/spatial/spatial_efficientnet_b0_best.pt
"""
from .run import main

__all__ = ["main"]
