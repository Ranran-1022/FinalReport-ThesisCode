"""
Central path configuration. All scripts import from here for consistent data layout.
- Example (AutoDL): data disk autodl-tmp; frame extracts live under FRAMES_BASE
- FF++ videos: FaceForensics++_C23 (used when running extract_frames)
- Celeb-DF-V2: CELEB_VIDEO_ROOT for cross-dataset generalization tests

Two FF++ frame protocols may coexist for ablations:
  Legacy 6 frames/video @ 224×224 (thesis default)
  Newer 32 frames/video @ 224×224 (common in DeepfakeBench-style setups)
"""
from pathlib import Path

# Root for extracted frames and related artifacts
FRAMES_BASE = Path("/root/autodl-tmp")

# Generic dataset root (videos, etc.)
DATA_ROOT = FRAMES_BASE

# ── FF++ raw videos ───────────────────────────────────────────────────────────
FF_VIDEO_ROOT = FRAMES_BASE / "FaceForensics++_C23"

# ── FF++ extracted frames (legacy 6 f/v, keep existing folders) ────────────
FF_FRAMES_OFFICIAL_ROOT      = FRAMES_BASE / "FF++_extracted_frames_official"
FF_FRAMES_OFFICIAL_TYPE_ROOT = FRAMES_BASE / "FF++_extracted_frames_official_type"

# ── FF++ extracted frames (32 f/v, 224×224; common in recent papers) ─────────
# Typical: python data_tools/extract_frames.py writes here by default
FF_FRAMES_32F_ROOT      = FRAMES_BASE / "FF++_extracted_frames_official_32f"
FF_FRAMES_32F_TYPE_ROOT = FRAMES_BASE / "FF++_extracted_frames_official_type_32f"

# ── Celeb-DF-V2 ───────────────────────────────────────────────────────────────
# Expected layout:
#   Celeb-real/
#   Celeb-synthesis/
#   YouTube-real/          (optional)
#   List_of_testing_videos.txt
CELEB_VIDEO_ROOT   = FRAMES_BASE / "Celeb-DF-v2"
CELEB_FRAMES_ROOT  = FRAMES_BASE / "Celeb-DF-v2_frames"   # frame extract output for cross-dataset eval

# ── Legacy aliases (avoid for new work) ───────────────────────────────────────
FF_FRAMES_ROOT          = FRAMES_BASE / "FF++_extracted_frames"
FF_FRAMES_FULLFRAME_ROOT = FRAMES_BASE / "FF++_extracted_frames_fullframe"
