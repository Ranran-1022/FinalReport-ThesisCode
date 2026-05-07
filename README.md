# Multi-Cue Face Anti-Spoofing / Deepfake Detection

PyTorch codebase for training and evaluating **spatial**, **frequency (F3-style FAD)**, and **three-branch fusion** models on FaceForensics++–style frame datasets.

**Thesis protocol:** this project’s reported experiments use **6 frames per video**. Prefer YAML presets under **`multi_clue_face_auth/configs/6f_new/`** and the **`checkpoints_6f_new`** checkpoint root unless you intentionally reproduce other sampling rates.

**Frequency branch in our work:** frequency-only training that matches the aligned full-resolution FAD recipe is configured in **`configs/train_freq_our_frequency_branch.yaml`** (formerly named `train_freq_only_f3_fad_align_f3net.yaml`). Use `--mode freq` with that file.

---

## Repository layout

Run all commands from the **repository root** (the folder that contains `multi_clue_face_auth/`, `eval/`, `data_tools/`, and `config/`).

```
.
├── config/
│   └── paths.py                 # Central paths: FF++ frames roots, video roots, Celeb-DF paths
├── datasets/
│   ├── faceforensics_dataset.py # FF++ image/video datasets
│   └── perturbations.py         # JPEG / blur perturbations for robustness-style evaluation
├── data_tools/
│   ├── ffpp_splits_loader.py
│   ├── extract_frames.py        # Extract + crop frames from videos
│   ├── make_splits.py
│   ├── make_splits_from_extracted.py
│   ├── reorganize_to_official_type.py  # Flat → per-manipulation folder layout
│   └── ffpp_official_splits/    # Official split JSONs (720 / 140 / 140)
├── multi_clue_face_auth/
│   ├── train.py                 # CLI entry: --config, --mode {spatial,freq,multi}
│   ├── models/
│   │   ├── classifiers.py       # SpatialClassifier, FreqClassifier, factory helpers
│   │   ├── spatial_net.py
│   │   ├── f3_fad.py            # FAD / frequency pathway implementations
│   │   └── fusion_net.py        # Fusion heads (e.g. attention-based)
│   ├── data/
│   │   ├── transforms.py
│   │   └── dataloaders.py
│   ├── training/
│   │   ├── runners.py           # run_spatial_only, run_freq_only, run_multi_three_branches
│   │   └── eval_utils.py
│   ├── utils/
│   │   ├── config.py            # YAML loading
│   │   ├── dct_utils.py
│   │   ├── metrics.py
│   │   └── seed.py
│   └── configs/                 # Training YAML presets (see below)
├── eval/
│   ├── __main__.py              # python -m eval
│   ├── run.py                   # Main evaluation CLI
│   ├── run_perturbation.py
│   └── run_robustness.py
└── f3net_paper/
    └── pretrained/              # Placeholder for Xception weights (see below)
```

---

## Training configs: `configs/` vs `configs/6f_new/`

Nothing in the Python code **imports** a fixed YAML path. Every experiment picks a file explicitly via `--config`.

| Location | Role |
|----------|------|
| **`multi_clue_face_auth/configs/6f_new/`** | **Primary for this thesis:** **6 frames/video**, `ckpt_root` usually **`checkpoints_6f_new`**, with notes on fusion warm-start from spatial + frequency branches on the **same** 6-frame data. |
| **`multi_clue_face_auth/configs/`** | Additional presets (e.g. `checkpoints`, `checkpoints-fusion-from-freq`) if you run **other** frame counts or want shared templates; keep `frames_root` / `ckpt_root` aligned with the data on disk. |

Always keep **`data_root`**, **`frames_root` / path overrides**, and **`ckpt_root`** consistent with the dataset you actually use.

### Inventory (quick reference)

**Root `configs/`**

| File | Typical use |
|------|-------------|
| `train_multi_type.yaml` | Per-manipulation **three-branch** training (`freq.mode: f3_fad`), `data_root: official_type`, fusion checkpoints under `checkpoints-fusion-from-freq`. |
| `train_multi_all.yaml` | **All four** FF++ manipulations jointly, merged real/fake ratio handling in YAML comments. |
| `train_freq_our_frequency_branch.yaml` | **Our frequency-only branch:** full-resolution aligned FAD (same recipe as described for F3-Net-style FAD); `--mode freq`. |
| `train_spatial.yaml` | Spatial-only EfficientNet-B0 baseline; `--mode spatial`. |
| `train_spatial_efficientnet_b4.yaml`, `train_spatial_xception.yaml` | Spatial-only with alternate backbones. |
| `train_spatial_all_b0.yaml`, `train_spatial_all_b4.yaml`, `train_spatial_all_xception.yaml` | Spatial-only **all-manipulation** variants. |

**`configs/6f_new/`**

| File | Typical use |
|------|-------------|
| `train_spatial_b0_6f.yaml`, `train_freq_6f.yaml` | Single-branch presets for the **6f** protocol. |
| `train_multi_6f.yaml` | Three-branch fusion for 6f; expects compatible `--spatial-init-ckpt` / `--freq-init-ckpt` when noted in comments. |
| `train_multi_all_6f.yaml` | All-manipulation fusion under **`checkpoints_6f_new`**. |
| `train_multi_all_v2.yaml`, `train_multi_f2f_v2.yaml` | Recipe variants (hyperparameters / protocol tweaks—read comments inside). |
| `train_multi_xception_6f.yaml` | Multi-branch with Xception spatial pathway for 6f. |
| `train_multi_xcep299_f2f.yaml` | Higher-resolution (299×299) Face2Face-oriented preset with matched `fad_grid_size`. |

---

## Quick start

### 1. Configure paths

Edit **`config/paths.py`** so `FRAMES_BASE`, `FF_VIDEO_ROOT`, and the `FF_FRAMES_*` roots point to **your** disks. The file documents **two** FF++ frame conventions (6-frame legacy vs 32-frame “standard” extracts).

### 2. Prepare data

```bash
# Extract frames (adjust flags to match your protocol; see paths.py)
python data_tools/extract_frames.py --official-splits --frames-per-video 6

# Optional: reorganize flat splits into official_type (fake/<ManipulationName>/...)
python data_tools/reorganize_to_official_type.py
```

Configs that set `data_root: official_type` expect the **per-manipulation** tree produced by `reorganize_to_official_type.py`.

### 3. Train (`multi_clue_face_auth`)

```bash
# Frequency-only branch used in our paper (aligned FAD; thesis uses 6-frame data — pair with 6f paths/checkpoints)
python -m multi_clue_face_auth.train \
  --config multi_clue_face_auth/configs/train_freq_our_frequency_branch.yaml \
  --mode freq

# Three-branch fusion (example: default YAML + optional CLI overrides)
python -m multi_clue_face_auth.train \
  --config multi_clue_face_auth/configs/train_multi_type.yaml \
  --mode multi

# Spatial-only / frequency-only using the same YAML backbone settings
python -m multi_clue_face_auth.train \
  --config multi_clue_face_auth/configs/train_multi_type.yaml \
  --mode spatial

python -m multi_clue_face_auth.train \
  --config multi_clue_face_auth/configs/train_multi_type.yaml \
  --mode freq
```

Useful CLI overrides (see `train.py`): `--fake-technique`, `--frames-root`, `--backbone`, `--freq-init-ckpt`, `--spatial-init-ckpt`.

**6-frame experiment example:**

```bash
python -m multi_clue_face_auth.train \
  --config multi_clue_face_auth/configs/6f_new/train_multi_6f.yaml \
  --mode multi \
  --fake-technique Face2Face \
  --spatial-init-ckpt "<path>/spatial_efficientnet_b0_best.pt" \
  --freq-init-ckpt "<path>/freq_best.pt"
```

### 4. Evaluate

```bash
python -m eval --ckpt checkpoints/Deepfakes/multi_f3_fad/multi_three_branches_best.pt

python -m eval --mode spatial --ckpt checkpoints/<technique>/spatial/spatial_efficientnet_b0_best.pt

python -m eval --mode freq --ckpt checkpoints/<technique>/freq_f3_fad/freq_best.pt

python -m eval.run_perturbation --all
```

Match **`--data-root`** and **`--fake-technique`** to the dataset used at training time when defaults differ.

### 5. Pretrained Xception (FAD pathway)

Several YAML files reference:

`f3net_paper/pretrained/xception-b5690688.pth`

Download the official ImageNet Xception weights (e.g. from the Cadene `pretrainedmodels` mirror) and place the file under `f3net_paper/pretrained/`. This checkout may only ship **`f3net_paper/pretrained/README.txt`** as a pointer; the rest of a standalone F3-Net reproduction is **not** guaranteed to be present in every export of this repository.

---

## Implementation notes

- **Fusion efficiency**: The multi-branch runner uses a single forward through each spatial/frequency backbone per batch and an attention-style fusion head (see `training/runners.py` and `models/fusion_net.py`).
- **Frequency mode**: `freq.mode: f3_fad` enables the FAD-style pathway with configurable `fad_grid_size`, `align_f3net_fad`, etc. Training stability is sensitive to learning-rate multipliers and normalization when changing backbone or DCT settings.
- **`train_multi_type.yaml` vs `train_spatial.yaml`**: Both can use `official_type`; older docs sometimes contrasted `official_type` with a flat `official` layout—verify `data_root` in the YAML you choose matches your on-disk structure.

---

## Dependencies

Install PyTorch (CUDA build if needed), PyYAML, and common scientific-Python stack (`numpy`, `tqdm`, `Pillow`, etc.) compatible with your environment. This tree does not ship a pinned `requirements.txt`; mirror versions from your lab environment or export them after a successful install.
