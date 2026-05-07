"""
Frequency-domain features: DCT / FFT magnitude maps (F3-Net–style and patch-level DCT patterns).
- Full-image and 8×8 block DCT with zigzag frequency bands
- Normalization: fixed range or percentile adaptive
- Multi-channel modes: gray / rgb / bands / block / block_highpass
"""
from __future__ import annotations

from typing import Literal, Tuple

import numpy as np

# Zigzag order for 8×8 DCT (JPEG-style), used for block frequency bands
ZIGZAG_8x8 = [
    (0, 0), (0, 1), (1, 0), (2, 0), (1, 1), (0, 2), (0, 3), (1, 2), (2, 1), (3, 0),
    (4, 0), (3, 1), (2, 2), (1, 3), (0, 4), (0, 5), (1, 4), (2, 3), (3, 2), (4, 1),
    (5, 0), (6, 0), (5, 1), (4, 2), (3, 3), (2, 4), (1, 5), (0, 6), (0, 7), (1, 6),
    (2, 5), (3, 4), (4, 3), (5, 2), (6, 1), (7, 0), (7, 1), (6, 2), (5, 3), (4, 4),
    (3, 5), (2, 6), (1, 7), (2, 7), (3, 6), (4, 5), (5, 4), (6, 3), (7, 2), (7, 3),
    (6, 4), (5, 5), (4, 6), (3, 7), (4, 7), (5, 6), (6, 5), (7, 4), (7, 5), (6, 6),
    (5, 7), (6, 7), (7, 6), (7, 7),
]


def to_gray_uint8(rgb: np.ndarray) -> np.ndarray:
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB, got {rgb.shape}")
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    gray = (0.299 * r + 0.587 * g + 0.114 * b).astype(np.float32)
    return np.clip(gray, 0, 255).astype(np.uint8)


def highpass_residual(
    gray: np.ndarray,
    sigma: float = 3.0,
    norm_mode: str = "percentile",
) -> np.ndarray:
    """
    High-frequency residual: gray - GaussianBlur(gray); emphasizes edges, noise, and forgery cues.
    Similar in spirit to SRM / NoisePrint-style pipelines (suppress low frequency, keep high).
    Output [0,1] float32; can be stacked to 3 channels before ImageNet normalization.
    """
    from scipy.ndimage import gaussian_filter
    gray_f = gray.astype(np.float32) / 255.0
    low = gaussian_filter(gray_f, sigma=sigma, mode="reflect")
    residual = gray_f - low
    # Residual may be signed; use magnitude then normalize (high-frequency energy)
    residual = np.abs(residual)
    if norm_mode == "percentile":
        lo, hi = float(np.percentile(residual, 1)), float(np.percentile(residual, 99))
        if hi - lo < 1e-9:
            return np.zeros_like(residual, dtype=np.float32)
        out = np.clip((residual - lo) / (hi - lo), 0.0, 1.0)
    else:
        out = np.clip(residual * 10.0, 0.0, 1.0)  # heuristic scale
    return out.astype(np.float32)


def _single_channel_freq(x: np.ndarray, method: str, log_scale: bool, eps: float) -> np.ndarray:
    """Single-channel magnitude spectrum."""
    x = x.astype(np.float32) - x.mean()
    if method == "dct":
        try:
            from scipy.fft import dctn  # type: ignore
            fmap = np.abs(dctn(x, type=2, norm="ortho"))
        except Exception:
            F = np.fft.fft2(x)
            fmap = np.abs(F).astype(np.float32)
    else:
        F = np.fft.fft2(x)
        fmap = np.abs(F).astype(np.float32)
    if log_scale:
        fmap = np.log(fmap + float(eps))
    return fmap.astype(np.float32)


def _normalize_freq(
    fmap: np.ndarray,
    norm_mode: str = "fixed",
    clip_max: float = 12.0,
    p_low: float = 1.0,
    p_high: float = 99.0,
) -> np.ndarray:
    """Normalize spectrum: fixed range vs percentile adaptive."""
    if norm_mode == "percentile":
        lo = float(np.percentile(fmap, p_low))
        hi = float(np.percentile(fmap, p_high))
        if hi - lo < 1e-12:
            return np.zeros_like(fmap, dtype=np.float32)
        fmap = np.clip((fmap - lo) / (hi - lo), 0.0, 1.0)
    else:
        fmap = np.clip(fmap, 0.0, clip_max) / clip_max
    return fmap.astype(np.float32)


def freq_map(
    gray: np.ndarray,
    method: Literal["dct", "fft"] = "dct",
    log_scale: bool = True,
    eps: float = 1e-6,
    norm_mode: str = "fixed",
    clip_max: float = 10.0,
) -> np.ndarray:
    """Full-image single-channel spectrum."""
    fmap = _single_channel_freq(gray, method, log_scale, eps)
    return _normalize_freq(fmap, norm_mode=norm_mode, clip_max=clip_max)


def block_dct_bands(
    gray: np.ndarray,
    block_size: int = 8,
    method: Literal["dct", "fft"] = "dct",
    log_scale: bool = True,
    eps: float = 1e-6,
    norm_mode: str = "fixed",
    clip_max: float = 10.0,
) -> np.ndarray:
    """
    8×8 block DCT with zigzag low / mid / high frequency bands (F3-Net–style patch DCT).
    - Low: first 4 zigzag coeffs (DC + low AC)
    - Mid: zigzag 4–8
    - High: zigzag 8–64 (sensitive to high-frequency artifacts)
    Returns (3, H, W) float32 at input spatial size (per-block scalar upsampled).
    """
    try:
        from scipy.fft import dctn  # type: ignore
    except ImportError:
        raise ImportError("block_dct requires scipy.fft.dctn")

    h, w = gray.shape
    if h % block_size != 0 or w % block_size != 0:
        gray = gray[: (h // block_size) * block_size, : (w // block_size) * block_size]
        h, w = gray.shape

    x = gray.astype(np.float32) - gray.mean()
    nh, nw = h // block_size, w // block_size

    low_vals = np.zeros((nh, nw), dtype=np.float32)
    mid_vals = np.zeros((nh, nw), dtype=np.float32)
    high_vals = np.zeros((nh, nw), dtype=np.float32)

    for i in range(nh):
        for j in range(nw):
            block = x[i * block_size : (i + 1) * block_size, j * block_size : (j + 1) * block_size]
            if method == "dct":
                coeffs = np.abs(dctn(block, type=2, norm="ortho"))
            else:
                coeffs = np.abs(np.fft.fft2(block))
            if log_scale:
                coeffs = np.log(coeffs + eps)

            zigzag = [coeffs[ZIGZAG_8x8[k]] for k in range(64)]
            low_vals[i, j] = np.mean(zigzag[:4])
            mid_vals[i, j] = np.mean(zigzag[4:8])
            high_vals[i, j] = np.mean(zigzag[8:64])

    # Upsample to original size (mode=F for float arrays to avoid PIL mis-interpreting scale)
    from PIL import Image
    def _resize_float_band(arr: np.ndarray) -> np.ndarray:
        im = Image.fromarray(arr.astype(np.float32), mode="F")
        return np.array(im.resize((w, h), Image.BILINEAR), dtype=np.float32)

    low_img = _resize_float_band(low_vals)
    mid_img = _resize_float_band(mid_vals)
    high_img = _resize_float_band(high_vals)

    out = np.stack([
        _normalize_freq(low_img, norm_mode=norm_mode, clip_max=clip_max),
        _normalize_freq(mid_img, norm_mode=norm_mode, clip_max=clip_max),
        _normalize_freq(high_img, norm_mode=norm_mode, clip_max=clip_max),
    ], axis=0)
    return out.astype(np.float32)


def freq_map_multi_channel(
    rgb: np.ndarray,
    method: Literal["dct", "fft"] = "dct",
    log_scale: bool = True,
    eps: float = 1e-6,
    channels: Literal["gray", "rgb", "bands", "block", "block_highpass"] = "rgb",
    norm_mode: str = "fixed",
    clip_max: float = 10.0,
) -> np.ndarray:
    """
    Multi-channel spectrum maps.
    - gray: 1ch grayscale full image
    - rgb: 3ch per-channel full-image DCT
    - bands: 3ch radial low/mid/high on full-image spectrum
    - block: 3ch 8×8 block DCT zigzag bands (F3-Net–style)
    - block_highpass: 4ch = block(3ch) + highpass_residual(1ch), complementary to DCT blocks
    """
    if channels == "block":
        gray = to_gray_uint8(rgb)
        return block_dct_bands(gray, 8, method, log_scale, eps, norm_mode, clip_max)

    if channels == "block_highpass":
        gray = to_gray_uint8(rgb)
        block = block_dct_bands(gray, 8, method, log_scale, eps, norm_mode, clip_max)
        hp = highpass_residual(gray, sigma=3.0, norm_mode="percentile")
        hp = hp[np.newaxis, ...]  # (1, H, W)
        return np.concatenate([block, hp], axis=0).astype(np.float32)

    if channels == "gray":
        gray = to_gray_uint8(rgb)
        fmap = _single_channel_freq(gray, method, log_scale, eps)
        fmap = _normalize_freq(fmap, norm_mode=norm_mode, clip_max=clip_max)
        return fmap.astype(np.float32)[np.newaxis, ...]

    if channels == "rgb":
        out = []
        for c in range(3):
            ch = rgb[..., c].astype(np.float32) - rgb[..., c].mean()
            fmap = _single_channel_freq(ch, method, log_scale, eps)
            fmap = _normalize_freq(fmap, norm_mode=norm_mode, clip_max=clip_max)
            out.append(fmap)
        return np.stack(out, axis=0).astype(np.float32)

    if channels == "bands":
        gray = to_gray_uint8(rgb)
        fmap = _single_channel_freq(gray, method, log_scale, eps)
        h, w = fmap.shape
        u = np.arange(h, dtype=np.float32)[:, np.newaxis]
        v = np.arange(w, dtype=np.float32)[np.newaxis, :]
        r = np.sqrt(u ** 2 + v ** 2)
        r_max = np.sqrt((h - 1) ** 2 + (w - 1) ** 2) + 1e-9
        mask_low = (r <= r_max / 3).astype(np.float32)
        mask_mid = ((r > r_max / 3) & (r <= 2 * r_max / 3)).astype(np.float32)
        mask_high = (r > 2 * r_max / 3).astype(np.float32)
        low = _normalize_freq(fmap * mask_low, norm_mode=norm_mode, clip_max=clip_max)
        mid = _normalize_freq(fmap * mask_mid, norm_mode=norm_mode, clip_max=clip_max)
        high = _normalize_freq(fmap * mask_high, norm_mode=norm_mode, clip_max=clip_max)
        return np.stack([low, mid, high], axis=0).astype(np.float32)

    raise ValueError(f"Unknown channels: {channels}")
