"""Colour tools: the MKL palette lock (and its beta blend) and Lab pixel clouds.

MKL (Pitie & Kokaram 2007) is the closed-form optimal transport map between two
Gaussians. Fitted once per clip, it's one global pointwise map, so it commutes
with any motion and can't add flicker.
"""

import cv2
import numpy as np


def _sqrtm(S: np.ndarray) -> np.ndarray:
    """Square root of a symmetric positive semi-definite matrix."""
    w, V = np.linalg.eigh(S)
    return (V * np.sqrt(np.clip(w, 1e-8, None))) @ V.T


def mkl_fit(src_px: np.ndarray, ref_px: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit the map sending the colour distribution of src to that of ref.

    src_px, ref_px: (N, 3) float pixels in [0, 1]. Pass ALL frames of a clip as src.
    Returns (mu_src, mu_ref, T) with T symmetric.
    """
    mx, my = src_px.mean(0), ref_px.mean(0)
    Sx = np.cov(src_px, rowvar=False) + 1e-6 * np.eye(3)
    Sy = np.cov(ref_px, rowvar=False) + 1e-6 * np.eye(3)
    Sxh = _sqrtm(Sx)
    Sxih = np.linalg.inv(Sxh)
    T = Sxih @ _sqrtm(Sxh @ Sy @ Sxh) @ Sxih
    return mx, my, T


def mkl_apply(img: np.ndarray, fit: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    """Apply a fitted map to an (H, W, 3) float image in [0, 1]."""
    mx, my, T = fit
    return ((img.reshape(-1, 3) - mx) @ T + my).reshape(img.shape).clip(0, 1)


def mkl_blend(img: np.ndarray, fit: tuple[np.ndarray, np.ndarray, np.ndarray], beta: float) -> np.ndarray:
    """The palette knob: 0 leaves img unchanged, 1 gives exactly the reference palette.

    A blend of two pointwise maps is still one pointwise map, so it can't add flicker either.
    """
    if beta == 0:
        return img
    return (1 - beta) * img + beta * mkl_apply(img, fit)


def to_float(frame: np.ndarray) -> np.ndarray:
    return frame.astype(np.float32) / 255


def to_uint8(img: np.ndarray) -> np.ndarray:
    return (img.clip(0, 1) * 255 + 0.5).astype(np.uint8)


def palette_lock(frames: list[np.ndarray], ref: np.ndarray, beta: float = 1.0) -> list[np.ndarray]:
    """One MKL map fitted on every frame of the clip together, applied to each frame.

    beta blends it with the clip's own colours (see mkl_blend). The baseline uses the
    full lock (1.0); the model's output is locked by the same beta that weighs style
    against content at sampling time.
    """
    src = np.concatenate([to_float(f).reshape(-1, 3) for f in frames])
    fit = mkl_fit(src, to_float(ref).reshape(-1, 3))
    return [to_uint8(mkl_blend(to_float(f), fit, beta)) for f in frames]


def lab_px(img: np.ndarray) -> np.ndarray:
    """(N, 3) Lab pixels of an RGB uint8 image (L in [0, 100], a and b roughly [-127, 127])."""
    return cv2.cvtColor(img.astype(np.float32) / 255, cv2.COLOR_RGB2LAB).reshape(-1, 3)
