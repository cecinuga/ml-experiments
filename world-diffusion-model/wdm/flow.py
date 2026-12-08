"""Optical flow, occlusion masks and the flow-warped temporal error.

Convention: flow(a, b)[y, x] is the displacement of pixel (x, y) of frame a to
its position in frame b. warp(b, flow(a, b)) pulls b back onto a's grid.
Flow is always computed on the SOURCE clip, never on a stylized output.
"""

from collections.abc import Sequence

import cv2
import numpy as np

_DIS = {}


def _dis(preset: int):
    if preset not in _DIS:
        _DIS[preset] = cv2.DISOpticalFlow_create(preset)
    return _DIS[preset]


def flow(a: np.ndarray, b: np.ndarray, preset: int = cv2.DISOPTICAL_FLOW_PRESET_MEDIUM) -> np.ndarray:
    """DIS optical flow from RGB uint8 frame a to frame b: (H, W, 2) float32."""
    ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    return _dis(preset).calc(ga, gb, None)


def warp(img: np.ndarray, fl: np.ndarray) -> np.ndarray:
    """Sample img at p + fl(p) for every pixel p (backward warping)."""
    H, W = fl.shape[:2]
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return cv2.remap(img, gx + fl[..., 0], gy + fl[..., 1], cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def visible(f_ab: np.ndarray, f_ba: np.ndarray) -> np.ndarray:
    """Forward-backward consistency check (Sundaram et al. 2010, as in Ruder et al. 2016).

    A pixel of a is visible in b when the forward flow and the backward flow
    sampled where it lands cancel out. Returns a boolean (H, W) mask.
    """
    back = warp(f_ba, f_ab)
    lhs = ((f_ab + back) ** 2).sum(-1)
    rhs = 0.01 * ((f_ab ** 2).sum(-1) + (back ** 2).sum(-1)) + 0.5
    return lhs < rhs


def source_flows(src: Sequence[np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
    """(forward flow, visibility mask) for each neighbouring pair of source frames."""
    out = []
    for t in range(len(src) - 1):
        f_ab, f_ba = flow(src[t], src[t + 1]), flow(src[t + 1], src[t])
        out.append((f_ab, visible(f_ab, f_ba)))
    return out


def warp_stats(frames: Sequence[np.ndarray], src: Sequence[np.ndarray],
               flows: list[tuple[np.ndarray, np.ndarray]] | None = None) -> tuple[float, float]:
    """(warp error, gradient energy) of a clip, both over pixels visible in both frames.

    Warp error: mean squared difference between frame t and frame t+1 warped back
    onto it, with flow from src. Gradient energy: mean squared spatial gradient of
    frame t. A warp that is off by a sub-pixel error delta leaves a residual of
    about (grad I . delta)^2, so even a perfectly steady clip has a warp error that
    grows with its gradient energy. Dividing by it makes the error contrast-free.
    """
    if len(frames) != len(src):
        raise ValueError("frames and src must have the same length")
    flows = flows if flows is not None else source_flows(src)
    errs, grads = [], []
    for t, (f_ab, m) in enumerate(flows):
        if not m.any():
            continue
        a = frames[t].astype(np.float32)
        back = warp(frames[t + 1], f_ab).astype(np.float32)
        errs.append(float(((a - back) ** 2).mean(-1)[m].mean()))
        gy, gx = np.gradient(a, axis=(0, 1))
        grads.append(float((gx ** 2 + gy ** 2).mean(-1)[m].mean()))
    if not errs:
        return 0.0, 0.0
    return float(np.mean(errs)), float(np.mean(grads))


def warp_error(frames: Sequence[np.ndarray], src: Sequence[np.ndarray],
               flows: list[tuple[np.ndarray, np.ndarray]] | None = None) -> float:
    """Raw flow-warped error of frames, with flow from src (see warp_stats)."""
    return warp_stats(frames, src, flows)[0]


def rel_warp(frames: Sequence[np.ndarray], src: Sequence[np.ndarray], normalize: bool = True,
             flows: list[tuple[np.ndarray, np.ndarray]] | None = None) -> float:
    """Warp error of frames relative to the source's own: 1.0 = as steady as the input.

    normalize=True (default) divides each warp error by its clip's gradient energy
    first, so a sharper or higher-contrast output isn't counted as flicker: doubling
    the contrast of the source gives about 1.1, adding per-frame noise gives about 5.
    """
    flows = flows if flows is not None else source_flows(src)
    e_out, g_out = warp_stats(frames, src, flows)
    e_src, g_src = warp_stats(src, src, flows)
    if not normalize:
        return e_out / max(e_src, 1e-6)
    return (e_out / max(g_out, 1e-6)) / max(e_src / max(g_src, 1e-6), 1e-9)


def carry(frame: np.ndarray, src: Sequence[np.ndarray]) -> list[np.ndarray]:
    """A perfectly steady clip: `frame` (aligned with src[0]) dragged along the source's motion.

    Each new frame pulls the previous one onto the next source frame's grid with the backward
    flow, so nothing changes except where the source moved. Its rel_warp is the metric's floor
    for that kind of content (interpolation blur on thin lines, flow error): if a filter's real
    score is far above its carried score, the flicker is in the filter, not in the measurement.
    """
    out = [frame]
    for t in range(len(src) - 1):
        moved = warp(out[-1].astype(np.float32), flow(src[t + 1], src[t]))
        out.append(np.clip(moved, 0, 255).astype(frame.dtype) if frame.dtype == np.uint8 else moved)
    return out
