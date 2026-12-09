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
    """One DIS instance per preset, made once and reused: not safe to share between threads."""
    if preset not in _DIS:
        _DIS[preset] = cv2.DISOpticalFlow_create(preset)
    return _DIS[preset]


def flow(a: np.ndarray, b: np.ndarray, preset: int = cv2.DISOPTICAL_FLOW_PRESET_MEDIUM) -> np.ndarray:
    """DIS optical flow from RGB uint8 frame a to frame b: (H, W, 2) float32."""
    ga = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    gb = cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    return _dis(preset).calc(ga, gb, None)


def warp(img: np.ndarray, fl: np.ndarray, interp: int = cv2.INTER_LINEAR) -> np.ndarray:
    """Sample img at p + fl(p) for every pixel p (backward warping)."""
    H, W = fl.shape[:2]
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return cv2.remap(img, gx + fl[..., 0], gy + fl[..., 1], interp, borderMode=cv2.BORDER_REPLICATE)


def visible(f_ab: np.ndarray, f_ba: np.ndarray) -> np.ndarray:
    """Forward-backward consistency check (Sundaram et al. 2010, as in Ruder et al. 2016).

    A pixel of a is visible in b when the forward flow and the backward flow
    sampled where it lands cancel out, and when it lands inside b at all. The
    second test matters when the camera pans: content entering the frame has no
    source in b, the warp can only copy b's border into it, and near the border
    the two flows can still agree. Returns a boolean (H, W) mask.
    """
    back = warp(f_ba, f_ab)
    lhs = ((f_ab + back) ** 2).sum(-1)
    rhs = 0.01 * ((f_ab ** 2).sum(-1) + (back ** 2).sum(-1)) + 0.5
    H, W = f_ab.shape[:2]
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    x, y = gx + f_ab[..., 0], gy + f_ab[..., 1]
    inside = (x >= 0) & (x <= W - 1) & (y >= 0) & (y <= H - 1)
    return (lhs < rhs) & inside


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
    """Mean squared difference between each frame and the next one warped back onto it
    with src's flow, on pixels visible in both."""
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


def flow_move(canvas: np.ndarray, src: Sequence[np.ndarray], margin: int = 0) -> list[np.ndarray]:
    """A still image moved the way a real clip moves: the type B2 training clips.

    canvas is (H + 2 margin, W + 2 margin, 3); frame 0 is its centre window, aligned with
    src[0]. Every later frame shows, at each pixel, the canvas point that the source's
    motion carried there, so a painting moves like real footage. The margin gives content
    that enters the frame real canvas pixels instead of a smeared border.

    Each pixel's track is chained back to frame 0 through the backward flows (a smooth
    coordinate field, which interpolates without loss) and the canvas is sampled once per
    frame, bicubic: resampling the previous frame at every step would blur fine brush
    texture a little more each frame.
    """
    H, W = src[0].shape[:2]
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    grid = np.stack([gx, gy], -1)
    disp = np.zeros_like(grid)          # frame t pixel -> its position in frame 0, minus the pixel
    frames = [canvas[margin:margin + H, margin:margin + W].copy()]
    for t in range(1, len(src)):
        back = flow(src[t], src[t - 1])                 # pixel of frame t -> its position in t-1
        # position in frame 0 = (position in t-1) + displacement of frame t-1 sampled there;
        # the displacement is replicated past the border, so new content extrapolates outward.
        disp = back + warp(disp, back)
        pos = grid + disp + margin
        frames.append(cv2.remap(canvas, pos[..., 0], pos[..., 1], cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_REFLECT))
    return frames


def backward_flows(src: Sequence[np.ndarray], soften: float = 2.0) -> list[tuple[np.ndarray, np.ndarray]]:
    """For t = 1..T-1: (flow from frame t back to t-1, soft trust mask on frame t's grid).

    The mask is the forward-backward check, faded over about `soften` pixels so that
    blending switches on and off smoothly instead of leaving a seam. The fade happens
    on the trusted side only (blurred mask times the hard mask): a pixel the check
    rejects is never blended, however close it is to trusted ones.
    """
    out = []
    for t in range(1, len(src)):
        f_back, f_fwd = flow(src[t], src[t - 1]), flow(src[t - 1], src[t])
        m = visible(f_back, f_fwd).astype(np.float32)
        out.append((f_back, cv2.GaussianBlur(m, (0, 0), soften) * m if soften > 0 else m))
    return out


def stabilize(frames: Sequence[np.ndarray], src: Sequence[np.ndarray], alpha: float = 0.5,
              back: list[tuple[np.ndarray, np.ndarray]] | None = None) -> list[np.ndarray]:
    """Flow-guided moving average: each frame is blended with the previous result moved onto it.

        y_0 = x_0,   y_t = alpha * x_t + (1 - alpha) * warp(y_{t-1})   where the flow is trusted

    It's a first-order low-pass filter in time that runs along the motion instead of
    through fixed pixels, so it removes flicker without smearing moving content. For
    flicker that is independent from frame to frame, the variance of the
    frame-to-frame difference shrinks by alpha^2 / (2 - alpha): 1/6 at alpha 0.5.
    Where the forward-backward check fails (occlusions, new content) the frame is
    kept as it is. alpha = 1 changes nothing. `back` is backward_flows(src), if
    already computed. The warp is bicubic: the result is resampled again at every
    frame, and bilinear sampling would blur fine texture a little more each time.
    """
    if alpha >= 1:
        return list(frames)
    back = back if back is not None else backward_flows(src)
    as_u8 = np.asarray(frames[0]).dtype == np.uint8   # uint8 in, uint8 out, converted as we go
    y = np.asarray(frames[0], np.float32)
    out = [np.clip(np.rint(y), 0, 255).astype(np.uint8) if as_u8 else y]
    for t in range(1, len(frames)):
        x = np.asarray(frames[t], np.float32)
        f_back, m = back[t - 1]
        w = (1 - alpha) * m
        w = w[..., None] if x.ndim == 3 else w
        y = (1 - w) * x + w * warp(y, f_back, cv2.INTER_CUBIC)
        out.append(np.clip(np.rint(y), 0, 255).astype(np.uint8) if as_u8 else y)
    return out
