"""Classical image operations: the strip and the procedural style filters.

Every function takes and returns RGB uint8 frames of shape (H, W, 3).

The strip is what the content input goes through. In training its settings are
drawn once per clip (`sample_strip`), so the denoiser can't learn to undo one
fixed blur and read the look back out of its input; at inference it's fixed
(sigma 2 px, no tone change).

The filters no longer make training targets: they only build the filter test
set, where the right answer is known (see `pairs.make_test_c`). Their
parameters are drawn once per clip (`sample_filter`), so every frame gets the
same look.
"""

from collections.abc import Callable, Sequence

import cv2
import numpy as np

Frame = np.ndarray
FrameFn = Callable[[Frame], Frame]

FILTER_NAMES = ("stylize", "pencil", "edge", "oil", "kuwahara", "xdog", "poster")


# Ranges of the training strip, drawn once per clip. Inference uses STRIP_DEFAULT.
STRIP_RANGES = {"sigma": (1.0, 3.0), "gamma": (0.7, 1.4), "contrast": (0.7, 1.3)}
STRIP_DEFAULT = {"sigma": 2.0, "gamma": 1.0, "contrast": 1.0}


def strip(frame: Frame, sigma: float = 2.0, gamma: float = 1.0, contrast: float = 1.0) -> Frame:
    """Grayscale, tone jitter, Gaussian blur: keeps shapes and motion, drops colour,
    grade and fine texture.

    gamma and contrast change the tone curve (g ** gamma, then a stretch around mid-grey),
    so the original grading can't be read back out of the result. With the defaults this
    is the inference strip: plain grayscale blurred by 2 px.
    """
    g = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    g = ((g ** gamma - 0.5) * contrast + 0.5).clip(0, 1)
    g = cv2.GaussianBlur(g, (0, 0), sigma)
    return cv2.cvtColor((g * 255 + 0.5).astype(np.uint8), cv2.COLOR_GRAY2RGB)


def sample_strip(rng: np.random.Generator) -> dict:
    """One training strip setting, drawn ONCE per clip."""
    return {k: float(rng.uniform(lo, hi)) for k, (lo, hi) in STRIP_RANGES.items()}


def kuwahara(img: Frame, r: int = 4) -> Frame:
    """Kuwahara filter: each pixel takes the mean colour of whichever of its
    four (r+1)x(r+1) quadrant boxes has the lowest luminance variance."""
    if r < 2 or r % 2:
        raise ValueError("r must be an even number >= 2")
    h = r // 2
    # Reflect-pad so quadrant boxes never wrap around the border.
    pad = cv2.copyMakeBorder(img, h, h, h, h, cv2.BORDER_REFLECT)
    f = pad.astype(np.float32)
    lum = cv2.cvtColor(pad, cv2.COLOR_RGB2GRAY).astype(np.float32)
    k = (r + 1, r + 1)
    mean = cv2.blur(f, k)
    m1, m2 = cv2.blur(lum, k), cv2.blur(lum * lum, k)
    var = m2 - m1 * m1
    H, W = img.shape[:2]
    # Box centred at (y + dy, x + dx) covers one quadrant of pixel (y, x).
    offsets = [(0, 0), (0, 2 * h), (2 * h, 0), (2 * h, 2 * h)]
    vs = np.stack([var[dy:dy + H, dx:dx + W] for dy, dx in offsets])
    ms = np.stack([mean[dy:dy + H, dx:dx + W] for dy, dx in offsets])
    idx = vs.argmin(0)[None, ..., None].repeat(3, -1)
    return np.take_along_axis(ms, idx, 0)[0].clip(0, 255).astype(np.uint8)


def xdog(img: Frame, sigma: float = 0.8, k: float = 1.6, p: float = 20.0,
         eps: float = 0.5, phi: float = 10.0) -> Frame:
    """Winnemoeller's extended difference of Gaussians: ink lines and dark fills."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    d = (1 + p) * cv2.GaussianBlur(g, (0, 0), sigma) - p * cv2.GaussianBlur(g, (0, 0), sigma * k)
    out = np.where(d >= eps, 1.0, 1.0 + np.tanh(phi * (d - eps)))
    return cv2.cvtColor((out * 255).clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)


def fit_palette(frames: Sequence[Frame], k: int, seed: int = 0) -> np.ndarray:
    """k-means palette over all frames of a clip, fitted once so it can't flicker."""
    px = np.concatenate([f.reshape(-1, 3) for f in frames])[::50].astype(np.float32)
    k = min(k, len(px))
    cv2.setRNGSeed(seed)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, _, centers = cv2.kmeans(px, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    return centers


def posterize(img: Frame, centers: np.ndarray) -> Frame:
    """Snap every pixel to its nearest palette colour.

    Works through 16384 pixels at a time, so the pixel-by-colour distance table stays
    a few MB instead of growing with the image.
    """
    px, n = img.reshape(-1, 1, 3).astype(np.float32), 16384
    idx = np.concatenate([((px[i:i + n] - centers[None]) ** 2).sum(-1).argmin(1)
                          for i in range(0, max(len(px), 1), n)])
    return centers[idx].reshape(img.shape).clip(0, 255).astype(np.uint8)


def make_filter(name: str, params: dict, clip: Sequence[Frame] | None = None) -> FrameFn:
    """Build one filter with fixed parameters. 'poster' needs the clip to fit its palette."""
    if name == "stylize":
        return lambda f: cv2.stylization(f, sigma_s=params["sigma_s"], sigma_r=params["sigma_r"])
    if name == "pencil":
        return lambda f: cv2.pencilSketch(f, sigma_s=params["sigma_s"], sigma_r=params["sigma_r"],
                                          shade_factor=params["shade"])[1]
    if name == "edge":
        return lambda f: cv2.edgePreservingFilter(f, flags=cv2.RECURS_FILTER,
                                                  sigma_s=params["sigma_s"], sigma_r=params["sigma_r"])
    if name == "oil":
        return lambda f: cv2.xphoto.oilPainting(f, params["size"], params["ratio"])
    if name == "kuwahara":
        return lambda f: kuwahara(f, params["r"])
    if name == "xdog":
        return lambda f: xdog(f, params["sigma"], 1.6, params["p"], params["eps"])
    if name == "poster":
        if clip is None:
            raise ValueError("'poster' needs the clip to fit its palette")
        centers = fit_palette(clip, params["k"])
        return lambda f: posterize(f, centers)
    raise ValueError(f"unknown filter {name!r}")


def sample_params(name: str, rng: np.random.Generator) -> dict:
    """Draw one parameter set for a filter. Ranges follow the Phase 1 doc."""
    u = rng.uniform
    if name in ("stylize", "edge"):
        return {"sigma_s": float(u(20, 120)), "sigma_r": float(u(0.2, 0.6))}
    if name == "pencil":
        return {"sigma_s": float(u(20, 80)), "sigma_r": float(u(0.05, 0.12)), "shade": float(u(0.01, 0.06))}
    if name == "oil":
        return {"size": int(rng.integers(3, 9)), "ratio": int(rng.integers(1, 4))}
    if name == "kuwahara":
        return {"r": int(rng.choice([2, 4, 6]))}
    if name == "xdog":
        return {"sigma": float(u(0.6, 1.4)), "p": float(u(10, 40)), "eps": float(u(0.3, 0.7))}
    if name == "poster":
        return {"k": int(rng.integers(4, 12))}
    raise ValueError(f"unknown filter {name!r}")


def sample_filter(rng: np.random.Generator, clip: Sequence[Frame],
                  names: Sequence[str] = FILTER_NAMES) -> tuple[str, dict, FrameFn]:
    """Pick a filter and its parameters ONCE per clip."""
    name = str(rng.choice(list(names)))
    params = sample_params(name, rng)
    return name, params, make_filter(name, params, clip)
