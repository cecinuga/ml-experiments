"""Classical style and content metrics. No neural network anywhere."""

from concurrent import futures

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from .color import lab_px
from .filters import strip


def swd(a: np.ndarray, b: np.ndarray, n_dir: int = 64, n: int = 4096, seed: int = 0) -> float:
    """Sliced Wasserstein-1 distance between two (N, 3) pixel clouds, e.g. Lab pixels."""
    rng = np.random.default_rng(seed)
    a = a[rng.choice(len(a), n)]
    b = b[rng.choice(len(b), n)]
    d = rng.normal(size=(n_dir, a.shape[1]))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return float(np.abs(np.sort(a @ d.T, 0) - np.sort(b @ d.T, 0)).mean())


# 4 scales x 6 orientations. Wavelength = 2.5 sigma, aspect ratio 0.5.
GABOR_KERNELS = [
    cv2.getGaborKernel((6 * s + 1, 6 * s + 1), s, th, 2.5 * s, 0.5, 0)
    for s in (1, 2, 4, 8)
    for th in np.arange(6) * np.pi / 6
]


def gabor_stats(img: np.ndarray) -> np.ndarray:
    """Texture descriptor: mean and std of |Gabor response| per kernel (48 numbers).

    The 24 filters run in a few threads (OpenCV and NumPy release the GIL), and each
    response is reduced as soon as it exists instead of all 24 being kept at once.
    """
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255

    def mean_std(k):
        r = np.abs(cv2.filter2D(g, -1, k))
        return r.mean(), r.std()

    with futures.ThreadPoolExecutor(4) as pool:
        stats = list(pool.map(mean_std, GABOR_KERNELS))
    return np.array([m for m, _ in stats] + [s for _, s in stats])


def gabor_distance(frames: list[np.ndarray], ref: np.ndarray) -> float:
    """L2 distance between a clip's mean Gabor statistics and the reference's."""
    g = np.mean([gabor_stats(f) for f in frames], 0)
    return float(np.linalg.norm(g - gabor_stats(ref)))


def _edges(gray: np.ndarray) -> np.ndarray:
    return cv2.Canny(gray, 50, 150) > 0


def content_scores(out: np.ndarray, src: np.ndarray) -> tuple[float, float]:
    """(SSIM on luminance, Canny edge F1) between output and source frames.

    Both are stripped first, so style texture added on top doesn't count as a
    content change. Edges match within 1 pixel.
    """
    a = cv2.cvtColor(strip(out), cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(strip(src), cv2.COLOR_RGB2GRAY)
    ea, eb = _edges(a), _edges(b)
    k = np.ones((3, 3), np.uint8)
    da = cv2.dilate(ea.astype(np.uint8), k) > 0
    db = cv2.dilate(eb.astype(np.uint8), k) > 0
    if not ea.any() and not eb.any():
        f1 = 1.0
    else:
        prec = (ea & db).sum() / max(ea.sum(), 1)
        rec = (eb & da).sum() / max(eb.sum(), 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
    return float(structural_similarity(a, b, data_range=255)), float(f1)


def clip_content_scores(out: list[np.ndarray], src: list[np.ndarray]) -> tuple[float, float]:
    """(SSIM on luminance, edge F1) of each output frame against its source frame, averaged."""
    s = np.array([content_scores(o, x) for o, x in zip(out, src)])
    return float(s[:, 0].mean()), float(s[:, 1].mean())


def known_answer_scores(out: list[np.ndarray], answer: list[np.ndarray]) -> dict:
    """Distance to the known right output, frame by frame (filter test set only).

    Lab SWD for colour and Gabor-statistics distance for texture, each between output
    frame t and answer frame t, averaged over the clip. Guidance pushes on the same kind
    of statistics but toward the reference, never toward the answer, so this is the one
    style number it can't optimize directly.
    """
    return {
        "answer_lab_swd": float(np.mean([swd(lab_px(o), lab_px(a)) for o, a in zip(out, answer)])),
        "answer_gabor": float(np.mean([np.linalg.norm(gabor_stats(o) - gabor_stats(a))
                                       for o, a in zip(out, answer)])),
    }
