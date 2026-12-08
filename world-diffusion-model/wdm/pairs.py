"""The three kinds of training pair. All classical: no neural teacher.

A. Natural swap:      clip x -> x itself; reference = a far-away frame of the same video.
B. Art pan:           a painting turned into a clip by a sliding crop -> that clip;
                      reference = a different crop of the same painting.
C. Procedural style:  clip x -> f(x), one filter with parameters drawn once per clip
                      (+ an MKL recolouring toward a painting); reference = f(frame
                      of a different video), recoloured the same way.

The content input of every pair is strip(source), computed later by the cache.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from .color import mkl_apply, mkl_fit, to_float, to_uint8
from .filters import FILTER_NAMES, sample_filter
from .flow import stabilize
from .video import read_image, read_video


@dataclass
class Pair:
    kind: str                      # "A", "B" or "C"
    source: list[np.ndarray]       # T frames whose stripped version is the content input
    target: list[np.ndarray]       # T frames the model should produce
    ref: np.ndarray                # the style reference image
    meta: dict = field(default_factory=dict)


def random_crop(img: np.ndarray, rng: np.random.Generator, size: int = 256,
                scale: tuple[float, float] = (0.6, 1.0), flip: bool = True) -> np.ndarray:
    """Square crop covering `scale` of the short side, resized to size x size."""
    H, W = img.shape[:2]
    s = int(rng.uniform(*scale) * min(H, W))
    y0, x0 = int(rng.integers(0, H - s + 1)), int(rng.integers(0, W - s + 1))
    out = cv2.resize(img[y0:y0 + s, x0:x0 + s], (size, size),
                     interpolation=cv2.INTER_AREA if s > size else cv2.INTER_LINEAR)
    if flip and rng.random() < 0.5:
        out = out[:, ::-1].copy()
    return out


def art_pan(painting: np.ndarray, rng: np.random.Generator, T: int = 8, size: int = 256) -> list[np.ndarray]:
    """Slide (and slightly zoom) a square crop across a painting: T frames of a
    smooth synthetic camera move. The painting itself is the target, so it can't flicker."""
    s = 512 / min(painting.shape[:2])            # short side to 512 first, to limit aliasing
    img = cv2.resize(painting, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    H, W = img.shape[:2]
    s0 = rng.uniform(0.5, 0.8) * min(H, W)       # crop side
    s1 = s0 * rng.uniform(0.9, 1.1)              # slight zoom across the clip
    x0, y0 = rng.uniform(0, W - max(s0, s1)), rng.uniform(0, H - max(s0, s1))
    dx, dy = rng.uniform(-0.15, 0.15, 2) * s0    # total drift across the clip
    frames = []
    for t in range(T):
        a = t / max(T - 1, 1)
        sc = s0 + a * (s1 - s0)
        x = float(np.clip(x0 + a * dx, 0, W - sc))
        y = float(np.clip(y0 + a * dy, 0, H - sc))
        M = np.float32([[size / sc, 0, -x * size / sc], [0, size / sc, -y * size / sc]])
        frames.append(cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REFLECT))
    return frames


def make_pair_a(frames: Sequence[np.ndarray], fps: float, start: int, rng: np.random.Generator,
                T: int = 8, gap_s: float = 3.0) -> Pair | None:
    """Natural swap. Returns None when the video has no frame at least gap_s away."""
    clip = list(frames[start:start + T])
    if len(clip) < T:
        return None
    gap = int(round(gap_s * fps))
    far = [i for i in range(len(frames)) if i <= start - gap or i >= start + T - 1 + gap]
    if not far:
        return None
    ref = random_crop(frames[int(rng.choice(far))], rng)
    return Pair("A", clip, clip, ref, {"start": start})


def make_pair_b(painting: np.ndarray, rng: np.random.Generator, T: int = 8) -> Pair:
    """Art pan."""
    clip = art_pan(painting, rng, T)
    ref = random_crop(painting, rng, scale=(0.3, 0.6), flip=False)
    return Pair("B", clip, clip, ref)


def recolour_clip(frames: list[np.ndarray], palette_img: np.ndarray) -> list[np.ndarray]:
    """One MKL map for the whole clip toward palette_img's colours."""
    src = np.concatenate([to_float(f).reshape(-1, 3) for f in frames])
    fit = mkl_fit(src, to_float(palette_img).reshape(-1, 3))
    return [to_uint8(mkl_apply(to_float(f), fit)) for f in frames]


# Blend weight of the flow-guided moving average applied to procedural targets.
# Filtering frame by frame flickers (see check_targets.py); 1.0 turns it off.
STABILIZE_ALPHA = 0.5


def make_pair_c(clip: Sequence[np.ndarray], other_frame: np.ndarray, rng: np.random.Generator,
                palette_img: np.ndarray | None = None,
                names: Sequence[str] = FILTER_NAMES, alpha: float = STABILIZE_ALPHA) -> Pair:
    """Procedural style: the same filter (and recolouring) on the clip and on the reference.

    The filtered clip is then stabilized along the source's optical flow, because most
    filters make hard per-pixel decisions that flip from frame to frame, and a target
    that flickers would teach the model to flicker.
    """
    clip = list(clip)
    name, params, f = sample_filter(rng, clip, names)
    target = stabilize([f(fr) for fr in clip], clip, alpha)
    ref = f(other_frame)
    if palette_img is not None:
        target = recolour_clip(target, palette_img)
        ref = recolour_clip([ref], palette_img)[0]
    return Pair("C", clip, target, ref, {"filter": name, "params": params, "alpha": alpha,
                                         "recoloured": palette_img is not None})


def iter_pairs(video_paths: Sequence, painting_paths: Sequence, rng: np.random.Generator,
               mix: tuple[float, float, float] = (0.4, 0.2, 0.4), T: int = 8,
               clips_per_video: int = 4, max_frames: int = 600) -> Iterator[Pair]:
    """Endless stream of pairs mixed A:B:C by `mix`.

    Each video is read once and gives `clips_per_video` clips (type A or C).
    Type C references come from a small reservoir of frames of *other* videos.
    """
    if not video_paths and mix[0] + mix[2] > 0:
        raise ValueError("types A and C need videos")
    if not painting_paths and mix[1] > 0:
        raise ValueError("type B needs paintings")
    p = np.asarray(mix, dtype=float) / sum(mix)
    reservoir: list[tuple[int, np.ndarray]] = []   # (video index, frame)
    vid_order = rng.permutation(len(video_paths)) if len(video_paths) else np.array([], int)
    vi = 0
    while True:
        kind = rng.choice(["A", "B", "C"], p=p)
        if kind == "B":
            painting = read_image(painting_paths[int(rng.integers(len(painting_paths)))], max_side=1024)
            yield make_pair_b(painting, rng, T)
            continue
        v = int(vid_order[vi % len(vid_order)])
        vi += 1
        if vi % len(vid_order) == 0:
            vid_order = rng.permutation(len(video_paths))
        try:
            frames, fps = read_video(video_paths[v], max_frames=max_frames)
        except OSError:
            continue
        if len(frames) < T:
            continue
        for _ in range(clips_per_video):
            start = int(rng.integers(0, len(frames) - T + 1))
            others = [f for j, f in reservoir if j != v]
            if kind == "C" and others:
                palette = None
                if painting_paths and rng.random() < 0.5:
                    palette = read_image(painting_paths[int(rng.integers(len(painting_paths)))], max_side=512)
                pair = make_pair_c(frames[start:start + T], others[int(rng.integers(len(others)))], rng, palette)
            else:
                pair = make_pair_a(frames, fps, start, rng, T)
            if pair is not None:
                pair.meta["video"] = str(video_paths[v])
                yield pair
            kind = rng.choice(["A", "C"], p=p[[0, 2]] / p[[0, 2]].sum())
        reservoir.append((v, frames[int(rng.integers(len(frames)))]))
        reservoir = reservoir[-32:]
