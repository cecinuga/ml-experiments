"""Training clips and the filter test set. All classical: no neural teacher, no labels.

Training is self-supervised: every training clip is its own target. What changes
between the types is only where the style reference comes from.

A.  Natural:            a clip of a real video; reference = a frame of the same video
                        at least 3 s away, randomly cropped and flipped.
B1. Art pan:            a painting turned into a clip by a sliding crop; reference =
                        a different crop of the same painting.
B2. Flow-moved painting: a painting crop moved along a real clip's optical flow, so it
                        moves like real footage; reference = a different crop of the
                        same painting.

Each training clip also carries its own strip setting (`filters.sample_strip`): the
content input is strip(clip) with that setting, computed later by the cache.

C.  Filter test set:    built from held-out clips only, never trained on. One filter
                        on a frame of another clip (the reference) and on the clip (the
                        known answer), stabilized along the clip's flow and recoloured
                        toward a painting. It's the one test where the right output of
                        style transfer is known.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from .color import mkl_apply, mkl_fit, to_float, to_uint8
from .filters import FILTER_NAMES, STRIP_DEFAULT, sample_filter, sample_strip
from .flow import flow_move, stabilize
from .video import read_image, read_video

TRAIN_KINDS = ("A", "B1", "B2")


@dataclass
class TrainClip:
    kind: str                      # "A", "B1" or "B2"
    frames: list[np.ndarray]       # T frames: the target, and (stripped) the content input
    ref: np.ndarray                # the style reference image
    strip: dict = field(default_factory=lambda: dict(STRIP_DEFAULT))   # this clip's strip setting
    meta: dict = field(default_factory=dict)


@dataclass
class FilterCase:
    source: list[np.ndarray]       # T frames of a held-out clip: the input
    ref: np.ndarray                # the filter applied to a frame of another clip
    answer: list[np.ndarray]       # the filter applied to the clip: the known right output
    filter: str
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


def _short_side_512(painting: np.ndarray) -> np.ndarray:
    """Short side to 512 first, so 256 px crops of half the painting don't alias."""
    s = 512 / min(painting.shape[:2])
    return cv2.resize(painting, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)


def art_pan(painting: np.ndarray, rng: np.random.Generator, T: int = 8, size: int = 256) -> list[np.ndarray]:
    """Slide (and slightly zoom) a square crop across a painting: T frames of a
    smooth synthetic camera move. The painting itself is the target, so it can't flicker."""
    img = _short_side_512(painting)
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


def painting_ref(painting: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The reference for B1 and B2: a different, closer crop of the same painting."""
    return random_crop(painting, rng, scale=(0.3, 0.6), flip=False)


def make_clip_a(frames: Sequence[np.ndarray], fps: float, start: int, rng: np.random.Generator,
                T: int = 8, gap_s: float = 3.0) -> TrainClip | None:
    """Natural clip. Returns None when the video has no frame at least gap_s away."""
    clip = list(frames[start:start + T])
    if len(clip) < T:
        return None
    gap = int(round(gap_s * fps))
    far = [i for i in range(len(frames)) if i <= start - gap or i >= start + T - 1 + gap]
    if not far:
        return None
    ref = random_crop(frames[int(rng.choice(far))], rng)
    return TrainClip("A", clip, ref, sample_strip(rng), {"start": start})


def make_clip_b1(painting: np.ndarray, rng: np.random.Generator, T: int = 8) -> TrainClip:
    """Art pan."""
    return TrainClip("B1", art_pan(painting, rng, T), painting_ref(painting, rng), sample_strip(rng))


def make_clip_b2(painting: np.ndarray, src: Sequence[np.ndarray], rng: np.random.Generator,
                 margin: int = 48) -> TrainClip:
    """Flow-moved painting: a 256 px painting crop moved along src's optical flow.

    This is `flow_move` in the Phase 1 doc. Eight frames is a third of a second, so the
    stretching where src has occlusions stays small.
    """
    H, W = src[0].shape[:2]
    img = _short_side_512(painting)
    canvas = random_crop(img, rng, size=H + 2 * margin, scale=(0.5, 0.8), flip=False)
    if W != H:
        canvas = cv2.resize(canvas, (W + 2 * margin, H + 2 * margin), interpolation=cv2.INTER_LINEAR)
    return TrainClip("B2", flow_move(canvas, src, margin), painting_ref(painting, rng), sample_strip(rng))


def recolour_clip(frames: list[np.ndarray], palette_img: np.ndarray) -> list[np.ndarray]:
    """One MKL map for the whole clip toward palette_img's colours."""
    src = np.concatenate([to_float(f).reshape(-1, 3) for f in frames])
    fit = mkl_fit(src, to_float(palette_img).reshape(-1, 3))
    return [to_uint8(mkl_apply(to_float(f), fit)) for f in frames]


# Blend weight of the flow-guided moving average applied to each filter's answer.
# Filtering frame by frame flickers; these are the highest values (in steps of 0.1) that
# pass the 1.3 gate on 12 DAVIS clips (see check_targets.py): oil 1.18 at 0.2, pencil 1.01
# at 0.3 (1.31 at 0.4). Every other filter passes at DEFAULT_TEST_ALPHA.
TEST_ALPHA = {"oil": 0.2, "pencil": 0.3}
DEFAULT_TEST_ALPHA = 0.5


def answer_alpha(name: str) -> float:
    return TEST_ALPHA.get(name, DEFAULT_TEST_ALPHA)


def make_test_c(clip: Sequence[np.ndarray], other_frame: np.ndarray, painting: np.ndarray | None,
                rng: np.random.Generator, names: Sequence[str] = FILTER_NAMES) -> FilterCase:
    """One filter test case: input clip, reference, known answer.

    The same filter (parameters drawn once) goes on the clip and on a frame of a different
    clip. The filtered clip is stabilized along the clip's optical flow, because most
    filters make hard per-pixel decisions that flip from frame to frame, and an answer that
    flickers would punish a model for being steadier than it. Both are then recoloured
    toward the same painting with one MKL map each (skipped when painting is None).
    """
    clip = list(clip)
    name, params, f = sample_filter(rng, clip, names)
    alpha = answer_alpha(name)
    answer = stabilize([f(fr) for fr in clip], clip, alpha)
    ref = f(other_frame)
    if painting is not None:
        answer = recolour_clip(answer, painting)
        ref = recolour_clip([ref], painting)[0]
    return FilterCase(clip, ref, answer, name, {"params": params, "alpha": alpha,
                                              "recoloured": painting is not None})


class _VideoCycle:
    """Videos in a fresh random order on every pass."""

    def __init__(self, paths: Sequence, rng: np.random.Generator):
        self.paths, self.rng = list(paths), rng
        self.order, self.i = rng.permutation(len(self.paths)), 0

    def next(self) -> int:
        if self.i == len(self.order):
            self.order, self.i = self.rng.permutation(len(self.paths)), 0
        self.i += 1
        return int(self.order[self.i - 1])


def _random_painting(paths: Sequence, rng: np.random.Generator, max_side: int = 1024) -> np.ndarray:
    return read_image(paths[int(rng.integers(len(paths)))], max_side=max_side)


def iter_training_clips(video_paths: Sequence, painting_paths: Sequence, rng: np.random.Generator,
                        mix: tuple[float, float, float] = (0.5, 0.25, 0.25), T: int = 8,
                        clips_per_video: int = 4, max_frames: int = 600) -> Iterator[TrainClip]:
    """Endless stream of training clips mixed A:B1:B2 by `mix`.

    Each video is read once and gives `clips_per_video` clips (type A or B2: B2 borrows the
    video's motion). When a video is too short for a type-A reference 3 s away, that clip
    becomes B2 if there are paintings, and is skipped otherwise.
    """
    if not video_paths and (mix[0] + mix[2]) > 0:
        raise ValueError("types A and B2 need videos")
    if not painting_paths and (mix[1] + mix[2]) > 0:
        raise ValueError("types B1 and B2 need paintings")
    p = np.asarray(mix, dtype=float) / sum(mix)
    videos = _VideoCycle(video_paths, rng) if video_paths else None
    empty_reads = 0
    while True:
        kind = TRAIN_KINDS[int(rng.choice(3, p=p))]
        if kind == "B1":
            yield make_clip_b1(_random_painting(painting_paths, rng), rng, T)
            continue
        v = videos.next()
        try:
            frames, fps = read_video(video_paths[v], max_frames=max_frames)
        except OSError:
            frames, fps = [], 0.0
        made = 0
        for _ in range(clips_per_video if len(frames) >= T else 0):
            start = int(rng.integers(0, len(frames) - T + 1))
            clip = make_clip_a(frames, fps, start, rng, T) if kind == "A" else None
            if clip is None and painting_paths:
                clip = make_clip_b2(_random_painting(painting_paths, rng), frames[start:start + T], rng)
            if clip is not None:
                clip.meta["video"] = str(video_paths[v])
                made += 1
                yield clip
            if p[0] + p[2] > 0:
                kind = "A" if rng.random() < p[0] / (p[0] + p[2]) else "B2"
        empty_reads = 0 if made else empty_reads + 1
        if empty_reads > 2 * len(video_paths):
            raise ValueError(f"no usable clips: videos need {T} frames, and type A needs a frame "
                             f"3 s away (add paintings to fall back to type B2)")


def iter_test_c(video_paths: Sequence, painting_paths: Sequence, rng: np.random.Generator,
                T: int = 8, clips_per_video: int = 2, max_frames: int = 600,
                names: Sequence[str] = FILTER_NAMES) -> Iterator[FilterCase]:
    """Endless stream of filter test cases from held-out videos (at least two of them).

    References come from a small reservoir of frames of *other* videos, so the reference
    never shows the input's own scene. Each case is recoloured toward a random painting
    when there are paintings.
    """
    if len(video_paths) < 2:
        raise ValueError("the filter test set needs at least two videos")
    videos = _VideoCycle(video_paths, rng)
    reservoir: list[tuple[int, np.ndarray]] = []   # (video index, frame)
    while True:
        v = videos.next()
        try:
            frames, _ = read_video(video_paths[v], max_frames=max_frames)
        except OSError:
            continue
        if len(frames) < T:
            continue
        others = [f for j, f in reservoir if j != v]
        for _ in range(clips_per_video if others else 0):
            start = int(rng.integers(0, len(frames) - T + 1))
            painting = _random_painting(painting_paths, rng, 512) if painting_paths else None
            case = make_test_c(frames[start:start + T], others[int(rng.integers(len(others)))],
                               painting, rng, names)
            case.meta.update(video=str(video_paths[v]), start=start)
            yield case
        reservoir.append((v, frames[int(rng.integers(len(frames)))]))
        reservoir = reservoir[-32:]
