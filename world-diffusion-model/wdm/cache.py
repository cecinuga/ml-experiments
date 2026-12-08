"""Encode clips and store them for the later phases.

Training cache, one .npz per training clip v (types A, B1, B2):
  c       (N, k) float16   Pi(E(strip(v)))  content tokens, with that clip's own random strip
  s       (N, k) float16   Pi(E(v))         target tokens: the clip itself
  ref     (256, 256, 3) uint8               style reference image
  jpg, off                                  the clip's frames as JPEG (for Phase 2's decoder)
  kind    "A" | "B1" | "B2"
  strip   json                              the strip setting used for c

Filter test set, written to its OWN folder so no training job can read it by accident,
one .npz per case:
  source, answer  (T, 256, 256, 3) uint8    input clip and known answer, lossless
  ref             (256, 256, 3) uint8       the filtered reference
  filter          str
  c, s            (N, k) float16            Pi(E(strip(source))) at the inference strip, and
                                            Pi(E(answer)); only when an encoder is given
"""

import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from .filters import strip
from .pairs import FilterCase, TrainClip
from .pca import PCA, PCAAccumulator
from .video import decode_jpegs, encode_jpegs


def _batched(it: Iterable, n: int):
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf


def content_clip(clip: TrainClip) -> list[np.ndarray]:
    """The content input: every frame through this clip's own strip setting."""
    return [strip(f, **clip.strip) for f in clip.frames]


def _check_train(group: list) -> None:
    if any(not isinstance(x, TrainClip) for x in group):
        raise TypeError("the training cache takes TrainClip only: the filter test set never goes in it")


def accumulate_tokens(encoder, clips: Iterable[TrainClip], n_clips: int, batch: int = 4,
                      dim: int = 768) -> PCAAccumulator:
    """Encode both the stripped input and the clip itself, for n_clips clips, into one accumulator."""
    acc = PCAAccumulator(dim)
    done = 0
    for group in _batched(clips, batch):
        group = group[: n_clips - done]
        _check_train(group)
        acc.add(encoder([content_clip(x) for x in group] + [x.frames for x in group]))
        done += len(group)
        if done >= n_clips:
            break
    return acc


def write_cache(encoder, pca: PCA, clips: Iterable[TrainClip], n_clips: int, out_dir: str | Path,
                batch: int = 4, start_index: int = 0) -> int:
    """Encode, project and save n_clips training clips. Returns how many were written."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    i, written = start_index, 0
    for group in _batched(clips, batch):
        group = group[: n_clips - written]
        _check_train(group)
        z = encoder([content_clip(x) for x in group] + [x.frames for x in group])
        c, s = z[: len(group)], z[len(group):]
        for x, ci, si in zip(group, c, s):
            buf, off = encode_jpegs(x.frames)
            np.savez(out / f"{i:07d}.npz",
                     c=pca.project(ci).astype(np.float16),
                     s=pca.project(si).astype(np.float16),
                     ref=x.ref, jpg=buf, off=off, kind=x.kind,
                     strip=json.dumps(x.strip), meta=json.dumps(x.meta, default=str))
            i += 1
            written += 1
        if written >= n_clips:
            break
    return written


def load_sample(path: str | Path) -> dict:
    d = np.load(path)
    return {
        "c": d["c"].astype(np.float32),
        "s": d["s"].astype(np.float32),
        "ref": d["ref"],
        "frames": decode_jpegs(d["jpg"], d["off"]),
        "kind": str(d["kind"]),
        "strip": json.loads(str(d["strip"])),
        "meta": json.loads(str(d["meta"])),
    }


def write_test_set(cases: Iterable[FilterCase], n_cases: int, out_dir: str | Path,
                   encoder=None, pca: PCA | None = None, batch: int = 4) -> int:
    """Save n_cases filter test cases (pixels always, tokens when encoder and pca are given)."""
    if (encoder is None) != (pca is None):
        raise ValueError("pass both encoder and pca, or neither")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = 0
    for group in _batched(cases, batch):
        group = group[: n_cases - written]
        if any(not isinstance(x, FilterCase) for x in group):
            raise TypeError("the test set takes FilterCase only")
        tokens = {}
        if encoder is not None:
            z = encoder([[strip(f) for f in x.source] for x in group] + [x.answer for x in group])
            tokens = {"c": z[: len(group)], "s": z[len(group):]}
        for j, x in enumerate(group):
            extra = {k: pca.project(v[j]).astype(np.float16) for k, v in tokens.items()}
            np.savez_compressed(out / f"{written:05d}.npz", source=np.stack(x.source),
                                answer=np.stack(x.answer), ref=x.ref, filter=x.filter,
                                meta=json.dumps(x.meta, default=str), **extra)
            written += 1
        if written >= n_cases:
            break
    return written


def load_test_case(path: str | Path) -> dict:
    d = np.load(path)
    out = {
        "source": list(d["source"]),
        "answer": list(d["answer"]),
        "ref": d["ref"],
        "filter": str(d["filter"]),
        "meta": json.loads(str(d["meta"])),
    }
    for k in ("c", "s"):
        if k in d:
            out[k] = d[k].astype(np.float32)
    return out
