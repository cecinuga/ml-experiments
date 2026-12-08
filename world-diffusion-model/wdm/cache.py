"""Encode pairs and store them for the later phases.

One .npz per pair:
  c       (N, k) float16   Pi(E(strip(source)))   content tokens
  s       (N, k) float16   Pi(E(target))          target tokens
  ref     (256, 256, 3) uint8                     style reference image
  tgt_jpg, tgt_off                                target frames as JPEG (for Phase 2's decoder)
  kind    "A" | "B" | "C"
"""

import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from .filters import strip
from .pairs import Pair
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


def content_clip(pair: Pair) -> list[np.ndarray]:
    return [strip(f) for f in pair.source]


def accumulate_tokens(encoder, pairs: Iterable[Pair], n_pairs: int, batch: int = 4,
                      dim: int = 768) -> PCAAccumulator:
    """Encode both the stripped source and the target of n_pairs pairs into one accumulator."""
    acc = PCAAccumulator(dim)
    done = 0
    for group in _batched(pairs, batch):
        group = group[: n_pairs - done]
        clips = [content_clip(p) for p in group] + [p.target for p in group]
        acc.add(encoder(clips))
        done += len(group)
        if done >= n_pairs:
            break
    return acc


def write_cache(encoder, pca: PCA, pairs: Iterable[Pair], n_pairs: int, out_dir: str | Path,
                batch: int = 4, start_index: int = 0) -> int:
    """Encode, project and save n_pairs pairs. Returns how many were written."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    i = start_index
    written = 0
    for group in _batched(pairs, batch):
        group = group[: n_pairs - written]
        z = encoder([content_clip(p) for p in group] + [p.target for p in group])
        c, s = z[: len(group)], z[len(group):]
        for p, ci, si in zip(group, c, s):
            buf, off = encode_jpegs(p.target)
            np.savez(out / f"{i:07d}.npz",
                     c=pca.project(ci).astype(np.float16),
                     s=pca.project(si).astype(np.float16),
                     ref=p.ref, tgt_jpg=buf, tgt_off=off, kind=p.kind,
                     meta=json.dumps(p.meta, default=str))
            i += 1
            written += 1
        if written >= n_pairs:
            break
    return written


def load_sample(path: str | Path) -> dict:
    d = np.load(path)
    return {
        "c": d["c"].astype(np.float32),
        "s": d["s"].astype(np.float32),
        "ref": d["ref"],
        "target": decode_jpegs(d["tgt_jpg"], d["tgt_off"]),
        "kind": str(d["kind"]),
        "meta": json.loads(str(d["meta"])),
    }
