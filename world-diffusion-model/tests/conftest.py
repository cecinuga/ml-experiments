"""Synthetic data for the tests: no downloads, no GPU."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def scene(size: int = 320, seed: int = 0) -> np.ndarray:
    """A colourful image with smooth gradients, shapes and some fine texture."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / size
    img = np.stack([0.5 + 0.4 * np.sin(6 * x + 1), 0.5 + 0.4 * np.cos(5 * y), 0.5 + 0.3 * np.sin(4 * (x + y))], -1)
    img = (img * 255).astype(np.uint8)
    for _ in range(12):
        c = tuple(int(v) for v in rng.integers(0, 256, 3))
        cv2.circle(img, tuple(int(v) for v in rng.integers(0, size, 2)), int(rng.integers(10, 50)), c, -1)
        cv2.rectangle(img, tuple(int(v) for v in rng.integers(0, size, 2)),
                      tuple(int(v) for v in rng.integers(0, size, 2)), c, 3)
    noise = rng.normal(0, 6, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def moving_clip(T: int = 8, size: int = 256, dx: float = 2.0, dy: float = 1.0, seed: int = 0) -> list[np.ndarray]:
    """T frames of a camera pan across `scene`: the camera moves (dx, dy) px per frame,
    so the content moves (-dx, -dy) on screen."""
    big = scene(size + 64, seed)
    out = []
    for t in range(T):
        M = np.float32([[1, 0, -(16 + dx * t)], [0, 1, -(16 + dy * t)]])
        out.append(cv2.warpAffine(big, M, (size, size), flags=cv2.INTER_LINEAR))
    return out


@pytest.fixture
def clip() -> list[np.ndarray]:
    return moving_clip()


@pytest.fixture
def data_dirs(tmp_path):
    """Two tiny videos (MJPG .avi) and two paintings on disk."""
    vids, paints = tmp_path / "videos", tmp_path / "paintings"
    vids.mkdir()
    paints.mkdir()
    for i in range(2):
        w = cv2.VideoWriter(str(vids / f"v{i}.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (256, 256))
        for f in moving_clip(T=60, seed=i):
            w.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        w.release()
        cv2.imwrite(str(paints / f"p{i}.png"), cv2.cvtColor(scene(600, seed=10 + i), cv2.COLOR_RGB2BGR))
    return vids, paints
