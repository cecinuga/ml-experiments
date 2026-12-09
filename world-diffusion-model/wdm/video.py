"""Reading videos and images into RGB uint8 frames of a fixed square size."""

from pathlib import Path

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def list_files(root: str | Path, exts: set[str]) -> list[Path]:
    """Files under root, searched recursively, whose suffix (any case) is in exts; sorted."""
    root = Path(root)
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in exts)


def resize_crop(frame: np.ndarray, size: int = 256) -> np.ndarray:
    """Resize the short side to `size`, then centre-crop to size x size.

    The crop is copied out, so a stored frame doesn't keep the whole resized image alive
    (for 16:9 video that is 78% more memory per frame).
    """
    h, w = frame.shape[:2]
    s = size / min(h, w)
    nh, nw = max(size, round(h * s)), max(size, round(w * s))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    frame = cv2.resize(frame, (nw, nh), interpolation=interp)
    y0, x0 = (nh - size) // 2, (nw - size) // 2
    return frame[y0:y0 + size, x0:x0 + size].copy()


def read_video(path: str | Path, size: int = 256, max_frames: int = 600,
               frame_step: int = 1) -> tuple[list[np.ndarray], float]:
    """Return (frames, fps) with frames as RGB uint8 size x size. fps is the
    rate of the returned frames (the file's rate divided by frame_step)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, i = [], 0
    while len(frames) < max_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        if i % frame_step == 0:
            frames.append(resize_crop(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), size))
        i += 1
    cap.release()
    return frames, fps / frame_step


def read_image(path: str | Path, max_side: int | None = None) -> np.ndarray:
    """RGB uint8 image; optionally downscaled so its long side is at most max_side."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"cannot read image {path}")
    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if max_side and max(img.shape[:2]) > max_side:
        s = max_side / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img


def write_image(path: str | Path, img: np.ndarray) -> None:
    """Saves an RGB image (OpenCV writes BGR)."""
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def encode_jpegs(frames: list[np.ndarray], quality: int = 95) -> tuple[np.ndarray, np.ndarray]:
    """Pack frames as JPEG bytes: (concatenated uint8 buffer, offsets of length T+1)."""
    bufs = []
    for f in frames:
        ok, b = cv2.imencode(".jpg", cv2.cvtColor(f, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        bufs.append(b.ravel())
    offsets = np.cumsum([0] + [len(b) for b in bufs]).astype(np.int64)
    return np.concatenate(bufs), offsets


def decode_jpegs(buf: np.ndarray, offsets: np.ndarray) -> list[np.ndarray]:
    """Frames back from one buffer of concatenated JPEGs: frame i is buf[offsets[i]:offsets[i + 1]]."""
    return [cv2.cvtColor(cv2.imdecode(buf[a:b], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            for a, b in zip(offsets[:-1], offsets[1:])]
