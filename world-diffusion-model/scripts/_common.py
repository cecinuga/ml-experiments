"""Shared helpers for the Phase 1 scripts. Lets the scripts run without installing the package."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from wdm.video import IMAGE_EXTS, VIDEO_EXTS, list_files, read_video  # noqa: E402


def add_data_args(p, paintings: bool = True) -> None:
    p.add_argument("--videos", required=True, help="folder of content videos (searched recursively)")
    if paintings:
        p.add_argument("--paintings", default=None, help="folder of painting images (searched recursively)")
    p.add_argument("--seed", type=int, default=0)


def data_lists(args) -> tuple[list[Path], list[Path]]:
    """Video and painting paths from the arguments; prints the counts, exits if there are no videos."""
    videos = list_files(args.videos, VIDEO_EXTS)
    paintings = list_files(args.paintings, IMAGE_EXTS) if getattr(args, "paintings", None) else []
    if not videos:
        sys.exit(f"no videos found under {args.videos}")
    print(f"{len(videos)} videos, {len(paintings)} paintings")
    return videos, paintings


def train_mix(paintings) -> tuple[float, float, float]:
    """A:B1:B2 = 50/25/25 with paintings; natural clips only without them."""
    return (0.5, 0.25, 0.25) if paintings else (1.0, 0.0, 0.0)


def rng(args) -> np.random.Generator:
    return np.random.default_rng(args.seed)


def random_clip(videos, rng: np.random.Generator, T: int = 8, max_frames: int = 600) -> list[np.ndarray]:
    """T consecutive frames from a random start of a random video; a video shorter than T is
    skipped and another one drawn (forever, if every video is shorter). Only the clip is
    returned, so the decoded video is freed."""
    while True:
        frames, _ = read_video(videos[int(rng.integers(len(videos)))], max_frames=max_frames)
        if len(frames) >= T:
            start = int(rng.integers(0, len(frames) - T + 1))
            return frames[start:start + T]


def verdict(ok: bool, what: str) -> None:
    print(f"\n{'PASS' if ok else 'FAIL'}: {what}")
