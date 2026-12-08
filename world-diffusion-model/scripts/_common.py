"""Shared helpers for the Phase 1 scripts. Lets the scripts run without installing the package."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from wdm.video import IMAGE_EXTS, VIDEO_EXTS, list_files  # noqa: E402


def add_data_args(p, paintings: bool = True) -> None:
    p.add_argument("--videos", required=True, help="folder of content videos (searched recursively)")
    if paintings:
        p.add_argument("--paintings", default=None, help="folder of painting images (searched recursively)")
    p.add_argument("--seed", type=int, default=0)


def data_lists(args) -> tuple[list[Path], list[Path]]:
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


def verdict(ok: bool, what: str) -> None:
    print(f"\n{'PASS' if ok else 'FAIL'}: {what}")
