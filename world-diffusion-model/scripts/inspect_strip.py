"""Look at the strip at the ends of its random ranges. No torch needed.

  python scripts/inspect_strip.py --video data/videos/some_clip.avi
  python scripts/inspect_strip.py --image data/paintings/some_painting.jpg

Writes one PNG (artifacts/inspect_strip/<name>.png), two rows of five 256 px panels:

  original | inference strip (sigma 2, no tone change) | 8 corners of the training ranges

The corners are every combination of sigma {1, 3} px, gamma {0.7, 1.4} and contrast
{0.7, 1.3}, labelled in the panel. What to check: no colour or grade survives at any
setting, and shapes stay readable even at sigma 3.
"""

import argparse
import itertools
from pathlib import Path

import _common  # noqa: F401  (puts the package on sys.path)
import cv2
import numpy as np

from wdm.filters import STRIP_RANGES, strip
from wdm.video import read_image, read_video, resize_crop, write_image


def label(img: np.ndarray, text: str) -> np.ndarray:
    img = img.copy()
    cv2.putText(img, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 220, 60), 1, cv2.LINE_AA)
    return img


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--video")
    src.add_argument("--image")
    p.add_argument("--out", default="artifacts/inspect_strip")
    args = p.parse_args()

    if args.video:
        frames, _ = read_video(args.video, max_frames=600)
        frame, name = frames[len(frames) // 2], Path(args.video).stem
    else:
        frame, name = resize_crop(read_image(args.image, max_side=1024)), Path(args.image).stem

    panels = [label(frame, "original"), label(strip(frame), "inference: s=2")]
    names = list(STRIP_RANGES)
    for vals in itertools.product(*(STRIP_RANGES[n] for n in names)):
        kw = dict(zip(names, vals))
        panels.append(label(strip(frame, **kw), f"s={kw['sigma']:g} g={kw['gamma']:g} c={kw['contrast']:g}"))
    grid = np.vstack([np.hstack(panels[:5]), np.hstack(panels[5:])])
    out = Path(args.out) / f"{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_image(out, grid)
    print("wrote", out)


if __name__ == "__main__":
    main()
