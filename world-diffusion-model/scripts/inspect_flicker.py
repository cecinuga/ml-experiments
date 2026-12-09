"""See the flicker with your own eyes, and check the metric on your own footage. No torch needed.

  python scripts/inspect_flicker.py --video data/videos/some_clip.mp4 --out artifacts/inspect

Takes one 8-frame clip and writes, for each filter, a slow mp4 and a PNG with
five panels per frame, into a folder named after the video
(artifacts/inspect/some_clip/<filter>.mp4 and .png):

  source | filtered | stabilized | residual of filtered | residual of stabilized

"Stabilized" is what the filter test set's answers actually are: the filtered
clip after the flow-guided moving average (wdm.flow.stabilize), with each filter's
own blend weight (wdm.pairs.TEST_ALPHA), or --alpha for all of them. Lower
alphas remove more flicker but lag more where the flow is wrong: look for
trails behind moving edges.
Residual = |out_t - warp(out_t+1)| on pixels the forward-backward check trusts,
amplified x4 (untrusted pixels are painted blue). It's what the flicker score
adds up: dark = steady, bright = changed between frames.

The table prints rel_warp for the filtered and the stabilized clip, plus
"floor": the filter's first frame dragged along the source's motion, steady by
construction, so its score is the ruler's own error for that kind of image.

It also prints metric sanity checks on this clip: the source with 2x contrast
(steady, so it should stay under the gate), the source with fresh noise on
every frame (real flicker, so it should be well above), and the carried
source (should be under 1).
"""

import argparse
from pathlib import Path

import _common  # noqa: F401  (puts the package on sys.path)
import cv2
import numpy as np

from wdm.filters import FILTER_NAMES, make_filter, sample_params
from wdm.flow import backward_flows, carry, rel_warp, source_flows, stabilize, warp
from wdm.pairs import answer_alpha
from wdm.video import read_video

GAIN = 4.0


def residuals(frames, flows):
    """One gray residual image per frame pair, with untrusted pixels marked blue."""
    out = []
    for t, (f_ab, m) in enumerate(flows):
        a = frames[t].astype(np.float32)
        back = warp(frames[t + 1].astype(np.float32), f_ab)
        r = np.clip(np.abs(a - back).mean(-1) * GAIN, 0, 255).astype(np.uint8)
        rgb = np.repeat(r[..., None], 3, -1)
        rgb[~m] = (40, 40, 160)
        out.append(rgb)
    return out


def write(frames_rgb, path: Path, fps: float) -> None:
    """Saves the frames as path.mp4 and, stacked top to bottom, as path.png."""
    h, w = frames_rgb[0].shape[:2]
    vw = cv2.VideoWriter(str(path.with_suffix(".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames_rgb:
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release()
    cv2.imwrite(str(path.with_suffix(".png")), cv2.cvtColor(np.vstack(frames_rgb), cv2.COLOR_RGB2BGR))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True)
    p.add_argument("--start", type=int, default=None, help="first frame (default: middle of the video)")
    p.add_argument("--out", default="artifacts/inspect", help="parent folder; files go in <out>/<video name>/")
    p.add_argument("--fps", type=float, default=2.0, help="playback speed of the mp4s (slow on purpose)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--alpha", type=float, default=None,
                   help="one stabilization blend weight for every filter (default: each filter's own; 1 = off)")
    args = p.parse_args()

    frames, _ = read_video(args.video, max_frames=600)
    if len(frames) < 8:
        raise SystemExit(f"need at least 8 frames, got {len(frames)}")
    start = args.start if args.start is not None else (len(frames) - 8) // 2
    src = frames[start:start + 8]
    del frames                                         # keep only the clip, not the whole video
    flows, back = source_flows(src), backward_flows(src)
    out_dir = Path(args.out) / Path(args.video).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    print(f"clip: frames {start}-{start + 7}, visible pixels {np.mean([m.mean() for _, m in flows]):.1%}\n")
    print("metric sanity on this clip:")
    sharper = [np.clip((f.astype(np.float32) - 128) * 2 + 128, 0, 255).astype(np.uint8) for f in src]
    noisy = [np.clip(f + np.random.default_rng(t).normal(0, 8, f.shape), 0, 255).astype(np.uint8)
             for t, f in enumerate(src)]
    print(f"  2x contrast (steady)   normalized {rel_warp(sharper, src, flows=flows):6.2f}  "
          f"raw {rel_warp(sharper, src, normalize=False, flows=flows):6.2f}   expect: normalized < 1.3, raw 2.5-4")
    print(f"  fresh noise each frame normalized {rel_warp(noisy, src, flows=flows):6.2f}"
          f"{'':15}expect: > 1.6")
    print(f"  source carried         normalized {rel_warp(carry(src[0], src), src, flows=flows):6.2f}"
          f"{'':15}expect: < 1\n")

    print(f"{'filter':<10} {'filtered':>9} {'stabilized':>11} {'floor':>7} {'alpha':>6}  params")
    for name in FILTER_NAMES:
        params = sample_params(name, rng)
        f = make_filter(name, params, src)
        out = [f(x) for x in src]
        alpha = args.alpha if args.alpha is not None else answer_alpha(name)
        stab = stabilize(out, src, alpha, back)
        r_out, r_stab = residuals(out, flows), residuals(stab, flows)
        blank = np.zeros_like(src[0])
        panels = [np.hstack([src[t], out[t], stab[t], r_out[t] if t < 7 else blank, r_stab[t] if t < 7 else blank])
                  for t in range(8)]
        write(panels, out_dir / name, args.fps)
        shown = {k: round(v, 3) if isinstance(v, float) else v for k, v in params.items()}
        print(f"{name:<10} {rel_warp(out, src, flows=flows):>9.2f} {rel_warp(stab, src, flows=flows):>11.2f} "
              f"{rel_warp(carry(out[0], src), src, flows=flows):>7.2f} {alpha:>6}  {shown}")
    print(f"\nwrote {out_dir}/<filter>.mp4 and .png  "
          f"(panels: source | filtered | stabilized | residual of filtered | residual of stabilized)")


if __name__ == "__main__":
    main()
