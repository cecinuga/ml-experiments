"""Gate check 2: procedural targets must not flicker more than their source clips.
No torch needed.

  python scripts/check_targets.py --videos data/videos --clips 40

For each filter, rel_warp of the filtered clip (1.0 = as steady as the source),
contrast-normalized so that a sharper output isn't mistaken for flicker. A filter
above --max-rel (default 1.3) should be dropped or have its parameter range
narrowed. Why 1.3: the normalization is only first-order. On synthetic pans
(integer and sub-pixel), doubling the contrast of a steady clip scored 1.02 to
1.26, and adding fresh noise to every frame (sigma 8) scored 1.6 to 5.5. 1.3
sits between the two: it passes "steady but punchier" and fails "redrawn".

Columns: mean and p90 of rel_warp; "floor", the score of the same filtered first
frame carried along the source's motion (perfectly steady, so anything it scores
is measurement error); "raw", the ratio without contrast normalization. A real
score far above its floor means the filter itself flickers. Also prints the share
of pixels the forward-backward check keeps, as a flow sanity check.
"""

import argparse
from collections import defaultdict

import _common
import numpy as np

from wdm.filters import FILTER_NAMES, make_filter, sample_params
from wdm.flow import carry, rel_warp, source_flows
from wdm.video import read_video


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _common.add_data_args(p, paintings=False)
    p.add_argument("--clips", type=int, default=40, help="number of source clips")
    p.add_argument("--max-rel", type=float, default=1.3)
    args = p.parse_args()
    videos, _ = _common.data_lists(args)
    rng = _common.rng(args)

    rel, raw, floor = defaultdict(list), defaultdict(list), defaultdict(list)
    visible_share = []
    done = 0
    while done < args.clips:
        frames, _ = read_video(videos[int(rng.integers(len(videos)))], max_frames=300)
        if len(frames) < 8:
            continue
        start = int(rng.integers(0, len(frames) - 7))
        src = frames[start:start + 8]
        flows = source_flows(src)
        visible_share.append(np.mean([m.mean() for _, m in flows]))
        for name in FILTER_NAMES:
            f = make_filter(name, sample_params(name, rng), src)
            out = [f(x) for x in src]
            rel[name].append(rel_warp(out, src, flows=flows))
            raw[name].append(rel_warp(out, src, normalize=False, flows=flows))
            floor[name].append(rel_warp(carry(out[0], src), src, flows=flows))
        done += 1
        print(f"\rclips: {done}/{args.clips}", end="", flush=True)

    print(f"\n\nvisible pixels (flow sanity): {np.mean(visible_share):.1%} on average\n")
    print(f"{'filter':<10} {'mean rel_warp':>14} {'p90':>8} {'floor':>8} {'raw':>8}  verdict")
    bad = []
    for name in FILTER_NAMES:
        r = np.array(rel[name])
        ok = r.mean() <= args.max_rel
        bad += [] if ok else [name]
        print(f"{name:<10} {r.mean():>14.3f} {np.percentile(r, 90):>8.3f} {np.mean(floor[name]):>8.3f} {np.mean(raw[name]):>8.2f}  "
              f"{'ok' if ok else 'DROP or narrow'}")
    _common.verdict(not bad, f"type-C targets flicker no more than {args.max_rel}x the source"
                    + (f" (failing: {', '.join(bad)})" if bad else ""))


if __name__ == "__main__":
    main()
