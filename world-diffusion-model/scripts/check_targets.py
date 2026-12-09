"""Gate check 2: the steadiness of the clips the model is judged on and trained on.
No torch needed.

  python scripts/check_targets.py --videos data/videos --clips 40
  python scripts/check_targets.py --videos data/videos --paintings data/paintings --clips 40 \
      --alphas 1 0.5 0.4 0.3 0.2

The flicker score is rel_warp (1.0 = as steady as the source), contrast-normalized
so that a sharper output isn't mistaken for flicker. The gate is --max-rel
(default 1.3). Why 1.3: the normalization is only first-order. On synthetic pans
(integer and sub-pixel), doubling the contrast of a steady clip scored 1.02 to
1.26, and adding fresh noise to every frame (sigma 8) scored 1.6 to 5.5. 1.3
sits between the two: it passes "steady but punchier" and fails "redrawn".

Filter answers. The filter test set's answers are not the raw filter output:
make_test_c stabilizes them with a flow-guided moving average (wdm.flow.stabilize),
with each filter's own blend weight alpha (wdm.pairs.TEST_ALPHA, 0.5 by default).
An answer that flickers would punish a model for being steadier than it. This
script scores each filter raw and at every alpha in --alphas:

  raw     rel_warp of the filter applied frame by frame (alpha = 1)
  floor   the filter's first frame carried along the source's motion: perfectly
          steady, so this is the measurement error for that kind of image
  a=...   rel_warp after stabilizing with that alpha
  keep    how much of the filter's texture change survives stabilization: the
          stabilized clip's Gabor statistics projected on the source -> filter
          direction. 1.0 = style untouched, 0 = back to the source's texture,
          above 1 = a bit more of the same (e.g. extra smoothing)

The verdict uses each filter's own alpha (or --alpha for all of them): a filter
passes when it flickers at most --max-rel and keeps at least --min-keep of its
texture. If one fails, lower its alpha in TEST_ALPHA; drop it from FILTER_NAMES
only if its answer visibly lags or blurs (inspect_flicker.py).

Flow-moved paintings (type B2 training clips, with --paintings): a painting crop
moved along the source's flow (wdm.flow.flow_move). It's scored against the source
whose motion it follows, with the same gate, and "detail" is the gradient energy
of its last frame over its first: 1.0 = no blur piles up over the clip. The same
for `carry`, which resamples at every step, is shown for comparison. Art pans need
no check: they're a rigid camera move over a still image.
"""

import argparse
from collections import defaultdict

import _common
import numpy as np

from wdm.filters import FILTER_NAMES, make_filter, sample_params
from wdm.flow import backward_flows, carry, flow_move, rel_warp, source_flows, stabilize
from wdm.metrics import gabor_stats
from wdm.pairs import answer_alpha, random_crop
from wdm.video import read_image, read_video


def clip_gabor(frames) -> np.ndarray:
    return np.mean([gabor_stats(f) for f in frames], 0)


def grad_energy(img) -> float:
    gy, gx = np.gradient(img.astype(np.float32), axis=(0, 1))
    return float((gx ** 2 + gy ** 2).mean())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _common.add_data_args(p)
    p.add_argument("--clips", type=int, default=40, help="number of source clips")
    p.add_argument("--max-rel", type=float, default=1.3)
    p.add_argument("--alpha", type=float, default=None,
                   help="one alpha for every filter's verdict (default: each filter's own, TEST_ALPHA)")
    p.add_argument("--alphas", type=float, nargs="+", default=None,
                   help="alphas to report (default: the ones the verdict uses)")
    p.add_argument("--min-keep", type=float, default=0.75,
                   help="minimum share of texture change that must survive stabilization (my default)")
    args = p.parse_args()
    verdict_alpha = {n: args.alpha if args.alpha is not None else answer_alpha(n) for n in FILTER_NAMES}
    alphas = sorted({a for a in (args.alphas or []) + list(verdict_alpha.values()) if a < 1}, reverse=True)
    videos, paintings = _common.data_lists(args)
    rng = _common.rng(args)

    raw, floor = defaultdict(list), defaultdict(list)
    rel, keep = defaultdict(list), defaultdict(list)   # keyed by (filter, alpha)
    visible_share = []
    moved = defaultdict(list)                          # flow-moved paintings
    done = 0
    while done < args.clips:
        frames, _ = read_video(videos[int(rng.integers(len(videos)))], max_frames=300)
        if len(frames) < 8:
            continue
        start = int(rng.integers(0, len(frames) - 7))
        src = frames[start:start + 8]
        del frames                                     # keep only the clip, not the whole video
        flows, back = source_flows(src), backward_flows(src)
        visible_share.append(np.mean([m.mean() for _, m in flows]))
        g_src = clip_gabor(src)
        for name in FILTER_NAMES:
            f = make_filter(name, sample_params(name, rng), src)
            out = [f(x) for x in src]
            raw[name].append(rel_warp(out, src, flows=flows))
            floor[name].append(rel_warp(carry(out[0], src), src, flows=flows))
            d = clip_gabor(out) - g_src             # the filter's texture change
            for a in alphas:
                st = stabilize(out, src, a, back)
                rel[name, a].append(rel_warp(st, src, flows=flows))
                keep[name, a].append(float(np.dot(clip_gabor(st) - g_src, d) / max(np.dot(d, d), 1e-12)))
        if paintings:
            canvas = random_crop(read_image(paintings[int(rng.integers(len(paintings)))], max_side=1024),
                                 rng, size=256 + 96, flip=False)
            b2, carried = flow_move(canvas, src, 48), carry(canvas[48:-48, 48:-48], src)
            moved["rel"].append(rel_warp(b2, src, flows=flows))
            moved["detail"].append(grad_energy(b2[-1]) / max(grad_energy(b2[0]), 1e-6))
            moved["carry_rel"].append(rel_warp(carried, src, flows=flows))
            moved["carry_detail"].append(grad_energy(carried[-1]) / max(grad_energy(carried[0]), 1e-6))
        done += 1
        print(f"\rclips: {done}/{args.clips}", end="", flush=True)

    print(f"\n\nvisible pixels (flow sanity): {np.mean(visible_share):.1%} on average")
    print(f"means over {args.clips} clips; verdict at each filter's alpha, "
          f"flicker <= {args.max_rel}, keep >= {args.min_keep}\n")
    head = f"{'filter':<10} {'raw':>7} {'floor':>6}" + "".join(f" {'a=' + str(a):>7} {'keep':>5}" for a in alphas)
    print(head + "  alpha  verdict")
    bad = []
    for name in FILTER_NAMES:
        row = f"{name:<10} {np.mean(raw[name]):>7.2f} {np.mean(floor[name]):>6.2f}"
        for a in alphas:
            row += f" {np.mean(rel[name, a]):>7.2f} {np.mean(keep[name, a]):>5.2f}"
        a = verdict_alpha[name]
        if a < 1:
            r, k = np.mean(rel[name, a]), np.mean(keep[name, a])
        else:
            r, k = np.mean(raw[name]), 1.0
        problems = (["flickers"] if r > args.max_rel else []) + (["loses its style"] if k < args.min_keep else [])
        bad += [name] if problems else []
        print(row + f"  {a:>5}  " + (" and ".join(problems) if problems else "ok"))
    _common.verdict(not bad, f"filter answers flicker no more than {args.max_rel}x the source "
                    f"and keep their style" + (f" (failing: {', '.join(bad)})" if bad else ""))
    if moved:
        print(f"\nflow-moved paintings: rel_warp {np.mean(moved['rel']):.2f}, detail {np.mean(moved['detail']):.2f}"
              f"   (carry: rel_warp {np.mean(moved['carry_rel']):.2f}, detail {np.mean(moved['carry_detail']):.2f})")
        _common.verdict(np.mean(moved["rel"]) <= args.max_rel,
                        f"flow-moved paintings flicker no more than {args.max_rel}x the source they follow")


if __name__ == "__main__":
    main()
