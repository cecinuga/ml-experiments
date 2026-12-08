"""Score the classical baseline on held-out pairs: the bar for Phase 4. No torch needed.

  python scripts/score_baseline.py --videos data/eval/videos --paintings data/eval/paintings \
      --pairs 100 --out artifacts/baseline.json

Three systems per pair:
  control   the source clip unchanged (no stylization)
  baseline  closest procedural filter + MKL palette lock
For type-C pairs the true answer f(x) exists, so it is scored too ("truth"),
and the baseline's texture distance to the truth is reported.
There's no pass or fail here: the numbers are the bar.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import _common
import numpy as np

from wdm.baseline import classical_baseline, score
from wdm.metrics import gabor_stats
from wdm.pairs import iter_pairs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _common.add_data_args(p)
    p.add_argument("--pairs", type=int, default=100)
    p.add_argument("--out", default="artifacts/baseline.json")
    args = p.parse_args()
    videos, paintings = _common.data_lists(args)
    mix = (0.4, 0.2, 0.4) if paintings else (0.5, 0.0, 0.5)

    rows = []
    for i, pair in enumerate(iter_pairs(videos, paintings, _common.rng(args), mix)):
        if i >= args.pairs:
            break
        out, chosen = classical_baseline(pair.source, pair.ref)
        row = {"kind": pair.kind, "chosen": chosen[0],
               "control": score(pair.source, pair.source, pair.ref),
               "baseline": score(out, pair.source, pair.ref)}
        if pair.kind == "C":
            row["truth"] = score(pair.target, pair.source, pair.ref)
            row["baseline_to_truth_gabor"] = float(np.mean(
                [np.linalg.norm(gabor_stats(a) - gabor_stats(b)) for a, b in zip(out, pair.target)]))
        rows.append(row)
        print(f"\rpairs: {i + 1}/{args.pairs}", end="", flush=True)
    print()

    summary = defaultdict(dict)
    for system in ("control", "baseline", "truth"):
        have = [r[system] for r in rows if system in r]
        if have:
            for m in have[0]:
                summary[system][m] = float(np.mean([h[m] for h in have]))
    gt = [r["baseline_to_truth_gabor"] for r in rows if "baseline_to_truth_gabor" in r]
    if gt:
        summary["baseline"]["gabor_to_truth_typeC"] = float(np.mean(gt))

    print(f"\n{'metric':<22}" + "".join(f"{s:>12}" for s in summary))
    for m in summary["baseline"]:
        print(f"{m:<22}" + "".join(f"{summary[s].get(m, float('nan')):>12.4f}" for s in summary))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print("\nsaved", args.out)


if __name__ == "__main__":
    main()
