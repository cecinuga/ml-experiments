"""Score the classical baseline on held-out data: the bar for Phase 4. No torch needed.

  python scripts/score_baseline.py --videos data/eval/videos --paintings data/eval/paintings \
      --clips 100 --test-set cache/test_c --out artifacts/baseline.json

Two parts:
  paintings   held-out clips, each with a crop of a held-out painting as the reference
  filter      the filter test set (build_test_set.py), where the right answer is known;
              without --test-set, --cases cases are drawn on the fly from --videos

Systems:
  control     the input clip unchanged (no stylization)
  baseline    closest procedural filter + MKL palette lock
  answer      (filter part only) the known answer itself, scored like the others
On the filter part the control and the baseline also get their distance to the known
answer (answer_lab_swd, answer_gabor). There's no pass or fail: the numbers are the bar.
"""

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import _common
import numpy as np

from wdm.baseline import classical_baseline, score
from wdm.cache import load_test_case
from wdm.metrics import known_answer_scores
from wdm.pairs import iter_test_c, painting_ref
from wdm.video import read_image, read_video


def painting_cases(videos, paintings, rng, n, T=8):
    """(input clip, painting reference) pairs from held-out videos and paintings."""
    done = 0
    while done < n:
        frames, _ = read_video(videos[int(rng.integers(len(videos)))], max_frames=600)
        if len(frames) < T:
            continue
        start = int(rng.integers(0, len(frames) - T + 1))
        clip = frames[start:start + T]
        del frames                                     # the generator waits at yield: don't hold the video
        painting = read_image(paintings[int(rng.integers(len(paintings)))], max_side=1024)
        yield clip, painting_ref(painting, rng)
        done += 1


def summarize(rows, systems):
    out = defaultdict(dict)
    for system in systems:
        have = [r[system] for r in rows if system in r]
        for m in (have[0] if have else {}):
            out[system][m] = float(np.mean([h[m] for h in have]))
    return out


def show(title, summary):
    print(f"\n{title}\n{'metric':<16}" + "".join(f"{s:>12}" for s in summary))
    metrics = list(dict.fromkeys(m for s in summary.values() for m in s))
    for m in metrics:
        print(f"{m:<16}" + "".join(f"{summary[s][m]:>12.4f}" if m in summary[s] else f"{'-':>12}" for s in summary))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _common.add_data_args(p)
    p.add_argument("--clips", type=int, default=100, help="clips with painting references")
    p.add_argument("--test-set", default=None, help="folder written by build_test_set.py")
    p.add_argument("--cases", type=int, default=100, help="filter cases to draw when there's no --test-set")
    p.add_argument("--out", default="artifacts/baseline.json")
    args = p.parse_args()
    videos, paintings = _common.data_lists(args)
    rng = _common.rng(args)
    report = {}

    if paintings:
        rows = []
        for i, (src, ref) in enumerate(painting_cases(videos, paintings, rng, args.clips)):
            out, chosen = classical_baseline(src, ref)
            rows.append({"chosen": chosen[0], "control": score(src, src, ref), "baseline": score(out, src, ref)})
            print(f"\rpainting references: {i + 1}/{args.clips}", end="", flush=True)
        report["paintings"] = {"summary": summarize(rows, ("control", "baseline")), "rows": rows}
        show("held-out clips with painting references", report["paintings"]["summary"])
    else:
        print("no --paintings: skipping the painting-reference part")

    if args.test_set:
        files = sorted(Path(args.test_set).glob("*.npz"))
        cases = (load_test_case(f) for f in files)
        total = len(files)
    else:
        cases = ({"source": c.source, "ref": c.ref, "answer": c.answer, "filter": c.filter}
                 for c in itertools.islice(iter_test_c(videos, paintings, rng), args.cases))
        total = args.cases
    rows = []
    for i, c in enumerate(cases):
        src, ref, ans = c["source"], c["ref"], c["answer"]
        out, chosen = classical_baseline(src, ref)
        rows.append({"filter": c["filter"], "chosen": chosen[0],
                     "control": {**score(src, src, ref), **known_answer_scores(src, ans)},
                     "baseline": {**score(out, src, ref), **known_answer_scores(out, ans)},
                     "answer": score(ans, src, ref)})
        print(f"\rfilter test set: {i + 1}/{total}", end="", flush=True)
    report["filter"] = {"summary": summarize(rows, ("control", "baseline", "answer")), "rows": rows}
    show("filter test set (known answers)", report["filter"]["summary"])
    hits = np.mean([r["chosen"] == r["filter"] for r in rows]) if rows else float("nan")
    print(f"baseline picked the answer's own filter in {hits:.0%} of cases")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print("\nsaved", args.out)


if __name__ == "__main__":
    main()
