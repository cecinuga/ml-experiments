"""Gate check 3: fit the PCA and check how much token variance 384 dims keep. Needs torch.

  python scripts/fit_pca.py --videos data/videos --paintings data/paintings \
      --clips 500 --out artifacts/pca.npz

Encodes both the stripped input and the clip itself for --clips training clips (A, B1
and B2 mixed 50/25/25), so the projection is fitted on everything that will pass
through it. 500 clips is about 1M tokens.
"""

import argparse
from pathlib import Path

import _common

from wdm.cache import accumulate_tokens
from wdm.encoder import Encoder
from wdm.pairs import iter_training_clips


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _common.add_data_args(p)
    p.add_argument("--clips", type=int, default=500)
    p.add_argument("--k", type=int, default=384)
    p.add_argument("--min-kept", type=float, default=0.95, help="gate: minimum share of variance the k dims must keep")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device", default=None)
    p.add_argument("--out", default="artifacts/pca.npz")
    args = p.parse_args()
    videos, paintings = _common.data_lists(args)

    acc = accumulate_tokens(Encoder(args.device),
                            iter_training_clips(videos, paintings, _common.rng(args), _common.train_mix(paintings)),
                            args.clips, args.batch)
    pca = acc.fit(args.k)
    print(f"tokens: {acc.n:,}")
    for k in (256, 384, 512):
        print(f"{k} dims keep {pca.kept(k):.2%} of the variance")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pca.save(args.out)
    print("saved", args.out)
    _common.verdict(pca.kept() >= args.min_kept,
                    f"PCA-{args.k} keeps at least {args.min_kept:.0%} (if not: rerun with --k 512)")


if __name__ == "__main__":
    main()
