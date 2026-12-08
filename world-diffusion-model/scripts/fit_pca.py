"""Gate check 3: fit the PCA and check how much token variance 384 dims keep. Needs torch.

  python scripts/fit_pca.py --videos data/videos --paintings data/paintings \
      --pairs 500 --out artifacts/pca.npz

Encodes both the stripped source and the target of --pairs pairs (A, B and C
mixed 40/20/40), so the projection is fitted on everything that will pass
through it. 500 pairs is about 1M tokens.
"""

import argparse
from pathlib import Path

import _common

from wdm.cache import accumulate_tokens
from wdm.encoder import Encoder
from wdm.pairs import iter_pairs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _common.add_data_args(p)
    p.add_argument("--pairs", type=int, default=500)
    p.add_argument("--k", type=int, default=384)
<<<<<<< HEAD
    p.add_argument("--min-kept", type=float, default=0.95, help="gate threshold (my default)")
=======
    p.add_argument("--min-kept", type=float, default=0.95, help="gate: minimum share of variance the k dims must keep")
>>>>>>> 2ad96ecd3012676a6b76d40a52de342f23d7d89f
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device", default=None)
    p.add_argument("--out", default="artifacts/pca.npz")
    args = p.parse_args()
    videos, paintings = _common.data_lists(args)
    mix = (0.4, 0.2, 0.4) if paintings else (0.5, 0.0, 0.5)

    acc = accumulate_tokens(Encoder(args.device), iter_pairs(videos, paintings, _common.rng(args), mix),
                            args.pairs, args.batch)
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
