"""Encode, project and store training pairs for Phases 2-5. Needs torch and pca.npz.

  python scripts/build_cache.py --videos data/videos --paintings data/paintings \
      --pca artifacts/pca.npz --pairs 40000 --out cache/train

About 1.5 MiB of tokens per pair plus the target frames as JPEG. Run it twice
with different --seed values to get two augmented views per clip. Use separate
video and painting folders for --out cache/val.
"""

import argparse

import _common

from wdm.cache import write_cache
from wdm.encoder import Encoder
from wdm.pairs import iter_pairs
from wdm.pca import PCA


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _common.add_data_args(p)
    p.add_argument("--pca", required=True)
    p.add_argument("--pairs", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--start-index", type=int, default=0, help="file numbering offset, to append to a cache")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    videos, paintings = _common.data_lists(args)
    mix = (0.4, 0.2, 0.4) if paintings else (0.5, 0.0, 0.5)

    n = write_cache(Encoder(args.device), PCA.load(args.pca),
                    iter_pairs(videos, paintings, _common.rng(args), mix),
                    args.pairs, args.out, args.batch, args.start_index)
    print(f"wrote {n} pairs to {args.out}")


if __name__ == "__main__":
    main()
