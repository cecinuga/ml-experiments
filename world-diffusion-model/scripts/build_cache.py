"""Encode, project and store training clips for Phases 2-5. Needs torch and pca.npz.

  python scripts/build_cache.py --videos data/videos --paintings data/paintings \
      --pca artifacts/pca.npz --clips 40000 --out cache/train

Training is self-supervised: every clip is its own target, mixed A:B1:B2 50/25/25
(natural clips, art pans, flow-moved paintings), or type A only without paintings.
Each clip gets its own random strip for the content tokens. About 1.5 MiB of tokens
per clip plus its frames as JPEG. Run it twice with different --seed values to get two
crops per clip, each with its own strip draw. The filter test set never goes here:
build it with build_test_set.py, into its own folder.
"""

import argparse

import _common

from wdm.cache import write_cache
from wdm.encoder import Encoder
from wdm.pairs import iter_training_clips
from wdm.pca import PCA


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _common.add_data_args(p)
    p.add_argument("--pca", required=True)
    p.add_argument("--clips", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--start-index", type=int, default=0, help="file numbering offset, to append to a cache")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    videos, paintings = _common.data_lists(args)

    n = write_cache(Encoder(args.device), PCA.load(args.pca),
                    iter_training_clips(videos, paintings, _common.rng(args), _common.train_mix(paintings)),
                    args.clips, args.out, args.batch, args.start_index)
    print(f"wrote {n} clips to {args.out}")


if __name__ == "__main__":
    main()
