"""Build the filter test set: held-out clips with a known right answer. No torch needed
(unless you add --pca, which also stores the encoded tokens).

  python scripts/build_test_set.py --videos data/eval/videos --paintings data/eval/paintings \
      --cases 200 --out cache/test_c

Each case: a held-out clip (the input), one filter applied to a frame of a different
clip (the reference), and the same filter applied to the clip (the answer), stabilized
along the clip's optical flow with the filter's own alpha (wdm.pairs.TEST_ALPHA) and
recoloured toward a random painting. Use videos and paintings that never go into the
training cache, and keep --out apart from the training cache so no training job can
read it by accident.

With --pca artifacts/pca.npz, each case also stores c = Pi(E(strip(input))) at the
inference strip and s = Pi(E(answer)), for the token-space checks of later phases.
"""

import argparse
import itertools

import _common

from wdm.cache import write_test_set
from wdm.pairs import iter_test_c


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _common.add_data_args(p)
    p.add_argument("--cases", type=int, default=200)
    p.add_argument("--out", default="cache/test_c")
    p.add_argument("--pca", default=None, help="also store encoded tokens (needs torch)")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--device", default=None)
    args = p.parse_args()
    videos, paintings = _common.data_lists(args)
    encoder = pca = None
    if args.pca:
        from wdm.encoder import Encoder
        from wdm.pca import PCA
        encoder, pca = Encoder(args.device), PCA.load(args.pca)

    cases = itertools.islice(iter_test_c(videos, paintings, _common.rng(args)), args.cases)
    n = write_test_set(_progress(cases, args.cases), args.cases, args.out, encoder, pca, args.batch)
    print(f"\nwrote {n} test cases to {args.out}")


def _progress(it, total):
    for i, x in enumerate(it):
        print(f"\rcases: {i + 1}/{total} ({x.filter})        ", end="", flush=True)
        yield x


if __name__ == "__main__":
    main()
