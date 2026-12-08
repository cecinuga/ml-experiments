"""Gate check 1: the encoder's output shape and token order. Needs torch.

  python scripts/check_encoder.py

Shape: 8 frames of 256x256 must give (1, 1024, 768).
Order: tokens are (time, row, column). Changing only frames 6-7 (the last
tubelet) must change the last 256 tokens the most.
"""

import argparse

import _common  # noqa: F401  (sets sys.path)
import numpy as np

from wdm.encoder import Encoder, expected_tokens


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    enc = Encoder(args.device)
    rng = np.random.default_rng(0)
    clip = [rng.integers(0, 256, (256, 256, 3), dtype=np.uint8) for _ in range(8)]
    z = enc([clip])
    want = (1, expected_tokens(8), 768)
    print("tokens:", z.shape, "expected:", want)
    shape_ok = z.shape == want

    changed = clip[:6] + [255 - clip[6], 255 - clip[7]]
    d = np.linalg.norm(enc([changed])[0] - z[0], axis=-1).reshape(4, 256).mean(1)
    print("mean token change per tubelet:", np.round(d, 3))
    order_ok = int(d.argmax()) == 3

    _common.verdict(shape_ok, "token shape")
    _common.verdict(order_ok, "token order (the last tubelet changed most)")


if __name__ == "__main__":
    main()
