"""Train one stage and watch it live in the dashboard.

  uv run scripts/train.py decoder                      # Candidate A's only training stage
  uv run scripts/train.py decoder --resume checkpoints/decoder/<run>/last.pt
  uv run scripts/train.py dynamics                     # optional world-model probe
  uv run scripts/train.py jepa                         # fallback: train the encoder from scratch
  uv run scripts/train.py decoder --config configs/smoke.toml --set decoder.steps=50

Dashboard, in another terminal:  uv run trainboard serve --logdir runs   ->  http://localhost:6006
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stwm.config import load_config  # noqa: E402
from stwm.train import train_decoder, train_dynamics, train_jepa  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["decoder", "dynamics", "jepa"])
    p.add_argument("--config", default="configs/candidate_a.toml")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config value, e.g. --set decoder.lr=5e-4 (repeatable)")
    p.add_argument("--resume", default=None, help="a last.pt checkpoint of the same stage")
    p.add_argument("--decoder", default="checkpoints/decoder.pt",
                   help="dynamics: reuse this decoder checkpoint's latent statistics, if it exists")
    a = p.parse_args()
    cfg = load_config(a.config, a.overrides)
    if a.stage == "decoder":
        out = train_decoder(cfg, resume=a.resume)
    elif a.stage == "dynamics":
        out = train_dynamics(cfg, decoder_ckpt=a.decoder, resume=a.resume)
    else:
        out = train_jepa(cfg, resume=a.resume)
    print(f"done: {out}")


if __name__ == "__main__":
    main()
