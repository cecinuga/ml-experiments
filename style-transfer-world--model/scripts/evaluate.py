"""Check STWM against its gates on held-out videos and styles, and show the result in the dashboard.

  uv run scripts/evaluate.py                       # held-out videos and paintings of the training split
  uv run scripts/evaluate.py --videos data/videos/davis-bear.avi --styles data/paintings/a.jpg data/paintings/b.jpg
  uv run scripts/evaluate.py --bands 0 2 8         # the same gates with the multi-band transfer

Every (video, style) pair is stylised and scored: flicker relative to the input (gate <= 1.3),
edges kept (gate >= 0.5) and, with two or more styles, the reference swap (each output must be
closest to its own style). The README's Gates section explains each one.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stwm.config import load_config  # noqa: E402
from stwm.data import read_image, read_video  # noqa: E402
from stwm.metrics import lab_cloud, sliced_w2, transfer_scores  # noqa: E402
from stwm.pipeline import CACHE_MB, CHUNK, STWM, crop_to_multiple  # noqa: E402
from stwm.train import EXPERIMENT, grid_image, prepare_data  # noqa: E402
from stwm.transfer import band_sigmas  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    data = p.add_argument_group("data", "--videos and --styles together, or neither: 3 held-out videos x 3 paintings")
    data.add_argument("--videos", nargs="*", default=None, metavar="PATH", help="videos to stylise")
    data.add_argument("--styles", nargs="*", default=None, metavar="PATH", help="style images")
    data.add_argument("--frames", type=int, default=48, metavar="N",
                      help="frames per video (default: %(default)s)")
    data.add_argument("--size", type=int, default=256, metavar="PX",
                      help="short side of the evaluated frames, in pixels (default: %(default)s)")

    model = p.add_argument_group("model and config")
    model.add_argument("--ckpt", default="checkpoints/decoder.pt", metavar="PATH",
                       help="decoder checkpoint from `train.py decoder` (default: %(default)s)")
    model.add_argument("--config", default="configs/stwm.toml", metavar="PATH",
                       help="config for the device, the data split and the dashboard folder (default: %(default)s)")
    model.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                       help="override a config value, e.g. --set run.device=cuda (repeatable)")

    tr = p.add_argument_group("transfer")
    tr.add_argument("--alpha", type=float, default=None, metavar="A",
                    help="style strength, as in stylize.py (default: transfer.alpha of the config)")
    tr.add_argument("--bands", type=float, nargs="+", default=None, metavar="SIGMA",
                    help="multi-band transfer, as in stylize.py: blur sigmas in pixels, one band each. Run once "
                         "with it and once without to compare the two on the same gates (default: no split)")

    perf = p.add_argument_group("speed and memory")
    perf.add_argument("--chunk", type=int, default=CHUNK, metavar="N",
                      help="frames per encoder batch; more = more memory, rarely faster on a CPU "
                           "(default: %(default)s)")
    perf.add_argument("--cache-mb", type=float, default=CACHE_MB, metavar="MB",
                      help="keep the latents (float16) and encode once when they need at most this many MB; "
                           "0 = always encode twice (default: %(default)g)")
    a = p.parse_args()
    try:
        band_sigmas(a.bands)
    except ValueError as e:
        p.error(str(e))
    cfg = load_config(a.config, a.overrides)
    alpha = cfg.transfer.alpha if a.alpha is None else a.alpha

    from trainboard import Run

    model = STWM.from_checkpoint(a.ckpt, cfg.run.device)
    if a.videos and a.styles:
        videos = [(Path(v).stem, crop_to_multiple(np.stack(read_video(v, short=a.size, max_frames=a.frames)[0]), 8))
                  for v in a.videos]
        styles = [(Path(s).stem, read_image(s, short=cfg.transfer.style_size)) for s in a.styles]
    else:
        split = prepare_data(cfg)
        videos = [(v.stem, crop_to_multiple(np.load(v, mmap_mode="r")[lo:min(hi, lo + a.frames)], 8))
                  for v, lo, hi in split.val_videos[:3]]
        styles = [(s.stem, np.load(s)) for s in split.val_paintings[:3]]

    with Run(cfg.run.logdir, name=cfg.run.name or "evaluate-stwm", experiment=EXPERIMENT,
             config={**cfg.to_dict(), "eval": {"ckpt": a.ckpt, "alpha": alpha, "bands": a.bands,
                                               "videos": [v for v, _ in videos], "styles": [s for s, _ in styles]}},
             description="STWM on held-out videos and styles: flicker, edges, reference swap.",
             tags=["evaluate"]) as run:
        run.note("How to read this", "Each step is one (video, style) pair. The gates are the ones the design "
                 "sets for STWM. Flicker 1.0 means as steady as the input; above 1.3 is visible. A failed "
                 "reference swap means outputs do not depend on which style you give, i.e. no real transfer.")
        run.define_metric("eval/flicker", "Flicker relative to input", "Gate: at most 1.3.", goal="min",
                          group="STWM", target=1.3, headline=True)
        run.define_metric("eval/edges", "Edges kept", "Correlation of edge maps with the input. Gate: at least 0.5.",
                          goal="max", group="STWM", target=0.5, headline=True)
        run.define_metric("eval/colour_closed", "Colour distance closed", "1 - SWD(output, style) / SWD(input, "
                          "style) in Lab, after the colour finish.", goal="max", group="STWM")
        run.start_stage("eval", total_steps=len(videos) * len(styles))
        outs: dict[tuple[int, int], np.ndarray] = {}
        flick, edges = [], []
        for vi, (vname, src) in enumerate(videos):
            src = np.ascontiguousarray(src)
            every = max(1, len(src) // 4)
            rows = [list(src[::every][:4])]
            for si, (sname, style) in enumerate(styles):
                res = model.stylize(src, style, alpha=alpha, bands=a.bands, chunk=a.chunk, cache_mb=a.cache_mb)
                outs[vi, si] = res.frames
                f, e, closed = transfer_scores(res.frames, src, style)
                flick.append(f)
                edges.append(e)
                run.log({"eval/flicker": f, "eval/edges": e, "eval/colour_closed": closed},
                        step=vi * len(styles) + si)
                run.event(f"{vname} x {sname}: flicker {f:.3f}, edges {e:.2f}, colour closed {closed:.2f}")
                rows.append(list(res.frames[::every][:4]))
            bands = f", bands {' '.join(f'{x:g}' for x in a.bands)}" if a.bands else ""
            run.log_image(f"{vname}", grid_image(rows), step=vi,
                          caption=f"Row 1: input. Then one row per style ({', '.join(s for s, _ in styles)}), "
                                  f"alpha {alpha:g}{bands}.")

        worst_f = max(flick)
        run.set_gate("Flicker at most 1.3", "pass" if worst_f <= 1.3 else "fail", value=round(worst_f, 3),
                     threshold="<= 1.3 (worst pair)", description="Stylised clips are as steady as the input, "
                     "up to the margin calibrated in world-diffusion-model.")
        worst_e = min(edges)
        run.set_gate("Edges kept", "pass" if worst_e >= 0.5 else "warn", value=round(worst_e, 3),
                     threshold=">= 0.5 (worst pair)", description="Content structure survives the transfer.")
        if len(styles) >= 2:
            clouds, ok = [lab_cloud(s) for _, s in styles], 0
            for (_, si), out in outs.items():
                oc = lab_cloud(out)
                ok += int(np.argmin([sliced_w2(oc, c) for c in clouds]) == si)
            run.set_gate("Reference swap changes the output", "pass" if ok == len(outs) else "fail",
                         value=f"{ok}/{len(outs)}", threshold="every output nearest its own style",
                         description="Each output is closer to the style it was given than to the other styles.")
        run.end_stage("eval")
    print(f"flicker worst {worst_f:.3f}, edges worst {worst_e:.3f}; see the dashboard for details")


if __name__ == "__main__":
    main()
