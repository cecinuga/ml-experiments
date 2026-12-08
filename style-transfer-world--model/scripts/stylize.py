"""Stylise a video with Candidate A: one style image, one knob.

  uv run scripts/stylize.py --video data/videos/davis-bear.avi --style data/paintings/starry.jpg
  uv run scripts/stylize.py --video ... --style ... --alpha 0.8          # stronger style
  uv run scripts/stylize.py --video ... --style ... --lam 3              # alpha = lam / (1 + lam) = 0.75
  uv run scripts/stylize.py --video ... --style ... --rho 0.9            # close 90% of the style distance
  uv run scripts/stylize.py --video ... --style ... --sweep 0 0.25 0.5 0.75 1

Writes, in --out: the stylised clip (MJPG .avi, no codec flicker), a side-by-side
(input | output) clip, a contact sheet PNG, and prints the scores: flicker relative to
the input (gate 1.3), how much of the colour distance to the style was closed, and how
well edges were kept.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stwm.data import read_image, read_video, write_image, write_video  # noqa: E402
from stwm.metrics import rel_warp, sliced_w2  # noqa: E402
from stwm.pipeline import CandidateA, crop_to_multiple  # noqa: E402
from stwm.train import edge_corr, grid_image  # noqa: E402
from stwm.transfer import lam_to_alpha, rgb_to_lab, rho_to_alpha  # noqa: E402


def scores(out: np.ndarray, src: np.ndarray, style: np.ndarray) -> dict:
    lab = lambda a: rgb_to_lab(a.astype(np.float32) / 255).reshape(-1, 3)  # noqa: E731
    s_lab = lab(style)
    d_in, d_out = sliced_w2(lab(src), s_lab), sliced_w2(lab(out), s_lab)
    return {
        "flicker_rel_warp": rel_warp(list(out), list(src)),
        "colour_distance_closed": 1 - d_out / max(d_in, 1e-6),
        "edge_corr": float(np.mean([edge_corr(a, b) for a, b in zip(out[::4], src[::4])])),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", required=True)
    p.add_argument("--style", required=True)
    p.add_argument("--ckpt", default="checkpoints/decoder.pt", help="decoder checkpoint from `train.py decoder`")
    k = p.add_mutually_exclusive_group()
    k.add_argument("--alpha", type=float, default=0.6, help="position on the transport path (0 = input, 1 = style)")
    k.add_argument("--lam", type=float, help="trade-off weight lambda of L_v + lambda L_s; alpha = lam / (1 + lam)")
    k.add_argument("--rho", type=float, help="share of the (squared) style distance to close; alpha = 1 - sqrt(1 - rho)")
    k.add_argument("--sweep", type=float, nargs="+", help="several alphas, one output each")
    p.add_argument("--colour", type=float, default=None, help="Lab colour-finish blend (default: same as alpha)")
    p.add_argument("--eps", type=float, default=1e-3)
    p.add_argument("--size", type=int, default=480, help="short side of the processed video")
    p.add_argument("--style-size", type=int, default=256, help="short side of the style image when encoded")
    p.add_argument("--max-frames", type=int, default=240)
    p.add_argument("--out", default="outputs")
    p.add_argument("--device", default="cpu")
    a = p.parse_args()

    alphas = a.sweep or [lam_to_alpha(a.lam) if a.lam is not None else rho_to_alpha(a.rho) if a.rho is not None else a.alpha]
    model = CandidateA.from_checkpoint(a.ckpt, a.device)
    frames, fps = read_video(a.video, short=a.size, max_frames=a.max_frames)
    src = crop_to_multiple(np.stack(frames), model.stride)
    style = read_image(a.style, short=a.style_size)
    out_dir = Path(a.out)
    stem = f"{Path(a.video).stem}__{Path(a.style).stem}"
    report = {}
    sheet_rows = [[f for f in src[:: max(1, len(src) // 4)][:4]]]
    for alpha in alphas:
        res = model.stylize(src, style, alpha=alpha, colour=a.colour, eps=a.eps)
        tag = f"{stem}__a{alpha:.2f}"
        write_video(out_dir / f"{tag}.avi", list(res.frames), fps)
        write_video(out_dir / f"{tag}__side_by_side.avi", [np.concatenate([s, o], 1) for s, o in zip(src, res.frames)], fps)
        sc = scores(res.frames, src, style)
        sc.update(alpha=alpha, colour=res.colour, latent_w2_full=res.w2_latent)
        report[f"{alpha:.2f}"] = sc
        sheet_rows.append([f for f in res.frames[:: max(1, len(src) // 4)][:4]])
        print(f"alpha {alpha:.2f}: flicker {sc['flicker_rel_warp']:.3f} (gate <= 1.3), colour distance closed "
              f"{sc['colour_distance_closed']:.2f}, edges kept {sc['edge_corr']:.2f}  ->  {out_dir / (tag + '.avi')}")
    h = sheet_rows[0][0].shape[0]
    thumb = np.zeros_like(sheet_rows[0][0])
    import cv2

    st = cv2.resize(style, (int(style.shape[1] * h / style.shape[0]), h))[:, : thumb.shape[1]]
    thumb[:, : st.shape[1]] = st
    write_image(out_dir / f"{stem}__sheet.png", grid_image([[thumb] + r for r in sheet_rows]))
    (out_dir / f"{stem}__scores.json").write_text(json.dumps(report, indent=2))
    print(f"contact sheet: {out_dir / (stem + '__sheet.png')}  (rows: input, then each alpha; left: the style)")


if __name__ == "__main__":
    main()
