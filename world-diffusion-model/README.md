# world-diffusion-model, Phase 1: the classical toolkit

Video style transfer as a diffusion model in the latent space of a frozen JEPA
<<<<<<< HEAD
world model (V-JEPA 2.1 ViT-B). Not autoregressive, not an LLM. The plan for
this phase is the doc
[Phase 1: Build the classical toolkit](https://claude.ai/artifact/TEUY1p8wSJW5yptNQiAEcM).
=======
world model (V-JEPA 2.1 ViT-B). Not autoregressive, not an LLM. The project
runs in six phases: (1) this classical toolkit, (2) a decoder from tokens back
to pixels, (3) a content-only denoiser, (4) style conditioning, (5) temporal
consistency, (6) evaluation and ablations.
>>>>>>> 2ad96ecd3012676a6b76d40a52de342f23d7d89f

Phase 1 trains nothing. It builds everything the later phases lean on:

| Piece | What it is | Where |
|---|---|---|
| Strip | grayscale + Gaussian blur: removes colour and fine texture (the "style") so the encoder sees content only | `wdm/filters.py` |
| 7 procedural styles | stylize, pencil, edge, oil, kuwahara, xdog, poster (OpenCV), parameters drawn once per clip | `wdm/filters.py` |
| MKL colour transfer | the closed-form linear map that gives one colour cloud the mean and covariance of another; also the final palette lock | `wdm/color.py` |
| Training pairs | A: two clips of the same video (natural swap); B: a pan across a painting; C: a clip and a filter applied to it. Mixed 40/20/40 | `wdm/pairs.py` |
| Optical flow | DIS flow with the forward-backward occlusion check | `wdm/flow.py` |
| Classical metrics | Lab sliced Wasserstein (colour), Gabor statistics (texture), SSIM and Canny F1 after stripping (content), flow-warped error (flicker) | `wdm/metrics.py`, `wdm/flow.py` |
| Encoder | frozen V-JEPA 2.1 ViT-B/16: 8 frames at 256 px give 1024 tokens of 768 dims | `wdm/encoder.py` |
| PCA | fixed projection 768 to 384 with one global scale | `wdm/pca.py` |
| Token cache | one `.npz` per pair: projected content and style tokens, target frames as JPEG | `wdm/cache.py` |
| Classical baseline | closest filter by Gabor distance (grid of about 30 settings) + MKL palette lock: the bar Phase 4 has to beat | `wdm/baseline.py` |

Everything except `wdm/encoder.py` is NumPy + OpenCV and runs on a laptop CPU.

## Install

```bash
cd world-diffusion-model
uv venv && uv pip install -e ".[dev]"          # classical parts + tests
uv pip install -e ".[encoder]"                  # adds torch, timm, einops for the encoder
```

(`pip install -e ".[dev]"` works the same.) This folder is its own project
because the repo-root `pyproject.toml` needs Python 3.14 and a local `thorcino`
checkout that this code doesn't use.

## Run order and gates

Data: put content videos in `data/videos/` and painting images in
`data/paintings/` (any nesting; mp4/avi/mov/mkv/webm, jpg/png/webp). Keep
held-out ones in `data/eval/`.

To start without your own footage, `python scripts/get_davis.py` puts 12 calm
clips from the DAVIS 2017 dataset in `data/videos/`. It fetches only those
clips' bytes from the zip with HTTP range requests, a few MB each, and stores
them as MJPG `.avi` so that no video codec adds flicker of its own.

| Step | Command | Needs | Gate |
|---|---|---|---|
| 0 | `pytest` | CPU | 32 tests pass |
| 1 | `python scripts/check_encoder.py` | torch, GPU helps | shape `(1, 1024, 768)`; changing the last 2 frames changes the last 256 tokens most |
| 2 | `python scripts/check_targets.py --videos data/videos --clips 40` | CPU | every filter's contrast-normalized flicker ≤ 1.3× the source |
| 3 | `python scripts/fit_pca.py --videos data/videos --paintings data/paintings --pairs 500` | torch, GPU | 384 dims keep ≥ 95% of token variance |
| 4 | `python scripts/score_baseline.py --videos data/eval/videos --paintings data/eval/paintings --pairs 100 --out artifacts/baseline.json` | CPU | no pass/fail: these numbers are the bar for Phase 4 |
| 5 | `python scripts/build_cache.py --videos data/videos --paintings data/paintings --pca artifacts/pca.npz --pairs 40000 --out cache/train` | torch, GPU | the cache Phases 2 to 5 train on |

A filter that fails step 2 gets dropped from `FILTER_NAMES` or has its range
narrowed in `sample_params`, then step 2 runs again.

To check step 2 by eye, `python scripts/inspect_flicker.py --video <one video>`
writes a slow mp4 per filter (source | filtered | residual | residual of a
steady copy) and prints sanity checks of the metric on that clip.

## The flicker metric, and why it's contrast-normalized

The flicker score warps frame t+1 back onto frame t with the source clip's
flow, and measures what doesn't match on pixels the forward-backward check
trusts. `rel_warp` divides the output's error by the source's error, so 1.0
means "as steady as the input".

The raw ratio has a bias. Flow is never exact: a sub-pixel error δ leaves a
residual of about (∇I · δ)², so any image with stronger gradients scores worse
even when it's perfectly steady. Doubling the contrast of a steady clip pushed
the raw ratio to 2.5 to 3.2 (it would be 4 without clipping at 0 and 255). So
each error is divided by the mean gradient energy |∇I|² on the same pixels:

    rel_warp = (E_out / G_out) / (E_src / G_src)

That's a first-order correction, so it isn't exact. On synthetic pans
(integer and sub-pixel steps), 2× contrast on a steady clip scored 1.02 to
1.26, while fresh noise on every frame (σ = 8) scored 1.6 to 5.5. The gate is
1.3, between the two: it passes "steady but punchier" and fails "redrawn every
frame". The plan's original 1.1 would fail some steady clips.

`check_targets.py` also prints a **floor**: the filter's first frame dragged
along the source's motion (`flow.carry`). That clip is steady by construction,
so its score is pure measurement error. On the smoke data the floor was
0.2 to 0.4 for every filter, so a score of 25 is the filter, not the ruler.

## What the smoke run showed

These numbers come from 3 small synthetic videos, not real footage, so they
only show the tools work. Real data decides.

| filter | rel_warp | floor | verdict at 1.3 |
|---|---|---|---|
| edge | 0.83 | 0.20 | ok |
| kuwahara | 1.07 | 0.25 | ok |
| stylize | 1.55 | 0.33 | fails |
| xdog | 1.61 | 0.33 | fails |
| poster | 2.28 | 0.32 | fails |
| oil | 8.74 | 0.35 | fails |
| pencil | 25.5 | 0.41 | fails |

The pattern has a reason. Filters that only average (edge-preserving
smoothing, kuwahara's mean of the calmest quadrant) are smooth functions of the
input, so a small change in the frame makes a small change in the output.
Filters with a hard decision inside amplify small changes: oil painting takes
the argmax of a local intensity histogram, poster snaps each pixel to its
nearest palette colour, xdog thresholds, and pencil's shading switches strokes
on and off. Camera noise or a half-pixel shift flips the decision, and the
output jumps. If real video confirms this, the fix is to drop those filters or
narrow their ranges toward the smooth end. The baseline inherits the same
problem: it applies its chosen filter frame by frame, so it flickers whenever
it picks one of these.

<<<<<<< HEAD
## Not tested here

`wdm/encoder.py`, `check_encoder.py`, `fit_pca.py` and `build_cache.py` need
torch, which this environment couldn't install. The cache and PCA logic is
tested with a fake encoder; the real hub model is first loaded in step 1.
=======
## Not run yet

`wdm/encoder.py`, `check_encoder.py`, `fit_pca.py` and `build_cache.py` need
torch and haven't been run yet. The cache and PCA logic is tested with a fake
encoder; the real hub model is first loaded in step 1.
>>>>>>> 2ad96ecd3012676a6b76d40a52de342f23d7d89f
