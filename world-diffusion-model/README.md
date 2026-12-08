# world-diffusion-model, Phase 1: the classical toolkit

Video style transfer as a diffusion model in the latent space of a frozen JEPA
world model (V-JEPA 2.1 ViT-B). Not autoregressive, not an LLM. The project
runs in six phases: (1) this classical toolkit, (2) a decoder from tokens back
to pixels, (3) a content-only denoiser, (4) style conditioning, (5) temporal
consistency, (6) evaluation and ablations.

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

Procedural targets are stabilized along the optical flow before they're used
(see "Taming the flicker" below). Step 2 scores them at the training blend
weight `STABILIZE_ALPHA` in `wdm/pairs.py`; `--alphas 0.5 0.4 0.3` reports
several at once. A filter that still fails gets dropped from `FILTER_NAMES`.

To check step 2 by eye, `python scripts/inspect_flicker.py --video <one video>`
writes a slow mp4 and a PNG per filter (source | filtered | stabilized |
residual of filtered | residual of stabilized) into
`artifacts/inspect/<video name>/`, and prints sanity checks of the metric on
that clip.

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

## What the flicker gate found

On 12 DAVIS 2017 clips (40 random 8-frame windows), filtering frame by frame,
only edge passes:

| filter | rel_warp | floor | verdict at 1.3 |
|---|---|---|---|
| edge | 1.05 | 0.41 | ok |
| poster | 1.93 | 0.58 | fails |
| xdog | 1.86 | 0.61 | fails |
| stylize | 2.02 | 0.52 | fails |
| kuwahara | 2.18 | 0.48 | fails |
| pencil | 4.30 | 0.66 | fails |
| oil | 8.99 | 0.57 | fails |

The metric's own sanity checks passed on these clips (2x contrast 1.03 to 1.12,
fresh noise 1.9 to 4.3, carried source under 1), so this is the filters.

The pattern has a reason. A filter that only averages (edge-preserving
smoothing) is a smooth function of its input: a small change in the frame makes
a small change in the output. Filters with a hard decision inside amplify small
changes: oil takes the argmax of a local intensity histogram, kuwahara picks
the calmest of four quadrants, poster snaps each pixel to its nearest palette
colour, xdog thresholds, and pencil switches strokes on and off. Sensor noise,
compression or a half-pixel shift flips the decision, and the output jumps.
The baseline inherits the same problem: it applies its chosen filter frame by
frame.

## Taming the flicker: stabilization

Dropping six of seven filters would leave almost no style variety, so the
targets are smoothed in time instead, along the motion (`wdm.flow.stabilize`):

    y_0 = x_0,    y_t = alpha * x_t + (1 - alpha) * warp(y_{t-1})

x_t is the filtered frame, and warp moves the previous result onto frame t's
grid with the source clip's optical flow. It's a first-order low-pass filter in
time that follows each point as it moves, so it removes flicker without
smearing moving content. Why it works: if the filter adds flicker n_t that is
independent from frame to frame (variance s^2), the frame-to-frame difference of
the raw output has variance 2 s^2, and after the filter

    y_t - y_{t-1} = alpha * (x_t - y_{t-1})   ->   variance 2 s^2 * alpha^2 / (2 - alpha)

so the flicker shrinks by alpha^2 / (2 - alpha): 1/6 at alpha 0.5, 1/19 at 0.3.
The style survives because it's the same in every frame, so averaging keeps it;
only the part that changes from frame to frame is averaged away.

Two details keep it honest. Where the forward-backward check fails
(occlusions, things entering the frame), the frame is kept as it is, with the
mask blurred so the switch leaves no seam. And the warp is bicubic: the result
is resampled again at every frame, and bilinear sampling would blur fine
texture a little more each time. The cost of a smaller alpha is more lag where
the flow is wrong, so alpha is the largest value that passes the gate.

## Not run yet

`wdm/encoder.py`, `check_encoder.py`, `fit_pca.py` and `build_cache.py` need
torch and haven't been run yet. The cache and PCA logic is tested with a fake
encoder; the real hub model is first loaded in step 1.
