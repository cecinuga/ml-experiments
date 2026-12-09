# world-diffusion-model, Phase 1: the classical toolkit

Video style transfer as a diffusion model in the latent space of a frozen JEPA
world model (V-JEPA 2.1 ViT-B). Not autoregressive, not an LLM. The project
runs in six phases: (1) this classical toolkit, (2) a decoder from tokens back
to pixels, (3) a content-only denoiser, (4) style conditioning and guided
sampling, (5) temporal consistency, (6) evaluation and ablations.

## The idea in one paragraph

Nothing is trained on stylized data, and there are no labels. The model learns
to **rebuild** a clip from two hints: a stripped version of the clip (gray,
blurred, tone-jittered: shapes and motion, no look) and a style reference taken
from the same source (another frame of the same video, or another crop of the
same painting). That teaches it to render any look it is shown. **Style
transfer happens at sampling time**: the sampler decodes its current guess,
scores it with a classical energy and follows the gradient,

    E_beta = (1 - beta) * D_content + beta * D_style + gamma * D_time

where D_content is the distance to the input's content tokens, D_style the
colour and texture distance to the reference, and D_time the flicker beyond the
input's own. beta is the user's knob between "keep my video" and "look like the
reference". The procedural filters are no longer training targets: they build
the one test where the right answer is known.

## What Phase 1 builds

Phase 1 trains nothing. It builds everything the later phases lean on:

| Piece | What it is | Where |
|---|---|---|
| Strip | grayscale, tone jitter (gamma, contrast), Gaussian blur. Random per training clip (σ 1–3 px, γ 0.7–1.4, contrast 0.7–1.3) so the denoiser can't undo one fixed blur; fixed at σ 2 px for inference | `wdm/filters.py` |
| Training clips | every clip is its own target. A: a real clip, reference = a frame of the same video ≥ 3 s away. B1: a pan across a painting, reference = another crop of it. B2: a painting crop moved along a real clip's optical flow. Mixed 50/25/25 | `wdm/pairs.py` |
| Filter test set | held-out clips only. One of 7 OpenCV filters (stylize, pencil, edge, oil, kuwahara, xdog, poster) on a frame of another clip (the reference) and on the clip (the known answer), stabilized along the flow and recoloured toward a painting | `wdm/pairs.py` |
| MKL colour transfer | the closed-form map giving one colour cloud the mean and covariance of another; `mkl_blend` is the β-blended palette lock | `wdm/color.py` |
| Optical flow | DIS flow, forward-backward occlusion check, flow-guided stabilization, `flow_move` for B2 clips | `wdm/flow.py` |
| Classical metrics | Lab sliced Wasserstein (colour), Gabor statistics (texture), SSIM and Canny F1 after stripping (content), flow-warped error (flicker), distance to the known answer | `wdm/metrics.py`, `wdm/flow.py` |
| Energy terms | D_content, D_style, D_time and E_beta in PyTorch, with torch twins of the strip, Lab, Gabor and warp tools | `wdm/energy.py` |
| Encoder | frozen V-JEPA 2.1 ViT-B/16: 8 frames at 256 px give 1024 tokens of 768 dims; a gradient path for the content term | `wdm/encoder.py` |
| PCA | fixed projection 768 to 384 with one global scale | `wdm/pca.py` |
| Token cache | one `.npz` per training clip (content and clip tokens, reference, frames); the test set in its own folder | `wdm/cache.py` |
| Classical baseline | closest filter by Gabor distance (grid of about 30 settings) + MKL palette lock: the bar Phase 4 has to beat | `wdm/baseline.py` |

Everything except `wdm/encoder.py` and `wdm/energy.py` is NumPy + OpenCV and
runs on a laptop CPU.

## Install

```bash
cd world-diffusion-model
uv venv && uv pip install -e ".[dev]"          # classical parts + tests
uv pip install -e ".[encoder]"                  # adds torch, timm, einops for the encoder and energy terms
```

(`pip install -e ".[dev]"` works the same.) This folder is its own project
because the repo-root `pyproject.toml` needs Python 3.14 and a local `thorcino`
checkout that this code doesn't use.

## Run order and gates

Data: put content videos in `data/videos/` and painting images in
`data/paintings/` (any nesting; mp4/avi/mov/mkv/webm, jpg/png/webp). Keep
held-out ones in `data/eval/`: the filter test set and the baseline score are
built only from those.

To start without your own footage, `python scripts/get_davis.py` puts 12 calm
clips from the DAVIS 2017 dataset in `data/videos/`. It fetches only those
clips' bytes from the zip with HTTP range requests, a few MB each, and stores
them as MJPG `.avi` so that no video codec adds flicker of its own.

| Step | Command | Needs | Gate |
|---|---|---|---|
| 0 | `pytest` | CPU (torch for `tests/test_energy.py`, skipped without it) | all tests pass |
| 1 | `python scripts/check_encoder.py` | torch, GPU helps | shape `(1, 1024, 768)`; changing the last 2 frames changes the last 256 tokens most; gradients reach the input |
| 2 | `python scripts/check_targets.py --videos data/videos --paintings data/paintings --clips 40` | CPU | each filter's stabilized answer flickers ≤ 1.3× its source and keeps ≥ 75% of its style shift; flow-moved paintings ≤ 1.3× |
| 3 | `python scripts/inspect_strip.py --video <one video>` | CPU | by eye: no colour or grade survives at any strip setting, shapes stay readable at σ 3 px |
| 4 | `python scripts/fit_pca.py --videos data/videos --paintings data/paintings --clips 500` | torch, GPU | 384 dims keep ≥ 95% of token variance |
| 5 | `python scripts/build_test_set.py --videos data/eval/videos --paintings data/eval/paintings --cases 200 --out cache/test_c` | CPU (`--pca` adds tokens, needs torch) | the filter test set, in its own folder |
| 6 | `python scripts/score_baseline.py --videos data/eval/videos --paintings data/eval/paintings --clips 100 --test-set cache/test_c` | CPU | no pass/fail: these numbers are the bar for Phase 4 |
| 7 | `python scripts/build_cache.py --videos data/videos --paintings data/paintings --pca artifacts/pca.npz --clips 40000 --out cache/train` | torch, GPU | the cache Phases 2 to 5 train on |

Step 2 scores each filter frame by frame and after stabilization at its own
blend weight (`TEST_ALPHA` in `wdm/pairs.py`); `--alphas 0.5 0.4 0.3 0.2`
reports several at once. To check it by eye, `python scripts/inspect_flicker.py
--video <one video>` writes a slow mp4 and a PNG per filter (source | filtered
| stabilized | residual of filtered | residual of stabilized) into
`artifacts/inspect/<video name>/`, and prints sanity checks of the metric on
that clip. Look for lag: trails behind moving edges in the stabilized column.

## Why the filters became a test set

Training on (clip, filter(clip)) pairs would teach the model seven OpenCV looks
and how to copy aligned local colour and texture, and real paintings never
look like that. Rebuilding a clip from its own stripped version and a reference
from the same source needs no stylized data at all, so every video and every
painting is usable. What a self-supervised model can't learn alone is to
*combine* a content from one source with a look from another: that's what the
energy guidance does at sampling time. The filters keep one job they're
uniquely good at: for a filter, the right output of "this clip in the style of
this filtered frame" is known exactly, so they measure whether the style
transfer is right and not only whether the statistics moved.

## The flicker metric, and why it's contrast-normalized

The flicker score warps frame t+1 back onto frame t with the source clip's
flow, and measures what doesn't match on pixels the forward-backward check
trusts. `rel_warp` divides the output's error by the source's error, so 1.0
means "as steady as the input".

The raw ratio has a bias. Flow is never exact: a sub-pixel error δ leaves a
residual of about (∇I · δ)², so any image with stronger gradients scores worse
even when it's perfectly steady. Doubling the contrast of a steady clip pushed
the raw ratio to 3.5 on DAVIS. So each error is divided by the mean gradient
energy |∇I|² on the same pixels:

    rel_warp = (E_out / G_out) / (E_src / G_src)

That's a first-order correction, so it isn't exact. 2× contrast on a steady
clip scores 1.02 to 1.26, while fresh noise on every frame (σ = 8) scores 1.6
to 5.5. The gate is 1.3, between the two: it passes "steady but punchier" and
fails "redrawn every frame". The plan's original 1.1 would fail some steady
clips. D_time in the energy is exactly this ratio minus one, clipped at zero.

`check_targets.py` also prints a **floor**: the filter's first frame dragged
along the source's motion (`flow.carry`). That clip is steady by construction,
so its score is pure measurement error, about 0.4 to 0.6 on DAVIS.

## Steady answers: stabilization along the flow

On 12 DAVIS 2017 clips (40 random 8-frame windows), filtering frame by frame,
only the edge-preserving filter passes. A filter that only averages is a smooth
function of its input; filters with a hard decision inside amplify small
changes: oil takes the argmax of a local histogram, kuwahara picks the calmest
of four quadrants, poster snaps to the nearest palette colour, xdog thresholds,
pencil switches strokes on and off. Sensor noise or a half-pixel shift flips
the decision, and the output jumps.

So the answers are smoothed in time, along the motion (`wdm.flow.stabilize`):

    y_0 = x_0,    y_t = alpha * x_t + (1 - alpha) * warp(y_{t-1})   where the flow is trusted

If the filter adds flicker that's independent from frame to frame, the
frame-to-frame difference shrinks by alpha² / (2 - alpha): 1/6 at 0.5, 1/19 at
0.3. The style survives because it's the same in every frame, so averaging
keeps it. Where the forward-backward check fails (occlusions, new content) the
frame is kept as it is, with a blurred mask so the switch leaves no seam, and
the warp is bicubic so fine texture doesn't soften a little more every frame.
Lower alpha lags more where the flow is wrong, so each filter gets the highest
alpha that passes:

| filter | frame by frame | α = 0.5 | α = 0.4 | α = 0.3 | α = 0.2 | chosen α | style kept |
|---|---|---|---|---|---|---|---|
| stylize | 2.11 | 0.89 | 0.74 | 0.61 | 0.51 | 0.5 | 1.00 |
| pencil | 4.58 | 1.67 | 1.31 | 1.01 | 0.78 | 0.3 | 0.99 |
| edge | 1.04 | 0.55 | 0.48 | 0.41 | 0.35 | 0.5 | 1.02 |
| oil | 9.64 | 3.40 | 2.51 | 1.76 | 1.18 | 0.2 | 0.96 |
| kuwahara | 2.25 | 0.95 | 0.78 | 0.64 | 0.52 | 0.5 | 1.00 |
| xdog | 1.92 | 0.90 | 0.77 | 0.66 | 0.57 | 0.5 | 0.97 |
| poster | 2.01 | 0.87 | 0.72 | 0.61 | 0.51 | 0.5 | 1.09 |

"Style kept" projects the stabilized clip's Gabor statistics onto the
direction from the source to the filtered clip: 1.0 means the whole style shift
survives. 95% of pixels pass the visibility check on average.

Lag, checked on two DAVIS clips (a camera pan following a car, and a train
crossing a still frame): no trails behind moving edges for oil at 0.2 or pencil
at 0.3. Lining up each stabilized frame's edges with its own filtered frame on
the moving pixels, the best match is at 0 px shift in every frame, with edge
correlation 0.87 to 0.89 for pencil and 0.74 to 0.78 for oil. The same average
without the flow, which is what lag looks like, scores 0.56 to 0.63 and 0.40 to
0.54. Lower alpha costs some texture, not position: pencil's hatching is a
little smoother at 0.3 than at 0.4, and oil gets softer, as expected from
averaging about five frames.

**Content entering the frame.** In a pan, new content has nothing to match in
the previous frame: the warp can only copy the border into it, and near the
border the forward and backward flows can still agree. Before `visible` also
required the flow to land inside the other frame, oil at α = 0.2 grew a grey,
streaked box at the edge where new scenery came in. Now those pixels are kept
exactly as filtered, and the stabilization mask fades on the trusted side only,
so a rejected pixel is never blended.

## Flow-moved paintings

Art pans give paintings, but only rigid camera moves. B2 clips give paintings
that move like real footage: a painting crop is dragged along a real clip's
backward flow (`wdm.flow.flow_move`). It's the same idea as `carry`, with one
difference that matters for brush texture: `carry` resamples the previous frame
at every step, and seven bilinear resamples blur it a little more each time.
`flow_move` chains each pixel's track back to frame 0 (a smooth coordinate
field, which interpolates without loss) and samples the painting once per
frame. On a sub-pixel test pan, the last frame keeps about 90% of the first
frame's gradient energy, against about 30% for `carry`. A margin of painting
around the crop gives content entering the frame real pixels instead of a
smeared border.

## The energy terms

`wdm/energy.py` holds the three distances the Phase 4 sampler will follow. They
are classical, so they're built and tested now:

- **D_content**: squared distance between Π(E(strip(x))) and the input's
  content tokens. It needs gradients through the frozen encoder
  (`Encoder.encode_t`).
- **D_style**: Lab sliced Wasserstein-1 to the reference's pixels, plus the
  squared distance between Gabor texture statistics.
- **D_time**: relu(contrast-corrected warp ratio − 1), with flows and masks
  from the input, computed once (`time_reference`).

Each term is divided by a fixed scale (a median measured on unguided samples
in Phase 4; 1.0 until then). The torch twins (`strip_t`, `lab_t`, `gabor_t`,
`warp_t`, `grad_energy_t`) are tested against their NumPy originals, and
`torch.autograd.gradcheck` runs on the whole energy on a tiny clip.

## Speed and memory

On a 4-core CPU with 854×480 videos, `check_targets.py` takes about 8 s per
clip (`--clips 40` in about 5 minutes) and `score_baseline.py` about 10 s for
one clip and two test cases, with a peak of 130 to 190 MB of RAM. The Gabor
texture statistics are about half of the time, the flicker metric most of the
rest. What keeps it there:

- the 24 Gabor filters run on 4 threads, and each response is reduced as soon
  as it exists instead of all 24 being kept;
- the scripts decode at most 300 (`check_targets.py`) or 600 frames of a video
  at 256 px and keep only the 8-frame clip;
- `score()` computes the source's optical flow once for both flicker scores;
- stabilization converts each frame to uint8 as it goes, and posterize assigns
  colours in blocks of 16384 pixels.

## Not run yet

`fit_pca.py` and `build_cache.py` haven't run on the real encoder: the cache,
test-set and PCA logic is tested with a fake encoder. `check_encoder.py` passes
on a CPU (shape, token order, gradients reaching the input), and
`tests/test_energy.py` runs whenever torch is installed.
