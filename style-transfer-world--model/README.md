# STWM: Style Transfer World Model

STWM is video style transfer with **no attention, no labels and no paired data**, built as an
attention-free "style transfer world model":

```
frames ──E (frozen)──► latents ──T_α (closed form)──► stylised latents ──D (trained)──► frames ──colour finish──► output
style  ──E (frozen)──► latent cloud ──┘ (fits T once per clip)
```

| Module | What it is | Parameters | Where the weights come from |
|---|---|---|---|
| **E**, encoder | ConvNeXt-V2 Tiny, stages 0-1 (192 channels at 1/8 resolution) | 1.24M | open weights (FCMAE, self-supervised), frozen |
| **T_α**, transfer | Gaussian optimal-transport map between latent clouds | 0 | computed per clip, in closed form |
| **D**, decoder | causal convolutional decoder | 1.27M | **trained here**: the only training STWM needs |
| P_dyn, world model | convolutional next-latent predictor | 2.3M | optional (`train.py dynamics`); not used by the closed-form transfer |

Everything trains and runs on a CPU. Training is watched live in a local dashboard
([`../training-dashboard`](../training-dashboard)), shared with other experiments.

**Where this version sits.** The research behind STWM laid out four ways to do the transfer
step, ordered by how much they learn: a closed-form transport map (this code); minimising a
content + style + time energy at inference; a small convolutional residual predictor with a
strength knob; a convolutional flow-matching model. The closed-form map goes first because it
needs the least data and training, and it answers the question the others depend on: does a
frozen, self-supervised latent space carry style at all?
## Quick start

```bash
cd style-transfer-world--model
uv sync --extra dev                          # PyTorch (CPU wheels), timm, OpenCV, the dashboard
cp .env.example .env                         # optional: your Hugging Face token in HF_TOKEN (stwm/hub.py)

# training data: a few DAVIS clips and a few hundred public-domain paintings
uv run scripts/get_davis.py                  # 12 calm clips -> data/train/videos
uv run scripts/get_davis.py --count 40       # or more: the 12 calm clips first, then A to Z (90 in total)
uv run scripts/get_paintings.py --count 600  # -> data/train/paintings (or drop your own images there)

# test set: clips and paintings training never sees (--exclude skips everything already in data/train)
uv run scripts/get_davis.py --count 6 --out data/test/videos --exclude data/train/videos
uv run scripts/get_paintings.py --count 12 --out data/test/paintings --exclude data/train/paintings

# the dashboard, in a second terminal (build the UI once: see ../training-dashboard/README.md)
uv run trainboard serve --logdir runs        # -> http://localhost:6006

# train the decoder (the only training stage of STWM); the first run downloads the
# frozen encoder's weights (about 110 MB) from the Hugging Face hub, later runs load
# them from the local cache without a network request
uv run scripts/train.py decoder              # stop any time; resume with --resume checkpoints/decoder/<run>/last.pt

# stylise, one knob
uv run scripts/stylize.py --video data/test/videos/davis-paragliding.avi --style data/test/paintings/aic-25749.jpg --alpha 0.6
uv run scripts/stylize.py --video ... --style ... --sweep 0 0.25 0.5 0.75 1    # contact sheet of the knob

# check the gates on the test set, first 3 videos x first 3 paintings (shows up in the dashboard too)
uv run scripts/evaluate.py                   # --max-videos 0 --max-styles 0: every pair

uv run pytest                                # 22 tests, ~15 s, synthetic data only
```

A two-minute check of the whole path on procedural data, before downloading anything:
`uv run scripts/train.py decoder --config configs/smoke.toml` (random encoder weights; it
proves the plumbing and fills the dashboard, it learns nothing useful).

## How it works

### 1. Why most of it is not trained

A JEPA-style latent space has to come from somewhere, and training one from scratch is the
expensive part (we estimated about 34 CPU-hours for the encoder alone). So the
encoder is reused frozen, from open weights, and only what has no open-weight equivalent is
trained: the decoder for that encoder's latent space.

Which open encoder? Three constraints decide it:

1. **No attention**: a convolutional network.
2. **Self-supervised**: no labels anywhere in the pipeline.
3. **Not colour-invariant.** A self-supervised encoder becomes invariant to whatever its
   training augments. Most contrastive and joint-embedding models (SimCLR, DINO, VICReg, and
   LeJEPA's recipe) use strong colour jitter and grayscale, so they learn to ignore exactly
   the palette that style transfer needs.

ConvNeXt-V2 pretrained with **FCMAE** (a fully convolutional masked autoencoder) meets all
three: convolutional, self-supervised, and MAE-style pretraining only crops and flips.
Cut after stage 1 it is a 1.24M-parameter network with a ~220 px receptive field at stride 8,
the same regime as VGG's `relu4_1`, the layer most arbitrary-style-transfer methods use.

Alternatives, behind one config switch (`encoder.kind`):

* `vicreg_resnet50`: ResNet-50 trained with VICReg, the joint-embedding method of LeCun's
  JEPA position paper, cut after `layer2` (1.4M, 512 channels at 1/8). Closer to "JEPA" in
  spirit, but colour-jittered in pretraining: kept as a comparison.
* `jepa`: the design's own encoder (blur-pooled ConvNeXt, 3.4M) trained from scratch as
  a JEPA world model, `train.py jepa`. This is the fallback if the frozen encoder fails the
  decoder's gates (held-out paintings reconstruct much worse than video, which would mean the
  encoder drops painted appearance).

Weights licence: the FCMAE checkpoints are CC-BY-NC 4.0 (research use).

### 2. The transfer: optimal transport in closed form

Treat every latent vector of the clip (every position of every frame) as a sample, and model
the clip as a Gaussian $\mathcal N(\mu_c, \Sigma_c)$; same for the style image,
$\mathcal N(\mu_s, \Sigma_s)$. The map that turns the first distribution into the second while
moving the vectors as little as possible (the Monge map) is affine:

$$T(z) = \mu_s + A\,(z - \mu_c), \qquad A = \Sigma_c^{-1/2}\left(\Sigma_c^{1/2}\,\Sigma_s\,\Sigma_c^{1/2}\right)^{1/2}\Sigma_c^{-1/2}$$

**The knob** slides along the straight transport path (McCann interpolation):
$T_\alpha(z) = (1-\alpha)\,z + \alpha\,T(z)$. This is not an arbitrary blend. Measure content
as "how far the latents moved" and style as the squared Wasserstein distance to the style
distribution; along the path they are $\alpha^2 W^2$ and $(1-\alpha)^2 W^2$, and minimising
$L_v + \lambda L_s$ over *every possible* map lands exactly on this path at

$$\alpha = \frac{\lambda}{1+\lambda}.$$

So the two-term objective (content + style, a trade-off weight) is solved exactly, with no
training, in a world where style is Gaussian statistics. `stylize.py` takes the knob in three
equivalent forms: `--alpha`, `--lam` (the weight λ), or `--rho`, the share of squared style
distance to close, since the remaining distance is $(1-\alpha)W$ and so
$\alpha = 1 - \sqrt{1-\rho}$.

**Why it is temporally coherent for free.** $T_\alpha$ is one affine map applied identically at
every position of every frame. A bilinear warp mixes positions with weights that sum to one;
an affine map mixes channels. They commute: $T(\mathrm{warp}(z)) = \mathrm{warp}(T(z))$ (there is
a test for this). So if the content latents move coherently with the video, the stylised
latents move coherently too. No optical flow, no temporal loss.

**Why clip-level statistics.** One frame at 256 px gives 1,024 latent vectors for a
192-dimensional covariance: noisy eigenvectors, so a per-frame map would wobble and the
colours would pump. Pooling the clip gives tens of thousands of samples and one map for all
frames. Covariances are regularised with $\varepsilon I$.

**Colour finish.** The same Gaussian transport in 3D, on Lab pixel colours (the
Monge-Kantorovich linear map), fitted once per clip and blended by the same knob unless
`--colour` says otherwise. One global map per clip, so it cannot add flicker either.

### 3. The decoder: the one thing that is trained

D maps standardised latents (1/8 resolution) back to RGB. It is trained by reconstruction,
which needs no labels: encode a clip with the frozen E, decode, compare with the clip.

* **Causal, not autoregressive.** Each block concatenates its own depthwise-filtered features
  from the *previous frame's latent* (`[h_t, h_{t-1}]`), never the previous *output*. That is a
  temporal convolution over inputs: it lets D keep texture steady across frames, and an error
  in frame t cannot feed back into frame t+1. The first frame uses itself as "previous", so a
  still image is exactly a video that does not move.
* **Noisy latents in training.** $z + \sigma\epsilon$, $\sigma \sim U(0, 0.3)$ in standardised
  units: transport moves latents off the data, and D must still render them cleanly.
* **Loss.** $L_1 + 0.2\,(1-\mathrm{SSIM}) + 0.1\,\lVert E(\hat x) - E(x)\rVert^2$. The last term
  is a perceptual loss measured with the frozen encoder itself, so there is no VGG and no
  supervised network anywhere.
* **Data.** Video clips (4 frames, shared random crop, flips, time reversal) and paintings
  moved by a synthetic camera (affine pan / zoom / rotation plus a slow elastic warp), 30% of
  the time, so D learns to draw painted textures and keep them steady. No colour or blur
  augmentation.
* **Equivariance details.** Per-position LayerNorm (no BatchNorm or GroupNorm, which would make
  a pixel depend on the rest of the frame), reflect padding, bilinear upsampling (no
  transposed convolutions, no checkerboard).

### 4. Gates: how you know it works

| Stage | Gate | Why |
|---|---|---|
| decoder | PSNR(held-out video) − PSNR(held-out paintings) < 3 dB | E keeps painted appearance, so style statistics measured in it mean something |
| decoder | PSNR lost with latent noise σ = 0.2 < 2 dB | D renders transported (moved) latents cleanly |
| evaluate | flicker ≤ 1.3 for every (video, style) pair | contrast-normalised warp error, calibrated in the `world-diffusion-model` experiment; 1.0 = as steady as the input |
| evaluate | edges kept ≥ 0.5 | content survives |
| evaluate | reference swap: each output closest to its own style | the style really comes from the reference |
| dynamics (optional) | gain over "copy last latent" > 1.05 | the latent is predictable: world-model material |
| jepa (fallback) | effective rank / channels > 0.25, gain over copy > 1.05 | no collapse, real dynamics |

The dashboard shows each gate with its value and threshold, next to the curves that feed it,
and an "STWM preview" image every few hundred steps: a held-out clip stylised with a
held-out painting by the decoder as it is at that moment.

## Cost

Measured on a 4-core cloud CPU (no GPU) with the default configuration: 1.4 to 2.0 s per
training step of 32 frames at 128 px crops (the range is the load of the shared machine), so
the default 20,000 steps take about 8 to 11 hours. About half of each step is the backward
pass, mostly through the decoder's convolutions and through the frozen encoder for the
perceptual term. The gates are re-checked at every validation pass, so you can tell early
whether a run is on track; the dashboard shows the time left. At inference, each frame goes
through the encoder twice (once for the clip statistics, once for the transfer) and the
decoder once.

Memory: about 4.5 GB peak RAM for training at the defaults (measured peak resident memory,
8 clips of 4 frames per step). Most of it is activations kept for the backward pass, so
`--set decoder.batch_clips=4` brings it to about 2.6 GB (and each step to about half the time).

## What is still open

* STWM has not been trained on real data yet: everything here has been run end to end
  on synthetic data only (tests and smoke runs). The first real decoder run is the next step.
* Style here is second-order statistics of 8-px cells. Brush strokes larger than a latent cell
  are out of reach by construction; the learned transfer variants (energy minimisation at
  inference, then a small learned predictor) address that.
* The ConvNeXt downsampling layers are stride-2 patchify convolutions without a blur filter,
  so sub-pixel motion can alias a little. The flicker gate will tell whether it matters.

## Layout

```
configs/      stwm.toml (default), smoke.toml (2-minute synthetic check), jepa_scratch.toml (fallback)
scripts/      train.py, stylize.py, evaluate.py, get_davis.py, get_paintings.py
tests/        transfer maths (incl. warp commutation), causality, SIGReg, data, end to end
stwm/
  config.py     defaults as dataclasses, then the TOML file, then --set overrides
  data.py       caching videos and paintings, clip sampling, synthetic data, uint8 <-> float frames
  nn.py         shared blocks: per-position LayerNorm, blurred downsampling, the ConvNeXt block
  encoders.py   the frozen encoders, the from-scratch JEPA encoder, per-channel latent statistics
  decoder.py    D: its block is a ConvNeXt block that also reads the previous frame's features
  dynamics.py   P_dyn, the next-latent predictor
  sigreg.py     SIGReg and the effective rank, for the JEPA fallback
  transfer.py   Gaussian optimal transport in latent space and the Lab colour finish
  pipeline.py   the STWM class: a checkpoint in, a stylised clip out, in two streaming passes
  metrics.py    every score in one place: PSNR, SSIM, sliced W2, flicker, edges, colour closed
  train.py      the three stages (decoder, dynamics, jepa) on shared helpers for setup, resume,
                optimiser, update step and checkpoints
```

Generated folders (git-ignored): `data/`, `cache/` (frames as arrays), `checkpoints/`
(`checkpoints/decoder.pt` is always the best decoder so far), `runs/` (dashboard logs),
`outputs/` (stylised videos).

Data comes in three parts, and no clip or painting is in more than one of them:

```
data/train/videos, data/train/paintings   training (data.video_dirs, data.painting_dirs); train.py holds out
                                          the last 2 videos and 10% of the paintings as validation, which
                                          picks the best checkpoint
data/test/videos,  data/test/paintings    test set (data.test_video_dirs, data.test_painting_dirs): only
                                          evaluate.py reads it, so its scores are on unseen material
```

## References

* Balestriero and LeCun, *LeJEPA* (2025), and Maes et al., *LeWorldModel* (2026): SIGReg and the two-term JEPA world model used by the fallback stage.
* Woo et al., *ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders* (2023): the FCMAE encoder.
* Bardes, Ponce and LeCun, *VICReg* (2022): the alternative encoder.
* Mroueh, *Wasserstein Style Transfer* (2020), and Li et al., *Learning Linear Transformations for Fast Image and Video Style Transfer* (2019): Gaussian transport as style transfer, and why linear maps suit video.
* Pitié and Kokaram (2007): the MKL colour transfer.
* Zhang, *Making Convolutional Networks Shift-Invariant Again* (2019): blurred downsampling.
* Pont-Tuset et al., *The 2017 DAVIS Challenge* (videos); the Art Institute of Chicago open-access API (paintings).
