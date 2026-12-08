"""Training stages, each logged live to the trainboard dashboard.

    decoder   S2, the only stage Candidate A needs: train D to render the frozen
              encoder's latents back to pixels (reconstruction, no labels).
    dynamics  optional: train P_dyn on the frozen latents (world-model probe; used by Candidate B).
    jepa      fallback S1: train E + P_dyn from scratch as a JEPA with SIGReg,
              only if the frozen open-weight encoder fails the decoder's gates.

Every stage writes checkpoints/<stage>/<run id>/{last,best}.pt and can resume from last.pt.
"""

from __future__ import annotations

import math
import os
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import Config
from .data import ClipSampler, ClipStream, cache_paintings, cache_videos, fixed_clips, list_files, make_synthetic, \
    split_data, IMAGE_EXTS, VIDEO_EXTS
from .decoder import CausalDecoder
from .dynamics import Dynamics
from .encoders import Encoder, JEPAEncoder, LatentStats, build_encoder
from .metrics import psnr, sliced_w2, ssim
from .sigreg import SIGReg, effective_rank
from .transfer import fit_gaussian, ot_from_stats, rgb_to_lab

EXPERIMENT = "style-transfer-world-model"


# ---------------------------------------------------------------------------- shared helpers


def keep_freed_memory() -> bool:
    """Make glibc's malloc keep freed memory for reuse instead of giving it back to the OS.

    One decoder step allocates and frees about 2 GB of activations. By default glibc hands big
    blocks out as fresh pages from the OS and trims the heap after they are freed, so every step
    page-faults and zero-fills the same memory again: about 460,000 page faults per step, 14% of
    the step time on a 4-core CPU. Keeping freed blocks in the heap removes most of them; peak
    memory stays the same and the arithmetic is untouched. Linux (glibc) only: elsewhere it does
    nothing and returns False.
    """
    if platform.system() != "Linux" or platform.libc_ver()[0] != "glibc":
        return False
    try:
        import ctypes

        libc = ctypes.CDLL("libc.so.6")
        libc.mallopt.argtypes = [ctypes.c_int, ctypes.c_int]
        m_trim_threshold, m_mmap_threshold = -1, -3
        # serve blocks up to 1 GB from the heap (older glibc caps this at 32 MB), never trim it
        ok = libc.mallopt(m_mmap_threshold, 1 << 30) or libc.mallopt(m_mmap_threshold, 32 << 20)
        return bool(ok and libc.mallopt(m_trim_threshold, 2**31 - 1))
    except (OSError, AttributeError):
        return False


def setup(cfg: Config) -> torch.device:
    keep_freed_memory()
    torch.manual_seed(cfg.run.seed)
    np.random.seed(cfg.run.seed)
    if cfg.run.threads > 0:
        torch.set_num_threads(cfg.run.threads)
    dev = cfg.run.device
    if dev == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, using the CPU")
        dev = "cpu"
    return torch.device(dev)


def prepare_data(cfg: Config, log=print):
    d = cfg.data
    if d.synthetic:
        videos, paintings = make_synthetic(Path(d.cache_dir) / "synthetic", seed=cfg.run.seed)
    else:
        vfiles = list_files(d.video_dirs, VIDEO_EXTS)
        pfiles = list_files(d.painting_dirs, IMAGE_EXTS)
        if not vfiles:
            raise SystemExit(f"No videos found in {d.video_dirs}. Run scripts/get_davis.py or point "
                             f"data.video_dirs at a folder of videos.")
        if not pfiles:
            log(f"WARNING: no paintings in {d.painting_dirs}: training on video only. The decoder will "
                f"then draw painted textures poorly (run scripts/get_paintings.py).")
        videos = cache_videos(vfiles, d.cache_dir, d.frame_size, d.max_frames, log=log)
        paintings = cache_paintings(pfiles, d.cache_dir, d.painting_size, log=log)
    return split_data(videos, paintings, d.val_videos, d.val_paintings, cfg.run.seed)


def make_samplers(cfg: Config, split, clip_len: int | None = None):
    d = cfg.data
    T = clip_len or d.clip_len
    kw = dict(clip_len=T, crop=d.crop, strides=tuple(d.strides), scale=(d.scale_min, 1.0))
    train = ClipSampler(split.train_videos, split.train_paintings, painting_ratio=d.painting_ratio, **kw)
    val_v = ClipSampler(split.val_videos, [], painting_ratio=0.0, **kw)
    val_p = ClipSampler([], split.val_paintings, painting_ratio=1.0, **kw)
    return train, val_v, val_p


def _worker_init(_):
    torch.set_num_threads(1)


def batches(sampler: ClipSampler, batch: int, workers: int, seed: int):
    """Infinite iterator of (clips float (B, T, 3, H, W) in [0, 1], is_painting (B,))."""
    loader = torch.utils.data.DataLoader(
        ClipStream(sampler, seed), batch_size=batch, num_workers=workers, worker_init_fn=_worker_init,
        persistent_workers=workers > 0, prefetch_factor=4 if workers > 0 else None,
    )
    for clips, is_p in loader:
        yield clips.float() / 255, is_p


def cosine_lr(step: int, warmup: int, total: int, floor: float = 0.05) -> float:
    if step < warmup:
        return (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p))


def open_run(cfg: Config, stage: str, description: str, run_id: str | None = None):
    from trainboard import Run

    cfg_dict = cfg.to_dict()
    cfg_dict["environment"] = {"torch": torch.__version__, "threads": torch.get_num_threads(),
                               "device": cfg.run.device, "python": platform.python_version()}
    return Run(cfg.run.logdir, name=cfg.run.name or stage, experiment=EXPERIMENT, config=cfg_dict,
               description=description, tags=[stage, cfg.encoder.kind], run_id=run_id, resume=run_id is not None)


def encode_clips(E: Encoder, stats: LatentStats | None, x: torch.Tensor) -> torch.Tensor:
    """(B, T, 3, H, W) -> (B, T, C, h, w), standardised if stats is given."""
    b, t = x.shape[:2]
    z = E(x.flatten(0, 1))
    if stats is not None:
        z = stats.norm(z)
    return z.view(b, t, *z.shape[1:])


@torch.no_grad()
def fit_latent_stats(E: Encoder, it, n_batches: int, device) -> LatentStats:
    stats = LatentStats(E.info.channels)
    zs = []
    for _ in range(n_batches):
        x, _ = next(it)
        zs.append(E(x.flatten(0, 1).to(device)).cpu())
    stats.fit(zs)
    return stats.to(device)


def save_ckpt(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def grid_image(rows: list[list[np.ndarray]], pad: int = 4) -> np.ndarray:
    """Tile equally sized RGB uint8 images into one picture with a light gutter."""
    h, w = rows[0][0].shape[:2]
    ncol = max(len(r) for r in rows)
    out = np.full((len(rows) * (h + pad) + pad, ncol * (w + pad) + pad, 3), 235, np.uint8)
    for i, r in enumerate(rows):
        for j, im in enumerate(r):
            y, x = pad + i * (h + pad), pad + j * (w + pad)
            out[y:y + h, x:x + w] = im[:h, :w]
    return out


def u8(x: torch.Tensor) -> np.ndarray:
    """(3, H, W) float -> (H, W, 3) uint8."""
    return (x.detach().clamp(0, 1) * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()


def edge_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Correlation of Sobel edge magnitudes of two RGB uint8 images: 1 = same edges."""
    import cv2

    def mag(im):
        g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32)
        return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)).ravel()

    ma, mb = mag(a), mag(b)
    return float(np.corrcoef(ma, mb)[0, 1]) if ma.std() > 0 and mb.std() > 0 else 0.0


def describe_encoder(run, E: Encoder) -> None:
    run.add_model("E encoder", E, trainable=False, role="encoder (video and style)", source=E.info.source,
                  description=E.info.description)


# ---------------------------------------------------------------------------- stage: decoder (S2)

DECODER_NOTE = """The decoder D learns to turn the encoder's latent maps (1/8 resolution) back into frames.
It is the only module Candidate A has to train: the encoder is reused frozen from open weights, and the
style transfer itself is a closed-form optimal-transport map (no weights).

How it learns, with no labels: encode a clip with the frozen encoder, add a little noise to the latents
(transport moves latents a bit, so D must render slightly moved latents cleanly), decode, and compare with
the clip itself (L1 + SSIM + distance in the encoder's own feature space).

What to watch: validation PSNR rising for video AND paintings (a big gap means the encoder dropped painted
appearance), the noisy-latent PSNR drop staying small, and the Candidate A preview images getting sharper."""


def define_decoder_metrics(run, cfg: Config) -> None:
    dc = cfg.decoder
    m = run.define_metric
    m("decoder/loss", "Training loss", f"What the optimiser minimises: {dc.w_l1:g} L1 + {dc.w_ssim:g} (1 - SSIM) "
      f"+ {dc.w_feat:g} feature distance.", goal="min", group="Training losses", scale="log", headline=True)
    m("decoder/l1", "Pixel error (L1)", "Mean absolute difference between decoded and real pixels, on a 0-1 scale "
      "(0.02 is about 5 grey levels out of 255).", goal="min", group="Training losses", scale="log")
    m("decoder/ssim", "Structural similarity (SSIM)", "Local structure match between decoded and real frames "
      "(1 = identical). Catches blur that L1 forgives.", goal="max", group="Training losses")
    m("decoder/feat", "Feature distance", "Squared distance between E(decoded) and E(real) in standardised latent "
      "units. A perceptual loss computed with the frozen encoder itself, so no extra network or labels.",
      goal="min", group="Training losses", scale="log")
    m("val/psnr_video", "PSNR, held-out video", "Reconstruction quality on clips the decoder never trained on. "
      "+3 dB = half the squared error; ~25 dB looks soft, 30+ dB looks good.", goal="max", group="Validation",
      unit="dB", headline=True, chart="Reconstruction PSNR, held-out (video vs paintings)")
    m("val/psnr_painting", "PSNR, held-out paintings", "Same, on paintings moved by a synthetic camera. If it "
      "stays far below video, the encoder throws away painted appearance (the 'E too invariant' risk).",
      goal="max", group="Validation", unit="dB", headline=True,
      chart="Reconstruction PSNR, held-out (video vs paintings)")
    m("val/psnr_gap", "PSNR gap: video minus paintings", f"Gate: below {dc.gate_painting_gap_db:g} dB, "
      f"paintings are rendered about as well as real frames.", goal="min", group="Validation", unit="dB",
      target=dc.gate_painting_gap_db)
    m("val/noise_drop", f"PSNR lost with noisy latents (sigma {dc.eval_noise:g})", f"Transport moves latents off "
      f"the data; this measures how much a decoder suffers when latents are perturbed. Gate: below "
      f"{dc.gate_noise_drop_db:g} dB.", goal="min", group="Validation", unit="dB", target=dc.gate_noise_drop_db)
    m("val/ssim_video", "SSIM, held-out video", "", goal="max", group="Validation",
      chart="Reconstruction SSIM, held-out (video vs paintings)")
    m("val/ssim_painting", "SSIM, held-out paintings", "", goal="max", group="Validation",
      chart="Reconstruction SSIM, held-out (video vs paintings)")
    m("val/temporal_ratio", "Frame-to-frame change, output / input", "Mean absolute change between consecutive "
      "decoded frames divided by the same for the input clip. 1.0 = the decoder adds no flicker of its own; "
      "above 1 = it shimmers.", goal=None, group="Validation", target=1.0)
    m("preview/style_closed", "Candidate A: share of colour distance closed", "On a held-out clip and painting "
      f"at alpha = {cfg.transfer.alpha:g}: 1 - SWD(output, style) / SWD(input, style) on Lab pixels, before the "
      "colour finish. Higher = the latent transport alone moves colours toward the style.", goal="max",
      group="Candidate A preview")
    m("preview/edge_corr", "Candidate A: edges kept", "Correlation of edge maps between stylised output and "
      "input (1 = identical edges). Content preservation: should stay well above 0.5.", goal="max",
      group="Candidate A preview")
    m("optim/lr", "Learning rate", "Linear warm-up, then cosine decay to 5%.", group="Optimisation", scale="log")
    m("optim/grad_norm", "Gradient norm", f"Before clipping at {dc.grad_clip:g}. Spikes mean unstable steps.",
      group="Optimisation", scale="log")
    m("speed/frames_per_s", "Training throughput", "Frames processed per second (each step: batch_clips x "
      "clip_len frames).", goal="max", group="System", unit="frames/s")


@torch.no_grad()
def eval_decoder(E, stats, D, val_v, val_p, cfg: Config, device) -> tuple[dict[str, float], dict]:
    D.eval()
    out: dict[str, float] = {}
    recon = {}
    for name, x in (("video", val_v), ("painting", val_p)):
        if x is None or not len(x):
            continue
        x = x.to(device)
        z = encode_clips(E, stats, x)
        xh = D(z)
        g = torch.Generator(device="cpu").manual_seed(0)
        zn = z + cfg.decoder.eval_noise * torch.randn(z.shape, generator=g).to(device)
        xn = D(zn)
        out[f"val/psnr_{name}"] = psnr(xh, x)
        out[f"val/ssim_{name}"] = float(ssim(xh.flatten(0, 1).clamp(0, 1), x.flatten(0, 1)))
        out[f"val/psnr_noisy_{name}"] = psnr(xn, x)
        recon[name] = (x, xh, xn)
        if name == "video":
            d_out = (xh[:, 1:] - xh[:, :-1]).abs().mean().item()
            d_in = (x[:, 1:] - x[:, :-1]).abs().mean().item()
            out["val/temporal_ratio"] = d_out / max(d_in, 1e-6)
    if "val/psnr_video" in out and "val/psnr_painting" in out:
        out["val/psnr_gap"] = out["val/psnr_video"] - out["val/psnr_painting"]
    drops = [out[f"val/psnr_{k}"] - out[f"val/psnr_noisy_{k}"] for k in ("video", "painting") if f"val/psnr_{k}" in out]
    if drops:
        out["val/noise_drop"] = float(np.mean(drops))
    D.train()
    return out, recon


@torch.no_grad()
def candidate_a_preview(E, stats, D, clip: torch.Tensor, style: torch.Tensor, alphas, eps, device):
    """clip: (T, 3, H, W), style: (3, h, w). Returns rows of images and two scores at alphas[-1]."""
    D.eval()
    zc = stats.norm(E(clip.to(device))).cpu()
    zs = stats.norm(E(style[None].to(device))).cpu()
    mu_c, S_c = fit_gaussian(zc)
    mu_s, S_s = fit_gaussian(zs)
    ot = ot_from_stats(mu_c, S_c, mu_s, S_s, eps)
    rows, scores = [[u8(f) for f in clip]], {}
    for a in alphas:
        y = D(ot.apply(zc, a)[None].to(device))[0].cpu()
        rows.append([u8(f) for f in y])
        last = (y, a)
    y, a = last
    style_lab = rgb_to_lab(style.permute(1, 2, 0).numpy()).reshape(-1, 3)
    in_lab = rgb_to_lab(clip.permute(0, 2, 3, 1).numpy()).reshape(-1, 3)
    out_lab = rgb_to_lab(y.clamp(0, 1).permute(0, 2, 3, 1).numpy()).reshape(-1, 3)
    d_in, d_out = sliced_w2(in_lab, style_lab), sliced_w2(out_lab, style_lab)
    scores["preview/style_closed"] = 1 - d_out / max(d_in, 1e-6)
    scores["preview/edge_corr"] = float(np.mean([edge_corr(u8(a_), u8(b_)) for a_, b_ in zip(y, clip)]))
    D.train()
    return rows, scores


def train_decoder(cfg: Config, resume: str | None = None) -> Path:
    device = setup(cfg)
    dc = cfg.decoder
    ck = torch.load(resume, map_location="cpu", weights_only=False) if resume else None
    run = open_run(cfg, "decoder", "S2: train the causal decoder D on the frozen encoder's latents (Candidate A).",
                   run_id=ck["run_id"] if ck else None)
    with run:
        run.note("What this stage does", DECODER_NOTE)
        run.add_stage("data", "Prepare data", "Cache videos and paintings as arrays; hold out validation clips.")
        run.add_stage("stats", "Measure latents", "Per-channel mean and std of the frozen encoder's latents.")
        run.add_stage("decoder", "Train decoder D", "Reconstruction with noisy latents. The only trained module "
                      "of Candidate A.", total_steps=dc.steps)
        define_decoder_metrics(run, cfg)

        run.start_stage("data")
        split = prepare_data(cfg, log=run.event)
        train_s, val_vs, val_ps = make_samplers(cfg, split)
        run.event(f"{len(split.train_videos)} training videos, {len(split.val_videos)} validation videos, "
                  f"{len(split.train_paintings)} training paintings, {len(split.val_paintings)} validation paintings.")
        val_v = fixed_clips(val_vs, dc.val_clips, "video", seed=123) if split.val_videos else None
        val_p = fixed_clips(val_ps, dc.val_clips, "painting", seed=321) if split.val_paintings else None
        run.end_stage("data")

        E = build_encoder(cfg.encoder.kind, cfg.encoder.variant, cfg.encoder.pretrained, cfg.encoder.checkpoint,
                          cfg.encoder.stage).to(device)
        describe_encoder(run, E)
        it = batches(train_s, dc.batch_clips, cfg.data.workers, cfg.run.seed + (ck["step"] if ck else 0))

        run.start_stage("stats")
        if ck:
            stats = LatentStats(E.info.channels)
            stats.load_state_dict(ck["stats"])
            stats = stats.to(device)
        else:
            stats = fit_latent_stats(E, it, dc.stats_batches, device)
        run.event(f"Latent channels: {E.info.channels}; raw std ranges {stats.std.min():.3g} to {stats.std.max():.3g}.")
        run.end_stage("stats")

        dargs = dict(widths=list(dc.widths), blocks=list(dc.blocks), expand=dc.expand, temporal=dc.temporal)
        D = CausalDecoder(E.info.channels, **dargs).to(device)
        run.add_model("D decoder", D, role="decoder", source="trained in this run",
                      description="Causal convolutional decoder: depthwise 7x7, previous frame's features, "
                                  "pointwise layers; bilinear x2 upsampling. No attention.")
        run.add_model("T transport", 0, trainable=False, role="style transfer",
                      source="closed form (no weights)", description="Clip-level Gaussian optimal-transport map "
                      "in latent space, recomputed for every clip and style; alpha slides along the path.")
        opt = torch.optim.AdamW(D.parameters(), lr=dc.lr, weight_decay=dc.weight_decay)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_lr(s, dc.warmup, dc.steps))
        start, best = 0, -1e9
        if ck:
            D.load_state_dict(ck["decoder"])
            opt.load_state_dict(ck["optimizer"])
            sched.load_state_dict(ck["scheduler"])
            start, best = ck["step"], ck.get("best", best)
            run.event(f"Resumed from {resume} at step {start}.")

        ck_dir = Path(cfg.run.ckpt_dir) / "decoder" / run.id
        encoder_spec = dict(kind=cfg.encoder.kind, variant=cfg.encoder.variant, pretrained=cfg.encoder.pretrained,
                            checkpoint=cfg.encoder.checkpoint, stage=cfg.encoder.stage)

        def payload(step: int) -> dict:
            return dict(kind="decoder", step=step, best=best, run_id=run.id, config=cfg.to_dict(),
                        encoder_spec=encoder_spec, stats=stats.state_dict(), decoder=D.state_dict(),
                        decoder_args=dargs, optimizer=opt.state_dict(), scheduler=sched.state_dict())

        run.set_gate("Paintings reconstruct like video", "pending", threshold=f"gap < {dc.gate_painting_gap_db:g} dB",
                     description="Held-out paintings decode almost as well as held-out frames: the frozen encoder "
                                 "keeps painted appearance, so style statistics measured with it are meaningful.")
        run.set_gate("Noisy latents still decode sharply", "pending", threshold=f"drop < {dc.gate_noise_drop_db:g} dB",
                     description="Transport moves latents away from the data; D must still render them cleanly.")

        preview_style = None
        if split.val_paintings:
            p = np.load(split.val_paintings[0])
            s = min(p.shape[:2])
            preview_style = torch.from_numpy(np.ascontiguousarray(p[:s, :s])).permute(2, 0, 1).float() / 255
            preview_style = F.interpolate(preview_style[None], size=(cfg.data.crop * 2, cfg.data.crop * 2),
                                          mode="area")[0]

        run.start_stage("decoder", total_steps=dc.steps)
        D.train()
        t_last, frames_since = time.time(), 0
        for step in range(start, dc.steps):
            x, _ = next(it)
            x = x.to(device)
            with torch.no_grad():
                z = encode_clips(E, stats, x)
            sigma = torch.rand(x.shape[0], 1, 1, 1, 1, device=device) * dc.noise_max
            xh = D(z + sigma * torch.randn_like(z))
            flat_h, flat_x = xh.flatten(0, 1), x.flatten(0, 1)
            l1 = (flat_h - flat_x).abs().mean()
            s = ssim(flat_h.clamp(0, 1), flat_x)
            feat = (stats.norm(E(flat_h.clamp(0, 1))) - z.flatten(0, 1)).square().mean() if dc.w_feat > 0 else l1 * 0
            loss = dc.w_l1 * l1 + dc.w_ssim * (1 - s) + dc.w_feat * feat
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(D.parameters(), dc.grad_clip)
            opt.step()
            sched.step()
            frames_since += x.shape[0] * x.shape[1]

            if step % dc.log_every == 0 or step == dc.steps - 1:
                now = time.time()
                vals = {"decoder/loss": loss.item(), "decoder/l1": l1.item(), "decoder/ssim": s.item(),
                        "decoder/feat": feat.item(), "optim/lr": sched.get_last_lr()[0], "optim/grad_norm": gn.item()}
                if now > t_last:
                    vals["speed/frames_per_s"] = frames_since / (now - t_last)
                t_last, frames_since = now, 0
                run.log(vals, step=step)
                if not math.isfinite(loss.item()):
                    raise FloatingPointError(f"loss is {loss.item()} at step {step}")

            last = step == dc.steps - 1
            if step % dc.eval_every == 0 or last:
                ev, recon = eval_decoder(E, stats, D, val_v, val_p, cfg, device)
                run.log({k: v for k, v in ev.items() if not k.startswith("val/psnr_noisy")}, step=step)
                if "val/psnr_gap" in ev:
                    ok = ev["val/psnr_gap"] < dc.gate_painting_gap_db
                    run.set_gate("Paintings reconstruct like video", "pass" if ok else "fail",
                                 value=round(ev["val/psnr_gap"], 2), threshold=f"gap < {dc.gate_painting_gap_db:g} dB",
                                 description="Held-out paintings decode almost as well as held-out frames.")
                if "val/noise_drop" in ev:
                    ok = ev["val/noise_drop"] < dc.gate_noise_drop_db
                    run.set_gate("Noisy latents still decode sharply", "pass" if ok else "fail",
                                 value=round(ev["val/noise_drop"], 2), threshold=f"drop < {dc.gate_noise_drop_db:g} dB",
                                 description="Transport moves latents away from the data; D must still render them.")
                score = np.mean([ev.get("val/psnr_video", 0), ev.get("val/psnr_painting", ev.get("val/psnr_video", 0))])
                if score > best:
                    best = score
                    save_ckpt(ck_dir / "best.pt", payload(step + 1))
                    shutil.copyfile(ck_dir / "best.pt", Path(cfg.run.ckpt_dir) / "decoder.pt")

                if step % dc.sample_every == 0 or last:
                    rows = []
                    for name, (xv, xh_, xn_) in recon.items():
                        for i in range(min(2, xv.shape[0])):
                            rows.append([u8(xv[i, 0]), u8(xh_[i, 0]), u8(xn_[i, 0]), u8(xv[i, -1]), u8(xh_[i, -1])])
                    if rows:
                        run.log_image("Reconstruction", grid_image(rows), step=step,
                                      caption="Columns: input frame 1, decoded, decoded from noisy latents, input "
                                              "last frame, decoded. Rows: held-out video clips, then paintings.")
                    if val_v is not None and preview_style is not None:
                        prow, pscores = candidate_a_preview(E, stats, D, val_v[0], preview_style,
                                                            [0.5 * cfg.transfer.alpha, cfg.transfer.alpha, 1.0],
                                                            cfg.transfer.eps, device)
                        thumb = u8(F.interpolate(preview_style[None], size=prow[0][0].shape[:2], mode="area")[0])
                        img = grid_image([[thumb] + r for r in prow])
                        run.log_image("Candidate A preview", img, step=step,
                                      caption=f"Left: the style (a held-out painting). Rows: input clip, then "
                                              f"stylised at alpha = {0.5 * cfg.transfer.alpha:g}, "
                                              f"{cfg.transfer.alpha:g} and 1, decoded by the decoder as it is now "
                                              f"(no colour finish).")
                        run.log(pscores, step=step)

            if (step + 1) % dc.ckpt_every == 0 or last:
                save_ckpt(ck_dir / "last.pt", payload(step + 1))
        run.end_stage("decoder")
        run.event(f"Best checkpoint: {ck_dir / 'best.pt'} (copied to {Path(cfg.run.ckpt_dir) / 'decoder.pt'}).")
    return ck_dir / "best.pt"


# ---------------------------------------------------------------------------- stage: dynamics (optional)


def train_dynamics(cfg: Config, decoder_ckpt: str | None = None, resume: str | None = None) -> Path:
    device = setup(cfg)
    dy = cfg.dynamics
    ck = torch.load(resume, map_location="cpu", weights_only=False) if resume else None
    run = open_run(cfg, "dynamics", "Optional: train the world model P_dyn on frozen latents (predict the next "
                   "latent from the last two).", run_id=ck["run_id"] if ck else None)
    with run:
        run.note("What this stage does", "P_dyn predicts the next latent map from the previous two. It starts as "
                 "'copy the last latent' and every step of training is measured against that baseline. Candidate A "
                 "does not need it; it shows how predictable (world-model-like) the frozen latent is, and Candidate B "
                 "uses it where optical flow fails.")
        m = run.define_metric
        m("dynamics/loss", "Prediction error", "Mean squared error between predicted and real next latents "
          "(standardised units).", goal="min", group="Training", scale="log", headline=True)
        m("dynamics/copy", "Copy-last error", "The same error for the trivial guess 'nothing moves'.", goal="min",
          group="Training", scale="log")
        m("val/gain_over_copy", "Gain over copying", "Copy-last error divided by prediction error on held-out video. "
          "Above 1 = the model has learned something about motion. Gate: above 1.05.", goal="max", group="Validation",
          headline=True, target=1.05)
        m("optim/lr", "Learning rate", "", group="Optimisation", scale="log")
        run.add_stage("data", "Prepare data")
        run.add_stage("dynamics", "Train P_dyn", total_steps=dy.steps)
        run.start_stage("data")
        split = prepare_data(cfg, log=run.event)
        clip_len = max(cfg.data.clip_len, dy.history + 2)
        train_s, val_vs, _ = make_samplers(cfg, split, clip_len=clip_len)
        train_s.painting_ratio = 0.0  # world dynamics are learned from real motion only
        val_v = fixed_clips(val_vs, 8, "video", seed=123)
        run.end_stage("data")

        E = build_encoder(cfg.encoder.kind, cfg.encoder.variant, cfg.encoder.pretrained, cfg.encoder.checkpoint,
                          cfg.encoder.stage).to(device)
        describe_encoder(run, E)
        it = batches(train_s, dy.batch_clips, cfg.data.workers, cfg.run.seed)
        if decoder_ckpt and Path(decoder_ckpt).exists():
            stats = LatentStats(E.info.channels)
            stats.load_state_dict(torch.load(decoder_ckpt, map_location="cpu", weights_only=False)["stats"])
            stats = stats.to(device)
        else:
            stats = fit_latent_stats(E, it, 8, device)
        P = Dynamics(E.info.channels, dy.width, dy.blocks, dy.history).to(device)
        run.add_model("P_dyn world model", P, role="dynamics", source="trained in this run")
        opt = torch.optim.AdamW(P.parameters(), lr=dy.lr, weight_decay=dy.weight_decay)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_lr(s, dy.warmup, dy.steps))
        start = 0
        if ck:
            P.load_state_dict(ck["dynamics"])
            opt.load_state_dict(ck["optimizer"])
            sched.load_state_dict(ck["scheduler"])
            start = ck["step"]
        run.set_gate("World model beats copying", "pending", threshold="gain > 1.05",
                     description="P_dyn predicts held-out latents better than 'nothing moves'.")
        ck_dir = Path(cfg.run.ckpt_dir) / "dynamics" / run.id
        run.start_stage("dynamics", total_steps=dy.steps)
        for step in range(start, dy.steps):
            x, _ = next(it)
            with torch.no_grad():
                z = encode_clips(E, stats, x.to(device))
            pred, tgt, copy_ = P.rollout_pairs(z)
            loss = (pred - tgt).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(P.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % dy.log_every == 0:
                run.log({"dynamics/loss": loss.item(), "dynamics/copy": (copy_ - tgt).square().mean().item(),
                         "optim/lr": sched.get_last_lr()[0]}, step=step)
            last = step == dy.steps - 1
            if step % dy.eval_every == 0 or last:
                with torch.no_grad():
                    P.eval()
                    zv = encode_clips(E, stats, val_v.to(device))
                    pv, tv, cv = P.rollout_pairs(zv)
                    gain = (cv - tv).square().mean().item() / max((pv - tv).square().mean().item(), 1e-12)
                    P.train()
                run.log({"val/gain_over_copy": gain}, step=step)
                run.set_gate("World model beats copying", "pass" if gain > 1.05 else "fail", value=round(gain, 3),
                             threshold="gain > 1.05", description="P_dyn predicts held-out latents better than "
                             "'nothing moves'.")
            if (step + 1) % dy.ckpt_every == 0 or last:
                save_ckpt(ck_dir / "last.pt", dict(kind="dynamics", step=step + 1, run_id=run.id, config=cfg.to_dict(),
                                                   dynamics=P.state_dict(), stats=stats.state_dict(),
                                                   optimizer=opt.state_dict(), scheduler=sched.state_dict()))
        run.end_stage("dynamics")
    return ck_dir / "last.pt"


# ---------------------------------------------------------------------------- stage: jepa (fallback S1)


def train_jepa(cfg: Config, resume: str | None = None) -> Path:
    device = setup(cfg)
    jc = cfg.jepa
    ck = torch.load(resume, map_location="cpu", weights_only=False) if resume else None
    run = open_run(cfg, "jepa", "Fallback S1: train the encoder E and world model P_dyn from scratch as a JEPA "
                   "(next-latent prediction + SIGReg). Only if the frozen open-weight encoder fails its gates.",
                   run_id=ck["run_id"] if ck else None)
    with run:
        run.note("What this stage does", "A JEPA world model in the LeWorldModel recipe: encode every frame, predict "
                 "the next frame's latent from the last two with P_dyn, and minimise the prediction error. Alone that "
                 "would collapse (a constant latent predicts itself perfectly), so SIGReg pushes the latents of each "
                 "batch towards an isotropic Gaussian. No EMA target, no stop-gradient, no pixel reconstruction, and "
                 "no colour augmentation (the encoder must keep colour for style statistics).")
        m = run.define_metric
        m("jepa/loss", "Total loss", "prediction + SIGReg terms", goal="min", group="Training", scale="log")
        m("jepa/pred", "Prediction error", "MSE between predicted and real next latents.", goal="min",
          group="Training", scale="log", headline=True)
        m("jepa/sigreg", "SIGReg (pooled)", "Epps-Pulley distance of pooled embeddings from N(0, I) along random "
          "directions. Falls as the latents spread out; a collapse makes it jump.", goal="min", group="Training",
          scale="log")
        m("jepa/sigreg_local", "SIGReg (per position)", "The same on individual latent vectors (the design's proposal: "
          "keeps the per-position covariance well conditioned for transport).", goal="min", group="Training",
          scale="log")
        m("val/gain_over_copy", "Gain over copying", "Copy-last error / prediction error on held-out video. Gate: "
          "above 1.05.", goal="max", group="Validation", target=1.05, headline=True)
        m("val/rank_ratio", "Effective rank / channels", "RankMe of per-position latents divided by the channel "
          "count. 1 = every direction used; near 0 = collapse. Gate: above 0.25.", goal="max", group="Validation",
          target=0.25, headline=True)
        m("optim/lr", "Learning rate", "", group="Optimisation", scale="log")
        run.add_stage("data", "Prepare data")
        run.add_stage("jepa", "Train E + P_dyn", total_steps=jc.steps)
        run.start_stage("data")
        split = prepare_data(cfg, log=run.event)
        train_s, val_vs, _ = make_samplers(cfg, split, clip_len=jc.clip_len)
        val_v = fixed_clips(val_vs, 8, "video", seed=123)
        run.end_stage("data")

        E = JEPAEncoder(frozen=False).to(device)
        P = Dynamics(E.info.channels, cfg.dynamics.width, cfg.dynamics.blocks, cfg.dynamics.history).to(device)
        reg = SIGReg(jc.sigreg_proj, jc.sigreg_knots).to(device)
        run.add_model("E encoder", E, role="encoder", source="trained in this run", description=E.info.description)
        run.add_model("P_dyn world model", P, role="predictor", source="trained in this run")
        params = list(E.parameters()) + list(P.parameters())
        opt = torch.optim.AdamW(params, lr=jc.lr, weight_decay=jc.weight_decay)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_lr(s, jc.warmup, jc.steps))
        start = 0
        if ck:
            E.load_state_dict(ck["encoder"])
            P.load_state_dict(ck["dynamics"])
            opt.load_state_dict(ck["optimizer"])
            sched.load_state_dict(ck["scheduler"])
            start = ck["step"]
        it = batches(train_s, jc.batch_clips, cfg.data.workers, cfg.run.seed + start)
        ck_dir = Path(cfg.run.ckpt_dir) / "jepa" / run.id
        run.set_gate("Latents do not collapse", "pending", threshold="rank ratio > 0.25")
        run.set_gate("World model beats copying", "pending", threshold="gain > 1.05")
        run.start_stage("jepa", total_steps=jc.steps)
        for step in range(start, jc.steps):
            x, _ = next(it)
            s = encode_clips(E, None, x.to(device))                     # (B, T, C, h, w)
            pred, tgt, _ = P.rollout_pairs(s)
            l_pred = (pred - tgt).square().mean()
            pooled = s.mean((-2, -1)).transpose(0, 1)                   # (T, B, C)
            l_sig = reg(pooled)
            b, t, c, h, w = s.shape
            idx = torch.randint(0, h * w, (jc.local_positions,), device=device)
            local = s.flatten(-2)[..., idx].permute(1, 0, 3, 2).reshape(t, b * jc.local_positions, c)
            l_loc = reg(local) if jc.local_sigreg_weight > 0 else l_pred * 0
            loss = l_pred + jc.sigreg_weight * l_sig + jc.local_sigreg_weight * l_loc
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            if step % jc.log_every == 0:
                run.log({"jepa/loss": loss.item(), "jepa/pred": l_pred.item(), "jepa/sigreg": l_sig.item(),
                         "jepa/sigreg_local": l_loc.item(), "optim/lr": sched.get_last_lr()[0]}, step=step)
                if not math.isfinite(loss.item()):
                    raise FloatingPointError(f"loss is {loss.item()} at step {step}")
            last = step == jc.steps - 1
            if step % jc.eval_every == 0 or last:
                with torch.no_grad():
                    E.eval(), P.eval()
                    zv = encode_clips(E, None, val_v.to(device))
                    pv, tv, cv = P.rollout_pairs(zv)
                    gain = (cv - tv).square().mean().item() / max((pv - tv).square().mean().item(), 1e-12)
                    vecs = zv.movedim(2, -1).reshape(-1, zv.shape[2])
                    vecs = vecs[torch.randperm(vecs.shape[0])[:4096]]
                    rr = effective_rank(vecs) / zv.shape[2]
                    E.train(), P.train()
                run.log({"val/gain_over_copy": gain, "val/rank_ratio": rr}, step=step)
                run.set_gate("Latents do not collapse", "pass" if rr > 0.25 else "fail", value=round(rr, 3),
                             threshold="rank ratio > 0.25", description="RankMe of latents / channels.")
                run.set_gate("World model beats copying", "pass" if gain > 1.05 else "fail", value=round(gain, 3),
                             threshold="gain > 1.05", description="P_dyn beats 'nothing moves' on held-out video.")
            if (step + 1) % jc.ckpt_every == 0 or last:
                save_ckpt(ck_dir / "last.pt", dict(kind="jepa", step=step + 1, run_id=run.id, config=cfg.to_dict(),
                                                   encoder=E.state_dict(), dynamics=P.state_dict(),
                                                   optimizer=opt.state_dict(), scheduler=sched.state_dict()))
        run.end_stage("jepa")
        run.event(f"To use this encoder: --set encoder.kind=jepa --set encoder.checkpoint={ck_dir / 'last.pt'}")
    return ck_dir / "last.pt"
