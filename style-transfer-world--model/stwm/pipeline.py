"""Candidate A end to end: encode -> clip-level Gaussian transport -> causal decode -> Lab colour finish.

    frames ──E──> s_t ──standardise──> z_t ──T_alpha──> z'_t ──D (causal)──> frames' ──MKL(beta)──> output
    style  ──E──> s   ──standardise──> z (cloud) ─┘ (fits the map, once per clip)

Two passes over the video: the first only accumulates the content latents' mean and
covariance (so a long 480p clip never has to sit in memory as latents), the second
encodes again, transports and decodes frame by frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from .decoder import CausalDecoder
from .encoders import Encoder, LatentStats, build_encoder
from .transfer import mkl_colour, ot_from_stats


class StreamingGaussian:
    """Running mean and covariance of latent vectors, accumulated in float64."""

    def __init__(self, c: int):
        self.n = 0
        self.s1 = torch.zeros(c, dtype=torch.float64)
        self.s2 = torch.zeros(c, c, dtype=torch.float64)

    def add(self, z: torch.Tensor) -> None:  # (..., C, h, w)
        x = z.movedim(-3, -1).reshape(-1, z.shape[-3]).double()
        self.n += x.shape[0]
        self.s1 += x.sum(0)
        self.s2 += x.T @ x

    def result(self) -> tuple[torch.Tensor, torch.Tensor]:
        mu = self.s1 / self.n
        S = (self.s2 - self.n * torch.outer(mu, mu)) / max(1, self.n - 1)
        return mu, (S + S.T) / 2


def to_tensor(frames: list[np.ndarray] | np.ndarray) -> torch.Tensor:
    """RGB uint8 (T, H, W, 3) -> float (T, 3, H, W) in [0, 1]."""
    arr = np.stack(frames) if isinstance(frames, list) else frames
    return torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2).float() / 255


def to_uint8(x: torch.Tensor) -> np.ndarray:
    """float (T, 3, H, W) -> RGB uint8 (T, H, W, 3)."""
    return (x.clamp(0, 1) * 255 + 0.5).byte().permute(0, 2, 3, 1).cpu().numpy()


def crop_to_multiple(frames: np.ndarray, m: int) -> np.ndarray:
    h, w = frames.shape[-3:-1]
    h2, w2 = h - h % m, w - w % m
    y0, x0 = (h - h2) // 2, (w - w2) // 2
    return frames[..., y0:y0 + h2, x0:x0 + w2, :]


@dataclass
class StylizeResult:
    frames: np.ndarray                  # (T, H, W, 3) uint8, the output
    decoded: np.ndarray                 # before the colour finish
    alpha: float
    colour: float
    w2_latent: float                    # distance the map covers at alpha = 1
    info: dict = field(default_factory=dict)


class CandidateA:
    def __init__(self, encoder: Encoder, stats: LatentStats, decoder: CausalDecoder, device: str = "cpu"):
        self.E, self.stats, self.D = encoder.to(device).eval(), stats.to(device), decoder.to(device).eval()
        self.device = device
        self.stride = encoder.info.stride

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = "cpu") -> "CandidateA":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        e = ck["encoder_spec"]
        enc = build_encoder(e["kind"], e["variant"], e["pretrained"], e.get("checkpoint", ""), e.get("stage", 1))
        stats = LatentStats(enc.info.channels)
        stats.load_state_dict(ck["stats"])
        dec = CausalDecoder(enc.info.channels, **ck["decoder_args"])
        dec.load_state_dict(ck["decoder"])
        return cls(enc, stats, dec, device)

    @torch.no_grad()
    def encode(self, x: torch.Tensor, chunk: int = 8) -> torch.Tensor:
        """(T, 3, H, W) in [0, 1] -> standardised latents (T, C, H/8, W/8)."""
        out = [self.stats.norm(self.E(x[i:i + chunk].to(self.device))) for i in range(0, x.shape[0], chunk)]
        return torch.cat(out)

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Standardised latents (T, C, h, w) -> frames (T, 3, H, W), streaming the causal state."""
        out, state = [], None
        for t in range(z.shape[0]):
            x, state = self.D.step(z[t:t + 1].to(self.device), state)
            out.append(x.cpu())
        return torch.cat(out)

    @torch.no_grad()
    def style_stats(self, style: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        st = to_tensor(crop_to_multiple(style[None], self.stride))
        acc = StreamingGaussian(self.E.info.channels)
        acc.add(self.encode(st).cpu())
        return acc.result()

    @torch.no_grad()
    def stylize(self, frames: np.ndarray, style: np.ndarray, alpha: float = 0.6, colour: float | None = None,
                eps: float = 1e-3, chunk: int = 8) -> StylizeResult:
        """frames: (T, H, W, 3) uint8; style: (h, w, 3) uint8. colour=None uses alpha for the colour finish."""
        colour = alpha if colour is None else colour
        frames = crop_to_multiple(frames, self.stride)
        acc = StreamingGaussian(self.E.info.channels)
        for i in range(0, len(frames), chunk):                       # pass 1: content statistics
            acc.add(self.encode(to_tensor(frames[i:i + chunk])).cpu())
        mu_c, S_c = acc.result()
        mu_s, S_s = self.style_stats(style)
        ot = ot_from_stats(mu_c, S_c, mu_s, S_s, eps)
        out, state = [], None
        for i in range(0, len(frames), chunk):                       # pass 2: transport and decode
            z = self.encode(to_tensor(frames[i:i + chunk])).cpu()
            z = ot.apply(z, alpha)
            for t in range(z.shape[0]):
                x, state = self.D.step(z[t:t + 1].to(self.device), state)
                out.append(to_uint8(x.cpu())[0])
        decoded = np.stack(out)
        final = decoded
        if colour > 0:
            final = mkl_colour(decoded.astype(np.float32) / 255, style.astype(np.float32) / 255, beta=colour)
            final = (np.clip(final, 0, 1) * 255 + 0.5).astype(np.uint8)
        return StylizeResult(frames=final, decoded=decoded, alpha=alpha, colour=colour, w2_latent=ot.w2,
                             info={"content_points": acc.n})
