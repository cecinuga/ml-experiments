"""The three energy terms of guided sampling, in PyTorch so they have gradients. Needs torch.

    E_beta(x) = (1 - beta) D_content(x) / k_content + beta D_style(x) / k_style + gamma D_time(x) / k_time

The sampler (Phase 4) decodes its current clean estimate to pixels x, scores it with
E_beta and nudges the velocity along the gradient. beta is the user's knob between
content and style; gamma weighs flicker.

  D_content  squared distance between Pi(E(strip(x))) and the input's content tokens c
  D_style    Lab sliced Wasserstein distance to the reference, plus the squared distance
             between Gabor texture statistics
  D_time     how much more x flickers than the input, after contrast correction (zero when
             x is at least as steady): flow.rel_warp minus one, clipped at zero

Frames are [T, 3, H, W] float tensors in [0, 1]. Each torch twin matches its NumPy
original in this package (see tests/test_energy.py):

  strip_t        filters.strip at the inference setting (gamma 1, contrast 1)
  lab_t          the Lab conversion of color.lab_px (OpenCV's sRGB, D65)
  gabor_t        metrics.gabor_stats, averaged over frames
  warp_t         flow.warp (bilinear, border replicated)
  grad_energy_t  the gradient energy of flow.warp_stats
"""

from collections.abc import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .flow import source_flows, warp_stats
from .metrics import GABOR_KERNELS

GRAY = (0.299, 0.587, 0.114)                     # OpenCV's RGB -> gray weights
RGB2XYZ = ((0.412453, 0.357580, 0.180423),       # OpenCV's sRGB (D65) matrix
           (0.212671, 0.715160, 0.072169),
           (0.019334, 0.119193, 0.950227))
WHITE = (0.950456, 1.0, 1.088754)


def to_tensor(frames: Sequence[np.ndarray] | np.ndarray, device=None, dtype=torch.float32) -> torch.Tensor:
    """RGB uint8 frames (T, H, W, 3) -> [T, 3, H, W] float in [0, 1]."""
    x = torch.from_numpy(np.stack(list(frames)) if not isinstance(frames, np.ndarray) else frames)
    return x.to(device=device, dtype=dtype).permute(0, 3, 1, 2) / 255


def _gray(x: torch.Tensor) -> torch.Tensor:
    return (x * x.new_tensor(GRAY).view(1, 3, 1, 1)).sum(1, keepdim=True)


def _gauss(sigma: float, like: torch.Tensor) -> torch.Tensor:
    """Normalized 1-D Gaussian kernel with like's dtype and device."""
    k = int(round(sigma * 8 + 1)) | 1            # OpenCV's kernel size for float images
    r = torch.arange(k, dtype=like.dtype, device=like.device) - (k - 1) / 2
    g = torch.exp(-r ** 2 / (2 * sigma ** 2))
    return g / g.sum()


def strip_t(x: torch.Tensor, sigma: float = 2.0) -> torch.Tensor:
    """Grayscale + Gaussian blur, reflect-101 borders like OpenCV. [T, 3, H, W] -> same shape."""
    g, k = _gray(x), _gauss(sigma, x)
    p = len(k) // 2
    g = F.conv2d(F.pad(g, (p, p, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    g = F.conv2d(F.pad(g, (0, 0, p, p), mode="reflect"), k.view(1, 1, -1, 1))
    return g.expand(-1, 3, -1, -1)


def lab_t(x: torch.Tensor) -> torch.Tensor:
    """sRGB in [0, 1] -> CIE Lab (L in [0, 100]), as OpenCV's COLOR_RGB2LAB on floats."""
    x = x.clamp(0, 1)
    lin = torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    xyz = torch.einsum("ij,njhw->nihw", x.new_tensor(RGB2XYZ), lin) / x.new_tensor(WHITE).view(1, 3, 1, 1)
    e = 0.008856
    # clamp before the cube root: its gradient at 0 is infinite, and torch.where would
    # multiply that by 0 and get NaN even on the branch it doesn't pick
    f = torch.where(xyz > e, xyz.clamp_min(e) ** (1 / 3), 7.787 * xyz + 16 / 116)
    y = xyz[:, 1:2]
    L = torch.where(y > e, 116 * f[:, 1:2] - 16, 903.3 * y)
    return torch.cat([L, 500 * (f[:, 0:1] - f[:, 1:2]), 200 * (f[:, 1:2] - f[:, 2:3])], 1)


# The 24 Gabor kernels of metrics.GABOR_KERNELS, grouped by size (one conv per scale).
_GABOR_GROUPS = [np.stack([k for k in GABOR_KERNELS if k.shape[0] == n]) for n in
                 sorted({k.shape[0] for k in GABOR_KERNELS})]


def gabor_t(x: torch.Tensor) -> torch.Tensor:
    """Mean and std of |Gabor response| per kernel (48 numbers), averaged over frames.

    filter2D is a correlation with reflect-101 borders, and so is conv2d after a reflect pad.
    """
    g = _gray(x)
    means, stds = [], []
    for ks in _GABOR_GROUPS:
        p = ks.shape[-1] // 2
        w = torch.as_tensor(ks, dtype=x.dtype, device=x.device)[:, None]
        r = F.conv2d(F.pad(g, (p, p, p, p), mode="reflect"), w).abs()      # [T, 6, H, W]
        means.append(r.mean((-2, -1)))
        stds.append(r.std((-2, -1), correction=0))
    return torch.cat(means + stds, 1).mean(0)


def warp_t(img: torch.Tensor, fl: torch.Tensor) -> torch.Tensor:
    """Sample img at p + fl(p) (backward warping). img [N, C, H, W] or [C, H, W];
    fl [N, H, W, 2] or [H, W, 2] in pixels, (x, y) order, as flow.flow returns it."""
    single = img.dim() == 3
    img, fl = (img[None], fl[None]) if single else (img, fl)
    H, W = fl.shape[1:3]
    gy, gx = torch.meshgrid(torch.arange(H, dtype=fl.dtype, device=fl.device),
                            torch.arange(W, dtype=fl.dtype, device=fl.device), indexing="ij")
    x = (gx + fl[..., 0]) * (2 / (W - 1)) - 1
    y = (gy + fl[..., 1]) * (2 / (H - 1)) - 1
    out = F.grid_sample(img, torch.stack([x, y], -1).to(img.dtype), mode="bilinear",
                        padding_mode="border", align_corners=True)
    return out[0] if single else out


def _grad_xy(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Like np.gradient over the last two axes: central inside, one-sided at the edges."""
    def d(v, dim):
        n = v.shape[dim]
        first = v.narrow(dim, 1, 1) - v.narrow(dim, 0, 1)
        mid = (v.narrow(dim, 2, n - 2) - v.narrow(dim, 0, n - 2)) / 2
        last = v.narrow(dim, n - 1, 1) - v.narrow(dim, n - 2, 1)
        return torch.cat([first, mid, last], dim)
    return d(x, -2), d(x, -1)


def _masked_mean(v: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """v, masks: [T-1, H, W]. Mean over each frame's visible pixels, then over the frames
    that have any (frames with none are skipped, as in flow.warp_stats)."""
    m = masks.to(v.dtype)
    have = masks.flatten(1).any(1)
    per = (v * m).flatten(1).sum(1) / m.flatten(1).sum(1).clamp_min(1)
    return per[have].mean()


def grad_energy_t(frames: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Mean squared spatial gradient of frames 0..T-2, each over its visible pixels."""
    gy, gx = _grad_xy(frames[:-1])
    return _masked_mean((gx ** 2 + gy ** 2).mean(1), masks)


def time_reference(src: Sequence[np.ndarray], device=None) -> dict:
    """Everything D_time needs from the INPUT clip, computed once: forward flows, visibility
    masks and the input's own contrast-corrected warp error (src_ratio)."""
    fl = source_flows(src)
    e, g = warp_stats(src, src, fl)
    return {"flows": torch.from_numpy(np.stack([f for f, _ in fl])).to(device),
            "masks": torch.from_numpy(np.stack([m for _, m in fl])).to(device),
            "src_ratio": e / max(g, 1e-6)}


def d_content(out: torch.Tensor, c: torch.Tensor, encode: Callable, proj: Callable) -> torch.Tensor:
    """encode must keep gradients (Encoder.encode_t); c is [N, k], like proj's output."""
    z = proj(encode(strip_t(out).permute(1, 0, 2, 3)[None]))[0]          # [N, k]
    return (z - c).pow(2).mean()


def sw_dirs(n_dir: int = 64, seed: int = 0) -> torch.Tensor:
    """Fixed unit directions for the sliced Wasserstein distance: [n_dir, 3]."""
    d = np.random.default_rng(seed).normal(size=(n_dir, 3))
    return torch.from_numpy(d / np.linalg.norm(d, axis=1, keepdims=True)).float()


def d_style(out: torch.Tensor, ref: torch.Tensor, dirs: torch.Tensor, n: int = 4096,
            k_sw: float = 1.0, k_gabor: float = 1.0, seed: int = 0) -> torch.Tensor:
    """Lab sliced Wasserstein-1 to the reference's pixels, plus squared Gabor-statistics
    distance. ref is [1, 3, H, W]. k_sw and k_gabor balance the two halves (medians on
    unguided samples, measured in Phase 4; 1.0 until then). The pixel subsample is drawn
    from `seed`, so the same call gives the same value."""
    ref = ref.to(out)
    a = lab_t(out).permute(0, 2, 3, 1).reshape(-1, 3)
    b = lab_t(ref).permute(0, 2, 3, 1).reshape(-1, 3)
    n = min(n, len(a), len(b))
    gen = torch.Generator().manual_seed(seed)
    a = a[torch.randperm(len(a), generator=gen)[:n].to(a.device)]
    b = b[torch.randperm(len(b), generator=gen)[:n].to(b.device)]
    dirs = dirs.to(a)
    sw = (torch.sort(a @ dirs.T, 0)[0] - torch.sort(b @ dirs.T, 0)[0]).abs().mean()
    return sw / k_sw + (gabor_t(out) - gabor_t(ref)).pow(2).sum() / k_gabor


def d_time(out: torch.Tensor, flows: torch.Tensor, masks: torch.Tensor, src_ratio: float) -> torch.Tensor:
    """Flicker beyond the input's own: relu(contrast-corrected warp ratio - 1).
    flows, masks and src_ratio come from time_reference(input)."""
    masks = masks.to(out.device)
    err = ((out[:-1] - warp_t(out[1:], flows.to(out))) ** 2).mean(1)      # [T-1, H, W]
    return F.relu(_masked_mean(err, masks) / grad_energy_t(out, masks) / src_ratio - 1)


def energy(out: torch.Tensor, beta: float, gamma: float, terms: dict[str, Callable],
           k: dict[str, float] | None = None) -> torch.Tensor:
    """E_beta. terms: closures out -> scalar for 'content', 'style' and 'time' (a missing
    one counts as 0); k: their fixed scales (1.0 each until Phase 4 measures them)."""
    k = {"content": 1.0, "style": 1.0, "time": 1.0, **(k or {})}
    total = out.new_zeros(())
    for name, w in (("content", 1 - beta), ("style", beta), ("time", gamma)):
        if w and name in terms:
            total = total + w * terms[name](out) / k[name]
    return total


def make_terms(src: Sequence[np.ndarray], ref: np.ndarray, c: torch.Tensor | None = None,
               encode: Callable | None = None, proj: Callable | None = None,
               dirs: torch.Tensor | None = None, device=None, **style_kw) -> dict[str, Callable]:
    """The three closures for one input clip and reference, with everything that depends
    only on the input computed once. 'content' is left out unless c, encode and proj are given."""
    ref_t = to_tensor([ref], device)
    dirs = sw_dirs() if dirs is None else dirs
    tr = time_reference(src, device)
    terms = {"style": lambda out: d_style(out, ref_t, dirs, **style_kw),
             "time": lambda out: d_time(out, tr["flows"], tr["masks"], tr["src_ratio"])}
    if c is not None and encode is not None and proj is not None:
        terms["content"] = lambda out: d_content(out, c, encode, proj)
    return terms


def torch_projection(pca, device=None) -> Callable[[torch.Tensor], torch.Tensor]:
    """Pi as a differentiable torch function: (z - mu) @ U / scale."""
    mu = torch.from_numpy(pca.mu).to(device)
    U = torch.from_numpy(pca.U).to(device)
    scale = float(pca.scale)
    return lambda z: (z.float() - mu) @ U / scale
