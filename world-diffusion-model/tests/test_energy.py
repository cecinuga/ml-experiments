"""The energy terms of guided sampling: torch twins against their NumPy originals,
the terms' behaviour, and their gradients. Skipped where torch isn't installed."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from conftest import moving_clip, scene  # noqa: E402

from wdm.color import lab_px  # noqa: E402
from wdm.energy import (d_content, d_style, d_time, energy, gabor_t, grad_energy_t, lab_t,  # noqa: E402
                        make_terms, strip_t, sw_dirs, time_reference, to_tensor, torch_projection, warp_t)
from wdm.filters import strip  # noqa: E402
from wdm.flow import flow, rel_warp, source_flows, warp, warp_stats  # noqa: E402
from wdm.metrics import gabor_stats  # noqa: E402
from wdm.pca import PCAAccumulator  # noqa: E402

F64 = torch.float64


def noisy(src, sigma=8.0):
    return [np.clip(f + np.random.default_rng(t).normal(0, sigma, f.shape), 0, 255).astype(np.uint8)
            for t, f in enumerate(src)]


class FakeEncoderT:
    """Differentiable stand-in for V-JEPA: tubelet x patch means through a fixed matrix."""

    def __init__(self):
        self.W = torch.randn(3, 768, generator=torch.Generator().manual_seed(0), dtype=F64)

    def __call__(self, x):                                  # [B, 3, T, H, W] -> [B, N, 768]
        B, C, T, H, W = x.shape
        t = x.reshape(B, C, T // 2, 2, H // 16, 16, W // 16, 16).mean((3, 5, 7))
        return t.permute(0, 2, 3, 4, 1).reshape(B, -1, C) @ self.W.to(x)


# ---------- twins ----------

def test_strip_t_matches_strip(clip):
    got = strip_t(to_tensor(clip[:2]))[:, 0].numpy() * 255
    want = np.stack([strip(f)[..., 0] for f in clip[:2]]).astype(np.float32)
    assert np.abs(got - want).max() < 1.5          # strip rounds to uint8 twice


def test_lab_t_matches_opencv():
    img = scene(64, seed=3)
    got = lab_t(to_tensor([img]))[0].permute(1, 2, 0).reshape(-1, 3).numpy()
    assert np.abs(got - lab_px(img)).max() < 0.6


def test_gabor_t_matches_gabor_stats(clip):
    got = gabor_t(to_tensor(clip[:3])).numpy()
    want = np.mean([gabor_stats(f) for f in clip[:3]], 0)
    assert np.allclose(got, want, rtol=0.02, atol=2e-3)


def test_warp_t_matches_warp(clip):
    fl = flow(clip[1], clip[0])
    got = warp_t(to_tensor([clip[0]])[0], torch.from_numpy(fl)).permute(1, 2, 0).numpy() * 255
    want = warp(clip[0].astype(np.float32), fl)
    assert np.abs(got - want)[24:-24, 24:-24].mean() < 0.5


def test_grad_energy_t_matches_warp_stats(clip):
    fl = source_flows(clip)
    _, g = warp_stats(clip, clip, fl)
    masks = torch.from_numpy(np.stack([m for _, m in fl]))
    assert grad_energy_t(to_tensor(clip, dtype=F64), masks).item() * 255 ** 2 == pytest.approx(g, rel=1e-4)


def test_torch_projection_matches_pca():
    rng = np.random.default_rng(0)
    acc = PCAAccumulator(768)
    acc.add(rng.normal(size=(2000, 768)))
    pca = acc.fit(8)
    z = rng.normal(size=(5, 768)).astype(np.float32)
    assert np.allclose(torch_projection(pca)(torch.from_numpy(z)).numpy(), pca.project(z), atol=1e-4)


# ---------- the three terms ----------

def test_d_time_is_rel_warp_minus_one():
    src = moving_clip(dx=1.5, dy=0.5)
    tr = time_reference(src)
    nz = noisy(src)
    assert d_time(to_tensor(nz, dtype=F64), **tr).item() == pytest.approx(rel_warp(nz, src) - 1, rel=0.05)
    assert d_time(to_tensor(src, dtype=F64), **tr).item() == pytest.approx(0, abs=0.05)   # the input itself


def test_d_style_sliced_wasserstein_matches_numpy():
    a, b = scene(64, seed=1), scene(64, seed=2)
    dirs = sw_dirs()
    got = d_style(to_tensor([a], dtype=F64), to_tensor([b], dtype=F64), dirs, n=64 * 64, k_gabor=float("inf"))
    d = dirs.double().numpy()
    want = np.abs(np.sort(lab_px(a) @ d.T, 0) - np.sort(lab_px(b) @ d.T, 0)).mean()
    assert got.item() == pytest.approx(want, abs=0.3)


def test_d_style_is_small_on_the_reference_and_grows_with_change():
    ref = scene(128, seed=1)
    dirs, r = sw_dirs(), to_tensor([ref], dtype=F64)
    same = d_style(r.expand(4, -1, -1, -1), r, dirs).item()          # only pixel-subsampling noise
    swapped = d_style(r[:, [2, 1, 0]].expand(4, -1, -1, -1), r, dirs).item()
    soft = torch.nn.functional.avg_pool2d(r, 9, 1, 4, count_include_pad=False)   # same colours, no texture
    blurred = d_style(soft.expand(4, -1, -1, -1), r, dirs).item()
    assert same < 0.1 * swapped and same < 0.1 * blurred


def test_d_content_is_zero_on_the_input_and_has_gradients(clip):
    enc, proj = FakeEncoderT(), (lambda z: z[..., :16])
    x = to_tensor(clip, dtype=F64)
    c = proj(enc(strip_t(x).permute(1, 0, 2, 3)[None]))[0].detach()
    assert d_content(x, c, enc, proj).item() == pytest.approx(0, abs=1e-12)
    y = to_tensor(moving_clip(seed=1), dtype=F64).requires_grad_(True)
    v = d_content(y, c, enc, proj)
    v.backward()
    assert v.item() > 0 and bool(torch.isfinite(y.grad).all()) and y.grad.abs().max().item() > 0


def test_energy_mixes_the_terms_by_beta_and_gamma():
    terms = {"content": lambda o: torch.tensor(2.0), "style": lambda o: torch.tensor(3.0),
             "time": lambda o: torch.tensor(5.0)}
    x = torch.zeros(2, 3, 8, 8)
    assert energy(x, 0.0, 0.0, terms).item() == pytest.approx(2.0)          # content only
    assert energy(x, 1.0, 0.0, terms).item() == pytest.approx(3.0)          # style only
    assert energy(x, 0.5, 1.0, terms).item() == pytest.approx(2.5 + 5.0)
    assert energy(x, 1.0, 0.0, terms, k={"style": 3.0}).item() == pytest.approx(1.0)
    assert energy(x, 0.5, 0.0, {"style": terms["style"]}).item() == pytest.approx(1.5)   # no content term


def test_make_terms_on_a_real_clip():
    src = moving_clip(dx=1.5, dy=0.5)
    terms = make_terms(src, scene(256, seed=4))
    assert set(terms) == {"style", "time"}
    x = to_tensor(src)
    assert terms["time"](x).item() == pytest.approx(0, abs=0.05)
    assert terms["time"](to_tensor(noisy(src))).item() > 0.3
    assert torch.isfinite(terms["style"](x))


def test_energy_gradcheck_on_a_tiny_clip():
    src = [f[:48, :48].copy() for f in moving_clip(T=2, size=96, dx=1.5, dy=0.5)]
    gen = torch.Generator().manual_seed(0)
    x = (to_tensor(src, dtype=F64) + 0.03 * torch.randn(2, 3, 48, 48, generator=gen, dtype=F64))
    x = x.clamp(0.02, 0.98).requires_grad_(True)
    flows = time_reference(src)["flows"].double()
    masks = torch.ones(1, 48, 48, dtype=torch.bool)
    raw = (d_time(x.detach(), flows, masks, 1e-6).item() + 1) * 1e-6       # the ratio before the hinge
    enc, proj = FakeEncoderT(), (lambda z: z[..., :16])
    c = proj(enc(strip_t(to_tensor(src, dtype=F64)).permute(1, 0, 2, 3)[None]))[0]
    ref = to_tensor([scene(48, seed=2)], dtype=F64)
    terms = {"content": lambda o: d_content(o, c, enc, proj),
             "style": lambda o: d_style(o, ref, sw_dirs(16)),
             "time": lambda o: d_time(o, flows, masks, raw / 2)}           # hinge active: away from the kink
    assert torch.autograd.gradcheck(lambda o: energy(o, 0.5, 0.5, terms), (x,), eps=1e-6, atol=1e-5,
                                    rtol=1e-3, fast_mode=True)
