import itertools

import numpy as np
import pytest
from conftest import scene

from wdm.baseline import GRID, classical_baseline, score
from wdm.cache import accumulate_tokens, load_sample, write_cache
from wdm.encoder import expected_tokens
from wdm.pairs import art_pan, iter_pairs, make_pair_a, make_pair_b, make_pair_c
from wdm.pca import PCA, PCAAccumulator
from wdm.video import IMAGE_EXTS, VIDEO_EXTS, list_files, read_video


# ---------- pairs ----------

def test_art_pan_is_a_smooth_move():
    frames = art_pan(scene(700), np.random.default_rng(0), T=8)
    assert len(frames) == 8 and all(f.shape == (256, 256, 3) for f in frames)
    steps = [np.abs(a.astype(float) - b).mean() for a, b in zip(frames, frames[1:])]
    assert max(steps) < 40          # neighbouring frames are close: a camera move, not cuts


def test_pair_a_needs_a_far_frame(clip):
    rng = np.random.default_rng(0)
    assert make_pair_a(clip, fps=30, start=0, rng=rng) is None      # 8 frames, nothing 3 s away
    long = clip * 20                                                # 160 frames
    p = make_pair_a(long, fps=10, start=0, rng=rng)
    assert p.kind == "A" and p.target == p.source and p.ref.shape == (256, 256, 3)


def test_pair_b_and_c(clip):
    rng = np.random.default_rng(0)
    b = make_pair_b(scene(700), rng)
    assert b.kind == "B" and len(b.target) == 8
    c = make_pair_c(clip, scene(256, seed=3), rng, palette_img=scene(300, seed=4))
    assert c.kind == "C" and len(c.target) == 8 and c.meta["filter"]
    assert not np.array_equal(c.target[0], c.source[0])


def test_iter_pairs_reads_files(data_dirs):
    vids, paints = data_dirs
    videos, paintings = list_files(vids, VIDEO_EXTS), list_files(paints, IMAGE_EXTS)
    frames, fps = read_video(videos[0])
    assert len(frames) == 60 and fps == pytest.approx(10)
    pairs = list(itertools.islice(iter_pairs(videos, paintings, np.random.default_rng(0)), 30))
    assert {p.kind for p in pairs} == {"A", "B", "C"}
    assert all(len(p.source) == len(p.target) == 8 for p in pairs)


# ---------- PCA ----------

def test_pca_on_low_rank_tokens():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(20000, 40)) @ rng.normal(size=(40, 768)) + 0.01 * rng.normal(size=(20000, 768))
    acc = PCAAccumulator()
    for chunk in np.array_split(z, 7):
        acc.add(chunk)
    pca = acc.fit(48)
    assert pca.kept() > 0.999 and pca.kept(10) < pca.kept(40)
    p = pca.project(z)
    assert p.shape == (20000, 48)
    assert (p ** 2).mean() == pytest.approx(1.0, rel=0.01)              # unit average variance
    # orthogonal projection: reconstruction error = sum of dropped eigenvalues
    err = ((pca.unproject(p) - z) ** 2).sum(1).mean()
    assert err == pytest.approx(pca.eigvals[48:].sum(), rel=0.05)


def test_pca_save_load(tmp_path):
    rng = np.random.default_rng(1)
    acc = PCAAccumulator(16)
    acc.add(rng.normal(size=(500, 16)))
    pca = acc.fit(4)
    pca.save(tmp_path / "pca.npz")
    back = PCA.load(tmp_path / "pca.npz")
    x = rng.normal(size=(3, 16))
    assert np.allclose(back.project(x), pca.project(x))


# ---------- baseline ----------

def test_baseline_picks_the_filter_and_palette(clip):
    from wdm.filters import make_filter
    ref = make_filter("xdog", {"sigma": 0.8, "p": 20, "eps": 0.5})(scene(256, seed=9))
    out, (name, _) = classical_baseline(clip, ref)
    assert len(out) == len(clip) and name in {g[0] for g in GRID}
    s = score(out, clip, ref)
    assert set(s) == {"lab_swd", "gabor_dist", "ssim_l", "edge_f1", "rel_warp", "rel_warp_raw"}
    control = score(clip, clip, ref)
    assert s["lab_swd"] < control["lab_swd"]          # the palette lock moved colour toward the reference


# ---------- cache ----------

class FakeEncoder:
    """Stands in for V-JEPA: deterministic 768-dim tokens with the right shape."""

    def __init__(self):
        self.W = np.random.default_rng(0).normal(size=(3, 768)).astype(np.float32)

    def __call__(self, clips):
        out = []
        for c in clips:
            x = np.stack(c).astype(np.float32) / 255                   # (T, H, W, 3)
            T = len(c)
            tub = x.reshape(T // 2, 2, 16, 16, 16, 16, 3).mean((1, 3, 5))   # (T/2, 16, 16, 3)
            out.append(tub.reshape(-1, 3) @ self.W)
        return np.stack(out)


def test_cache_round_trip(data_dirs, tmp_path):
    vids, paints = data_dirs
    videos, paintings = list_files(vids, VIDEO_EXTS), list_files(paints, IMAGE_EXTS)
    enc = FakeEncoder()
    acc = accumulate_tokens(enc, iter_pairs(videos, paintings, np.random.default_rng(0)), n_pairs=6)
    assert acc.n == 6 * 2 * expected_tokens(8)
    pca = acc.fit(3)
    n = write_cache(enc, pca, iter_pairs(videos, paintings, np.random.default_rng(1)), 5, tmp_path / "cache")
    assert n == 5
    files = sorted((tmp_path / "cache").glob("*.npz"))
    sample = load_sample(files[0])
    assert sample["c"].shape == sample["s"].shape == (1024, 3)
    assert len(sample["target"]) == 8 and sample["ref"].shape == (256, 256, 3)
    assert sample["kind"] in {"A", "B", "C"}
