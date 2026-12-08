import numpy as np
import pytest
from conftest import moving_clip, scene

from wdm.color import lab_px, mkl_apply, mkl_fit, palette_lock, to_float
from wdm.filters import FILTER_NAMES, kuwahara, make_filter, posterize, fit_palette, sample_filter, sample_params, strip
from wdm.flow import carry, flow, rel_warp, source_flows, stabilize, visible, warp, warp_error
from wdm.metrics import content_scores, gabor_distance, swd


# ---------- filters ----------

def test_strip_is_gray_and_blurred(clip):
    s = strip(clip[0])
    assert s.shape == clip[0].shape and s.dtype == np.uint8
    assert np.array_equal(s[..., 0], s[..., 1]) and np.array_equal(s[..., 1], s[..., 2])
    # blur removes high-frequency energy
    assert np.abs(np.diff(s[..., 0].astype(float), axis=1)).mean() < np.abs(
        np.diff(clip[0].mean(-1), axis=1)).mean()


@pytest.mark.parametrize("name", FILTER_NAMES)
def test_every_filter_runs(name, clip):
    f = make_filter(name, sample_params(name, np.random.default_rng(1)), clip)
    out = f(clip[0])
    assert out.shape == clip[0].shape and out.dtype == np.uint8


def test_kuwahara_keeps_flat_regions():
    img = np.full((64, 64, 3), 120, np.uint8)
    assert np.array_equal(kuwahara(img, 4), img)


def test_poster_uses_at_most_k_colours(clip):
    centers = fit_palette(clip, 5)
    out = posterize(clip[0], centers)
    assert len(np.unique(out.reshape(-1, 3), axis=0)) <= 5


def test_filter_choice_is_reproducible(clip):
    a = sample_filter(np.random.default_rng(7), clip)
    b = sample_filter(np.random.default_rng(7), clip)
    assert a[0] == b[0] and a[1] == b[1]
    assert np.array_equal(a[2](clip[0]), b[2](clip[0]))


# ---------- colour ----------

def test_mkl_matches_mean_and_covariance():
    src, ref = to_float(scene(seed=1)).reshape(-1, 3), to_float(scene(seed=2)[::-1] // 2).reshape(-1, 3)
    out = mkl_apply(src.reshape(-1, 1, 3), mkl_fit(src, ref)).reshape(-1, 3)
    # clipping to [0, 1] can move the statistics a little
    assert np.allclose(out.mean(0), ref.mean(0), atol=0.02)
    assert np.allclose(np.cov(out, rowvar=False), np.cov(ref, rowvar=False), atol=0.01)


def test_mkl_is_identity_on_itself():
    src = to_float(scene()).reshape(-1, 3)
    assert np.allclose(mkl_apply(src, mkl_fit(src, src)), src, atol=1e-4)


def test_palette_lock_adds_no_flicker(clip):
    locked = palette_lock(clip, scene(seed=5))
    assert len(locked) == len(clip)
    # one global pointwise map commutes with motion: steadiness stays about the same
    assert rel_warp(locked, clip) < 1.3


# ---------- flow ----------

def test_flow_recovers_a_translation():
    c = moving_clip(T=2, dx=3, dy=2)
    f = flow(c[0], c[1])[32:-32, 32:-32]
    # the camera pans by (+3, +2), so scene content moves by (-3, -2) on screen
    assert np.allclose(np.median(f.reshape(-1, 2), 0), [-3, -2], atol=0.3)


def test_warp_brings_next_frame_back(clip):
    f = flow(clip[0], clip[1])
    back = warp(clip[1], f)
    inner = (slice(16, -16), slice(16, -16))
    err_warped = np.abs(back[inner].astype(float) - clip[0][inner]).mean()
    err_raw = np.abs(clip[1][inner].astype(float) - clip[0][inner]).mean()
    assert err_warped < 0.5 * err_raw


def test_visible_mostly_true_for_a_pan(clip):
    f_ab, f_ba = flow(clip[0], clip[1]), flow(clip[1], clip[0])
    assert visible(f_ab, f_ba).mean() > 0.8


def test_rel_warp_is_one_on_the_source_and_high_on_flicker(clip):
    assert rel_warp(clip, clip) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    flicker = [np.clip(f.astype(int) + rng.integers(-40, 40), 0, 255).astype(np.uint8) for f in clip]
    assert rel_warp(flicker, clip) > 2.0


def test_rel_warp_ignores_contrast_but_catches_noise(clip):
    sharper = [np.clip((f.astype(float) - 128) * 2 + 128, 0, 255).astype(np.uint8) for f in clip]
    assert rel_warp(sharper, clip) < 1.25                     # steady, just more contrast
    assert rel_warp(sharper, clip, normalize=False) > 2.0     # the raw ratio would call it flicker
    rng = np.random.default_rng(1)
    noisy = [np.clip(f + rng.normal(0, 8, f.shape), 0, 255).astype(np.uint8) for f in clip]
    assert rel_warp(noisy, clip) > 3.0


def test_warp_error_uses_given_flows(clip):
    flows = source_flows(clip)
    assert warp_error(clip, clip, flows) == pytest.approx(warp_error(clip, clip))


# ---------- metrics ----------

def test_swd():
    a = lab_px(scene(seed=1))
    same = swd(a, a)                                   # only subsampling noise
    shifted = swd(a, a + np.array([20.0, 0, 0]))
    assert same < 1.5 and shifted > 5 * same


def test_content_scores_identical_and_filtered(clip):
    s, f1 = content_scores(clip[0], clip[0])
    assert s == pytest.approx(1.0) and f1 == pytest.approx(1.0)
    noisy = np.full_like(clip[0], 128)
    s2, f2 = content_scores(noisy, clip[0])
    assert s2 < 0.9 * s and f2 < 0.1


def test_gabor_distance(clip):
    assert gabor_distance([clip[0]], clip[0]) == pytest.approx(0.0, abs=1e-9)
    assert gabor_distance([clip[0]], make_filter("xdog", {"sigma": 1.0, "p": 20, "eps": 0.5})(clip[0])) > 0.01


def test_carried_clip_is_the_floor_and_per_frame_filtering_is_not():
    # Sub-pixel pan, so interpolation blur is part of the test.
    src = moving_clip(dx=1.5, dy=0.5)
    noisy = [np.clip(f + np.random.default_rng(t).normal(0, 8, f.shape), 0, 255).astype(np.uint8)
             for t, f in enumerate(src)]
    steady = carry(noisy[0], src)                # same noisy texture, moved with the scene
    assert rel_warp(steady, src) < 1.0           # steady content scores at or below the source
    assert rel_warp(noisy, src) > 2 * rel_warp(steady, src)  # same texture, redrawn each frame


def test_stabilize_removes_flicker_and_leaves_steady_content_alone():
    src = moving_clip(dx=1.5, dy=0.5)
    noisy = [np.clip(f + np.random.default_rng(t).normal(0, 8, f.shape), 0, 255).astype(np.uint8)
             for t, f in enumerate(src)]
    assert stabilize(noisy, src, 1.0) == noisy                       # alpha 1 = off
    assert rel_warp(stabilize(noisy, src, 0.5), src) < 0.7 * rel_warp(noisy, src)
    steady = carry(noisy[0], src)                                    # nothing to remove here
    out = stabilize(steady, src, 0.5)
    diff = np.mean([np.abs(a.astype(float) - b)[16:-16, 16:-16].mean() for a, b in zip(out, steady)])
    assert diff < 2.0                                                # grey levels, out of 255
