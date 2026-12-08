import itertools

import numpy as np
import pytest
from conftest import moving_clip, scene

from wdm.baseline import GRID, classical_baseline, score
from wdm.cache import accumulate_tokens, load_sample, load_test_case, write_cache, write_test_set
from wdm.encoder import expected_tokens
from wdm.filters import STRIP_RANGES
from wdm.flow import rel_warp
from wdm.metrics import known_answer_scores
from wdm.pairs import (TEST_ALPHA, FilterCase, TrainClip, answer_alpha, art_pan, iter_test_c, iter_training_clips,
                       make_clip_a, make_clip_b1, make_clip_b2, make_test_c)
from wdm.pca import PCA, PCAAccumulator
from wdm.video import IMAGE_EXTS, VIDEO_EXTS, list_files, read_video


# ---------- training clips: every clip is its own target ----------

def _strip_in_range(clip: TrainClip) -> bool:
    return all(lo <= clip.strip[k] <= hi for k, (lo, hi) in STRIP_RANGES.items())


def test_art_pan_is_a_smooth_move():
    frames = art_pan(scene(700), np.random.default_rng(0), T=8)
    assert len(frames) == 8 and all(f.shape == (256, 256, 3) for f in frames)
    steps = [np.abs(a.astype(float) - b).mean() for a, b in zip(frames, frames[1:])]
    assert max(steps) < 40          # neighbouring frames are close: a camera move, not cuts


def test_clip_a_needs_a_far_frame(clip):
    rng = np.random.default_rng(0)
    assert make_clip_a(clip, fps=30, start=0, rng=rng) is None      # 8 frames, nothing 3 s away
    long = clip * 20                                                # 160 frames
    a = make_clip_a(long, fps=10, start=0, rng=rng)
    assert a.kind == "A" and len(a.frames) == 8 and a.ref.shape == (256, 256, 3)
    assert _strip_in_range(a)


def test_clip_b1_and_b2(clip):
    rng = np.random.default_rng(0)
    b1 = make_clip_b1(scene(700), rng)
    assert b1.kind == "B1" and len(b1.frames) == 8 and _strip_in_range(b1)
    # a sub-pixel pan: on an integer pan the source's own warp error is almost 0, so any
    # interpolation in the painting would dominate the ratio
    src = moving_clip(dx=1.5, dy=0.5)
    b2 = make_clip_b2(scene(700, seed=2), src, rng)
    assert b2.kind == "B2" and len(b2.frames) == 8 and b2.ref.shape == (256, 256, 3)
    assert rel_warp(b2.frames, src) < 1.3                           # it moves the way the clip moves
    assert not np.array_equal(b2.frames[0], src[0])                 # but it shows the painting
    assert b1.strip != b2.strip                                     # one strip draw per clip


def test_iter_training_clips_reads_files(data_dirs):
    vids, paints = data_dirs
    videos, paintings = list_files(vids, VIDEO_EXTS), list_files(paints, IMAGE_EXTS)
    frames, fps = read_video(videos[0])
    assert len(frames) == 60 and fps == pytest.approx(10)
    clips = list(itertools.islice(iter_training_clips(videos, paintings, np.random.default_rng(0)), 40))
    assert {c.kind for c in clips} == {"A", "B1", "B2"}
    assert all(isinstance(c, TrainClip) and len(c.frames) == 8 for c in clips)
    with pytest.raises(ValueError):
        next(iter_training_clips(videos, [], np.random.default_rng(0)))          # B needs paintings


def test_iter_training_clips_falls_back_to_b2_on_short_videos(data_dirs):
    vids, paints = data_dirs
    videos, paintings = list_files(vids, VIDEO_EXTS), list_files(paints, IMAGE_EXTS)
    # max_frames=20 at 10 fps: no frame is 3 s away, so type A is impossible
    clips = list(itertools.islice(iter_training_clips(videos, paintings, np.random.default_rng(0),
                                                      mix=(1, 0, 0), max_frames=20), 6))
    assert {c.kind for c in clips} == {"B2"}
    with pytest.raises(ValueError, match="no usable clips"):
        next(iter_training_clips(videos, [], np.random.default_rng(0), mix=(1, 0, 0), max_frames=20))


# ---------- the filter test set: known answers, never trained on ----------

def test_make_test_c_gives_a_steady_known_answer():
    clip = moving_clip(dx=1.5, dy=0.5)
    rng = np.random.default_rng(3)
    c = make_test_c(clip, scene(256, seed=3), scene(300, seed=4), rng, names=["oil"])
    assert isinstance(c, FilterCase) and c.filter == "oil" and c.meta["alpha"] == TEST_ALPHA["oil"] == 0.2
    assert len(c.answer) == 8 and c.ref.shape == (256, 256, 3)
    assert not np.array_equal(c.answer[0], c.source[0])
    assert answer_alpha("pencil") == 0.4 and answer_alpha("edge") == 0.5
    plain = make_test_c(clip, scene(256, seed=3), None, np.random.default_rng(3), names=["oil"])
    raw_oil = [__import__("cv2").xphoto.oilPainting(f, plain.meta["params"]["size"], plain.meta["params"]["ratio"])
               for f in clip]
    assert rel_warp(plain.answer, clip) < rel_warp(raw_oil, clip)    # stabilized beats frame by frame


def test_iter_test_c_uses_other_videos_for_the_reference(data_dirs):
    vids, paints = data_dirs
    videos, paintings = list_files(vids, VIDEO_EXTS), list_files(paints, IMAGE_EXTS)
    cases = list(itertools.islice(iter_test_c(videos, paintings, np.random.default_rng(0)), 4))
    assert all(isinstance(c, FilterCase) and c.meta["recoloured"] for c in cases)
    with pytest.raises(ValueError):
        next(iter_test_c(videos[:1], paintings, np.random.default_rng(0)))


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


def test_known_answer_scores(clip):
    from wdm.filters import make_filter
    f = make_filter("xdog", {"sigma": 0.8, "p": 20, "eps": 0.5})
    answer = [f(x) for x in clip]
    same = known_answer_scores(answer, answer)
    assert same["answer_gabor"] == pytest.approx(0, abs=1e-9) and same["answer_lab_swd"] < 0.5
    other = known_answer_scores(clip, answer)
    assert other["answer_gabor"] > 0.01 and other["answer_lab_swd"] > 5 * same["answer_lab_swd"]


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
    acc = accumulate_tokens(enc, iter_training_clips(videos, paintings, np.random.default_rng(0)), n_clips=6)
    assert acc.n == 6 * 2 * expected_tokens(8)
    pca = acc.fit(3)
    n = write_cache(enc, pca, iter_training_clips(videos, paintings, np.random.default_rng(1)), 5,
                    tmp_path / "cache")
    assert n == 5
    files = sorted((tmp_path / "cache").glob("*.npz"))
    sample = load_sample(files[0])
    assert sample["c"].shape == sample["s"].shape == (1024, 3)
    assert len(sample["frames"]) == 8 and sample["ref"].shape == (256, 256, 3)
    assert sample["kind"] in {"A", "B1", "B2"} and set(sample["strip"]) == set(STRIP_RANGES)
    assert not np.allclose(sample["c"], sample["s"])           # content tokens come from the stripped clip


def test_test_set_round_trip_and_separation(data_dirs, tmp_path):
    vids, paints = data_dirs
    videos, paintings = list_files(vids, VIDEO_EXTS), list_files(paints, IMAGE_EXTS)
    cases = list(itertools.islice(iter_test_c(videos, paintings, np.random.default_rng(0)), 3))
    with pytest.raises(TypeError):
        write_cache(FakeEncoder(), None, iter(cases), 3, tmp_path / "train")     # never in the training cache
    assert write_test_set(iter(cases), 3, tmp_path / "test_c") == 3              # pixels only, no torch
    back = load_test_case(sorted((tmp_path / "test_c").glob("*.npz"))[0])
    assert all(np.array_equal(a, b) for a, b in zip(back["answer"], cases[0].answer))     # lossless
    assert back["filter"] == cases[0].filter and "c" not in back
    acc = PCAAccumulator(768)
    acc.add(np.random.default_rng(0).normal(size=(2000, 768)))
    write_test_set(iter(cases), 2, tmp_path / "test_tok", FakeEncoder(), acc.fit(3))
    tok = load_test_case(sorted((tmp_path / "test_tok").glob("*.npz"))[0])
    assert tok["c"].shape == tok["s"].shape == (1024, 3)
