"""The classical baseline: the bar the model has to beat in Phase 4.

For a source clip and a style reference:
1. Try a fixed grid of (filter, parameters) on the first frame; keep the one whose
   Gabor texture statistics are closest to the reference's ("no filter" competes too).
2. Apply it to every frame.
3. Lock the palette to the reference with one MKL map for the whole clip.
"""

from collections.abc import Sequence

import numpy as np

from .color import lab_px, palette_lock
from .filters import make_filter
from .flow import rel_warp, source_flows
from .metrics import clip_content_scores, gabor_distance, gabor_stats, swd

# A fixed, deterministic grid: about 30 settings across the 7 filters.
GRID: list[tuple[str, dict]] = (
    [("none", {})]
    + [("stylize", {"sigma_s": s, "sigma_r": r}) for s in (30, 90) for r in (0.25, 0.5)]
    + [("edge", {"sigma_s": s, "sigma_r": r}) for s in (30, 90) for r in (0.25, 0.5)]
    + [("pencil", {"sigma_s": s, "sigma_r": 0.08, "shade": sh}) for s in (30, 70) for sh in (0.02, 0.05)]
    + [("oil", {"size": sz, "ratio": r}) for sz in (4, 7) for r in (1, 3)]
    + [("kuwahara", {"r": r}) for r in (2, 4, 6)]
    + [("xdog", {"sigma": s, "p": p, "eps": e}) for s, p, e in ((0.8, 20, 0.5), (1.2, 30, 0.4), (0.7, 15, 0.6))]
    + [("poster", {"k": k}) for k in (4, 6, 10)]
)


def _apply(name: str, params: dict, clip: Sequence[np.ndarray]):
    """The grid entry as a frame -> frame function; "none" leaves frames unchanged."""
    if name == "none":
        return lambda f: f
    return make_filter(name, params, clip)


def classical_baseline(source: Sequence[np.ndarray], ref: np.ndarray,
                       grid: list[tuple[str, dict]] = GRID) -> tuple[list[np.ndarray], tuple[str, dict]]:
    """Returns (stylized frames, chosen (filter, params))."""
    g_ref = gabor_stats(ref)
    best, best_d = None, np.inf
    for name, params in grid:
        f = _apply(name, params, source)
        d = float(np.linalg.norm(gabor_stats(f(source[0])) - g_ref))
        if d < best_d:
            best, best_d = (name, params), d
    f = _apply(*best, source)
    out = palette_lock([f(fr) for fr in source], ref)
    return out, best


def score(out: Sequence[np.ndarray], src: Sequence[np.ndarray], ref: np.ndarray) -> dict:
    """Every Phase 1 metric for one stylized clip. The source's flows are computed once
    and shared by both flicker scores."""
    out, src = list(out), list(src)
    ref_lab = lab_px(ref)
    ssim_l, edge_f1 = clip_content_scores(out, src)
    scores = {
        "lab_swd": float(np.mean([swd(lab_px(f), ref_lab) for f in out])),
        "gabor_dist": gabor_distance(out, ref),
        "ssim_l": ssim_l,
        "edge_f1": edge_f1,
    }
    flows = source_flows(src)
    scores["rel_warp"] = rel_warp(out, src, flows=flows)          # contrast-normalized
    scores["rel_warp_raw"] = rel_warp(out, src, normalize=False, flows=flows)
    return scores
