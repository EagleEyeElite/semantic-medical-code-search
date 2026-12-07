"""plots.fit_hits_curve: the smooth Hits@10-by-overlap curve and its 95% band."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("plots", Path(__file__).resolve().parents[1] / "scripts" / "plots.py")
plots = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plots)

WIDTH = 0.05
truth = lambda x: 1 / (1 + np.exp(-(10 * x - 4)))  # noqa: E731


def bins(per_bin, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(20):
        mid = i * WIDTH + WIDTH / 2
        hits = rng.binomial(per_bin, truth(mid))
        out.append({"lo": round(i * WIDTH, 4), "n": per_bin, "hits@10": hits / per_bin})
    return out


def test_the_curve_finds_a_known_logistic():
    x, p, lo, hi = plots.fit_hits_curve(bins(200), WIDTH)
    assert np.max(np.abs(p - truth(x))) < 0.06
    assert np.all(lo <= p) and np.all(p <= hi)


def test_the_band_is_a_95_percent_band():
    # Pointwise: at a fixed overlap, the true rate lies inside the band in about
    # 95 of 100 repetitions of the experiment (one draw says little -- along a
    # single curve the misses come in stretches).
    covered = []
    for seed in range(200):
        x, _, lo, hi = plots.fit_hits_curve(bins(100, seed), WIDTH, points=5)
        covered.append((lo <= truth(x)) & (truth(x) <= hi))
    rate = np.mean(covered, axis=0)
    assert np.all(rate > 0.88), rate


def test_more_queries_make_the_band_narrower():
    _, _, lo_few, hi_few = plots.fit_hits_curve(bins(20), WIDTH)
    _, _, lo_many, hi_many = plots.fit_hits_curve(bins(500), WIDTH)
    assert np.mean(hi_many - lo_many) < 0.5 * np.mean(hi_few - lo_few)


def test_a_panel_where_nearly_everything_is_a_hit_still_converges():
    near_one = [{"lo": round(i * WIDTH, 4), "n": 300, "hits@10": 1.0 if i > 3 else 0.9} for i in range(20)]
    x, p, lo, hi = plots.fit_hits_curve(near_one, WIDTH)
    assert np.all(np.isfinite(p)) and p.min() > 0.8 and p.max() <= 1.0


def test_too_little_to_fit_is_not_drawn():
    assert plots.fit_hits_curve(bins(2)[:3], WIDTH) is None
    assert plots.fit_hits_curve([{"lo": 0.1, "n": 5, "hits@10": 0.4}] * 6, WIDTH) is None
