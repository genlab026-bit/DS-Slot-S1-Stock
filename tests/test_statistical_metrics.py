import numpy as np

from src.statistical_tests import (
    chi2_independence_p,
    clark_west,
    diebold_mariano,
    holm,
    pesaran_timmermann,
)


def pt_independent(x, y):
    """Independent re-implementation following the 2x2-table form (rugarch DACTest logic)."""
    n = len(x)
    pyz = np.mean(y)
    px = np.mean(x)
    p = np.mean(x == y)
    pstar = pyz * px + (1 - pyz) * (1 - px)
    vp = pstar * (1 - pstar) / n
    vps = ((2 * pyz - 1) ** 2 * px * (1 - px) + (2 * px - 1) ** 2 * pyz * (1 - pyz)) / n \
        + 4 * pyz * px * (1 - pyz) * (1 - px) / n ** 2
    return (p - pstar) / np.sqrt(vp - vps)


def test_pt_hand_example():
    x = np.array([1, 1, 0, 1, 0, 1, 1, 0, 0, 1])
    y = np.array([1, 0, 0, 1, 0, 1, 1, 1, 0, 1])
    r = pesaran_timmermann(x, y)
    assert np.isclose(r["pt_stat"], pt_independent(x, y))
    assert r["hit_rate"] == 0.8


def test_pt_matches_chi2_asymptotically():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 5000)
    x = np.where(rng.random(5000) < 0.55, y, 1 - y)
    r = pesaran_timmermann(x, y)
    assert abs(r["p_two_sided"] - chi2_independence_p(x, y)) < 0.02


def test_pt_degenerate():
    y = np.array([0, 1, 1, 0])
    assert not pesaran_timmermann(np.ones(4), y)["defined"]
    assert np.isnan(pesaran_timmermann(np.zeros(4), y)["p_two_sided"])


def test_pt_size_under_null():
    rng = np.random.default_rng(7)
    rej = 0
    for _ in range(2000):
        y = rng.random(500) < 0.54
        x = rng.random(500) < 0.7
        rej += pesaran_timmermann(x, y)["p_two_sided"] < 0.05
    assert 0.03 < rej / 2000 < 0.07


def test_holm():
    p = np.array([0.01, 0.04, 0.03, 0.005, np.nan])
    adj = holm(p)
    np.testing.assert_allclose(adj[:4], [0.03, 0.06, 0.06, 0.02])
    assert np.isnan(adj[4])


def test_dm_hln_h1():
    rng = np.random.default_rng(3)
    e1, e2 = rng.normal(0, 1, 300), rng.normal(0, 1.3, 300)
    r = diebold_mariano(e1, e2, 1)
    d = e1 ** 2 - e2 ** 2
    dm = d.mean() / np.sqrt(np.var(d) / 300)
    assert np.isclose(r["dm_stat"], dm * np.sqrt((300 + 1 - 2) / 300))
    assert r["dm_stat"] < 0


def test_clark_west_detects_signal():
    rng = np.random.default_rng(5)
    f = rng.normal(0, 1, 2000)
    y = 0.3 * f + rng.normal(0, 1, 2000)
    assert clark_west(y, np.zeros(2000), 0.3 * f)["p_one_sided"] < 0.01


def test_dm_short_series_longer_than_hac_lag():
    """h = 21 gives a Newey-West lag of 40; a 29-forecast series must not crash."""
    rng = np.random.default_rng(0)
    e1, e2 = rng.normal(size=29), rng.normal(size=29)
    r = diebold_mariano(e1, e2, h=21)
    assert r["n"] == 29
    assert np.isnan(r["dm_stat"]) or np.isfinite(r["dm_stat"])
