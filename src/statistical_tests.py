"""Pesaran-Timmermann, Holm, Diebold-Mariano (HLN) and Clark-West tests.

PT (1992, JBES 10(4):461-465):
    P = hit rate, Py/Px = shares of realised/predicted ups,
    P* = Py Px + (1-Py)(1-Px),  V(P) = P*(1-P*)/n,
    V(P*) = (2Py-1)^2 Px(1-Px)/n + (2Px-1)^2 Py(1-Py)/n + 4 Py Px (1-Py)(1-Px)/n^2,
    S = (P - P*)/sqrt(V(P)-V(P*)) ~ N(0,1) under independence.
    Undefined (returned as NaN with defined=False) if Px or Py is 0 or 1 or the
    variance difference is not positive.
DM (1995) with the Harvey-Leybourne-Newbold (1997) correction. At h = 1 the
variance of the loss differential is its sample variance; at h > 1 the long-run
variance is the Newey-West (1987) HAC estimator (Bartlett kernel) with lag
2(h-1), i.e. twice the overlap order, because the Bartlett weights would
otherwise shrink the h-1 autocovariances that overlap creates. `hac_lag`
overrides the lag for sensitivity checks.
Clark-West (2007) for nested models (random walk nested in the model):
    f_t = e_rw^2 - (e_m^2 - (yhat_rw - yhat_m)^2), one-sided test of mean f > 0,
    with a Newey-West HAC standard error using the same lag rule.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def pesaran_timmermann(x_up, y_up) -> dict:
    x = np.asarray(x_up, float)
    y = np.asarray(y_up, float)
    n = len(x)
    out = {"n": n, "hit_rate": np.nan, "P_star": np.nan, "Px": np.nan, "Py": np.nan,
           "pt_stat": np.nan, "p_two_sided": np.nan, "p_one_sided": np.nan, "defined": False}
    if n == 0:
        return out
    P = float(np.mean(x == y))
    Px, Py = float(x.mean()), float(y.mean())
    Ps = Py * Px + (1 - Py) * (1 - Px)
    vP = Ps * (1 - Ps) / n
    vPs = ((2 * Py - 1) ** 2 * Px * (1 - Px) / n + (2 * Px - 1) ** 2 * Py * (1 - Py) / n
           + 4 * Py * Px * (1 - Py) * (1 - Px) / n ** 2)
    out.update(hit_rate=P, P_star=Ps, Px=Px, Py=Py)
    d = vP - vPs
    if not (0 < Px < 1 and 0 < Py < 1) or d <= 0:
        return out
    S = (P - Ps) / np.sqrt(d)
    out.update(pt_stat=float(S), p_two_sided=float(2 * stats.norm.sf(abs(S))),
               p_one_sided=float(stats.norm.sf(S)), defined=True)
    return out


def holm(pvals):
    p = np.asarray(pvals, float)
    adj = np.full_like(p, np.nan)
    ok = np.where(np.isfinite(p))[0]
    if len(ok) == 0:
        return adj
    order = ok[np.argsort(p[ok], kind="mergesort")]
    m = len(order)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        adj[i] = run
    return adj


def _acov(d, k):
    n = len(d)
    if k >= n:          # no pairs at this lag (series shorter than the HAC lag)
        return 0.0
    dm = d - d.mean()
    return float(np.sum(dm[k:] * dm[: n - k]) / n)


def long_run_var(d, lag, kernel="rect"):
    g0 = _acov(d, 0)
    s = g0
    for k in range(1, lag + 1):
        w = 1.0 if kernel == "rect" else 1 - k / (lag + 1)
        s += 2 * w * _acov(d, k)
    return s


def nw_lag(h: int) -> int:
    return 2 * (h - 1)


def diebold_mariano(e1, e2, h: int = 1, power: int = 2, hac_lag: int | None = None) -> dict:
    """Negative statistic => forecast 1 more accurate. Two-sided p from t(n-1)."""
    d = np.abs(np.asarray(e1, float)) ** power - np.abs(np.asarray(e2, float)) ** power
    n = len(d)
    out = {"n": n, "mean_loss_diff": float(d.mean()) if n else np.nan, "dm_stat": np.nan,
           "p_value": np.nan, "lrv_kernel": None}
    if n < 3:
        return out
    lag = nw_lag(h) if hac_lag is None else hac_lag
    v = long_run_var(d, lag, "bartlett")
    kern = f"newey-west, lag {lag}" if lag else "none (h = 1)"
    if v <= 0:
        return out
    dm = d.mean() / np.sqrt(v / n)
    k = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * k
    out.update(dm_stat=float(stat), p_value=float(2 * stats.t.sf(abs(stat), df=n - 1)),
               lrv_kernel=kern)
    return out


def clark_west(y, yhat_rw, yhat_m, h: int = 1, hac_lag: int | None = None) -> dict:
    """H0: equal MSPE (nested); H1: larger model better. One-sided p-value."""
    y, a, b = (np.asarray(v, float) for v in (y, yhat_rw, yhat_m))
    f = (y - a) ** 2 - ((y - b) ** 2 - (a - b) ** 2)
    n = len(f)
    v = long_run_var(f, nw_lag(h) if hac_lag is None else hac_lag, "bartlett")
    if n < 3 or v <= 0:
        return {"n": n, "cw_stat": np.nan, "p_one_sided": np.nan}
    s = f.mean() / np.sqrt(v / n)
    return {"n": n, "cw_stat": float(s), "p_one_sided": float(stats.norm.sf(s))}


def chi2_independence_p(x_up, y_up) -> float:
    """Asymptotically equivalent check for PT (2x2 Pearson chi-square, no correction)."""
    x = np.asarray(x_up, int)
    y = np.asarray(y_up, int)
    tab = np.array([[np.sum((x == i) & (y == j)) for j in (0, 1)] for i in (0, 1)])
    if (tab.sum(0) == 0).any() or (tab.sum(1) == 0).any():
        return np.nan
    return float(stats.chi2_contingency(tab, correction=False)[1])


def two_proportion_z(k1, n1, k2, n2) -> dict:
    p1, p2 = k1 / n1, k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    z = (p1 - p2) / se if se > 0 else np.nan
    return {"z": float(z), "p_two_sided": float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan}
