"""Auto-ARIMA (pmdarima), manuscript Section 3.3.1.

Fitted to log-prices. Order chosen once on the initial training window
(stepwise AIC search, KPSS-selected d <= 2, p,q <= 5, non-seasonal). At every
forecast origin the 1..21-step forecasts are produced *before* the new
observation is passed to ARIMA.update() (coefficients re-estimated on the
expanding window, warm-started from the current estimates). One pass therefore
yields the 1-, 5- and 21-day forecasts from the same information set.
Warnings and failed updates are counted, not hidden.
"""
from __future__ import annotations

import time
import warnings

import numpy as np


def _auto(y, cfg, seed):
    import pmdarima as pm
    return pm.auto_arima(y, start_p=cfg.start_p, start_q=cfg.start_q, max_p=cfg.max_p,
                         max_q=cfg.max_q, d=None, max_d=cfg.max_d, test=cfg.test,
                         seasonal=False, m=1, stepwise=cfg.stepwise,
                         information_criterion=cfg.information_criterion,
                         suppress_warnings=True, error_action="ignore", trace=False,
                         random_state=seed)


def run(split, cfg, seed=42, horizons=(1, 5, 21), log=print, max_origins=None):
    l = split.logp
    H = max(horizons)
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as w0:
        warnings.simplefilter("always")
        model = _auto(l[: split.n_train], cfg, seed)
    fit_time = time.perf_counter() - t0
    order = model.order
    info = {"order": str(order), "p": order[0], "d": order[1], "q": order[2],
            "with_intercept": bool(getattr(model, "with_intercept", False)),
            "aic_train": float(model.aic()), "n_train": int(split.n_train),
            "initial_fit_warnings": len(w0), "initial_fit_time_s": fit_time}
    origins = split.origins(1)
    if max_origins:
        origins = origins[:max_origins]
    fc = np.full((len(origins), H), np.nan)          # log-price forecasts l[t+1..t+H]
    n_warn = n_fail = 0
    upd_times = []
    t1 = time.perf_counter()
    for i, t in enumerate(origins):
        # model has seen l[0..t]
        fc[i] = np.asarray(model.predict(n_periods=H), dtype=float)
        if t + 1 < split.n:
            ts = time.perf_counter()
            with warnings.catch_warnings(record=True) as ww:
                warnings.simplefilter("always")
                try:
                    model.update([l[t + 1]], maxiter=cfg.update_maxiter)
                except Exception as e:     # keep the previous coefficients, record failure
                    n_fail += 1
                    log(f"    ARIMA update failed at origin {t}: {e}")
            n_warn += sum(1 for x in ww if "Converg" in type(x.message).__name__
                          or "converge" in str(x.message).lower())
            upd_times.append(time.perf_counter() - ts)
    info.update(walk_forward_time_s=time.perf_counter() - t1, n_updates=len(upd_times),
                mean_update_time_s=float(np.mean(upd_times)) if upd_times else np.nan,
                convergence_warnings=int(n_warn), failed_updates=int(n_fail),
                final_params=str(np.round(model.params(), 6).tolist()))
    out = {}
    for h in horizons:
        oh = split.origins(h)
        oh = oh[oh <= origins[-1]]
        idx = np.searchsorted(origins, oh)
        out[h] = (oh, fc[idx, h - 1] - l[oh])          # predicted cumulative log-return
    return out, info, model


def latency(model, n=1000):
    t = time.perf_counter()
    for _ in range(n):
        np.asarray(model.predict(n_periods=1))
    return time.perf_counter() - t
