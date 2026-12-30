"""Prophet (Appendix C): default (A) and reconfigured (B) configurations.

Fitted to log-prices with ds = actual trading dates. Refitted every 5 test
origins on the expanding window (rows 0..t only); the model fitted at origin t
forecasts the target dates of origins t, t+1, ..., t+4 (each target date is a
trading date that is known in advance from the exchange calendar; its price is
not). The 80 % predictive interval is kept for a Gaussian-approximation CRPS.

Daily seasonality: with one observation per trading day stamped 00:00 the
24-hour Fourier terms equal sin(2*pi*j)=0 / cos(2*pi*j)=1 at every timestamp,
i.e. a constant absorbed by the trend offset (checked numerically in
`daily_seasonality_check`).
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

for _n in ("prophet", "cmdstanpy"):
    logging.getLogger(_n).setLevel(logging.ERROR)


def _new(cfg):
    from prophet import Prophet
    return Prophet(growth=cfg.growth, daily_seasonality=cfg.daily_seasonality,
                   weekly_seasonality=cfg.weekly_seasonality,
                   yearly_seasonality=cfg.yearly_seasonality,
                   changepoint_prior_scale=cfg.changepoint_prior_scale,
                   seasonality_prior_scale=cfg.seasonality_prior_scale,
                   n_changepoints=cfg.n_changepoints, interval_width=cfg.interval_width,
                   holidays=None)


def _fit(df, cfg, seed):
    for n in ("prophet", "cmdstanpy"):
        logging.getLogger(n).setLevel(logging.ERROR)
    np.random.seed(seed)
    m = _new(cfg)
    try:
        m.fit(df, seed=seed)
    except TypeError:
        m = _new(cfg)
        m.fit(df)
    return m


def run(split, cfg, seed=42, log=print, max_origins=None):
    df_all = pd.DataFrame({"ds": split.dates, "y": split.logp})
    origins = split.origins(1)
    if max_origins:
        origins = origins[:max_origins]
    yhat = np.empty(len(origins))
    lo = np.empty(len(origins))
    hi = np.empty(len(origins))
    flags = np.zeros(len(origins), int)
    fit_times = []
    first = None
    t0 = time.perf_counter()
    for s in range(0, len(origins), cfg.refit_every):
        t = int(origins[s])
        ts = time.perf_counter()
        m = _fit(df_all.iloc[: t + 1], cfg, seed)        # rows 0..t only
        fit_times.append(time.perf_counter() - ts)
        flags[s] = 1
        if first is None:
            first = m
        blk = origins[s:s + cfg.refit_every]
        np.random.seed(seed)
        fc = m.predict(pd.DataFrame({"ds": split.dates[blk + 1]}))
        yhat[s:s + len(blk)] = fc["yhat"].to_numpy()
        lo[s:s + len(blk)] = fc["yhat_lower"].to_numpy()
        hi[s:s + len(blk)] = fc["yhat_upper"].to_numpy()
    info = {"config": cfg.name, "n_refits": len(fit_times),
            "initial_fit_time_s": fit_times[0], "mean_refit_time_s": float(np.mean(fit_times)),
            "walk_forward_time_s": time.perf_counter() - t0,
            "n_changepoints": int(len(first.changepoints))}
    return origins, yhat - split.logp[origins], lo, hi, flags, info, first


def daily_seasonality_check(model, dates) -> float:
    """Max-min spread of the fitted daily seasonal component over the given dates."""
    comp = model.predict(pd.DataFrame({"ds": dates}))
    if "daily" not in comp:
        return float("nan")
    return float(comp["daily"].max() - comp["daily"].min())


def latency(model, dates, n=1000):
    frames = [pd.DataFrame({"ds": [dates[i % len(dates)]]}) for i in range(n)]
    t = time.perf_counter()
    for f in frames:
        model.predict(f)
    return time.perf_counter() - t
