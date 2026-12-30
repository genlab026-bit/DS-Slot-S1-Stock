"""Shared helpers of the additional analyses: headline forecasts, price splits, stationary bootstrap, backtest."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as C
from src import data_collection as D
from src.backtesting import asset_returns, strategy_returns
from src.preprocessing import make_split

P = C.paths()
TICKERS = C.TICKERS
MODELS = ("arima", "lstm", "patchtst")
OUT = P["tables"]
BASELINES = P["predictions"] / "baselines"
_FILES = {"arima": "main/arima", "lstm": "cadence/lstm_every_origin", "patchtst": "cadence/patchtst_every_origin"}
_splits, _counts = {}, {}


def headline_forecasts(window):
    """One-day forecasts of the three headline models under the Headline Protocol."""
    return pd.concat([pd.read_parquet(P["predictions"] / f"{f}__{t}__{window}__h1.parquet").assign(model=m)
                      for t in TICKERS for m, f in _FILES.items()])


def split(ticker, window):
    if (ticker, window) not in _splits:
        _splits[ticker, window] = make_split(ticker, D.load(ticker, P), window, None)
    return _splits[ticker, window]


def bootstrap_index(n, block=10, b=10_000, seed=C.SEED):
    """(b, n) stationary-bootstrap index matrix: geometric blocks, circular wrap-around."""
    g = np.random.default_rng(seed)
    new = g.random((b, n)) < 1 / block
    new[:, 0] = True
    start = g.integers(0, n, (b, n))
    pos = np.arange(n)
    last = np.maximum.accumulate(np.where(new, pos, 0), 1)
    return ((np.take_along_axis(start, last, 1) + pos - last) % n).astype(np.int32)


def bootstrap_counts(n):
    """How often each day is drawn in each resample; enough for every statistic built from daily sums."""
    if n not in _counts:
        _counts[n] = np.stack([np.bincount(r, minlength=n) for r in bootstrap_index(n)]).astype(np.float32)
    return _counts[n]


def ci(x):
    return np.nanpercentile(x, [2.5, 97.5])


def bootstrap_mean(frame):
    """Ticker average (percent) of a days x tickers frame and its bootstrap distribution."""
    m = frame.sort_index().to_numpy()
    ok = np.isfinite(m).astype(float)
    c = bootstrap_counts(len(m))
    return 100 * np.nanmean(m, 0).mean(), 100 * ((c @ np.nan_to_num(m)) / (c @ ok)).mean(1)


def _gate3_stats(c, net, gross, bench, pos):
    """Rows: Sharpe, Sharpe minus buy-and-hold, alpha, exposure-matched timing return (net, gross), buy-and-hold Sharpe."""
    ok = np.isfinite(net).astype(float)
    total = lambda a: c @ (np.nan_to_num(a) * ok)
    k = c @ ok
    mn, mg, mb, mx = total(net) / k, total(gross) / k, total(bench) / k, total(pos) / k
    sd = lambda a, m: np.sqrt(np.maximum((total(a * a) / k - m * m) * k / (k - 1), 1e-18))
    beta = (total(net * bench) / k - mn * mb) / (total(bench * bench) / k - mb ** 2)
    ann = np.sqrt(C.TRADING_DAYS)
    s, s0, pp = ann * mn / sd(net, mn), ann * mb / sd(bench, mb), 100 * C.TRADING_DAYS
    return np.stack([s, s - s0, pp * (mn - beta * mb), pp * (mn - mx * mb), pp * (mg - mx * mb), s0])


def backtest(signals, window, timing, cost_one_way=5.0):
    """Ticker averages of the 1-day long/short backtest with bootstrap intervals.

    signals: {ticker: (origin indices, predicted up 0/1)}. timing: 'executable' (next open) or 'idealised'
    (close to close). The timing return compares the strategy with a constant position of the same average
    exposure, in percentage points per year."""
    net, gross, bench, pos, turn = {}, {}, {}, {}, []
    for t, (o, up) in signals.items():
        s = split(t, window)
        r, ok = asset_returns(s.price, s.open_adj, o, 1, timing)
        r, u, day = r[ok], up[ok], s.dates[o[ok] + 1]
        n, g, x = strategy_returns(u, r, "long_short", cost_one_way)
        b = strategy_returns(u, r, "always_up", cost_one_way)[0]
        net[t], gross[t], bench[t], pos[t] = (pd.Series(v, index=day) for v in (n, g, b, x))
        turn.append(np.abs(np.diff(np.r_[0, x])).mean())
    net, gross, bench, pos = (pd.DataFrame(v).sort_index()[list(signals)].to_numpy() for v in (net, gross, bench, pos))
    point = _gate3_stats(np.ones((1, len(net))), net, gross, bench, pos)[:, 0]
    boot = np.nanmean(_gate3_stats(bootstrap_counts(len(net)), net, gross, bench, pos), -1)
    r = {"net_exposure_pct": 100 * np.nanmean(np.nanmean(pos, 0)), "turnover_pct": 100 * np.mean(turn)}
    for j, k in enumerate(["sharpe", "sharpe_minus_bh", "alpha", "timing_net", "timing_gross", "bh_sharpe"]):
        r[k] = point[j].mean()
        r[k + "_lo"], r[k + "_hi"] = ci(boot[j])
    return r
