"""Offline historical backtest of directional forecasts (Section 4.6). No orders, no broker.

Signal: predicted direction at origin t (computed from the close of day t).
Two timing assumptions, both reported:
  * idealised   - position taken AT the close of day t (the same close that
                  produced the signal; equivalent to assuming a market-on-close
                  order can be sized with the closing price) and held to the
                  close of t+h: return = p[t+h]/p[t] - 1.
  * executable  - position entered at the (adjusted) open of t+1 and closed at
                  the open of t+1+h: return = o[t+1+h]/o[t+1] - 1. Origins whose
                  exit open lies outside the sample are dropped (counted).
Strategies: long/short (+1 up / -1 down) and long/flat (+1 / 0).
Costs: one-way cost c (bps of traded notional) x |change in position|;
10 bps round trip = 5 bps one way. A long->short flip trades 2 units.
Always-up = buy-and-hold (+1 every period, one entry cost). Sharpe uses rf = 0.
Turnover is |change in position|, so a flip from +1 to -1 counts as 200 % of capital.
Short-borrow: each scenario is also run with a fee of BORROW_BPS_PER_YEAR on the short
notional, accrued over the h trading days a short position is held (borrow_bps column).
Adjusted prices include dividends; slippage, market impact and taxes are not modelled.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def perf(net: np.ndarray, gross: np.ndarray, pos: np.ndarray, periods_per_year: float) -> dict:
    n = len(net)
    eq = np.cumprod(1 + net)
    dd = eq / np.maximum.accumulate(eq) - 1
    sd = np.std(net, ddof=1) if n > 1 else np.nan
    turn = np.abs(np.diff(np.concatenate([[0.0], pos])))
    return {"n_periods": n,
            "cum_return_pct": 100 * (eq[-1] - 1),
            "cum_return_gross_pct": 100 * (np.prod(1 + gross) - 1),
            "ann_return_pct": 100 * (eq[-1] ** (periods_per_year / n) - 1),
            "ann_vol_pct": 100 * sd * np.sqrt(periods_per_year),
            "sharpe": float(np.mean(net) / sd * np.sqrt(periods_per_year)) if sd and sd > 0 else np.nan,
            "sharpe_gross": float(np.mean(gross) / np.std(gross, ddof=1) * np.sqrt(periods_per_year))
            if np.std(gross, ddof=1) > 0 else np.nan,
            "max_drawdown_pct": 100 * dd.min(),
            "turnover_pct_per_period": 100 * turn.mean(),
            "n_trades": int((turn > 0).sum())}


def strategy_returns(pred_up, gross_asset_ret, kind, cost_one_way_bps, borrow_bps=0.0, h=1):
    pos = np.where(pred_up == 1, 1.0, -1.0 if kind == "long_short" else 0.0)
    if kind == "always_up":
        pos = np.ones_like(gross_asset_ret)
    gross = pos * gross_asset_ret
    turn = np.abs(np.diff(np.concatenate([[0.0], pos])))
    net = gross - turn * cost_one_way_bps / 1e4 - (pos < 0) * borrow_bps / 1e4 * h / C.TRADING_DAYS
    return net, gross, pos


def asset_returns(split_price, split_open, origins, h, timing):
    o = np.asarray(origins)
    if timing == "idealised":
        return split_price[o + h] / split_price[o] - 1, np.ones(len(o), bool)
    ok = o + 1 + h < len(split_open)
    r = np.full(len(o), np.nan)
    r[ok] = split_open[o[ok] + 1 + h] / split_open[o[ok] + 1] - 1
    return r, ok


def run_backtests(preds: pd.DataFrame, splits: dict, models, windows=("primary", "secondary")):
    rows, curves = [], []
    for (win, h), g in preds[preds["model"].isin(models)].groupby(["test_window", "horizon"]):
        if win not in windows or h not in (1, 21):
            continue
        ppy = C.TRADING_DAYS / h
        for t, gt in g.groupby("ticker"):
            sp = splits[(t, win)]
            # non-overlapping periods for h > 1: every h-th origin, starting at the first
            for m, gm in gt.groupby("model"):
                gm = gm.sort_values("origin_index")
                if h > 1:
                    gm = gm.iloc[::h]
                o = gm["origin_index"].to_numpy()
                for timing in ("idealised", "executable"):
                    ar, ok = asset_returns(sp.price, sp.open_adj, o, h, timing)
                    up = gm["predicted_direction"].to_numpy()[ok]
                    a = ar[ok]
                    for kind in (["long_short", "long_flat"] + (["always_up"] if m == models[0] else [])):
                        for rt, bb in [(c, b) for c in C.COST_SCENARIOS_ROUND_TRIP_BPS
                                       for b in ((0.0, C.BORROW_BPS_PER_YEAR) if kind == "long_short" else (0.0,))]:
                            net, gross, pos = strategy_returns(up, a, kind, rt / 2, bb, h)
                            name = "always_up" if kind == "always_up" else m
                            r = perf(net, gross, pos, ppy)
                            r.update(ticker=t, test_window=win, horizon=h, model=name,
                                     strategy="buy_and_hold" if kind == "always_up" else kind,
                                     timing=timing, cost_round_trip_bps=rt, borrow_bps=bb,
                                     dropped_origins=int((~ok).sum()))
                            rows.append(r)
                            if rt == 10 and bb == 0 and h == 1:
                                curves.append(pd.DataFrame({
                                    "ticker": t, "test_window": win, "model": name,
                                    "strategy": r["strategy"], "timing": timing,
                                    "date": gm["target_date"].to_numpy()[ok], "net_ret": net}))
    res = pd.DataFrame(rows)
    cur = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()
    return res, cur


def basket(curves: pd.DataFrame) -> pd.DataFrame:
    """Equal-weighted basket of the ten per-ticker strategies (daily rebalanced)."""
    rows = []
    for (win, m, s, tm), g in curves.groupby(["test_window", "model", "strategy", "timing"]):
        b = g.groupby("date")["net_ret"].mean().sort_index().to_numpy()
        r = perf(b, b, np.ones(len(b)), C.TRADING_DAYS)
        r.update(ticker="BASKET", test_window=win, model=m, strategy=s, timing=tm, horizon=1,
                 cost_round_trip_bps=10)
        r.pop("turnover_pct_per_period"); r.pop("n_trades"); r.pop("sharpe_gross"); r.pop("cum_return_gross_pct")
        rows.append(r)
    return pd.DataFrame(rows)
