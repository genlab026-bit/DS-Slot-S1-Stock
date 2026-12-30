"""Directional effect sizes and the Gate 3 performance tables (Tables 9, E11, E13 and S7).

    python -m extra.effect_sizes_gate3          (after src.analysis)

Reads only saved forecasts and prices; no model is trained. Writes to results/tables:
  gate2_effects_per_ticker.csv, gate2_effects_average.csv   confusion counts, balanced accuracy and
        the excess hit rate over independence (P - P*)
  gate3_performance_per_ticker.csv, gate3_performance_average.csv   return, risk, turnover, exposure,
        alpha, beta and information ratio against buy-and-hold in the same ticker, for the three models,
        the random walk (no signal: position 0), always-up, buy-and-hold and always-short
Bootstrap: 10,000 stationary resamples, seed 42, expected block 10 days, dates resampled jointly for
all tickers (as in src/reviewer_analysis.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as C
from src.backtesting import asset_returns, perf, strategy_returns
from src.reviewer_analysis import MODELS, R, ci, sb_indices
from src.statistical_tests import long_run_var, pesaran_timmermann

BLOCK = 10
COST = 5.0          # bps one way = 10 bps per round trip
CHUNK = 250


def excess_and_balanced(x, y, ok):
    """x, y, ok: (..., dates, tickers) arrays of 0/1; returns P - P* and balanced accuracy per ticker."""
    n = ok.sum(-2)
    px, py = (x * ok).sum(-2) / n, (y * ok).sum(-2) / n
    pxy = (x * y * ok).sum(-2) / n
    exc = 2 * (pxy - px * py)                                   # P - P* = 2 cov(x, y)
    bal = 0.5 + (pxy - px * py) / (2 * py * (1 - py))           # (TPR + TNR) / 2
    return exc, bal


def gate2(r):
    per, avg = [], []
    for w in C.WINDOWS:
        g = r.main_common[(r.main_common.test_window == w) & (r.main_common.horizon == 1)]
        for m in MODELS:
            q = g[g.model == m]
            X = q.pivot(index="target_date", columns="ticker", values="predicted_direction")
            Y = q.pivot(index="target_date", columns="ticker", values="actual_direction")
            ok = X.notna().to_numpy().astype(float)
            x, y = np.nan_to_num(X.to_numpy(float)), np.nan_to_num(Y.to_numpy(float))
            exc, bal = excess_and_balanced(x, y, ok)
            for j, t in enumerate(X.columns):
                k = ok[:, j] > 0
                a, b, n = x[k, j], y[k, j], int(k.sum())
                pt = pesaran_timmermann(a, b)
                per.append({"test_window": w, "model": m, "ticker": t, "n": n,
                            "tp": int(((a == 1) & (b == 1)).sum()), "fp": int(((a == 1) & (b == 0)).sum()),
                            "fn": int(((a == 0) & (b == 1)).sum()), "tn": int(((a == 0) & (b == 0)).sum()),
                            "hit": 100 * pt["hit_rate"], "p_star": 100 * pt["P_star"], "excess_pp": 100 * exc[j],
                            "balanced_acc": 100 * bal[j], "pt_stat": pt["pt_stat"],
                            "pt_p": pt["p_two_sided"]})
            idx = sb_indices(len(X), BLOCK)
            be, bb = [], []
            for s in range(0, len(idx), CHUNK):
                i = idx[s:s + CHUNK]
                e, b = excess_and_balanced(x[i], y[i], ok[i])
                be.append(e.mean(-1))
                bb.append(b.mean(-1))
            be, bb = 100 * np.concatenate(be), 100 * np.concatenate(bb)
            p = pd.DataFrame(per)
            p = p[(p.test_window == w) & (p.model == m)]
            c = p[["tp", "fp", "fn", "tn"]].sum()
            avg.append({"test_window": w, "model": m, **c.to_dict(),
                        "tpr_pooled": 100 * c.tp / (c.tp + c.fn), "tnr_pooled": 100 * c.tn / (c.tn + c.fp),
                        "excess_pp": 100 * exc.mean(), "excess_lo": ci(be)[0], "excess_hi": ci(be)[1],
                        "balanced_acc": 100 * bal.mean(), "bal_lo": ci(bb)[0], "bal_hi": ci(bb)[1],
                        "n_pt_defined": int(p.pt_stat.notna().sum())})
    pd.DataFrame(per).to_csv(r.T / "gate2_effects_per_ticker.csv", index=False)
    pd.DataFrame(avg).to_csv(r.T / "gate2_effects_average.csv", index=False)


def regress(s, b):
    """OLS of strategy on benchmark returns along the date axis: alpha (per day) and beta."""
    ms, mb = np.nanmean(s, -2), np.nanmean(b, -2)
    cov = np.nanmean(s * b, -2) - ms * mb
    beta = cov / (np.nanmean(b * b, -2) - mb ** 2)
    return ms - beta * mb, beta


def info_ratio(s, b):
    a = s - b
    sd = np.nanstd(a, axis=-2, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sd > 1e-12, np.nanmean(a, -2) / sd * np.sqrt(C.TRADING_DAYS), np.nan)


def sharpe(s):
    sd = np.nanstd(s, axis=-2, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sd > 1e-12, np.nanmean(s, -2) / sd * np.sqrt(C.TRADING_DAYS), np.nan)


def gate3(r):
    per, avg = [], []
    for w in C.WINDOWS:
        g = r.main_common[(r.main_common.test_window == w) & (r.main_common.horizon == 1)]
        net = {}
        for (t, m), x in g[g.model.isin(MODELS)].groupby(["ticker", "model"]):
            x = x.sort_values("origin_index")
            sp = r.splits[(t, w)]
            a, ok = asset_returns(sp.price, sp.open_adj, x["origin_index"].to_numpy(), 1, "executable")
            up, a, dt = x["predicted_direction"].to_numpy()[ok], a[ok], x["target_date"].to_numpy()[ok]
            jobs = [((m, "long_short"), up, "long_short")]
            if m == "arima":                                       # benchmarks: once per ticker, same days
                jobs += [(("buy_and_hold", "long"), up, "always_up"), (("always_up", "long_short"), np.ones_like(up), "long_short"),
                         (("random_walk", "no_signal"), None, None), (("always_short", "long_short"), np.zeros_like(up), "long_short")]
            for name, u, kind in jobs:
                nt, gr, pos = (np.zeros(len(a)),) * 3 if kind is None else strategy_returns(u, a, kind, COST)
                net.setdefault(name, {})[t] = pd.Series(nt, index=dt)
                p = perf(nt, gr, pos, C.TRADING_DAYS)
                per.append({"test_window": w, "model": name[0], "strategy": name[1], "ticker": t, "n": p["n_periods"],
                            "ann_return_pct": p["ann_return_pct"], "ann_vol_pct": p["ann_vol_pct"], "sharpe": p["sharpe"],
                            "max_drawdown_pct": p["max_drawdown_pct"], "turnover_pct": p["turnover_pct_per_period"],
                            "long_pct": 100 * (pos > 0).mean(), "short_pct": 100 * (pos < 0).mean(),
                            "net_exposure_pct": 100 * pos.mean(), "gross_exposure_pct": 100 * np.abs(pos).mean()})
        ref = pd.DataFrame(net[("buy_and_hold", "long")]).sort_index()
        B, idx = ref.to_numpy(), sb_indices(len(ref), BLOCK)
        P = pd.DataFrame(per)
        for name, d in net.items():
            S = pd.DataFrame(d).reindex(ref.index)[ref.columns].to_numpy()
            al, be = regress(S, B)
            ir = info_ratio(S, B)
            for j, t in enumerate(ref.columns):
                k = np.isfinite(S[:, j])
                u = S[k, j] - al[j] - be[j] * B[k, j]
                bb = B[k, j]
                f = u * (1 - bb.mean() * (bb - bb.mean()) / bb.var())      # influence function of alpha
                se = np.sqrt(max(long_run_var(f, 10, "bartlett"), 0) / k.sum())
                q = (P.test_window == w) & (P.model == name[0]) & (P.strategy == name[1]) & (P.ticker == t)
                P.loc[q, ["alpha_ann_pct", "beta", "alpha_t_nw10", "info_ratio"]] = [
                    100 * C.TRADING_DAYS * al[j], be[j], al[j] / se if se > 1e-12 else np.nan, ir[j]]
            bs = {k: [] for k in ("sharpe", "alpha", "ir", "dsh")}
            for s in range(0, len(idx), CHUNK):
                i = idx[s:s + CHUNK]
                Sb, Bb = S[i], B[i]
                sh = sharpe(Sb)
                bs["sharpe"].append(np.nanmean(sh, -1))
                bs["dsh"].append(np.nanmean(sh - sharpe(Bb), -1))
                bs["alpha"].append(100 * C.TRADING_DAYS * regress(Sb, Bb)[0].mean(-1))
                bs["ir"].append(np.nanmean(info_ratio(Sb, Bb), -1) if name[0] not in ("buy_and_hold", "always_up") else np.full(len(i), np.nan))
            q = P[(P.test_window == w) & (P.model == name[0]) & (P.strategy == name[1])]
            row = {"test_window": w, "model": name[0], "strategy": name[1], "n_tickers_sharpe": int(q.sharpe.notna().sum()),
                   "n_tickers_ir": int(q.info_ratio.notna().sum())}
            row.update(q.drop(columns=["test_window", "model", "strategy", "ticker", "n"]).mean().to_dict())
            row["diff_sharpe"] = float(np.nanmean(sharpe(S) - sharpe(B)))
            for k, v in bs.items():
                v = np.concatenate(v)
                row[k + "_lo"], row[k + "_hi"] = ci(v) if np.isfinite(v).any() else (np.nan, np.nan)
            avg.append(row)
        per = P.to_dict("records")
    pd.DataFrame(per).to_csv(r.T / "gate3_performance_per_ticker.csv", index=False)
    pd.DataFrame(avg).to_csv(r.T / "gate3_performance_average.csv", index=False)


def main():
    r = R()
    r.main_common, _ = r.main_common_of(r.preds_head)
    gate2(r)
    gate3(r)


if __name__ == "__main__":
    main()
