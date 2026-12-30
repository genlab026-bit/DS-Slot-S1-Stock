"""Uncertainty and sensitivity analyses: bootstrap intervals, HAC tests, regime thresholds, cost tiers.

    python -m src.reviewer_analysis          (after src.analysis)

Stationary bootstrap (Politis & Romano, 1994), 10,000 resamples, percentile 95 % intervals.
Expected block length 10 trading days at h = 1 and max(10, 2h) at h > 1 (h = 5: 10, h = 21: 42);
lengths 5 and 21 are reported as a sensitivity check. Averages over tickers resample calendar
dates jointly for all tickers, so the co-movement between stocks is preserved.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .analysis import A
from .backtesting import asset_returns, strategy_returns
from .statistical_tests import clark_west, diebold_mariano, holm, pesaran_timmermann
from .volatility_regimes import rv_series

B = 10_000
MODELS = ["arima", "lstm", "patchtst"]


def sb_indices(n, mean_block, b=B, seed=C.SEED):
    """(b, n) stationary-bootstrap index matrix: geometric blocks, circular wrap-around."""
    g = np.random.default_rng(seed)
    new = g.random((b, n)) < 1.0 / mean_block
    new[:, 0] = True
    start = g.integers(0, n, (b, n))
    pos = np.arange(n)
    last = np.maximum.accumulate(np.where(new, pos, 0), axis=1)
    return (np.take_along_axis(start, last, 1) + pos - last) % n


def block(h):
    return 10 if h == 1 else max(10, 2 * h)


def ci(x):
    return np.nanpercentile(x, [2.5, 97.5])


def sharpe(x, ppy, axis=-1):
    return np.nanmean(x, axis) / np.nanstd(x, axis=axis, ddof=1) * np.sqrt(ppy)


def boot_mean(M, idx, chunk=250):
    """Mean over tickers of the per-ticker means of resampled rows; M is dates x tickers (NaN = not traded)."""
    ok, Z = np.isfinite(M).astype(np.float32), np.nan_to_num(M).astype(np.float32)
    out = []
    for s in range(0, len(idx), chunk):
        i = idx[s:s + chunk]
        out.append((Z[i].sum(1) / ok[i].sum(1)).mean(1))
    return np.concatenate(out)


def boot_sharpe(M, idx, ppy, chunk=250):
    out = []
    for s in range(0, len(idx), chunk):
        out.append(sharpe(M[idx[s:s + chunk]], ppy, axis=1).mean(1))
    return np.concatenate(out)


class R(A):
    def da_ci(self):
        cm, rows, av = self.main_common, [], []
        for (w, h), g in cm.groupby(["test_window", "horizon"]):
            hit = {}
            for m in MODELS + ["always_up", "always_down"]:
                x = g[g.model == (m if m in MODELS else "rw")]
                if not len(x):
                    continue
                y = x["actual_direction"]
                v = (x["predicted_direction"] == y) if m in MODELS else (y == (1 if m == "always_up" else 0))
                hit[m] = x.assign(hit=v.astype(float)).pivot(index="target_date", columns="ticker", values="hit")
            for L in ([block(h), 5, 21] if h == 1 else [block(h)]):
                head = L == block(h)
                D = hit["always_up"].index
                idx = sb_indices(len(D), L)
                bm = {m: boot_mean(100 * H.reindex(D).to_numpy(), idx) for m, H in hit.items()}
                for m, H in hit.items():
                    lo, hi = ci(bm[m])
                    dlo, dhi = ci(bm[m] - bm["always_up"])
                    e = 100 * H.mean().mean()
                    av.append({"test_window": w, "horizon": h, "model": m, "block": L, "headline": head, "dir_acc": e,
                               "lo": lo, "hi": hi, "diff_vs_always_up": e - 100 * hit["always_up"].mean().mean(),
                               "diff_lo": dlo, "diff_hi": dhi})
                    if head:
                        for t in H:
                            z = 100 * H[t].dropna().to_numpy()
                            lo, hi = ci(z[sb_indices(len(z), L)].mean(1))
                            rows.append({"test_window": w, "horizon": h, "model": m, "ticker": t, "n": len(z),
                                         "dir_acc": z.mean(), "lo": lo, "hi": hi, "block": L})
        pd.DataFrame(rows).to_csv(self.T / "ci_directional_per_ticker.csv", index=False)
        pd.DataFrame(av).to_csv(self.T / "ci_directional_average.csv", index=False)

    def sharpe_ci(self):
        cm, rows, av = self.main_common, [], []
        for h in (1, 21):
            g = cm[(cm.test_window == "primary") & (cm.horizon == h)]
            ppy, L = C.TRADING_DAYS / h, 10 if h == 1 else 3       # h = 21: 3 non-overlapping periods = 63 days
            net = {}
            for (t, m), x in g[g.model.isin(MODELS)].groupby(["ticker", "model"]):
                x = x.sort_values("origin_index").iloc[::h]
                sp = self.splits[(t, "primary")]
                a, ok = asset_returns(sp.price, sp.open_adj, x["origin_index"].to_numpy(), h, "executable")
                up, a, dt = x["predicted_direction"].to_numpy()[ok], a[ok], x["target_date"].to_numpy()[ok]
                kinds = [("long_short", m), ("long_flat", m + "_lf")] + ([("always_up", "always_up")] if m == "arima" else [])
                for k, name in kinds:
                    net.setdefault(name, {})[t] = pd.Series(strategy_returns(up, a, k, 5.0)[0], index=dt)
            ref = pd.DataFrame(net["always_up"]).sort_index() if h == 1 else None
            ab = None
            for name in ["always_up"] + [k for k in net if k != "always_up"]:
                for t, s in net[name].items():
                    z, b0 = s.to_numpy(), net["always_up"][t].to_numpy()
                    idx = sb_indices(len(z), L)
                    bs = sharpe(z[idx], ppy)
                    d = bs - sharpe(b0[idx], ppy)
                    (lo, hi), (dl, dh) = ci(bs), ci(d)
                    rows.append({"horizon": h, "model": name, "ticker": t, "n": len(z), "sharpe": sharpe(z, ppy), "lo": lo,
                                 "hi": hi, "diff_vs_bh": sharpe(z, ppy) - sharpe(b0, ppy), "diff_lo": dl, "diff_hi": dh})
                if h == 1:
                    M = pd.DataFrame(net[name]).reindex(ref.index)[ref.columns].to_numpy()
                    bs = boot_sharpe(M, sb_indices(len(M), L), ppy)
                    ab = bs if name == "always_up" else ab
                    (lo, hi), (dl, dh) = ci(bs), ci(bs - ab)
                    e, e0 = sharpe(M, ppy, 0).mean(), sharpe(ref.to_numpy(), ppy, 0).mean()
                    av.append({"horizon": h, "model": name, "sharpe": e, "lo": lo, "hi": hi,
                               "diff_vs_bh": e - e0, "diff_lo": dl, "diff_hi": dh})
        pd.DataFrame(rows).to_csv(self.T / "ci_sharpe_per_ticker.csv", index=False)
        pd.DataFrame(av).to_csv(self.T / "ci_sharpe_average.csv", index=False)

    def hac(self):
        """DM and Clark-West at every horizon, Newey-West lag 2(h-1); lag h-1 as sensitivity.
        Clark-West is also run against the drift-augmented random walk."""
        rows = []
        for (w, h, t), g in self.main_common.groupby(["test_window", "horizon", "ticker"]):
            pr = g.pivot(index="target_date", columns="model", values="predicted_price")
            rr = g.pivot(index="target_date", columns="model", values="predicted_return")
            a = g.drop_duplicates("target_date").set_index("target_date").loc[pr.index]
            for m in [x for x in MODELS + ["rw_drift"] if x in pr]:
                for ref in ("rw", "rw_drift"):
                    if m == ref:
                        continue
                    for nm, lag in ([("2(h-1)", 2 * (h - 1)), ("h-1", h - 1)] if h > 1 else [("2(h-1)", 0)]):
                        d = diebold_mariano(pr[m] - a.actual_price, pr[ref] - a.actual_price, h, hac_lag=lag)
                        c = clark_west(a.actual_return, rr[ref], rr[m], h, hac_lag=lag)
                        rows.append({"test_window": w, "horizon": h, "ticker": t, "model": m, "ref": ref, "lag": nm,
                                     "dm_stat": d["dm_stat"], "dm_p": d["p_value"], "cw_stat": c["cw_stat"],
                                     "cw_p": c["p_one_sided"]})
        d = pd.DataFrame(rows)
        k = ["test_window", "horizon", "model", "ref", "lag"]
        for _, g in d.groupby(k):
            d.loc[g.index, "dm_p_holm"] = holm(g.dm_p.to_numpy())
            d.loc[g.index, "cw_p_holm"] = holm(g.cw_p.to_numpy())
        d.to_csv(self.T / "hac_tests.csv", index=False)
        s = d.groupby(k).apply(lambda g: pd.Series({
            "dm_better": int(((g.dm_p <= .05) & (g.dm_stat < 0)).sum()), "dm_worse": int(((g.dm_p <= .05) & (g.dm_stat > 0)).sum()),
            "dm_better_holm": int(((g.dm_p_holm <= .05) & (g.dm_stat < 0)).sum()),
            "dm_worse_holm": int(((g.dm_p_holm <= .05) & (g.dm_stat > 0)).sum()),
            "cw_raw": int((g.cw_p <= .05).sum()), "cw_holm": int((g.cw_p_holm <= .05).sum())})).reset_index()
        s.to_csv(self.T / "hac_tests_summary.csv", index=False)

    def regime_thresholds(self):
        g1 = self.main_common[self.main_common.horizon == 1]
        cnt, parts = [], []
        for (t, w), g in g1.groupby(["ticker", "test_window"]):
            sp = self.splits[(t, w)]
            tr = rv_series(sp.logp[: sp.n_train])
            o = g.drop_duplicates("origin_index").origin_index.to_numpy()
            rv = rv_series(sp.logp)
            for q, nm in ((50, "median"), (75, "p75")):
                th = np.nanpercentile(tr, q)
                cnt.append({"ticker": t, "test_window": w, "threshold": nm, "value": th,
                            "n_calm": int((rv[o] <= th).sum()), "n_turbulent": int((rv[o] > th).sum())})
                parts.append(g.assign(threshold=nm, volatility_regime=np.where(rv[g.origin_index.to_numpy()] > th, "turbulent", "calm")))
        pd.DataFrame(cnt).to_csv(self.T / "regime_day_counts.csv", index=False)
        d = pd.concat(parts)
        pt = self.per_ticker(d, extra_keys=("volatility_regime", "threshold"))
        pt.to_csv(self.T / "regime_threshold_per_ticker.csv", index=False)
        self.summarise(pt, extra_keys=("volatility_regime", "threshold")).to_csv(self.T / "regime_threshold_metrics.csv", index=False)

    def robust(self):
        """Tuned PatchTST and seed runs (Computational-Budget Sensitivity Protocol, every 63 test days)."""
        d = self.preds[(self.preds.test_window == "primary") & (self.preds.horizon == 1)]
        ms = [m for m in d.model.unique() if "_seed" in m or m == "patchtst_tuned"]
        rows = []
        base = d[d.experiment == "main"]
        for m in MODELS[1:] + ms:
            for t, g in d[(d.model == m) & d.experiment.isin(["main", "robust"])].groupby("ticker"):
                g = g.set_index("target_date").sort_index()
                q = lambda k: base[(base.model == k) & (base.ticker == t)].set_index("target_date").reindex(g.index).predicted_price
                e, er, ep = g.predicted_price - g.actual_price, q("rw") - g.actual_price, q("patchtst") - g.actual_price
                pt = pesaran_timmermann(g.predicted_direction, g.actual_direction)
                dm = diebold_mariano(e, er, 1)
                dp = diebold_mariano(e, ep, 1) if m == "patchtst_tuned" else {}
                rows.append({"model": m, "ticker": t, "n": len(g), "rmse": np.sqrt((e ** 2).mean()),
                             "rel_rmse": np.sqrt((e ** 2).mean() / (er ** 2).mean()), "dir_acc": 100 * pt["hit_rate"],
                             "up_share": 100 * g.actual_direction.mean(), "pred_up": 100 * g.predicted_direction.mean(),
                             "pt_p": pt["p_two_sided"], "dm_rw": dm["dm_stat"], "dm_rw_p": dm["p_value"],
                             "dm_default": dp.get("dm_stat"), "dm_default_p": dp.get("p_value")})
        r = pd.DataFrame(rows)
        for _, g in r.groupby("model"):
            r.loc[g.index, "pt_p_holm"] = holm(g.pt_p.to_numpy())
        r.to_csv(self.T / "robustness_budget_protocol.csv", index=False)


def main():
    x = R()
    x.main_common, _ = x.main_common_of(x.preds_head)
    for s in ("hac", "regime_thresholds", "robust", "da_ci", "sharpe_ci"):
        getattr(x, s)()
        print("ok", s, flush=True)


if __name__ == "__main__":
    main()
