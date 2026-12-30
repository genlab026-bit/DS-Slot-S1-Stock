"""Additional baselines: logistic regression, gradient boosting and a DLinear-type model (Table 10, Appendix E.14).

    python -m extra.additional_baselines                      # fits missing series, then the summary tables
    python -m extra.additional_baselines fit AAPL primary     # one series (to run several in parallel)
    python -m extra.additional_baselines summary

All three are re-estimated at every origin on data observed up to that origin. The penalty or the number of
trees is chosen once per ticker and window on the last 10 percent of the initial training window.
Forecasts: results/predictions/baselines/. Tables: baselines_summary.csv, baselines_per_ticker.csv.
"""
import sys
import warnings

import numpy as np
import pandas as pd

from src import config as C
from src.statistical_tests import diebold_mariano, holm, pesaran_timmermann

from .common import BASELINES, OUT, TICKERS, backtest, bootstrap_mean, ci, headline_forecasts, split

WINDOW, KERNEL, FIRST = 60, 25, 70           # DLinear input length, moving-average length, first training day
WINDOWS = ("primary", "secondary")


def features(logp):
    """Known at the close of day j: 20 lagged returns, 5/21/63-day returns, 21-day volatility."""
    n = len(logp)
    r = np.r_[np.nan, np.diff(logp)]
    lags = [np.r_[np.full(k, np.nan), r[:n - k]] for k in range(20)]
    mom = [np.r_[np.full(k, np.nan), logp[k:] - logp[:-k]] for k in (5, 21, 63)]
    return np.column_stack(lags + mom + [pd.Series(r).rolling(21).std().to_numpy()])


def decomposition(logp):
    """60-day window relative to its last value, split into a 25-day moving average and the remainder."""
    z = np.stack([logp[j - WINDOW + 1:j + 1] - logp[j] if j >= WINDOW - 1 else np.full(WINDOW, np.nan)
                  for j in range(len(logp))])
    e = (KERNEL - 1) // 2
    pad = np.nan_to_num(np.concatenate([np.repeat(z[:, :1], e, 1), z, np.repeat(z[:, -1:], e, 1)], 1))
    trend = np.apply_along_axis(lambda a: np.convolve(a, np.ones(KERNEL) / KERNEL, "valid"), 1, pad)
    return np.concatenate([trend, z - trend], 1)


def ridge(x, y, lam):
    m, b = x.mean(0), y.mean()
    a = x - m
    return np.linalg.solve(a.T @ a + lam * len(y) * np.eye(a.shape[1]), a.T @ (y - b)), m, b


def fit_series(t, w):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss
    warnings.filterwarnings("ignore")
    s = split(t, w)
    logp = s.logp
    r = np.r_[np.nan, np.diff(logp)]
    x, d = features(logp), decomposition(logp)
    up, nxt = np.r_[(r[1:] > 0).astype(float), np.nan], np.r_[r[1:], np.nan]
    origins = np.asarray(s.origins(1))
    tr = np.arange(FIRST, origins[0])                        # targets observed before the first origin
    nv = int(round(0.1 * len(tr)))
    a, b = tr[:-nv], tr[-nv:]

    def logit(i, c):
        m, sd = x[i].mean(0), x[i].std(0)
        return m, sd, LogisticRegression(C=c, max_iter=300).fit((x[i] - m) / sd, up[i])

    def boost(i, it):
        return HistGradientBoostingClassifier(max_iter=it, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=50,
                                              early_stopping=False, random_state=C.SEED).fit(x[i], up[i])

    def logit_loss(c):
        m, sd, q = logit(a, c)
        return log_loss(up[b], q.predict_proba((x[b] - m) / sd)[:, 1], labels=[0, 1])

    scale = np.nanvar(d[a], 0).mean()

    def ridge_loss(lam):
        beta, m, c = ridge(d[a], nxt[a], lam * scale)
        return np.mean((nxt[b] - (d[b] - m) @ beta - c) ** 2)

    best_c = min([1e-4, 1e-3, 1e-2, 1e-1, 1], key=logit_loss)
    best_it = min([25, 50, 100], key=lambda it: log_loss(up[b], boost(a, it).predict_proba(x[b])[:, 1], labels=[0, 1]))
    best_lam = min([1e-3, 1e-2, 1e-1, 1, 10, 100], key=ridge_loss)
    rows = []
    for o in origins:
        i = np.arange(FIRST, o)                              # the last training target is the price of day o
        m, sd, q = logit(i, best_c)
        beta, md, c = ridge(d[i], nxt[i], best_lam * scale)
        rows.append((o, q.predict_proba(((x[o] - m) / sd)[None])[0, 1],
                     boost(i, best_it).predict_proba(x[o][None])[0, 1], float((d[o] - md) @ beta + c)))
    f = pd.DataFrame(rows, columns=["origin_index", "p_logit", "p_gb", "r_dlinear"])
    f["ticker"], f["window"], f["date"] = t, w, s.dates[origins + 1]
    f["actual_up"] = (logp[origins + 1] > logp[origins]).astype(int)
    f["C"], f["it"], f["lam"] = best_c, best_it, best_lam
    BASELINES.mkdir(parents=True, exist_ok=True)
    f.to_parquet(BASELINES / f"base_{t}_{w}.parquet")
    print("fitted", t, w, flush=True)


def summary():
    rows, per = [], []
    for w in WINDOWS:
        q = {t: pd.read_parquet(BASELINES / f"base_{t}_{w}.parquet") for t in TICKERS}
        ref = headline_forecasts(w).query("model == 'arima'").set_index(["ticker", "origin_index"])
        for t in TICKERS:                                    # same days and outcomes as the headline models
            assert (ref.loc[t].loc[q[t].origin_index].actual_direction.to_numpy() == q[t].actual_up.to_numpy()).all()
        au, au_b = bootstrap_mean(pd.DataFrame({t: q[t].set_index("date").actual_up.astype(float) for t in TICKERS}))
        for m, rule in (("logit", lambda g: g.p_logit > .5), ("gb", lambda g: g.p_gb > .5),
                        ("dlinear", lambda g: g.r_dlinear > 0)):
            up = {t: rule(q[t]).astype(int).to_numpy() for t in TICKERS}
            hit, hit_b = bootstrap_mean(pd.DataFrame({t: pd.Series((up[t] == q[t].actual_up).astype(float).to_numpy(),
                                                                   index=q[t].date) for t in TICKERS}))
            pt = [pesaran_timmermann(up[t], q[t].actual_up) for t in TICKERS]
            ph = holm([x["p_two_sided"] for x in pt])
            r = {"window": w, "model": m, "hit": hit, "hit_lo": ci(hit_b)[0], "hit_hi": ci(hit_b)[1],
                 "pred_up_pct": 100 * np.mean([up[t].mean() for t in TICKERS]), "always_up": au, "diff": hit - au,
                 "diff_lo": ci(hit_b - au_b)[0], "diff_hi": ci(hit_b - au_b)[1], "holm_significant": int((ph <= .05).sum()),
                 "pt_undefined": int(sum(not x["defined"] for x in pt)),
                 "excess_pp": 100 * np.mean([x["hit_rate"] - x["P_star"] for x in pt])}
            if m == "dlinear":
                dm = {"price": [], "log_return": []}
                rel = []
                for t in TICKERS:
                    s, o, f = split(t, w), q[t].origin_index.to_numpy(), q[t].r_dlinear.to_numpy()
                    a = np.log(s.price[o + 1] / s.price[o])
                    e, e0 = s.price[o] * np.exp(f) - s.price[o + 1], s.price[o] - s.price[o + 1]
                    rel.append(np.sqrt((e ** 2).mean() / (e0 ** 2).mean()))
                    for k, x1, x0 in (("price", e, e0), ("log_return", f - a, -a)):
                        v = diebold_mariano(x1, x0)
                        dm[k].append((v["dm_stat"], v["p_value"]))
                r["rel_rmse"] = np.mean(rel)
                for k, v in dm.items():
                    v = np.array(v)
                    h = holm(v[:, 1])
                    r[f"dm_{k}_better"], r[f"dm_{k}_worse"] = int(((h <= .05) & (v[:, 0] < 0)).sum()), int(((h <= .05) & (v[:, 0] > 0)).sum())
            for timing in ("executable", "idealised"):
                z = backtest({t: (q[t].origin_index.to_numpy(), up[t]) for t in TICKERS}, w, timing)
                r.update({f"{timing}_{k}": v for k, v in z.items()})
            rows.append(r)
            per += [{"window": w, "model": m, "ticker": t, "hit": 100 * x["hit_rate"], "pred_up": x["Px"],
                     "pt_p": x["p_two_sided"], "pt_p_holm": y, "excess_pp": 100 * (x["hit_rate"] - x["P_star"])}
                    for t, x, y in zip(TICKERS, pt, ph)]
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "baselines_summary.csv", index=False)
    pd.DataFrame(per).to_csv(OUT / "baselines_per_ticker.csv", index=False)
    print(r.iloc[:, :13].round(2).to_string())


if __name__ == "__main__":
    arg = sys.argv[1:]
    if arg[:1] == ["fit"]:
        fit_series(arg[1], arg[2])
    else:
        for w_ in WINDOWS:
            for t_ in TICKERS:
                if arg[:1] != ["summary"] and not (BASELINES / f"base_{t_}_{w_}.parquet").exists():
                    fit_series(t_, w_)
        summary()
