"""Independent checks of the intervals and Newey-West tests (does not import src statistics).

    python tools/check_interval_stats.py STOCK_ROOT

Newey-West p-values are recomputed with statsmodels, the hit-rate intervals with a plain-loop
stationary bootstrap and another random seed. Writes results/tables/interval_stats_checks.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.reviewer_analysis import R  # noqa: E402  (only to load the forecasts)

T = Path(sys.argv[1]) / "results" / "tables"
a = R()
cm, _ = a.main_common_of(a.preds_head)
rows = []
h_ = pd.read_csv(T / "hac_tests.csv")
for (w, h, t), g in cm[cm.horizon > 1].groupby(["test_window", "horizon", "ticker"]):
    p = g.pivot(index="target_date", columns="model", values="predicted_price")
    y = g.drop_duplicates("target_date").set_index("target_date").actual_price.reindex(p.index)
    for m in ("arima", "lstm", "patchtst"):
        if m not in p:
            continue
        d = (p[m] - y) ** 2 - (p["rw"] - y) ** 2
        n, L = len(d), 2 * (h - 1)
        fit = sm.OLS(d.to_numpy(), np.ones(n)).fit(cov_type="HAC", cov_kwds={"maxlags": L, "use_correction": False})
        s = fit.tvalues[0] * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
        mine = 2 * stats.t.sf(abs(s), n - 1)
        q = h_[(h_.test_window == w) & (h_.horizon == h) & (h_.ticker == t) & (h_.model == m) & (h_.ref == "rw") & (h_.lag == "2(h-1)")]
        rows.append(("DM p", w, h, t, m, float(q.dm_p.iloc[0]), mine, 1e-6))
av = pd.read_csv(T / "ci_directional_average.csv")
g = np.random.default_rng(7)
for w in ("primary", "secondary"):
    x = cm[(cm.test_window == w) & (cm.horizon == 1)]
    for m in ("arima", "lstm", "patchtst"):
        k = x[x.model == m].copy()
        k["hit"] = 100.0 * (k.predicted_direction == k.actual_direction)
        H = k.pivot(index="target_date", columns="ticker", values="hit")
        H = H.reindex(sorted(x.target_date.unique())).to_numpy()
        n, out = len(H), []
        for _ in range(3000):
            i, idx = 0, []
            while len(idx) < n:
                s, ln = g.integers(n), g.geometric(0.1)
                idx += [(s + j) % n for j in range(ln)]
            out.append(np.nanmean(H[idx[:n]], axis=0).mean())
        q = av[(av.test_window == w) & (av.horizon == 1) & (av.model == m) & av.headline].iloc[0]
        for nm, v, u in zip(("lo", "hi"), (q.lo, q.hi), np.percentile(out, [2.5, 97.5])):
            rows.append((f"hit CI {nm}", w, 1, "avg", m, v, u, 0.15))
r = pd.DataFrame(rows, columns=["check", "window", "horizon", "ticker", "model", "table", "recomputed", "tol"])
r["ok"] = (r.table - r.recomputed).abs() <= r.tol
r.loc[r.table.isna() & r.recomputed.isna(), "ok"] = True
r.to_csv(T / "interval_stats_checks.csv", index=False)
print(f"{int(r.ok.sum())}/{len(r)} passed")
print(r[~r.ok].to_string())
