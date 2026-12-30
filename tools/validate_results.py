"""Independent validation of the reported tables.

Recomputes headline quantities directly from the raw prediction files and the processed
price data, using only numpy/pandas/scipy (no import from src/), and compares them with the
CSV tables produced by src/analysis.py. Writes results/tables/validation_checks.csv.

    python tools/validate_results.py <STOCK_ROOT>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(sys.argv[1])
T = ROOT / "results" / "tables"
OUT = T / "validation_checks.csv"
PRED = ROOT / "results" / "predictions"
checks = []


def chk(name, expected, got, tol=1e-6, note=""):
    ok = (np.isnan(expected) and np.isnan(got)) or abs(expected - got) <= tol * max(1.0, abs(expected))
    checks.append({"check": name, "table_value": expected, "recomputed": got, "pass": bool(ok), "note": note})


def pt(x, y):
    n = len(x)
    P, px, py = np.mean(x == y), x.mean(), y.mean()
    ps = py * px + (1 - py) * (1 - px)
    v = ps * (1 - ps) / n - ((2 * py - 1) ** 2 * px * (1 - px) / n + (2 * px - 1) ** 2 * py * (1 - py) / n
                             + 4 * py * px * (1 - py) * (1 - px) / n ** 2)
    if not (0 < px < 1 and 0 < py < 1) or v <= 0:
        return np.nan
    return 2 * stats.norm.sf(abs((P - ps) / np.sqrt(v)))


# 1. raw prediction files: alignment and leakage invariants
# Section 4.7: Tables 4-9 and S7 use the every-origin LSTM/PatchTST series (results/predictions/cadence)
EO = {"lstm": "lstm_every_origin", "patchtst": "patchtst_every_origin"}
files = sorted((PRED / "main").glob("*.parquet")) + sorted((PRED / "cadence").glob("*_every_origin__*.parquet"))
bad_align = 0
for f in files:
    d = pd.read_parquet(f)
    h = int(d["horizon"].iloc[0])
    if not (pd.to_datetime(d["target_date"]) > pd.to_datetime(d["forecast_origin"])).all():
        bad_align += 1
    # last observed price must be the price at the origin, actual return = log(actual/last)
    r = np.log(d["actual_price"] / d["last_observed_price"])
    if not np.allclose(r, d["actual_return"], atol=1e-10):
        bad_align += 1
    pr = np.log(d["predicted_price"] / d["last_observed_price"])
    if not np.allclose(pr, d["predicted_return"], atol=1e-8):
        bad_align += 1
checks.append({"check": f"alignment invariants over {len(files)} prediction files", "table_value": 0,
               "recomputed": bad_align, "pass": bad_align == 0,
               "note": "target after origin; returns consistent with prices"})

# 2. actual prices in the prediction files equal the processed adjusted closes
proc = ROOT / "data" / "processed"
mism = 0
for f in files[:: max(1, len(files) // 40)]:
    d = pd.read_parquet(f)
    tk = d["ticker"].iloc[0]
    px = pd.read_csv(proc / f"{tk}.csv", index_col=0, parse_dates=True)
    col = "adj_close" if "adj_close" in px else "Adj Close"
    s = px[col].reindex(pd.to_datetime(d["target_date"]))
    # Yahoo re-scales the whole adjusted-close history after each new dividend, so a fresh
    # download can differ from the stored prices by a constant factor (returns are unchanged).
    # Require the two series to be proportional; rtol 1e-5 absorbs float rounding.
    ratio = s.to_numpy() / d["actual_price"].to_numpy()
    if not np.allclose(ratio, ratio[0], rtol=1e-5):
        mism += 1
checks.append({"check": "actual prices match processed Yahoo data (sampled files)", "table_value": 0,
               "recomputed": mism, "pass": mism == 0, "note": "proportional (adjusted closes are re-scaled after later dividends)"})

# 3. per-ticker RMSE, directional accuracy and PT p-value (main, h = 1), on the analysis' common dates
ptm = pd.read_csv(T / "per_ticker_metrics.csv")
ptm = ptm[(ptm["experiment"] == "main") & (ptm["horizon"] == 1)]
for w in ptm["test_window"].unique():
    frames = {}
    for m in ("rw", "arima", "lstm", "patchtst"):
        for f in (PRED / "main").glob(f"{m}__*__{w}__h1.parquet"):
            d = pd.read_parquet(f)
            frames[(m, d["ticker"].iloc[0])] = d
        if m in EO:      # every-origin series replace the every-63-day ones (Section 4.7)
            for f in (PRED / "cadence").glob(f"{EO[m]}__*__{w}__h1.parquet"):
                d = pd.read_parquet(f)
                frames[(m, d["ticker"].iloc[0])] = d
    for (m, tk), d in frames.items():
        others = [frames[(mm, tk)] for mm in ("rw", "arima", "lstm", "patchtst") if (mm, tk) in frames]
        common = set(d["target_date"])
        for o in others:
            common &= set(o["target_date"])
        d = d[d["target_date"].isin(common)]
        row = ptm[(ptm["test_window"] == w) & (ptm["model"] == m) & (ptm["ticker"] == tk)]
        if not len(row):
            continue
        row = row.iloc[0]
        e = d["predicted_price"] - d["actual_price"]
        chk(f"RMSE {m} {tk} {w}", row["rmse"], float(np.sqrt(np.mean(e ** 2))))
        x = (d["predicted_return"] > 0).astype(int).to_numpy()
        y = (d["actual_return"] > 0).astype(int).to_numpy()
        chk(f"DA {m} {tk} {w}", row["dir_acc"], 100 * float(np.mean(x == y)))
        if m != "rw":
            chk(f"PT p {m} {tk} {w}", row["pt_p"], pt(x, y), tol=1e-6)

# 4. Holm adjustment reproduces the per-family adjusted p-values
hol = pd.read_csv(T / "holm_corrected_results.csv")
bad = 0
for fam, g in hol.groupby("holm_family"):
    p = g["pt_p"].to_numpy()
    ok = np.isfinite(p)
    if ok.sum() == 0:
        continue
    q = p[ok]
    o = np.argsort(q)
    adj = np.empty_like(q)
    run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (len(q) - r) * q[i]))
        adj[i] = run
    if not np.allclose(adj, g["pt_p_holm"].to_numpy()[ok], atol=1e-12):
        bad += 1
checks.append({"check": "Holm-adjusted p-values (all families)", "table_value": 0, "recomputed": bad,
               "pass": bad == 0, "note": "independent re-implementation"})

# 5. overall table = mean of per-ticker values
ov = pd.read_csv(T / "overall_metrics.csv")
for _, r in ov[(ov["experiment"] == "main")].iterrows():
    g = ptm[(ptm["test_window"] == r["test_window"]) & (ptm["model"] == r["model"])] if r["horizon"] == 1 else None
    if g is not None and len(g):
        chk(f"overall RMSE mean {r['model']} {r['test_window']}", r["rmse"], g["rmse"].mean())
        chk(f"overall DA mean {r['model']} {r['test_window']}", r["dir_acc"], g["dir_acc"].mean())

# 6. every-origin series: one forecast per origin, origins consecutive
bad = 0
cad = sorted((PRED / "cadence").glob("*_every_origin__*.parquet"))
for f in cad:
    o = pd.read_parquet(f, columns=["origin_index"])["origin_index"].to_numpy()
    if len(set(o)) != len(o) or not np.array_equal(np.sort(o), np.arange(o.min(), o.min() + len(o))):
        bad += 1
checks.append({"check": f"every-origin series: unique, consecutive origins ({len(cad)} series)", "table_value": 0,
               "recomputed": bad, "pass": bad == 0, "note": "assembled from 50-origin blocks"})

c = pd.DataFrame(checks)
c.to_csv(OUT, index=False)
print(f"{c['pass'].sum()} / {len(c)} checks passed -> {OUT}")
print(c[~c["pass"]].to_string()[:3000])
