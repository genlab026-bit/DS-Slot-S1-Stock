"""Diebold-Mariano tests on price errors and on log-return errors, side by side (Table E12).

    python -m extra.log_return_tests  -> results/tables/dm_log_returns.csv, dm_log_returns_summary.csv

Saved forecasts only; same common test days, Newey-West lag 2(h-1), HLN correction and Holm families as
Tables E8-E10.
"""
import numpy as np
import pandas as pd

from src.reviewer_analysis import MODELS, R
from src.statistical_tests import diebold_mariano, holm

from .common import OUT


def main():
    r = R()
    c, _ = r.main_common_of(r.preds_head)
    rows = []
    for (w, h, t), g in c.groupby(["test_window", "horizon", "ticker"]):
        if w == "secondary" and h > 1:
            continue
        pr, rr = (g.pivot(index="target_date", columns="model", values=v) for v in ("predicted_price", "predicted_return"))
        a = g.drop_duplicates("target_date").set_index("target_date").loc[pr.index]
        pairs = [(m, "rw") for m in MODELS + ["rw_drift"]] + ([(m, "rw_drift") for m in MODELS] if h > 1 else [])
        pairs += [("lstm", "arima"), ("patchtst", "arima"), ("patchtst", "lstm")]
        for m, ref in pairs:
            for scale, f, y in (("price", pr, a.actual_price), ("log_return", rr, a.actual_return)):
                e1, e2 = f[m] - y, f[ref] - y
                d = diebold_mariano(e1, e2, h)
                rows.append({"window": w, "horizon": h, "ticker": t, "model": m, "ref": ref, "scale": scale, "n": d["n"],
                             "rel_rmse": float(np.sqrt(np.mean(e1 ** 2) / np.mean(e2 ** 2))),
                             "dm_stat": d["dm_stat"], "p": d["p_value"]})
    d = pd.DataFrame(rows)
    key = ["window", "horizon", "model", "ref", "scale"]
    for _, g in d.groupby(key):
        d.loc[g.index, "p_holm"] = holm(g.p.to_numpy())
    d.to_csv(OUT / "dm_log_returns.csv", index=False)
    s = d.assign(better=(d.p <= .05) & (d.dm_stat < 0), worse=(d.p <= .05) & (d.dm_stat > 0),
                 better_holm=(d.p_holm <= .05) & (d.dm_stat < 0), worse_holm=(d.p_holm <= .05) & (d.dm_stat > 0))
    s = s.groupby(key)[["better", "worse", "better_holm", "worse_holm"]].sum()
    s.to_csv(OUT / "dm_log_returns_summary.csv")
    print(s.to_string())


if __name__ == "__main__":
    main()
