"""Statistical power of the Pesaran-Timmermann test (Appendix E.10).

    python -m extra.power_analysis    -> results/tables/power_per_ticker.csv, power_gate2.csv

Minimum detectable effect: excess hit rate over independence found with 80 percent probability, at a
two-sided 5 percent level and at the first Holm step (0.05 / 10). power_gate2.csv gives the probability that
at least one of the ten tickers is significant when all share the same true excess (tickers independent).
"""
import numpy as np
import pandas as pd
from scipy import stats

from src.statistical_tests import pesaran_timmermann

from .common import OUT, headline_forecasts


def main():
    z, rows = stats.norm.isf, []
    for w in ("primary", "secondary"):
        for (m, t), g in headline_forecasts(w).groupby(["model", "ticker"]):
            x, y = g.predicted_direction.to_numpy(float), g.actual_direction.to_numpy(float)
            r = pesaran_timmermann(x, y)
            rows.append({"window": w, "model": m, "ticker": t, "n": len(g), "pred_up": x.mean(), "actual_up": y.mean(),
                         "se_pp": 100 * (r["hit_rate"] - r["P_star"]) / r["pt_stat"] if r["defined"] else np.nan})
    q = pd.DataFrame(rows)
    for k, a in (("unadjusted", 0.025), ("holm", 0.0025)):
        q["mde_" + k] = (z(a) + z(0.2)) * q.se_pp
    q.to_csv(OUT / "power_per_ticker.csv", index=False)
    g2 = [{"window": w, "model": m, "true_excess_pp": d,
           "p_at_least_one": 1 - np.prod([1 - stats.norm.sf(z(0.0025) - d / s) for s in g.se_pp.dropna()])}
          for (w, m), g in q.groupby(["window", "model"]) for d in (1, 2, 3, 4, 5)]
    g2 = pd.DataFrame(g2)
    g2.to_csv(OUT / "power_gate2.csv", index=False)
    print(q.groupby(["window", "model"])[["mde_unadjusted", "mde_holm"]].mean().round(2).to_string())
    print(g2.pivot_table(index=["window", "model"], columns="true_excess_pp", values="p_at_least_one").round(2).to_string())


if __name__ == "__main__":
    main()
