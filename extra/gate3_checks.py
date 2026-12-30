"""Gate 3 checks: close-to-close execution, exposure-matched benchmark, zero cost (Table E14).

    python -m extra.gate3_checks      -> results/tables/gate3_checks.csv
"""
import pandas as pd

from .common import MODELS, OUT, backtest, headline_forecasts


def main():
    rows = []
    for w in ("primary", "secondary"):
        p = headline_forecasts(w).sort_values("origin_index")
        for m in MODELS:
            sig = {t: (g.origin_index.to_numpy(), g.predicted_direction.to_numpy())
                   for t, g in p[p.model == m].groupby("ticker")}
            for timing in ("executable", "idealised"):
                for cost in (5.0, 0.0):
                    rows.append({"window": w, "model": m, "timing": timing, "cost_round_trip_bps": 2 * cost,
                                 **backtest(sig, w, timing, cost)})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "gate3_checks.csv", index=False)
    print(r.iloc[:, :12].round(2).to_string())


if __name__ == "__main__":
    main()
