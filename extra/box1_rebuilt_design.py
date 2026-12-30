"""Box 1: the single-split design of Xiao et al. (2022) with one element changed at a time.

    python -m extra.box1_rebuilt_design            # table from the saved forecasts
    python -m extra.box1_rebuilt_design --train    # estimate every model again (downloads the highs), then the table

Daily highs of Apple, Alphabet, Amazon and Netflix; test year 2018 (251 days). ARIMA(1,0,1) is fitted on
2016-2017; the LSTM (3 layers x 100 units, dropout 0.1, 60-day window) is trained on 2010-2015 and validated on
2016-2017. The source does not state epochs, batch size, learning rate, scaler scope or price adjustment and
names a cross-entropy loss. Choices here: squared-error loss, the training loop of src/nn_training.py, a min-max
scaler fitted on the training block only, split-adjusted highs. Absolute RMSEs are not comparable with the source.

Models: arima_single_split (one fit, no new prices), arima_fixed_coefficients (one fit, each new price given),
arima_walk_forward (re-estimated daily), lstm_* (min-max scaling) and lstm_return_* (log-prices relative to the
last one, divided by the training standard deviation of log-returns), each with one fit (single_split) or
retrained every 63 days (walk_forward, Computational-Budget Sensitivity Protocol), and random_walk.
Forecasts: results/predictions/box1/box1_forecasts.parquet. Table: results/tables/box1_results.csv.
"""
import sys

import numpy as np
import pandas as pd

from src import config as C
from src.statistical_tests import diebold_mariano, holm, pesaran_timmermann

STOCKS = ["AAPL", "GOOGL", "AMZN", "NFLX"]
ORDER = ["arima_single_split", "arima_fixed_coefficients", "arima_walk_forward", "lstm_single_split",
         "lstm_walk_forward", "lstm_return_single_split", "lstm_return_walk_forward", "random_walk"]
WINDOW, RETRAIN = 60, 63
P = C.paths()
SAVED = P["predictions"] / "box1" / "box1_forecasts.parquet"


def highs():
    f = P["raw"] / "xiao_high_2010_2018.csv"
    if not f.exists():
        import yfinance as yf
        d = yf.download(STOCKS, start="2010-01-01", end="2019-01-01", auto_adjust=False, progress=False)["High"]
        d[STOCKS].to_csv(f)
    return pd.read_csv(f, index_col=0, parse_dates=True).dropna()


def arima_forecasts(x, i16, i18):
    from statsmodels.tsa.arima.model import ARIMA
    n = len(x) - i18
    one = ARIMA(x[i16:i18], order=(1, 0, 1)).fit()
    out = {"arima_single_split": np.asarray(one.forecast(n)),
           "arima_fixed_coefficients": np.asarray(one.append(x[i18:], refit=False).fittedvalues)[-n:]}
    roll, par = [], None
    for o in range(i18 - 1, i18 - 1 + n):
        m = ARIMA(x[i16:o + 1], order=(1, 0, 1))
        r = m.fit() if par is None else m.fit(start_params=par)
        par = r.params
        roll.append(float(r.forecast(1)[0]))
    out["arima_walk_forward"] = np.array(roll)
    return out


def lstm_forecast(x, n_train, n_val_end, origins, scaling, device):
    """Train on targets < n_train, validate on [n_train, n_val_end); forecast x[o + 1] for each origin o."""
    from src import lstm_model
    from src.nn_training import fit, predict
    logp = np.log(x)
    if scaling == "minmax":
        lo, hi = x[:n_train].min(), x[:n_train].max()
        z = (x - lo) / (hi - lo)
        inputs = lambda ks: np.stack([z[k - WINDOW:k] for k in ks])[..., None].astype("f4")
        target = lambda ks: z[ks].astype("f4")
        price = lambda p: p * (hi - lo) + lo
    else:
        s = np.std(np.diff(logp[:n_train]), ddof=1)
        inputs = lambda ks: np.stack([(logp[k - WINDOW:k] - logp[k - 1]) / s for k in ks])[..., None].astype("f4")
        target = lambda ks: ((logp[ks] - logp[ks - 1]) / s).astype("f4")
        price = lambda p: x[origins] * np.exp(p * s)
    tr, va = np.arange(WINDOW, n_train), np.arange(n_train, n_val_end)
    m, _ = fit(lambda: lstm_model.build(100, 3, 0.1), inputs(tr), target(tr), inputs(va), target(va), 1e-3,
               C.TrainConfig(), C.SEED, device)
    return price(predict(m, inputs(origins + 1), device))


def estimate():
    from src.nn_training import device
    dev, df, out = device(), highs(), []
    for t in STOCKS:
        x, d = df[t].to_numpy(float), df.index
        i16, i18 = int((d < "2016-01-01").sum()), int((d < "2018-01-01").sum())
        n = len(x) - i18
        o = np.arange(i18 - 1, i18 - 1 + n)
        f = arima_forecasts(x, i16, i18)
        for scaling, name in (("minmax", "lstm"), ("return", "lstm_return")):
            f[f"{name}_single_split"] = lstm_forecast(x, i16, i18, o, scaling, dev)
            w = np.empty(n)
            for s in range(0, n, RETRAIN):
                av = o[s] + 1                                 # prices x[0..o] are observed
                w[s:s + RETRAIN] = lstm_forecast(x, av - int(round(0.1 * (av - WINDOW))), av, o[s:s + RETRAIN], scaling, dev)
            f[f"{name}_walk_forward"] = w
        f["random_walk"] = x[o]
        out += [pd.DataFrame({"ticker": t, "model": k, "target_date": d[o + 1], "actual": x[o + 1], "previous": x[o],
                              "predicted": v}) for k, v in f.items()]
        print("estimated", t, flush=True)
    return pd.concat(out, ignore_index=True)


def table(forecasts):
    rows = []
    for (m, t), g in forecasts.groupby(["model", "ticker"]):
        e, e0 = g.predicted - g.actual, g.previous - g.actual
        rw = m == "random_walk"
        pt = pesaran_timmermann(g.predicted > g.previous, g.actual > g.previous)
        dm = {} if rw else diebold_mariano(e, e0, 1)
        rows.append({"ticker": t, "model": m, "n": len(g), "rmse": np.sqrt((e ** 2).mean()),
                     "rel_rmse_vs_rw": np.sqrt((e ** 2).mean() / (e0 ** 2).mean()), "dm_vs_rw": dm.get("dm_stat"),
                     "dm_p_vs_rw": dm.get("p_value"), "dir_acc": np.nan if rw else 100 * pt["hit_rate"],
                     "up_share": 100 * (g.actual > g.previous).mean(), "pt_p": pt["p_two_sided"]})
    r = pd.DataFrame(rows)
    for _, g in r.groupby("model"):
        r.loc[g.index, "pt_p_holm"] = holm(g.pt_p.to_numpy(float))
    return r


def main():
    if "--train" in sys.argv:
        f = estimate()
        SAVED.parent.mkdir(parents=True, exist_ok=True)
        f.to_parquet(SAVED, index=False)
    r = table(pd.read_parquet(SAVED))
    r.to_csv(P["tables"] / "box1_results.csv", index=False)
    print(r.pivot(index="ticker", columns="model", values="rmse").reindex(STOCKS)[ORDER].round(3).to_string())


if __name__ == "__main__":
    main()
