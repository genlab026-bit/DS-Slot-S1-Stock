"""Figures 2, 3 and S1-S9 of the paper, generated only from saved results (Figure 1: extra/gate_diagram.py).

File names keep the original order fig01-fig11; the paper numbers are in PAPER and in figure_manifest.csv.

    python -m src.visualization [--smoke]

400-DPI PNG + vector PDF. Colour order (colour-vision-deficiency safe,
Okabe-Ito): ARIMA blue, LSTM vermillion, PatchTST green, random walk grey.
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from . import config as C
from . import data_collection as D
from .preprocessing import make_split

COL = {"arima": "#0072B2", "lstm": "#D55E00", "patchtst": "#009E73", "rw": "#7f7f7f",
       "lstm_vix": "#CC79A7", "lstm_volume": "#E69F00", "always_up": "#000000"}
LAB = {"arima": "ARIMA", "lstm": "LSTM (Bayesian-tuned)", "patchtst": "PatchTST", "rw": "Random walk",
       "lstm_vix": "LSTM + VIX", "lstm_volume": "LSTM + volume", "always_up": "Always-up / buy-and-hold"}
WIN = {"primary": "Primary window", "secondary": "Secondary window (2018-2020)"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
                     "axes.labelsize": 10, "legend.fontsize": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 400, "figure.dpi": 100})

PAPER = {1: "S1", 2: "S2", 3: "S3", 4: "S4", 5: "2", 6: "S5", 7: "S6", 8: "S7", 9: "S8", 10: "3", 11: "S9"}


class F:
    def __init__(self, smoke=False):
        self.P = C.paths(smoke=smoke)
        self.T = self.P["tables"]
        self.out = self.P["figures"]
        self.preds = pd.read_parquet(self.P["root"] / "results" / "all_predictions.parquet")
        self.manifest = []

    def save(self, fig, name, num, caption_key, sources):
        for ext in ("png", "pdf"):
            fig.savefig(self.out / f"{name}.{ext}", bbox_inches="tight", dpi=400)
        plt.close(fig)
        self.manifest.append({"item": f"Figure {PAPER[num]}" if num in PAPER else "not in the paper", "file": f"figures/{name}.png",
                              "vector": f"figures/{name}.pdf", "description": caption_key,
                              "source_files": ";".join(sources), "script": "src/visualization.py"})

    # 1
    def fig1_split(self, ticker="AAPL"):
        vix = D.load(C.VIX, self.P)
        df = D.load(ticker, self.P)
        fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.6), sharey=False)
        for ax, w in zip(axes, C.WINDOWS):
            sp = make_split(ticker, df, w, vix)
            d, p = sp.dates, sp.price
            ax.plot(d[: sp.n_train], p[: sp.n_train], color="#0072B2", lw=0.8, label="Initial training window")
            ax.plot(d[sp.n_train:], p[sp.n_train:], color="#D55E00", lw=0.8, label="Test window (walk-forward)")
            if w == "secondary":
                post = df.loc[pd.Timestamp(C.SECONDARY_TEST_END) + pd.Timedelta(days=1):, "adj_close"]
                ax.plot(post.index, post.values, color="#cccccc", lw=0.6, label="Not loaded (after 2020-12-31)")
            o = sp.origins(1)
            for k in o[:: 63]:
                ax.axvline(d[k], color="0.6", lw=0.4, ls=":")
            ax.set_title(f"{WIN[w]}: train {d[0].date()} to {d[sp.n_train - 1].date()}, "
                         f"test {d[sp.n_train].date()} to {d[-1].date()} (n={sp.n - sp.n_train})")
            ax.set_ylabel("Adjusted close (USD)")
            ax.legend(loc="upper left", frameon=False)
        axes[1].set_xlabel("Date (Headline Protocol: every test day is a retraining origin; dotted lines:\nevery 63 test days, Computational-Budget Sensitivity Protocol only)")
        fig.tight_layout()
        self.save(fig, "fig01_chronological_split", 1, "Chronological split AAPL", ["data/processed/AAPL.csv"])

    def _flow(self, boxes, note, fc):
        """Boxes left to right in rows of three, joined by arrows, with a note underneath."""
        rows = (len(boxes) + 2) // 3
        fig, ax = plt.subplots(figsize=(7.2, 1.25 * rows + 0.8))
        ax.set_xlim(0, 3)
        ax.set_ylim(-0.75, rows)
        ax.axis("off")
        c = [(k % 3 + 0.5, rows - k // 3 - 0.5) for k in range(len(boxes))]
        for (x, y), txt in zip(c, boxes):
            ax.add_patch(FancyBboxPatch((x - 0.43, y - 0.34), 0.86, 0.68, boxstyle="round,pad=0.02", fc=fc, ec="0.3"))
            ax.text(x, y, txt, ha="center", va="center", fontsize=8.2)
        st = dict(arrowstyle="-|>", color="0.3", shrinkA=0, shrinkB=0)
        for (x1, y1), (x2, y2) in zip(c[:-1], c[1:]):
            if y1 == y2:
                ax.annotate("", (x2 - 0.45, y2), (x1 + 0.45, y1), arrowprops=st)
            else:                                        # wrap to the start of the next row
                ym = (y1 + y2) / 2
                ax.plot([x1, x1, x2], [y1 - 0.36, ym, ym], color="0.3", lw=1)
                ax.annotate("", (x2, y2 + 0.36), (x2, ym), arrowprops=st)
        ax.text(1.5, -0.4, note, ha="center", va="center", fontsize=9)
        return fig

    # 2
    def fig2_lstm_arch(self):
        cfg = pd.read_csv(self.T / "lstm_config.csv")
        cnt = lambda c: ", ".join(f"{k}: {v}" for k, v in cfg[c].value_counts().sort_index().items())
        fig = self._flow(["Input window (W x 1):\nlog-prices minus last value,\nscaled by training s.d.",
                          "LSTM stack:\n1-3 layers, H units,\ninter-layer dropout p", "Final hidden state\nof the top layer",
                          "Dropout p, then\nlinear layer (H to 1)", "Predicted log-return,\nscaled back",
                          "Price forecast:\nlast price x exp(return)"],
                         f"Number of the {len(cfg)} ticker-window studies selecting each value:\nlayers {{{cnt('num_layers')}}}; "
                         f"hidden units {{{cnt('hidden_units')}}};\nwindow {{{cnt('window')}}}; dropout {{{cnt('dropout')}}}", "#f2f2f2")
        self.save(fig, "fig02_lstm_architecture", 2, "LSTM architecture", ["results/tables/lstm_config.csv"])

    # 3
    def fig3_training(self, ticker="AAPL", window="primary"):
        tr = pd.read_csv(self.T / "optuna_trials.csv")
        tr = tr[(tr["ticker"] == ticker) & (tr["test_window"] == window)].sort_values("value")
        best = tr.iloc[0]
        fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.2), sharex=True)
        for _, r in tr.iloc[1:21].iterrows():
            axes[0].plot(np.arange(1, len(json.loads(r["user_attrs_val_curve"])) + 1),
                         json.loads(r["user_attrs_val_curve"]), color="0.75", lw=0.6)
        vc = json.loads(best["user_attrs_val_curve"])
        tcv = json.loads(best["user_attrs_train_curve"])
        e = np.arange(1, len(vc) + 1)
        axes[0].plot(e, tcv, color="#0072B2", lw=1.2, label="Best trial: training MSE")
        axes[0].plot(e, vc, color="#D55E00", lw=1.4, label="Best trial: validation MSE")
        axes[0].plot([], [], color="0.75", label="Next-best 20 trials: validation MSE")
        be = int(best["user_attrs_best_epoch"])
        for ax in axes:
            ax.axvline(be, color="k", ls="--", lw=0.8)
        axes[0].set_ylabel("MSE (scaled returns)")
        axes[0].legend(frameon=False)
        da = json.loads(best["user_attrs_val_da_curve"])
        axes[1].plot(e, 100 * np.array(da), color="#D55E00")
        axes[1].axhline(50, color="0.5", lw=0.6)
        axes[1].set_ylabel("Validation hit rate (%)")
        axes[1].set_xlabel(f"Epoch (dashed: restored epoch {be})")
        axes[0].set_title(f"{ticker}, {WIN[window].lower()}: initial training window, chronological validation block")
        fig.tight_layout()
        self.save(fig, "fig03_lstm_training_curves", 3, "LSTM training curves", ["results/tables/optuna_trials.csv"])

    # 4
    def fig4_patchtst_arch(self):
        cfg = pd.read_csv(self.T / "patchtst_config.csv")
        pl = ", ".join(f"L = {k}: {v}" for k, v in cfg["patch_length"].value_counts().sort_index().items())
        fig = self._flow(["Input window (<= 60 days):\nrelative log-prices,\ninstance normalisation",
                          "Non-overlapping patches:\nL in {4, 8, 16}, stride = L", "Linear patch embedding\n(d = 64), learned positions",
                          "Transformer encoder:\n3 layers, 8 heads,\nFFN 128, BatchNorm", "Flatten head:\ndirect h-step path",
                          "De-normalise: step h =\ncumulative log-return"],
                         f"Selected patch lengths in the {len(cfg)} ticker-window tunings: {pl}.\n"
                         f"Parameters: {int(cfg['n_params'].min()):,}-{int(cfg['n_params'].max()):,}.", "#eef6f1")
        self.save(fig, "fig04_patchtst_architecture", 4, "PatchTST architecture", ["results/tables/patchtst_config.csv"])

    # 5
    def fig5_actual_vs_pred(self, ticker="AAPL"):
        sel = ((self.preds["ticker"] == ticker) & (self.preds["test_window"] == "primary") &
               (self.preds["horizon"] == 1))
        d = self.preds[sel & (self.preds["experiment"] == "main")]
        # Section 4.7: the every-origin LSTM/PatchTST forecasts replace the every-63-day ones
        eo = self.preds[sel & (self.preds["experiment"] == "cadence")]
        for m in ("lstm", "patchtst"):
            g = eo[eo["model"] == f"{m}_every_origin"]
            if len(g):
                d = pd.concat([d[d["model"] != m], g.assign(model=m)])
        fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.0))
        for ax, last in zip(axes, (None, 60)):
            a = d[d["model"] == "rw"].sort_values("target_date")
            if last:
                cut = a["target_date"].iloc[-min(last, len(a))]
                a = a[a["target_date"] >= cut]
            ax.plot(a["target_date"], a["actual_price"], color="k", lw=1.0, label="Actual")
            for m in ("arima", "lstm", "patchtst"):
                g = d[d["model"] == m].sort_values("target_date")
                g = g[g["target_date"].isin(a["target_date"])]
                ax.plot(g["target_date"], g["predicted_price"], color=COL[m], lw=0.8, label=LAB[m], alpha=0.9)
            ax.plot(a["target_date"], a["predicted_price"], color=COL["rw"], lw=0.7, ls="--", label="Random walk (lagged price)")
            ax.set_ylabel("Adjusted close (USD)")
        axes[0].legend(ncol=3, frameon=False, fontsize=9)
        axes[1].set_title("Last 60 test days")
        fig.autofmt_xdate()
        fig.tight_layout()
        self.save(fig, "fig05_actual_vs_predicted_aapl", 5, "Actual vs predicted AAPL", ["results/all_predictions.parquet"])

    def _bars(self, ax, df, val, models, regimes, ref=None, base=None):
        x = np.arange(len(regimes))
        w = 0.8 / len(models)
        for i, m in enumerate(models):
            ys = [df[(df["model"] == m) & (df["volatility_regime"] == r)][val].mean() for r in regimes]
            b = base or 0
            ax.bar(x + (i - (len(models) - 1) / 2) * w, np.array(ys) - b, w, bottom=b, color=COL[m], label=LAB[m])
        ax.set_xticks(x)
        ax.set_xticklabels([r.capitalize() for r in regimes])

    # 6
    def fig6_da_regime(self):
        reg = pd.read_csv(self.T / "per_regime_metrics.csv")
        da = pd.read_csv(self.T / "per_regime_per_ticker.csv")
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.9), sharey=True)
        for ax, w in zip(axes, C.WINDOWS):
            r = reg[(reg["test_window"] == w) & (reg["horizon"] == 1)]
            self._bars(ax, r, "dir_acc", ["arima", "lstm", "patchtst"], ["calm", "turbulent"], base=50)
            dd = da[(da["test_window"] == w) & (da["model"] == "rw")]
            for j, rg in enumerate(["calm", "turbulent"]):
                up = dd[dd["volatility_regime"] == rg]["actual_up_pct"].mean()
                ax.hlines(up, j - 0.45, j + 0.45, color="k", ls=":", lw=1)
                ax.hlines(100 - up, j - 0.45, j + 0.45, color="0.5", ls=":", lw=1)
            ax.axhline(50, color="0.3", lw=0.6)
            ax.set_title(WIN[w])
        axes[0].set_ylabel("Mean directional accuracy (%)")
        axes[0].plot([], [], color="k", ls=":", label="Always-up (share of up days)")
        axes[0].plot([], [], color="0.5", ls=":", label="Always-down")
        fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="lower center")
        fig.tight_layout(rect=(0, 0.14, 1, 1))
        self.save(fig, "fig06_directional_accuracy_regimes", 6, "DA by regime",
                  ["results/tables/per_regime_metrics.csv", "results/tables/per_regime_per_ticker.csv"])

    # 7
    def fig7_rmse_regime(self):
        reg = pd.read_csv(self.T / "per_regime_metrics.csv")
        ov = pd.read_csv(self.T / "overall_metrics.csv")
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.9))
        for ax, w in zip(axes, C.WINDOWS):
            r = reg[(reg["test_window"] == w) & (reg["horizon"] == 1)]
            ms = ["arima", "lstm", "patchtst", "rw"]
            self._bars(ax, r, "nrmse_pct", ms, ["calm", "turbulent"])
            for i, m in enumerate(ms):
                v = ov[(ov["test_window"] == w) & (ov["horizon"] == 1) & (ov["model"] == m)]["nrmse_pct"].mean()
                ax.axhline(v, color=COL[m], ls="--", lw=0.7)
            ax.set_title(WIN[w])
        axes[0].set_ylabel("RMSE (% of mean price)")
        fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=4, loc="lower center")
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        self.save(fig, "fig07_rmse_regimes", 7, "RMSE by regime",
                  ["results/tables/per_regime_metrics.csv", "results/tables/overall_metrics.csv"])

    # 8
    def fig8_horizons(self):
        mh = pd.read_csv(self.T / "multi_horizon_metrics.csv")
        pt = pd.read_csv(self.T / "multi_horizon_per_ticker.csv")
        cif = self.T / "ci_directional_average.csv"   # from reviewer_analysis (full runs only)
        ci = pd.read_csv(cif) if cif.exists() else None
        if ci is not None:
            ci = ci[(ci["test_window"] == "primary") & ci["headline"]]
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.7))
        for m in ["arima", "lstm", "patchtst", "rw"]:
            g = mh[mh["model"] == m].sort_values("horizon")
            axes[0].plot(g["horizon"], g["nrmse_pct"], marker="o", color=COL[m], label=LAB[m])
            if m != "rw":
                x = g["horizon"] + {"arima": -0.35, "lstm": 0, "patchtst": 0.35}[m]
                y = g["dir_acc"].to_numpy()
                yerr = None
                if ci is not None:
                    k = ci[ci["model"] == m].set_index("horizon").loc[g["horizon"]]
                    yerr = [y - k["lo"].to_numpy(), k["hi"].to_numpy() - y]
                axes[1].errorbar(x, y, yerr=yerr, marker="o", ms=4,
                                 capsize=2.5, elinewidth=0.9, color=COL[m], label=LAB[m])
        up = pt[pt["model"] == "rw"].groupby("horizon")["actual_up_pct"].mean()
        axes[1].plot(up.index, up.values, color="k", ls="--", label="Always-up")
        axes[1].axhline(50, color="0.5", lw=0.6)
        for ax in axes:
            ax.set_xticks([1, 5, 21])
            ax.set_xlabel("Horizon (trading days)")
        axes[0].set_ylabel("RMSE (% of mean price)")
        axes[1].set_ylabel("Directional accuracy (%)")
        axes[0].legend(frameon=False, fontsize=9)
        axes[1].legend(frameon=False, fontsize=9)
        fig.tight_layout()
        self.save(fig, "fig08_multi_horizon", 8, "Multi-horizon",
                  ["results/tables/multi_horizon_metrics.csv", "results/tables/multi_horizon_per_ticker.csv"])

    # 9
    def fig9_exog(self):
        pt = pd.read_csv(self.T / "exogenous_feature_per_ticker.csv")
        tick = [t for t in C.TICKERS if t in set(pt["ticker"])]
        fig, axes = plt.subplots(2, 5, figsize=(7.2, 3.8), sharey=True)
        for ax, t in zip(axes.flat, tick):
            g = pt[pt["ticker"] == t]
            ms = ["lstm", "lstm_vix", "lstm_volume"]
            ax.bar(range(3), [g[g["model"] == m]["dir_acc"].iloc[0] for m in ms], color=[COL[m] for m in ms])
            ax.axhline(g[g["model"] == "rw"]["actual_up_pct"].iloc[0], color="k", ls="--", lw=0.8)
            ax.set_title(t, fontsize=10)
            ax.set_xticks([])
            ax.set_ylim(40, 65)
        axes[0, 0].set_ylabel("DA (%)")
        axes[1, 0].set_ylabel("DA (%)")
        handles = [plt.Rectangle((0, 0), 1, 1, color=COL[m]) for m in ["lstm", "lstm_vix", "lstm_volume"]]
        fig.legend(handles + [plt.Line2D([], [], color="k", ls="--")],
                   [LAB["lstm"], LAB["lstm_vix"], LAB["lstm_volume"], "Always-up"], ncol=4, frameon=False,
                   loc="lower center", fontsize=9)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        self.save(fig, "fig09_exogenous_features", 9, "Exogenous", ["results/tables/exogenous_feature_per_ticker.csv"])

    # 10
    def fig10_equity(self):
        cur = pd.read_parquet(self.P["backtests"] / "equity_curve_returns.parquet")
        cur = cur[(cur["test_window"] == "primary") & (cur["timing"] == "executable")]
        fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.0), sharex=True)
        for ax, t in zip(axes, ["AAPL", "MSFT", "BASKET"]):
            for m in ["arima", "lstm", "patchtst", "always_up"]:
                g = cur[(cur["model"] == m) & (cur["strategy"].isin(["long_short", "buy_and_hold"]))]
                if t == "BASKET":
                    s = g.groupby("date")["net_ret"].mean().sort_index()
                else:
                    s = g[g["ticker"] == t].set_index("date")["net_ret"].sort_index()
                ax.plot(s.index, np.cumprod(1 + s.values), color=COL[m], lw=0.9, label=LAB[m].replace("Always-up / buy", "Buy"))
            ax.axhline(1, color="0.5", lw=0.5)
            ax.set_title("Equal-weighted basket of ten tickers" if t == "BASKET" else t)
            ax.set_ylabel("Growth of 1 USD")
        fig.autofmt_xdate()
        fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=4, loc="lower center")
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        self.save(fig, "fig10_backtest_equity_curves", 10, "Equity curves", ["results/backtests/equity_curve_returns.parquet"])

    # 11
    def fig11_cadence(self):
        r = pd.read_csv(self.T / "retraining_sensitivity.csv")
        if r.empty:
            return
        if "horizon" in r:      # Figure S9 shows the h = 1 study of Section 4.7 (AAPL, MSFT)
            r = r[(r["horizon"] == 1) & r["ticker"].isin(["AAPL", "MSFT"])]
        r["run"] = r["ticker"] + " " + r["test_window"].str.capitalize() + " " + r["model"].map(
            {"lstm": "LSTM", "patchtst": "PatchTST"})
        runs = r["run"].unique()
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.4))
        x = np.arange(len(runs))
        for j, (cad, c) in enumerate([("every_63", "#56B4E9"), ("every_origin", "#D55E00")]):
            g = r[r["cadence"] == cad].set_index("run").reindex(runs)
            axes[0].bar(x + (j - .5) * .38, g["dir_acc"], .38, color=c, label={"every_63": "Every 63 test days", "every_origin": "Every origin"}[cad])
            axes[1].bar(x + (j - .5) * .38, g["rmse"], .38, color=c)
        axes[0].set_ylabel("Directional accuracy (%)")
        axes[0].set_ylim(40, 63)
        axes[1].set_ylabel("RMSE (USD)")
        for ax in axes:
            ax.set_xticks(x)
            ax.set_xticklabels(runs, fontsize=8.5, rotation=45, ha="right", rotation_mode="anchor")
        axes[0].legend(frameon=False, fontsize=9)
        fig.tight_layout()
        self.save(fig, "fig11_retraining_cadence", 11, "Cadence", ["results/tables/retraining_sensitivity.csv"])

    def figS_diagnostics(self):
        d = self.preds[(self.preds["experiment"] == "main") & (self.preds["horizon"] == 1)]
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
        for ax, w in zip(axes, C.WINDOWS):
            g = d[d["test_window"] == w]
            bins = np.linspace(-0.04, 0.04, 81)
            ax.hist(g[g["model"] == "rw"]["actual_return"], bins=bins, color="0.8", label="Realised", density=True)
            for m in ["arima", "lstm", "patchtst"]:
                ax.hist(g[g["model"] == m]["predicted_return"], bins=bins, histtype="step", color=COL[m],
                        label=LAB[m], density=True, lw=1)
            ax.set_yscale("log")
            ax.set_title(WIN[w])
            ax.set_xlabel("Daily log-return")
        fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=4, loc="lower center")
        fig.tight_layout(rect=(0, 0.09, 1, 1))
        self.save(fig, "figS1_forecast_return_distributions", "S1", "Predicted vs realised return distributions",
                  ["results/all_predictions.parquet"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    f = F(a.smoke)
    for fn in ["fig1_split", "fig2_lstm_arch", "fig3_training", "fig4_patchtst_arch", "fig5_actual_vs_pred",
               "fig6_da_regime", "fig7_rmse_regime", "fig8_horizons", "fig9_exog", "fig10_equity",
               "fig11_cadence", "figS_diagnostics"]:
        try:
            getattr(f, fn)()
            print("ok", fn, flush=True)
        except Exception as e:
            import traceback
            print("FAILED", fn, e)
            traceback.print_exc()
    pd.DataFrame(f.manifest).to_csv(f.P["tables"] / "figure_manifest.csv", index=False)


if __name__ == "__main__":
    main()
