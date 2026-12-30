"""Builds every result table from the saved prediction records.

    python -m src.analysis [--smoke]

Conventions
* Headline comparisons use the common set of target dates shared by all
  compared models for a (ticker, window, horizon); dropped dates are counted.
* "Macro" = equal-weight mean of per-ticker metrics; "pooled" = computed on
  all ticker-days stacked (descriptive only for inference).
* Holm families: for a given (experiment, test window, horizon, model,
  regime/subset) the ten per-ticker PT p-values form one family.
* PT for h > 1 uses non-overlapping origins (every h-th) as the headline,
  because overlapping h-step outcomes are serially dependent; the
  overlapping-sample PT is reported as descriptive.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import data_collection as D
from .backtesting import basket, run_backtests
from .evaluation import directional, magnitude, mase_scale
from .preprocessing import make_split
from .statistical_tests import (
    clark_west,
    diebold_mariano,
    holm,
    pesaran_timmermann,
    two_proportion_z,
)

HEAD = ["arima", "lstm", "patchtst"]
REFS = ["rw", "rw_drift"]


def load_predictions(P) -> pd.DataFrame:
    # assembled series only: cadence block files sit in sub-folders, and baselines/ and box1/ belong to extra/
    fs = [f for d in ("main", "cadence", "exog", "prophet", "robust") for f in sorted((P["predictions"] / d).glob("*.parquet"))]
    df = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    df.to_parquet(P["predictions"] / "all_predictions.parquet.tmp")
    Path(P["predictions"] / "all_predictions.parquet.tmp").replace(P["root"] / "results" / "all_predictions.parquet")
    return df


def common(df, models):
    """Restrict to target dates shared by all `models` within each (ticker, window, horizon)."""
    d = df[df["model"].isin(models)]
    keys = ["ticker", "test_window", "horizon"]
    cnt = d.groupby(keys + ["target_date"])["model"].nunique().rename("k").reset_index()
    full = cnt[cnt["k"] == len(models)].drop(columns="k")
    out = d.merge(full, on=keys + ["target_date"])
    dropped = len(d) - len(out)
    return out, dropped


class A:
    def __init__(self, smoke=False):
        self.P = C.paths(smoke=smoke)
        self.T = self.P["tables"]
        self.preds = load_predictions(self.P)
        self.tickers = [t for t in C.TICKERS if t in set(self.preds["ticker"])]
        vix = D.load(C.VIX, self.P)
        self.splits = {(t, w): make_split(t, D.load(t, self.P), w, vix)
                       for t in self.tickers for w in C.WINDOWS}
        self.derived = []
        self.notes = {}
        self.preds_head = self.every_origin_head()

    def every_origin_head(self):
        """Section 4.7: the cadence expectation was not met on AAPL/MSFT (directional-accuracy
        change > 0.5 pp), so all tickers were re-run at every origin and the every-origin results
        replace the every-63-day results throughout Tables 4-9 and S7. A main-experiment LSTM/PatchTST
        series is replaced only when its every-origin series covers every origin; otherwise the
        every-63-day series is kept and listed in analysis_notes.json. self.preds keeps the
        every-63-day records (Computational-Budget Sensitivity Protocol: exogenous-feature, tuning and seed
        experiments, and the cadence sensitivity itself)."""
        df = self.preds
        cad = df[(df["experiment"] == "cadence") & df["model"].str.endswith("_every_origin")]
        replaced, kept = [], []
        drop = pd.Series(False, index=df.index)
        new = []
        for (m, t, w, h), g in cad.groupby(["model", "ticker", "test_window", "horizon"]):
            base_m = m.replace("_every_origin", "")
            n_exp = len(self.splits[(t, w)].origins(h))
            tag = f"{base_m}/{t}/{w}/h{h}"
            if len(g) != n_exp or g["origin_index"].nunique() != n_exp:
                kept.append(f"{tag} ({len(g)}/{n_exp} origins)")
                continue
            drop |= ((df["experiment"] == "main") & (df["model"] == base_m) & (df["ticker"] == t) &
                     (df["test_window"] == w) & (df["horizon"] == h))
            new.append(g.assign(model=base_m, experiment="main"))
            replaced.append(tag)
        self.notes["every_origin_replaces_every_63"] = {"replaced": replaced, "kept_every_63": kept}
        self.add("every_origin_series_replacing_every_63", len(replaced),
                 "Section 4.7 rule: every-origin series used in Tables 4-9 and S7", "analysis_notes.json")
        if not new:
            return df
        return pd.concat([df[~drop], *new], ignore_index=True)

    def add(self, name, value, desc, source):
        self.derived.append({"quantity": name, "value": value, "description": desc, "source": source})

    def scale(self, t, w, h):
        sp = self.splits[(t, w)]
        return mase_scale(sp.price[: sp.n_train], h)

    # ------------------------------------------------------------ per ticker
    def per_ticker(self, df, extra_keys=()):
        rows = []
        keys = ["experiment", "test_window", "horizon", "model", "ticker", *extra_keys]
        for k, g in df.groupby(keys):
            d = dict(zip(keys, k))
            r = {**d, **magnitude(g, self.scale(d["ticker"], d["test_window"], d["horizon"])),
                 **directional(g)}
            if d["horizon"] > 1:   # non-overlapping PT (headline for h>1)
                gn = g.sort_values("origin_index").iloc[:: d["horizon"]]
                pt = pesaran_timmermann(gn["predicted_direction"], gn["actual_direction"])
                r.update(pt_stat_overlapping=r["pt_stat"], pt_p_overlapping=r["pt_p"],
                         pt_stat=pt["pt_stat"], pt_p=pt["p_two_sided"], pt_defined=pt["defined"],
                         n_nonoverlap=len(gn), dir_acc_nonoverlap=100 * pt["hit_rate"])
            rows.append(r)
        out = pd.DataFrame(rows)
        # relative RMSE vs RW on identical dates
        base = out[out["model"] == "rw"].set_index(["test_window", "horizon", "ticker", *extra_keys])["rmse"]
        idx = list(zip(*[out[c] for c in ["test_window", "horizon", "ticker", *extra_keys]]))
        out["rmse_rw"] = [base.get(i, np.nan) for i in idx]
        out["rel_rmse_vs_rw"] = out["rmse"] / out["rmse_rw"]
        out["pct_improvement_vs_rw"] = 100 * (1 - out["rel_rmse_vs_rw"])
        # Holm within each family across tickers
        fam = ["experiment", "test_window", "horizon", "model", *extra_keys]
        out["pt_p_holm"] = np.nan
        for _, g in out.groupby(fam):
            out.loc[g.index, "pt_p_holm"] = holm(g["pt_p"].to_numpy())
        out["sig_raw_05"] = out["pt_p"] <= 0.05
        out["sig_holm_05"] = out["pt_p_holm"] <= 0.05
        return out

    def summarise(self, pt, extra_keys=()):
        keys = ["experiment", "test_window", "horizon", "model", *extra_keys]
        rows = []
        for k, g in pt.groupby(keys):
            d = dict(zip(keys, k))
            r = {**d, "n_tickers": len(g), "n_forecasts": int(g["n"].sum())}
            for c in ["rmse", "mae", "mape", "nrmse_pct", "mase", "rel_rmse_vs_rw", "pct_improvement_vs_rw",
                      "dir_acc", "pred_up_pct", "actual_up_pct", "zero_direction_pct"]:
                r[c] = g[c].mean()
            r["rmse_median"] = g["rmse"].median()
            r["sig_raw_count"] = int(g["sig_raw_05"].sum())
            r["sig_holm_count"] = int(g["sig_holm_05"].sum())
            r["pt_undefined_count"] = int((~g["pt_defined"].astype(bool)).sum())
            r["beats_rw_rmse_count"] = int((g["rel_rmse_vs_rw"] < 1).sum())
            rows.append(r)
        out = pd.DataFrame(rows)
        # lowest-RMSE count among headline models (incl. RW) per ticker
        out["lowest_rmse_count"] = 0
        for (e, w, h, *ek), g in pt[pt["model"].isin(HEAD + ["rw"])].groupby(
                ["experiment", "test_window", "horizon", *extra_keys]):
            winners = g.loc[g.groupby("ticker")["rmse"].idxmin(), "model"].value_counts()
            for m, c in winners.items():
                sel = (out["experiment"] == e) & (out["test_window"] == w) & (out["horizon"] == h) & (out["model"] == m)
                for kk, vv in zip(extra_keys, ek):
                    sel &= out[kk] == vv
                out.loc[sel, "lowest_rmse_count"] = c
        return out

    def pooled(self, df, keys):
        rows = []
        for k, g in df.groupby(keys):
            d = dict(zip(keys, k))
            h = d.get("horizon", 1)
            gn = g if h == 1 else g.sort_values(["ticker", "origin_index"]).groupby("ticker").apply(
                lambda x: x.iloc[::h]).reset_index(drop=True)
            pt = pesaran_timmermann(gn["predicted_direction"], gn["actual_direction"])
            e = g["predicted_price"] - g["actual_price"]
            rows.append({**d, "n_pooled": len(gn), "pooled_dir_acc": 100 * pt["hit_rate"],
                         "pooled_pt_z": pt["pt_stat"], "pooled_pt_p": pt["p_two_sided"],
                         "pooled_rmse": float(np.sqrt(np.mean(e ** 2))),
                         "pooled_mae": float(np.mean(np.abs(e))),
                         "label": "descriptive only (cross-sectional dependence ignored)"})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------ tables
    def dataset_stats(self):
        meta = json.loads((self.P["metadata"] / "data_collection_meta.json").read_text())
        rows = []
        for t in C.TICKERS + [C.VIX]:
            m = meta["tickers"].get(t, {})
            r = {"ticker": t, "first_date": m.get("first_date"), "last_date": m.get("last_date"),
                 "n_obs": m.get("n_obs"), "span_years": m.get("span_years"),
                 "max_gap_days": m.get("max_gap_days"), "duplicates_removed": m.get("duplicates_removed"),
                 "invalid_prices_removed": m.get("invalid_prices_removed"), "eligible": m.get("eligible"),
                 "reason": m.get("reason")}
            if t in self.tickers:
                for w in C.WINDOWS:
                    sp = self.splits[(t, w)]
                    r.update({f"{w}_n_series": sp.n, f"{w}_n_train": sp.n_train, f"{w}_n_test": sp.n - sp.n_train,
                              f"{w}_train_start": str(sp.dates[0].date()),
                              f"{w}_train_end": str(sp.dates[sp.n_train - 1].date()),
                              f"{w}_test_start": str(sp.dates[sp.n_train].date()),
                              f"{w}_test_end": str(sp.dates[-1].date()),
                              f"{w}_origins_h1": len(sp.origins(1)),
                              f"{w}_regime_threshold": float(np.nanmedian(pd.Series(np.diff(sp.logp[:sp.n_train])).rolling(21).std()))})
                    if w == "primary":
                        r["vix_missing_on_stock_dates"] = sp.info.get("vix_missing_on_stock_dates")
                        r["nonpositive_volume_days"] = sp.info.get("nonpositive_volume_days")
                lr = np.diff(self.splits[(t, "primary")].logp)
                r.update(mean_daily_log_return=lr.mean(), sd_daily_log_return=lr.std(ddof=1),
                         share_up_days=100 * (lr > 0).mean())
            rows.append(r)
        df = pd.DataFrame(rows)
        df.to_csv(self.T / "dataset_stats.csv", index=False)
        e = df[df["ticker"].isin(self.tickers)]
        self.add("n_eligible_tickers", int(e["eligible"].sum()), "tickers passing all criteria", "dataset_stats.csv")
        self.add("obs_min", int(e["n_obs"].min()), "min observations", "dataset_stats.csv")
        self.add("obs_max", int(e["n_obs"].max()), "max observations", "dataset_stats.csv")
        self.add("primary_test_start_min", e["primary_test_start"].min(), "", "dataset_stats.csv")
        self.add("primary_test_start_max", e["primary_test_start"].max(), "", "dataset_stats.csv")
        self.add("primary_ntest_min", int(e["primary_n_test"].min()), "", "dataset_stats.csv")
        self.add("primary_ntest_max", int(e["primary_n_test"].max()), "", "dataset_stats.csv")
        self.add("secondary_ntest_min", int(e["secondary_n_test"].min()), "", "dataset_stats.csv")
        self.add("secondary_ntest_max", int(e["secondary_n_test"].max()), "", "dataset_stats.csv")
        return df

    def configs(self):
        R = self.P["runs"]
        rows = []
        for t in self.tickers:
            for w in C.WINDOWS:
                f = R / f"arima__{t}__{w}.json"
                if f.exists():
                    rows.append(json.loads(f.read_text()))
        pd.DataFrame(rows).to_csv(self.T / "arima_config.csv", index=False)
        lrows, prows, trials, ptrials = [], [], [], []
        O = self.P["optuna"]
        for t in self.tickers:
            for w in C.WINDOWS:
                f = O / f"best_lstm__{t}__{w}.json"
                if f.exists():
                    b = json.loads(f.read_text())
                    tr = pd.read_csv(O / f"trials_lstm__{t}__{w}.csv")
                    best = tr.loc[tr["value"].idxmin()]
                    lrows.append({"ticker": t, "test_window": w, **b["params"], "best_val_mse": b["best_val_mse"],
                                  "n_trials": b["n_trials"],
                                  "n_unique_configs": int(tr[[c for c in tr.columns if c.startswith("params_")]]
                                                          .drop_duplicates().shape[0]),
                                  "search_time_s": b["search_time_s"],
                                  # robust to resumed studies: sum of per-trial wall times
                                  "search_time_trials_s": float((pd.to_datetime(tr["datetime_complete"])
                                                                 - pd.to_datetime(tr["datetime_start"]))
                                                                .dt.total_seconds().sum()),
                                  "n_incomplete_trials": int((tr["state"] != "COMPLETE").sum())
                                  if "state" in tr else 0,
                                  "best_epoch": best.get("user_attrs_best_epoch"),
                                  "n_params": best.get("user_attrs_n_params")})
                    trials.append(tr)
                f = O / f"best_patchtst__{t}__{w}.json"
                if f.exists():
                    b = json.loads(f.read_text())
                    tp = pd.read_csv(O / f"trials_patchtst__{t}__{w}.csv")
                    sel = tp[tp["patch_length"] == b["params"]["patch_length"]].iloc[0]
                    prows.append({"ticker": t, "test_window": w, **b["params"], "stride": b["params"]["patch_length"],
                                  "num_patches": sel["num_patches"], "truncated_oldest_obs": sel["truncated_oldest_obs"],
                                  "val_mse": sel["val_mse"], "n_params": sel["n_params"],
                                  "n_candidates": b["n_candidates"], "search_time_s": b["search_time_s"]})
                    ptrials.append(tp)
        pd.DataFrame(lrows).to_csv(self.T / "lstm_config.csv", index=False)
        pd.DataFrame(prows).to_csv(self.T / "patchtst_config.csv", index=False)
        if trials:
            pd.concat(trials).to_csv(self.T / "optuna_trials.csv", index=False)
        if ptrials:
            pd.concat(ptrials).drop(columns=["train_curve", "val_curve"]).to_csv(
                self.T / "patchtst_tuning_trials.csv", index=False)

    @staticmethod
    def main_common_of(preds):
        df = preds[preds["experiment"] == "main"]
        rows_pt, drops = [], {}
        for (w, h), g in df.groupby(["test_window", "horizon"]):
            models = [m for m in HEAD + REFS if m in set(g["model"])]
            c, dropped = common(g, models)
            drops[f"{w}_h{h}"] = dropped
            rows_pt.append(c)
        return pd.concat(rows_pt), drops

    def main_tables(self):
        # every table except the exogenous-feature, robustness and cadence ones uses the
        # every-origin LSTM/PatchTST series (Section 4.7)
        cm, drops = self.main_common_of(self.preds_head)
        self.main_common = cm
        self.main_common_63, drops63 = self.main_common_of(self.preds)
        self.notes["common_date_drops_every_63"] = drops63
        pt = self.per_ticker(cm)
        pt.to_csv(self.T / "per_ticker_metrics.csv", index=False)
        ov = self.summarise(pt)
        pooled = self.pooled(cm, ["experiment", "test_window", "horizon", "model"])
        ov = ov.merge(pooled[["experiment", "test_window", "horizon", "model", "pooled_rmse", "pooled_mae",
                              "pooled_dir_acc"]], how="left")
        ov.to_csv(self.T / "overall_metrics.csv", index=False)
        self.notes["common_date_drops"] = drops
        h1 = pt[pt["horizon"] == 1]
        cols = ["test_window", "ticker", "model", "n", "dir_acc", "pred_up_pct", "actual_up_pct",
                "pred_down_pct", "actual_down_pct", "tp_up_up", "fp_up_down", "fn_down_up", "tn_down_down",
                "zero_direction_pct", "pt_stat", "pt_p", "pt_p_holm", "sig_raw_05", "sig_holm_05", "pt_defined"]
        da = h1[cols].copy()
        # naive directional baselines on the same dates
        base = []
        for (w, t), g in cm[(cm["horizon"] == 1) & (cm["model"] == "rw")].groupby(["test_window", "ticker"]):
            y = g["actual_direction"].to_numpy()
            sp = self.splits[(t, w)]
            r = np.diff(sp.logp)
            o = g["origin_index"].to_numpy()
            ups = np.cumsum(r > 0)          # ups[o-1] = # up days among r[1..o]
            maj = (ups[o - 1] / o > 0.5).astype(int)     # expanding, ex-ante
            train_maj = int((r[: sp.n_train - 1] > 0).mean() > 0.5)
            for name, x in [("always_up", np.ones_like(y)), ("always_down", np.zeros_like(y)),
                            ("majority_expanding", maj), ("majority_train", np.full_like(y, train_maj))]:
                base.append({"test_window": w, "ticker": t, "model": name, "n": len(y),
                             "dir_acc": 100 * np.mean(x == y), "pred_up_pct": 100 * x.mean(),
                             "actual_up_pct": 100 * y.mean(), "pt_defined": False})
        da = pd.concat([da, pd.DataFrame(base)], ignore_index=True)
        da.to_csv(self.T / "directional_accuracy.csv", index=False)
        # Pre-registered decision rule (manuscript, Disclosure Statements - Pre-registration):
        # a neural model offers a material directional advantage only if its ticker-averaged DA
        # exceeds max(ARIMA, always-up) by >= 3.0 pp AND >= 1 ticker is Holm-significant (5%).
        rule = []
        for w, g in da.groupby("test_window"):
            mean_da = g.groupby("model")["dir_acc"].mean()
            bench = max(mean_da.get("arima", np.nan), mean_da.get("always_up", np.nan))
            for m in ("lstm", "patchtst"):
                if m not in mean_da:
                    continue
                gm = g[g["model"] == m]
                margin = mean_da[m] - bench
                n_sig = int(gm["sig_holm_05"].fillna(False).astype(bool).sum())
                ok = bool(margin >= 3.0 and n_sig >= 1)
                rule.append({"test_window": w, "model": m, "mean_dir_acc": mean_da[m],
                             "arima_mean_dir_acc": mean_da.get("arima", np.nan),
                             "always_up_mean_dir_acc": mean_da.get("always_up", np.nan),
                             "benchmark": bench, "margin_pp": margin, "n_tickers_holm_sig": n_sig,
                             "criterion_margin_ge_3pp": bool(margin >= 3.0),
                             "criterion_holm_sig_ge_1": n_sig >= 1, "material_advantage": ok})
                self.add(f"decision_rule_{w}_{m}", ok,
                         f"pre-registered rule: margin {margin:.2f} pp vs max(ARIMA, always-up); "
                         f"{n_sig} Holm-significant tickers", "directional_accuracy.csv")
        pd.DataFrame(rule).to_csv(self.T / "preregistered_decision_rule.csv", index=False)
        ptres = pt[["experiment", "test_window", "horizon", "model", "ticker", "n", "dir_acc", "pt_stat", "pt_p",
                    "pt_p_one_sided", "pt_defined", "sig_raw_05"] +
                   [c for c in ["n_nonoverlap", "pt_stat_overlapping", "pt_p_overlapping"] if c in pt]]
        ptres.to_csv(self.T / "pt_test_results.csv", index=False)
        hol = pt[["experiment", "test_window", "horizon", "model", "ticker", "pt_p", "pt_p_holm",
                  "sig_raw_05", "sig_holm_05"]].copy()
        hol["holm_family"] = hol["experiment"] + "|" + hol["test_window"] + "|h" + hol["horizon"].astype(str) + "|" + hol["model"]
        hol.to_csv(self.T / "holm_corrected_results.csv", index=False)
        pooled.to_csv(self.T / "pooled_pt_statistics.csv", index=False)
        mh = ov[(ov["test_window"] == "primary")]
        mh.to_csv(self.T / "multi_horizon_metrics.csv", index=False)
        pt[pt["test_window"] == "primary"].to_csv(self.T / "multi_horizon_per_ticker.csv", index=False)
        return pt, ov

    def dm_tables(self):
        cm = self.main_common
        pairs = [("lstm", "arima"), ("lstm", "rw"), ("arima", "rw"), ("patchtst", "rw"),
                 ("patchtst", "arima"), ("patchtst", "lstm"), ("rw_drift", "rw")]
        rows = []
        for (w, h, t), g in cm.groupby(["test_window", "horizon", "ticker"]):
            piv = g.pivot_table(index="target_date", columns="model",
                                values=["predicted_price", "predicted_return"], aggfunc="first")
            act = g.drop_duplicates("target_date").set_index("target_date").loc[piv.index]
            for a, b in pairs:
                if a not in piv["predicted_price"] or b not in piv["predicted_price"]:
                    continue
                e1 = piv["predicted_price"][a] - act["actual_price"]
                e2 = piv["predicted_price"][b] - act["actual_price"]
                r = diebold_mariano(e1, e2, h)
                row = {"test_window": w, "horizon": h, "ticker": t, "model_1": a, "model_2": b, **r}
                if b == "rw" and a != "rw_drift":
                    cw = clark_west(act["actual_return"], piv["predicted_return"][b],
                                    piv["predicted_return"][a], h)
                    row.update(cw_stat=cw["cw_stat"], cw_p_one_sided=cw["p_one_sided"])
                rows.append(row)
        dm = pd.DataFrame(rows)
        dm["dm_p_holm"] = np.nan
        dm["cw_p_holm"] = np.nan
        for _, g in dm.groupby(["test_window", "horizon", "model_1", "model_2"]):
            dm.loc[g.index, "dm_p_holm"] = holm(g["p_value"].to_numpy())
            if "cw_p_one_sided" in g:
                dm.loc[g.index, "cw_p_holm"] = holm(g["cw_p_one_sided"].to_numpy())
        # p is undefined when the two forecasts are identical (an ARIMA(0,1,0) is the random walk)
        dm["dm_outcome_05"] = np.where(~(dm["p_value"] <= 0.05), "not different",
                                       np.where(dm["dm_stat"] < 0, "model_1 more accurate", "model_1 less accurate"))
        dm.to_csv(self.T / "diebold_mariano_results.csv", index=False)
        summ = dm.groupby(["test_window", "horizon", "model_1", "model_2", "dm_outcome_05"]).size().unstack(fill_value=0)
        summ.to_csv(self.T / "diebold_mariano_summary.csv")
        cw = dm.dropna(subset=["cw_stat"]).groupby(["test_window", "horizon", "model_1"]).agg(
            cw_sig_raw=("cw_p_one_sided", lambda p: int((p <= 0.05).sum())),
            cw_sig_holm=("cw_p_holm", lambda p: int((p <= 0.05).sum())), n=("ticker", "size"))
        cw.to_csv(self.T / "clark_west_summary.csv")

    def regimes(self):
        from .volatility_regimes import original_labels
        cm = self.main_common
        cm1 = cm[cm["horizon"] == 1]
        pt = self.per_ticker(cm1, extra_keys=("volatility_regime",))
        pt.to_csv(self.T / "per_regime_per_ticker.csv", index=False)
        s = self.summarise(pt, extra_keys=("volatility_regime",))
        # calm-minus-turbulent DA difference (pooled two-proportion z, descriptive)
        s.to_csv(self.T / "per_regime_metrics.csv", index=False)
        # sensitivity: original outcome-conditioned definition
        parts = []
        for (t, w), g in cm1.groupby(["ticker", "test_window"]):
            sp = self.splits[(t, w)]
            lab, _, thr = original_labels(sp, g["origin_index"].to_numpy())
            parts.append(g.assign(volatility_regime=lab, regime_threshold_original=thr))
        cs = pd.concat(parts)
        pts = self.per_ticker(cs, extra_keys=("volatility_regime",))
        ss = self.summarise(pts, extra_keys=("volatility_regime",))
        ss.insert(0, "definition", "original: RV window ends on target day; test-period median (outcome-conditioned)")
        ss.to_csv(self.T / "per_regime_sensitivity.csv", index=False)
        rows = []
        for (w, m), g in cm1.groupby(["test_window", "model"]):
            a = g[g["volatility_regime"] == "calm"]
            b = g[g["volatility_regime"] == "turbulent"]
            k1 = int((a["predicted_direction"] == a["actual_direction"]).sum())
            k2 = int((b["predicted_direction"] == b["actual_direction"]).sum())
            z = two_proportion_z(k1, len(a), k2, len(b)) if len(a) and len(b) else {"z": np.nan, "p_two_sided": np.nan}
            rows.append({"test_window": w, "model": m, "n_calm": len(a), "n_turbulent": len(b),
                         "da_calm_pooled": 100 * k1 / max(len(a), 1), "da_turb_pooled": 100 * k2 / max(len(b), 1),
                         "z_calm_minus_turb": z["z"], "p_two_sided": z["p_two_sided"],
                         "label": "descriptive (pooled across tickers)"})
        pd.DataFrame(rows).to_csv(self.T / "regime_difference_tests.csv", index=False)

    def exogenous(self):
        df = self.preds
        ex = df[(df["experiment"].isin(["main", "exog"])) & (df["test_window"] == "primary") & (df["horizon"] == 1)]
        models = ["lstm", "lstm_vix", "lstm_volume", "arima", "rw"]
        ex = ex[ex["model"].isin(models)]
        if ex["model"].nunique() < 3:
            return
        c, dropped = common(ex, [m for m in models if m in set(ex["model"])])
        c = c.assign(experiment="exog")
        pt = self.per_ticker(c)
        pt.to_csv(self.T / "exogenous_feature_per_ticker.csv", index=False)
        s = self.summarise(pt)
        rows = []
        for t, g in c.groupby("ticker"):
            piv = g.pivot_table(index="target_date", columns="model", values="predicted_price", aggfunc="first")
            act = g.drop_duplicates("target_date").set_index("target_date").loc[piv.index, "actual_price"]
            for m in ("lstm_vix", "lstm_volume"):
                if m in piv:
                    r = diebold_mariano(piv[m] - act, piv["lstm"] - act, 1)
                    rows.append({"ticker": t, "model_1": m, "model_2": "lstm", **r})
        dm = pd.DataFrame(rows)
        if len(dm):
            dm["dm_p_holm"] = np.nan
            for _, g in dm.groupby("model_1"):
                dm.loc[g.index, "dm_p_holm"] = holm(g["p_value"].to_numpy())
            dm.to_csv(self.T / "exogenous_dm_vs_univariate.csv", index=False)
        reg = self.summarise(self.per_ticker(c, extra_keys=("volatility_regime",)), extra_keys=("volatility_regime",))
        s.to_csv(self.T / "exogenous_feature_metrics.csv", index=False)
        reg.to_csv(self.T / "exogenous_feature_per_regime.csv", index=False)
        pooled = self.pooled(c, ["experiment", "test_window", "horizon", "model"])
        pooled.to_csv(self.T / "pooled_pt_exogenous.csv", index=False)

    def prophet(self):
        df = self.preds
        out = {}
        for name in ("default", "reconfigured"):
            m = f"prophet_{name}"
            d = df[df["model"].isin([m, "arima", "rw"]) & (df["horizon"] == 1) &
                   df["experiment"].isin(["main", "prophet"])]
            if m not in set(d["model"]):
                continue
            c, _ = common(d, [m, "arima", "rw"])
            c = c.assign(experiment="prophet")
            pt = self.per_ticker(c)
            s = self.summarise(pt)
            pooled = self.pooled(c, ["experiment", "test_window", "horizon", "model"])
            s = s.merge(pooled[["test_window", "model", "pooled_pt_p", "pooled_dir_acc"]], how="left")
            # Gaussian-approx CRPS in log-price units (80 % interval -> sigma)
            g = c[c["model"] == m]
            mu = np.log(g["predicted_price"])
            sig = (g["pi_upper_logp"] - g["pi_lower_logp"]) / (2 * 1.2815515655446004)
            y = np.log(g["actual_price"])
            from scipy.stats import norm
            z = (y - mu) / sig
            crps = sig * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))
            cov = ((y >= g["pi_lower_logp"]) & (y <= g["pi_upper_logp"]))
            cr = g.assign(crps=crps.to_numpy(), covered=cov.to_numpy()).groupby("test_window").agg(
                crps_logp_mean=("crps", "mean"), pi80_coverage_pct=("covered", lambda v: 100 * v.mean()))
            s = s.merge(cr, left_on="test_window", right_index=True, how="left")
            s.loc[s["model"] != m, ["crps_logp_mean", "pi80_coverage_pct"]] = np.nan
            runs = [json.loads(f.read_text()) for f in self.P["runs"].glob(f"{m}__*.json")]
            if runs:
                s.attrs["daily_spread_max"] = max(r.get("daily_component_spread", np.nan) for r in runs)
                self.add(f"{m}_daily_component_max_spread", s.attrs["daily_spread_max"],
                         "max-min of fitted daily seasonal term over training dates (0 => inert)", "runs/*.json")
            s.to_csv(self.T / f"prophet_{name}_results.csv", index=False)
            pt.to_csv(self.T / f"prophet_{name}_per_ticker.csv", index=False)
            out[name] = s
        if "reconfigured" in out:
            s = out["reconfigured"]
            pr = s[(s["test_window"] == "primary")]
            rm = pr[pr["model"] == "prophet_reconfigured"]["rmse"].iloc[0]
            ra = pr[pr["model"] == "arima"]["rmse"].iloc[0]
            ratio = rm / ra
            decision = "reinstate" if ratio <= 1.2 else "retain in Appendix C"
            self.add("prophet_reconfigured_rmse_over_arima_primary", ratio,
                     "decision rule: <= 1.20 reinstates Prophet", "prophet_reconfigured_results.csv")
            self.add("prophet_decision", decision, "Appendix C decision rule outcome", "prophet_reconfigured_results.csv")
            self.notes["prophet_decision"] = decision

    def cadence(self):
        """Table S9: every-origin versus every-63-day retraining, per ticker, window and horizon,
        on the target dates both series share (every-63-day records from self.preds)."""
        df = self.preds
        cad = df[df["experiment"] == "cadence"]
        if cad.empty:
            pd.DataFrame().to_csv(self.T / "retraining_sensitivity.csv", index=False)
            return
        rows, dms = [], []
        btf = self.P["runs"] / "cadence_block_times.csv"
        bt = pd.read_csv(btf) if btf.exists() else None
        for (t, w, m, h), g in cad.groupby(["ticker", "test_window", "model", "horizon"]):
            base_m = m.replace("_every_origin", "")
            b = df[(df["experiment"] == "main") & (df["model"] == base_m) & (df["ticker"] == t) &
                   (df["test_window"] == w) & (df["horizon"] == h)]
            dates = sorted(set(g["target_date"]) & set(b["target_date"]))
            for lab, d in (("every_63", b), ("every_origin", g)):
                d = d[d["target_date"].isin(dates)]
                mg = magnitude(d, self.scale(t, w, h))
                dr = directional(d)
                stem = f"{m if lab == 'every_origin' else base_m}__{t}__{w}__h{h}"
                runs = [json.loads(f.read_text()) for f in self.P["runs"].glob(f"{stem}*.json")
                        if f.stem == stem or f.stem[len(stem):].startswith("__")]
                ttime = sum(r["total_time_s"] for r in runs)
                nret = sum(r["n_retrains"] for r in runs)
                nblk, ntimed = (1, 1) if runs else (1, 0)
                if lab == "every_origin" and bt is not None:
                    # per-block compute times recovered from run records and worker logs;
                    # the series total is reported only when every block has a measured time
                    s = bt[(bt["model"] == base_m) & (bt["ticker"] == t) & (bt["window"] == w) & (bt["h"] == h)]
                    nblk, ntimed = len(s), int(s["time_s"].notna().sum())
                    ttime = float(s["time_s"].sum()) if ntimed == nblk else np.nan
                    nret = len(g)
                rows.append({"ticker": t, "test_window": w, "model": base_m, "horizon": h, "cadence": lab,
                             "n": len(d), "rmse": mg["rmse"], "mae": mg["mae"], "mape": mg["mape"],
                             "dir_acc": dr["dir_acc"], "pt_stat": dr["pt_stat"], "pt_p": dr["pt_p"],
                             "n_retrains": nret, "n_blocks": nblk,
                             "n_blocks_timed": ntimed, "total_time_s": ttime,
                             "complete": len(d) == len(self.splits[(t, w)].origins(h))})
            gi = g.set_index("target_date")
            bi = b.set_index("target_date")
            ix = gi.index.intersection(bi.index)
            rr = diebold_mariano(gi.loc[ix, "predicted_price"] - gi.loc[ix, "actual_price"],
                                 bi.loc[ix, "predicted_price"] - bi.loc[ix, "actual_price"], h)
            dms.append({"ticker": t, "test_window": w, "model": base_m, "horizon": h, **rr})
        r = pd.DataFrame(rows)
        for _, g in r.groupby(["ticker", "test_window", "model", "horizon"]):
            ref = g[g["cadence"] == "every_63"].iloc[0]
            r.loc[g.index, "delta_rmse_pct"] = 100 * (g["rmse"] / ref["rmse"] - 1)
            r.loc[g.index, "delta_da_pp"] = g["dir_acc"] - ref["dir_acc"]
        r.to_csv(self.T / "retraining_sensitivity.csv", index=False)
        pd.DataFrame(dms).to_csv(self.T / "retraining_sensitivity_dm.csv", index=False)

    def backtests(self):
        cm = self.main_common                # every-origin LSTM/PatchTST, as in Tables 4-9 and S7
        res, cur = run_backtests(cm, self.splits, ["arima", "lstm", "patchtst"])
        res.to_csv(self.T / "backtest_all.csv", index=False)
        base = res[(res["cost_round_trip_bps"] == 10) & (res["borrow_bps"] == 0)]
        base.to_csv(self.T / "backtest_results.csv", index=False)
        tcs = res.groupby(["test_window", "horizon", "timing", "strategy", "model", "cost_round_trip_bps", "borrow_bps"])[
            ["sharpe", "sharpe_gross", "ann_return_pct", "cum_return_pct", "max_drawdown_pct",
             "turnover_pct_per_period"]].mean().reset_index()
        tcs.to_csv(self.T / "transaction_cost_sensitivity.csv", index=False)
        if len(cur):
            cur.to_parquet(self.P["backtests"] / "equity_curve_returns.parquet")
            basket(cur).to_csv(self.T / "backtest_basket.csv", index=False)

    def error_analysis(self):
        cm = self.main_common                # every-origin LSTM/PatchTST, as in Tables 4-9 and S7
        rows, dist = [], []
        for (w, m), g in cm[cm["horizon"] == 1].groupby(["test_window", "model"]):
            parts = []
            for t, gt in g.groupby("ticker"):
                sp = self.splits[(t, w)]
                med = np.median(np.abs(np.diff(sp.logp[: sp.n_train])))
                q = np.abs(gt["predicted_return"])
                try:
                    terc = pd.qcut(q.rank(method="first"), 3, labels=["low", "mid", "high"])
                except ValueError:
                    terc = pd.Series(["low"] * len(gt), index=gt.index)
                parts.append(gt.assign(large_move=np.abs(gt["actual_return"]) > med, pred_tercile=terc.values))
            d = pd.concat(parts)
            err = d["predicted_direction"] != d["actual_direction"]
            fu = (d["predicted_direction"] == 1) & (d["actual_direction"] == 0)
            fd = (d["predicted_direction"] == 0) & (d["actual_direction"] == 1)
            sd_a = d["actual_return"].std()
            rows.append({
                "test_window": w, "model": m, "n": len(d), "error_rate_pct": 100 * err.mean(),
                "false_up_share_of_errors_pct": 100 * fu.sum() / max(err.sum(), 1),
                "false_down_share_of_errors_pct": 100 * fd.sum() / max(err.sum(), 1),
                "err_small_moves_pct": 100 * err[~d["large_move"]].mean(),
                "err_large_moves_pct": 100 * err[d["large_move"]].mean(),
                "err_low_pred_tercile_pct": 100 * err[d["pred_tercile"] == "low"].mean(),
                "err_high_pred_tercile_pct": 100 * err[d["pred_tercile"] == "high"].mean(),
                "err_calm_pct": 100 * err[d["volatility_regime"] == "calm"].mean(),
                "err_turbulent_pct": 100 * err[d["volatility_regime"] == "turbulent"].mean(),
                "mean_pred_return_bp": 1e4 * d["predicted_return"].mean(),
                "mean_actual_return_bp": 1e4 * d["actual_return"].mean(),
                "sd_pred_return_bp": 1e4 * d["predicted_return"].std(),
                "sd_actual_return_bp": 1e4 * sd_a,
                "sd_ratio_pred_over_actual": d["predicted_return"].std() / sd_a,
                "corr_pred_actual_return": d[["predicted_return", "actual_return"]].corr().iloc[0, 1]
                if d["predicted_return"].std() > 0 else np.nan,
                "pred_up_pct": 100 * d["predicted_direction"].mean(),
                "mean_price_error_usd": (d["predicted_price"] - d["actual_price"]).mean(),
                "label": "outcome-conditioned diagnostic; not a trading rule"})
            q = d["predicted_return"].quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
            dist.append({"test_window": w, "model": m, **{f"q{int(k * 100):02d}_bp": 1e4 * v for k, v in q.items()}})
        pd.DataFrame(rows).to_csv(self.T / "error_analysis.csv", index=False)
        pd.DataFrame(dist).to_csv(self.T / "forecast_return_distribution.csv", index=False)

    def latency(self):
        rows = []
        lat = self.P["metrics"] / "latency_raw.csv"
        L = pd.read_csv(lat) if lat.exists() else pd.DataFrame()
        R = self.P["runs"]
        def agg(pattern, key):
            vals = [json.loads(f.read_text()) for f in R.glob(pattern)]
            return vals
        for m in ["arima", "lstm", "patchtst", "prophet_default", "prophet_reconfigured", "lstm_vix", "lstm_volume"]:
            runs = [r for r in agg(f"{m}__*.json", m) if r.get("horizon", 1) == 1 and "__" not in str(r.get("model", ""))]
            if m in ("lstm", "patchtst"):
                runs = [json.loads(f.read_text()) for f in R.glob(f"{m}__*__h1.json")]
            if not runs:
                continue
            if m == "arima":
                init = [r["initial_fit_time_s"] for r in runs]
                tot = [r["initial_fit_time_s"] + r["walk_forward_time_s"] for r in runs]
                ret = [r["mean_update_time_s"] for r in runs]
            elif m.startswith("prophet"):
                init = [r["initial_fit_time_s"] for r in runs]
                tot = [r["walk_forward_time_s"] for r in runs]
                ret = [r["mean_refit_time_s"] for r in runs]
            else:
                init = [r["retrain_log"][0]["train_time_s"] for r in runs]
                tot = [r["total_time_s"] for r in runs]
                ret = [np.mean([x["train_time_s"] for x in r["retrain_log"]]) for r in runs]
            row = {"model": m, "n_runs": len(runs), "initial_training_s_mean": np.mean(init),
                   "retrain_or_update_s_mean": np.mean(ret), "walk_forward_total_s_mean": np.mean(tot),
                   "walk_forward_total_s_sum": np.sum(tot)}
            if m == "lstm":
                lc = self.T / "lstm_config.csv"
                row["search_s_mean"] = (pd.read_csv(lc)["search_time_trials_s"].mean()
                                        if lc.exists() else np.nan)
            if m == "patchtst":
                b = [json.loads(f.read_text()) for f in self.P["optuna"].glob("best_patchtst__*.json")]
                row["search_s_mean"] = np.mean([x["search_time_s"] for x in b]) if b else np.nan
            for dev in ("cpu", "cuda"):
                if len(L):
                    x = L[(L["model"] == m) & (L["device"] == dev)]
                    if len(x):
                        row[f"latency_1000_ms_{dev}"] = x["latency_total_ms"].iloc[0]
                        row[f"latency_per_pred_ms_{dev}"] = x["latency_per_pred_ms"].iloc[0]
                        if "n_params" in x and pd.notna(x["n_params"].iloc[0]):
                            row["n_params_aapl"] = x["n_params"].iloc[0]
                        if "gpu_peak_mem_mb" in x:
                            row[f"gpu_peak_mem_mb_{dev}"] = x["gpu_peak_mem_mb"].iloc[0]
            rows.append(row)
        pd.DataFrame(rows).to_csv(self.T / "latency_benchmark.csv", index=False)

    def finish(self):
        pd.DataFrame(self.derived).to_csv(self.T / "derived_calculations.csv", index=False)
        (self.T / "analysis_notes.json").write_text(json.dumps(self.notes, indent=2, default=str))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    x = A(a.smoke)
    for step in ("dataset_stats", "configs", "main_tables", "dm_tables", "regimes", "exogenous",
                 "prophet", "cadence", "backtests", "error_analysis", "latency"):
        try:
            getattr(x, step)()
            print("ok", step, flush=True)
        except Exception as e:
            import traceback
            print("FAILED", step, e, flush=True)
            traceback.print_exc()
    x.finish()


if __name__ == "__main__":
    main()
