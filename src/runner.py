"""Experiment orchestration with per-job checkpointing (resume-safe).

Every job writes its prediction file only when complete; a job whose output
exists is skipped, so any stage can be re-run after a disconnect.

Stages
  data      download + validate (10 tickers + ^VIX)
  cpu       random walks, ARIMA (all horizons), Prophet A/B, both windows
  gpu       Optuna LSTM, LSTM h=1 (+5,21 primary), PatchTST tuning + forecasts,
            exogenous LSTMs (primary)
  cadence   every-origin retraining sensitivity (LSTM, PatchTST)
  latency   inference / training benchmarks
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import data_collection as D
from .preprocessing import make_split


def cadence_part_path(P, m, t, window, h, start):
    """Part file of an every-origin series (h = 1 keeps the original location and names)."""
    d = P["predictions"] / "cadence" / ("parts" if h == 1 else f"parts_h{h}")
    return d / f"{m}__{t}__{window}__{start:04d}.parquet"


class Runner:
    def __init__(self, stage, smoke=False, tickers=None):
        self.cfg = C.ExperimentConfig()
        self.smoke = smoke
        self.P = C.paths(smoke=smoke)
        self.stage = stage
        self.tickers = tickers or self.cfg.tickers
        self.max_origins = 30 if smoke else None
        self.assemble_only = False
        if smoke:
            self.cfg.lstm_space.n_trials = 3
            self.cfg.train.max_epochs = 5
            self.cfg.train.retrain_every = 10
        self.logf = self.P["logs"] / f"{stage}.log"
        self.jobf = self.P["logs"] / f"jobs_{stage}.csv"
        (self.P["root"] / "config_used.json").write_text(json.dumps(self.cfg.to_dict(), indent=2))

    # ------------------------------------------------------------ utils
    def log(self, msg):
        line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
        print(line, flush=True)
        with open(self.logf, "a") as f:
            f.write(line + "\n")

    def job(self, job_id, fn, out: Path):
        if out.exists():
            return "skipped"
        t0 = time.time()
        status, err = "done", ""
        try:
            fn()
        except Exception as e:
            status, err = "failed", f"{type(e).__name__}: {e}"
            self.log(f"FAILED {job_id}: {err}\n{traceback.format_exc()}")
        new = not self.jobf.exists()
        with open(self.jobf, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["job_id", "stage", "status", "start", "duration_s", "output", "error"])
            w.writerow([job_id, self.stage, status, dt.datetime.fromtimestamp(t0).isoformat(timespec="seconds"),
                        round(time.time() - t0, 1), str(out.relative_to(self.P["root"])), err])
        self.log(f"{status.upper():6s} {job_id} ({time.time() - t0:.0f}s)")
        return status

    def split(self, ticker, window):
        vix = D.load(C.VIX, self.P)
        return make_split(ticker, D.load(ticker, self.P), window, vix)

    def pred_path(self, exp, model, ticker, window, h):
        d = self.P["predictions"] / exp
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{model}__{ticker}__{window}__h{h}.parquet"

    def runinfo_path(self, name):
        return self.P["runs"] / f"{name}.json"

    def save_runinfo(self, name, obj):
        self.runinfo_path(name).write_text(json.dumps(obj, indent=2, default=str))

    def horizons(self, window):
        return C.HORIZONS if window == "primary" else [1]

    # ------------------------------------------------------------ stages
    def run_data(self):
        D.collect(self.P, self.tickers)

    def run_cpu(self, which=("rw", "arima", "prophet")):
        from . import arima_model, prophet_model
        from .walk_forward import prediction_frame, random_walk
        tick = D.eligible_tickers(self.P)
        tick = [t for t in tick if t in self.tickers]
        for window in C.WINDOWS:
            for t in tick:
                sp = self.split(t, window)
                if "rw" in which:
                    for h in C.HORIZONS:
                        for drift in (False, True):
                            m = "rw_drift" if drift else "rw"
                            out = self.pred_path("main", m, t, window, h)

                            def f(sp=sp, h=h, drift=drift, m=m, out=out):
                                o, r = random_walk(sp, h, drift)
                                if self.max_origins:
                                    o, r = o[: self.max_origins], r[: self.max_origins]
                                prediction_frame(sp, o, h, r, m, "main", m).to_parquet(out)
                            self.job(f"{m}/{t}/{window}/h{h}", f, out)
                if "arima" in which:
                    out1 = self.pred_path("main", "arima", t, window, 1)

                    def fa(sp=sp, t=t, window=window):
                        res, info, model = arima_model.run(sp, self.cfg.arima, self.cfg.seed,
                                                           C.HORIZONS, self.log, self.max_origins)
                        info.update(ticker=t, test_window=window,
                                    latency_1000_s=arima_model.latency(model, C.LATENCY_N))
                        self.save_runinfo(f"arima__{t}__{window}", info)
                        for h in sorted(res, reverse=True):     # h=1 last: it marks completion
                            o, r = res[h]
                            prediction_frame(sp, o, h, r, "arima", "main", f"arima{info['order']}",
                                             retrain_flag=np.ones(len(o), int)).to_parquet(
                                self.pred_path("main", "arima", t, window, h))
                    self.job(f"arima/{t}/{window}", fa, out1)
                if "prophet" in which:
                    for name, pc in C.prophet_configs().items():
                        m = f"prophet_{name}"
                        out = self.pred_path("prophet", m, t, window, 1)

                        def fp(sp=sp, pc=pc, m=m, out=out, t=t, window=window):
                            o, r, lo, hi, flags, info, first = prophet_model.run(
                                sp, pc, self.cfg.seed, self.log, self.max_origins)
                            info.update(ticker=t, test_window=window,
                                        daily_component_spread=prophet_model.daily_seasonality_check(
                                            first, sp.dates[: sp.n_train]))
                            self.save_runinfo(f"{m}__{t}__{window}", info)
                            df = prediction_frame(sp, o, 1, r, m, "prophet", m, retrain_flag=flags,
                                                  extra={"pi_lower_logp": lo, "pi_upper_logp": hi})
                            df.to_parquet(out)
                        self.job(f"{m}/{t}/{window}", fp, out)

    def run_gpu(self, parts=("main", "exog")):
        from .hyperparameter_optimization import tune_lstm, tune_patchtst
        tick = [t for t in D.eligible_tickers(self.P) if t in self.tickers]
        tc = self.cfg.train
        for window in C.WINDOWS:
            for t in tick:
                sp = self.split(t, window)
                # ---------------- Optuna
                best_f = self.P["optuna"] / f"best_lstm__{t}__{window}.json"

                def fo(sp=sp, best_f=best_f):
                    best, val, df, el = tune_lstm(sp, self.cfg.lstm_space, tc, self.cfg.seed,
                                                  self.P["optuna"], log=self.log)
                    df.to_csv(self.P["optuna"] / f"trials_lstm__{sp.ticker}__{sp.window}.csv", index=False)
                    best_f.write_text(json.dumps({"params": best, "best_val_mse": val,
                                                  "search_time_s": el, "n_trials": len(df)}, indent=2))
                if "main" in parts:
                    self.job(f"optuna/{t}/{window}", fo, best_f)
                if not best_f.exists():
                    continue
                hp = json.loads(best_f.read_text())["params"]
                # ---------------- LSTM forecasts
                for h in (self.horizons(window) if "main" in parts else []):
                    out = self.pred_path("main", "lstm", t, window, h)
                    self.job(f"lstm/{t}/{window}/h{h}",
                             lambda sp=sp, h=h, out=out: self._neural(sp, "lstm", hp, h, tc.retrain_every,
                                                                      "main", "lstm", out), out)
                # ---------------- PatchTST
                pbest_f = self.P["optuna"] / f"best_patchtst__{t}__{window}.json"

                def fpt(sp=sp, pbest_f=pbest_f):
                    best, df, el = tune_patchtst(sp, hp["window"], self.cfg.patchtst, tc,
                                                 self.cfg.seed, log=self.log)
                    df.to_csv(self.P["optuna"] / f"trials_patchtst__{sp.ticker}__{sp.window}.csv", index=False)
                    pbest_f.write_text(json.dumps({"params": best, "search_time_s": el,
                                                   "n_candidates": len(df)}, indent=2))
                if "main" in parts:
                    self.job(f"patchtst_tune/{t}/{window}", fpt, pbest_f)
                    if pbest_f.exists():
                        php = json.loads(pbest_f.read_text())["params"]
                        for h in self.horizons(window):
                            out = self.pred_path("main", "patchtst", t, window, h)
                            self.job(f"patchtst/{t}/{window}/h{h}",
                                     lambda sp=sp, h=h, out=out: self._neural(
                                         sp, "patchtst", php, h, tc.retrain_every, "main", "patchtst", out), out)
                # ---------------- exogenous (primary, h=1)
                if "exog" in parts and window == "primary":
                    for ex in ("vix", "volume"):
                        m = f"lstm_{ex}"
                        out = self.pred_path("exog", m, t, window, 1)
                        self.job(f"{m}/{t}/{window}",
                                 lambda sp=sp, ex=ex, m=m, out=out: self._neural(
                                     sp, "lstm", hp, 1, tc.retrain_every, "exog", m, out, exog=ex), out)

    def _neural(self, sp, kind, hp, h, every, exp, model_name, out, exog=None, origins=None,
                save_ckpt=True):
        from .walk_forward import neural_walk_forward, prediction_frame
        name = f"{model_name}__{sp.ticker}__{sp.window}__h{h}"
        ck = self.P["checkpoints"] / f"{name}.pt" if save_ckpt else None
        res = neural_walk_forward(sp, kind, hp, h, self.cfg.train, self.cfg.seed, every, exog,
                                  self.cfg.patchtst, ck, self.log, self.max_origins, origins)
        info = {"ticker": sp.ticker, "test_window": sp.window, "model": model_name, "horizon": h,
                "kind": kind, "hp": hp, "exog": exog, "retrain_every": every,
                "n_origins": int(len(res["origins"])), "n_retrains": len(res["retrain_log"]),
                "total_time_s": res["total_time_s"], "device": res["device"],
                "retrain_log": res["retrain_log"],
                "history0": res["history0"]}
        self.save_runinfo(name if origins is None else f"{name}__{int(origins[0])}", info)
        cid = json.dumps(hp, sort_keys=True)
        df = prediction_frame(sp, res["origins"], h, res["pred_logret"], model_name, exp, cid,
                              retrain_flag=res["retrain_flag"])
        df.to_parquet(out)
        self.log(f"  {name}: {len(df)} forecasts, {len(res['retrain_log'])} retrains, "
                 f"{res['total_time_s']:.0f}s on {res['device']}")

    def cadence_plan(self):
        """Every-origin series. Section 4.7 first runs AAPL and MSFT at h = 1 (both windows); the
        pre-stated rule was not met, so, as the protocol prescribes, every ticker is re-run at every
        origin for every neural series that enters Tables 4-9 and S7 (primary: h = 1, 5, 21; secondary: h = 1)."""
        first = [("AAPL", "primary", "lstm", 1), ("MSFT", "primary", "lstm", 1),
                 ("AAPL", "secondary", "lstm", 1), ("MSFT", "secondary", "lstm", 1),
                 ("AAPL", "primary", "patchtst", 1), ("MSFT", "primary", "patchtst", 1),
                 ("AAPL", "secondary", "patchtst", 1), ("MSFT", "secondary", "patchtst", 1)]
        tick = [t for t in D.eligible_tickers(self.P) if t in self.tickers]
        rest = [(t, w, k, h) for k in ("lstm", "patchtst") for w in C.WINDOWS for h in self.horizons(w)
                for t in tick]
        return first + [x for x in rest if x not in first]

    def run_cadence(self, plan=None, chunk=50, wait_s=0):
        """Every-origin retraining, saved in chunks of `chunk` origins (resume-safe; several
        machines can share a series through tools/cadence_worker.py). A series is assembled once
        all of its chunks exist. With wait_s > 0 the stage waits for the tuned configuration
        produced by the concurrently running gpu stage."""
        for t, window, kind, h in (plan or self.cadence_plan()):
            sp = self.split(t, window)
            f = self.P["optuna"] / f"best_{kind}__{t}__{window}.json"
            waited = 0
            while not f.exists() and waited < wait_s:
                time.sleep(60)
                waited += 60
            if not f.exists():
                self.log(f"cadence: no tuned config for {kind}/{t}/{window} yet")
                continue
            hp = json.loads(f.read_text())["params"]
            m = f"{kind}_every_origin"
            final = self.pred_path("cadence", m, t, window, h)
            if final.exists():
                continue
            origins = sp.origins(h)
            if self.max_origins:
                origins = origins[: self.max_origins]
            outs = []
            for s in range(0, len(origins), chunk):
                sub = origins[s:s + chunk]
                out = cadence_part_path(self.P, m, t, window, h, s)
                out.parent.mkdir(parents=True, exist_ok=True)
                outs.append(out)
                if not self.assemble_only:
                    self.job(f"{m}/{t}/{window}/h{h}/{s}", lambda sp=sp, sub=sub, out=out, h=h: self._neural(
                        sp, kind, hp, h, 1, "cadence", m, out, origins=sub, save_ckpt=False), out)
            if all(o.exists() for o in outs):
                pd.concat([pd.read_parquet(o) for o in outs]).to_parquet(final)
                self.log(f"cadence complete: {final.name}")

    def run_latency(self):
        from .benchmarking import run_latency
        run_latency(self)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["data", "cpu", "gpu", "cadence", "latency", "env"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tickers", nargs="*")
    ap.add_argument("--which", nargs="*", default=["rw", "arima", "prophet"])
    ap.add_argument("--parts", nargs="*", default=["main", "exog"])
    ap.add_argument("--wait", type=int, default=0, help="cadence: seconds to wait for tuned configs")
    ap.add_argument("--assemble-only", action="store_true", help="cadence: only assemble complete series")
    a = ap.parse_args(argv)
    r = Runner(a.stage, smoke=a.smoke, tickers=a.tickers)
    r.assemble_only = a.assemble_only
    r.log(f"=== stage {a.stage} start (smoke={a.smoke}) root={r.P['root']}")
    if a.stage == "data":
        r.run_data()
    elif a.stage == "cpu":
        r.run_cpu(tuple(a.which))
    elif a.stage == "gpu":
        r.run_gpu(tuple(a.parts))
    elif a.stage == "cadence":
        r.run_cadence(wait_s=a.wait)
    elif a.stage == "latency":
        r.run_latency()
    elif a.stage == "env":
        from .benchmarking import environment_metadata
        environment_metadata(r.P)
    r.log(f"=== stage {a.stage} end")


if __name__ == "__main__":
    main()
