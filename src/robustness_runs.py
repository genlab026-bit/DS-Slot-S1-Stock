"""Robustness runs under the Computational-Budget Sensitivity Protocol (retraining every 63 test days).

    python -m src.robustness_runs tune  TICKER          # 25-trial Optuna search for PatchTST + walk-forward
    python -m src.robustness_runs seed  TICKER MODEL SEED
    python -m src.robustness_runs queue [N_WORKERS]     # everything, resume-safe

tune: PatchTST gets the LSTM's budget (25 TPE trials, seed 42, same validation block) over
learning rate, model dimension, dropout and patch length; primary window, h = 1.
seed: the headline LSTM / PatchTST configuration re-trained with another seed (seed 42 is the
main run) on AAPL, MSFT, NVDA and JPM; primary window, h = 1. Hyperparameters are not re-tuned.
Outputs: results/predictions/robust/*.parquet, results/runs/robust__*.json,
results/optuna/{trials,best}_patchtst_tuned__*.
"""
from __future__ import annotations

import dataclasses
import json
import os
import subprocess as sp
import sys
import time

from . import config as C
from . import data_collection as D
from . import patchtst_model
from .hyperparameter_optimization import _data
from .nn_training import device, fit, torch
from .preprocessing import make_split
from .walk_forward import neural_walk_forward, prediction_frame

SPACE = {"learning_rate": [1e-4, 3e-4, 1e-3, 3e-3], "d_model": [32, 64, 128],
         "dropout": [0.0, 0.2, 0.4], "patch_length": [4, 8, 16]}
SEED_TICKERS = ["AAPL", "MSFT", "NVDA", "JPM"]
SEEDS = [1, 2, 3, 4]
W = "primary"


def split_of(P, t):
    return make_split(t, D.load(t, P), W, D.load(C.VIX, P))


def cfg_of(p):
    return dataclasses.replace(C.PatchTSTConfig(), learning_rate=p["learning_rate"], d_model=p["d_model"],
                               ffn_dim=2 * p["d_model"], dropout=p["dropout"])


def run_walk(P, sp_, kind, hp, ptcfg, seed, model, cid):
    out = P["predictions"] / "robust" / f"{model}__{sp_.ticker}__{W}__h1.parquet"
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    r = neural_walk_forward(sp_, kind, hp, 1, C.TrainConfig(), seed, 63, ptcfg=ptcfg)
    df = prediction_frame(sp_, r["origins"], 1, r["pred_logret"], model, "robust", cid, r["retrain_flag"])
    (P["runs"] / f"robust__{model}__{sp_.ticker}.json").write_text(json.dumps(
        {"model": model, "ticker": sp_.ticker, "seed": seed, "hp": hp, "total_time_s": r["total_time_s"],
         "device": r["device"], "retrain_log": r["retrain_log"]}))
    df.to_parquet(str(out) + ".tmp")
    os.replace(str(out) + ".tmp", out)


def tune(P, t):
    if (P["predictions"] / "robust" / f"patchtst_tuned__{t}__{W}__h1.parquet").exists():
        return                                  # finished: nothing to search or forecast
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    s = split_of(P, t)
    win = json.loads((P["optuna"] / f"best_patchtst__{t}__{W}.json").read_text())["params"]["window"]
    db = P["optuna"] / f"patchtst_tuned__{t}__{W}.db"
    st = optuna.create_study(study_name="p", storage=f"sqlite:///{db.as_posix()}", direction="minimize",
                             sampler=optuna.samplers.TPESampler(seed=C.SEED), load_if_exists=True)
    data = _data(s, win, 1, C.TrainConfig(), path=True)

    def obj(tr):
        p = {k: tr.suggest_categorical(k, v) for k, v in SPACE.items()}
        for o in st.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,)):
            if o.params == p:                  # same seed and data give the same value: reuse it
                tr.set_user_attr("duplicate_of", o.number)
                return o.value
        c = cfg_of(p)
        _, h = fit(lambda: patchtst_model.build(win, p["patch_length"], 1, c), *data, c.learning_rate,
                   C.TrainConfig(), C.SEED, device(), forward=patchtst_model.forward)
        for k in ("best_epoch", "epochs_run", "train_time_s", "n_params"):
            tr.set_user_attr(k, h[k])
        print(t, tr.number, p, round(h["best_val_loss"], 5), round(h["train_time_s"]), flush=True)
        return h["best_val_loss"]

    done = sum(x.state.name == "COMPLETE" for x in st.trials)
    if done < 25:
        st.optimize(obj, n_trials=25 - done)
    df = st.trials_dataframe()
    df.insert(0, "ticker", t)
    df.to_csv(P["optuna"] / f"trials_patchtst_tuned__{t}__{W}.csv", index=False)
    b = {"params": {"window": win, **st.best_params}, "best_val_mse": st.best_value, "n_trials": 25}
    (P["optuna"] / f"best_patchtst_tuned__{t}__{W}.json").write_text(json.dumps(b))
    run_walk(P, s, "patchtst", b["params"], cfg_of(b["params"]), C.SEED, "patchtst_tuned", "tuned25")


def seed_run(P, t, kind, seed):
    hp = json.loads((P["optuna"] / f"best_{kind}__{t}__{W}.json").read_text())["params"]
    run_walk(P, split_of(P, t), kind, hp, C.PatchTSTConfig(), seed, f"{kind}_seed{seed}", f"seed{seed}")


def queue(n):
    P = C.paths()
    first = [["tune", t] for t in SEED_TICKERS]
    rest = [["tune", t] for t in C.TICKERS if t not in SEED_TICKERS]
    sd = lambda ss: [["seed", t, k, str(s)] for s in ss for t in SEED_TICKERS for k in ("lstm", "patchtst")]
    name = lambda j: "patchtst_tuned" if j[0] == "tune" else f"{j[2]}_seed{j[3]}"
    q = [j for j in sd(SEEDS[:2]) + first + rest + sd(SEEDS[2:])
         if not (P["predictions"] / "robust" / f"{name(j)}__{j[1]}__{W}__h1.parquet").exists()]
    print(len(q), "robustness runs to do", flush=True)
    failed = 0
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    flags = getattr(sp, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    run = []
    while q or run:
        for p, j in list(run):
            if p.poll() is not None:
                print(time.strftime("%d %H:%M"), "done" if p.returncode == 0 else f"FAILED {p.returncode}", *j, flush=True)
                failed += p.returncode != 0
                run.remove((p, j))
        while q and len(run) < n:
            j = q.pop(0)
            log = open(P["logs"] / ("robust_" + "_".join(j) + ".out"), "a")
            run.append((sp.Popen([sys.executable, "-W", "ignore", "-m", "src.robustness_runs", *j], env=env, stdout=log,
                                 stderr=sp.STDOUT, creationflags=flags), j))
        time.sleep(15)
    if failed:
        sys.exit(f"{failed} robustness runs failed; see results/logs/robust_*.out")
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "queue":
        queue(int(a[1]) if len(a) > 1 else 3)
    else:
        torch().set_num_threads(1)
        P_ = C.paths()
        tune(P_, a[1]) if a[0] == "tune" else seed_run(P_, a[1], a[2], int(a[3]))
