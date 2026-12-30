"""Optuna (TPE) search for the LSTM and validation-only patch-length tuning for PatchTST.

Both use ONLY the initial training window of the relevant test window
(data l[0..n_train-1]); the validation block is the chronological last 10 %
of the anchors available there. Test data are never seen.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import pandas as pd

from . import lstm_model, patchtst_model
from .nn_training import device, fit
from .preprocessing import build_xy, return_scale, train_val_anchors


def _data(split, W, h, tc, path=False):
    avail = split.n_train
    s = return_scale(split.logp[:avail])
    tr, va = train_val_anchors(avail, h, W, tc.val_frac)
    Xtr, ytr = build_xy(split, tr, W, h, s, path=path)
    Xva, yva = build_xy(split, va, W, h, s, path=path)
    return Xtr, ytr, Xva, yva


def tune_lstm(split, space, tc, seed, out_dir: Path, local_dir: Path = Path("/tmp/optuna"), log=print):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    out_dir.mkdir(parents=True, exist_ok=True)
    local_dir.mkdir(parents=True, exist_ok=True)
    name = f"lstm_{split.ticker}_{split.window}"
    db_local = local_dir / f"{name}.db"
    db_drive = out_dir / f"{name}.db"
    if db_drive.exists() and not db_local.exists():
        shutil.copy(db_drive, db_local)              # resume an interrupted study
    storage = f"sqlite:///{db_local}"
    study = optuna.create_study(study_name=name, storage=storage, direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=seed),
                                load_if_exists=True)
    dev = device()
    cache = {}

    def objective(trial):
        hp = {"hidden_units": trial.suggest_categorical("hidden_units", list(space.hidden_units)),
              "num_layers": trial.suggest_categorical("num_layers", list(space.num_layers)),
              "window": trial.suggest_categorical("window", list(space.window)),
              "learning_rate": trial.suggest_categorical("learning_rate", list(space.learning_rate)),
              "dropout": trial.suggest_categorical("dropout", list(space.dropout))}
        W = hp["window"]
        if W not in cache:
            cache[W] = _data(split, W, 1, tc)
        Xtr, ytr, Xva, yva = cache[W]
        m, hist = fit(lambda: lstm_model.build(hp["hidden_units"], hp["num_layers"], hp["dropout"]),
                      Xtr, ytr, Xva, yva, hp["learning_rate"], tc, seed, dev)
        for k in ("best_epoch", "epochs_run", "train_time_s", "n_params", "n_train", "n_val"):
            trial.set_user_attr(k, hist[k])
        trial.set_user_attr("val_dir_acc_best", hist["val_dir_acc"][hist["best_epoch"] - 1])
        trial.set_user_attr("train_curve", json.dumps(hist["train_loss"]))
        trial.set_user_attr("val_curve", json.dumps(hist["val_loss"]))
        trial.set_user_attr("val_da_curve", json.dumps(hist["val_dir_acc"]))
        return hist["best_val_loss"]

    done = len([t for t in study.trials if t.state.name == "COMPLETE"])
    t0 = time.perf_counter()
    remaining = space.n_trials - done
    for _ in range(max(0, remaining)):
        study.optimize(objective, n_trials=1)
        shutil.copy(db_local, db_drive)              # persist after every trial
        tl = study.trials[-1]
        log(f"  optuna {name} trial {tl.number}: val={tl.value:.5f} {tl.params}")
    elapsed = time.perf_counter() - t0
    df = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs", "state",
                                       "datetime_start", "datetime_complete"))
    df.insert(0, "ticker", split.ticker)
    df.insert(1, "test_window", split.window)
    best = dict(study.best_params)
    best_trial = study.best_trial
    return best, best_trial.value, df, elapsed


def tune_patchtst(split, lstm_window, ptcfg, tc, seed, log=print):
    W = min(ptcfg.max_window, int(lstm_window))
    dev = device()
    rows = []
    t0 = time.perf_counter()
    Xtr, ytr, Xva, yva = _data(split, W, 1, tc, path=True)
    for L in ptcfg.patch_lengths:
        m, hist = fit(lambda: patchtst_model.build(W, L, 1, ptcfg), Xtr, ytr, Xva, yva,
                      ptcfg.learning_rate, tc, seed, dev, forward=patchtst_model.forward)
        rows.append({"ticker": split.ticker, "test_window": split.window, "window": W,
                     "patch_length": L, "stride": L,
                     "num_patches": patchtst_model.num_patches(W, L),
                     "truncated_oldest_obs": patchtst_model.truncated_obs(W, L),
                     "val_mse": hist["best_val_loss"], "best_epoch": hist["best_epoch"],
                     "epochs_run": hist["epochs_run"], "train_time_s": hist["train_time_s"],
                     "n_params": hist["n_params"],
                     "train_curve": json.dumps(hist["train_loss"]),
                     "val_curve": json.dumps(hist["val_loss"])})
        log(f"  patchtst {split.ticker}/{split.window} W={W} L={L}: val={hist['best_val_loss']:.5f} "
            f"ep={hist['best_epoch']}/{hist['epochs_run']} {hist['train_time_s']:.1f}s")
    df = pd.DataFrame(rows)
    best = df.loc[df["val_mse"].idxmin()]
    return {"window": W, "patch_length": int(best["patch_length"])}, df, time.perf_counter() - t0
