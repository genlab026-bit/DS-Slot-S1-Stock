"""Unified expanding-window walk-forward framework and prediction records.

At every forecast origin t only l[0..t] (and exogenous data dated <= t) is
used. Neural models are retrained from scratch at every `retrain_every`-th
origin on all data available at that origin; between retrains the frozen
model (and its frozen scaling constants) receives the latest observed window.
Forecasts of a frozen block are computed in one batched forward pass; this is
numerically identical to computing them one origin at a time because each
row's input uses only data up to its own origin.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import lstm_model, patchtst_model
from .nn_training import device, fit, predict, torch
from .preprocessing import (
    build_xy,
    exog_scale,
    input_at,
    return_scale,
    train_val_anchors,
)
from .volatility_regimes import headline_labels


def prediction_frame(split, origins, h, pred_logret, model, experiment, config_id,
                     retrain_flag=None, extra=None) -> pd.DataFrame:
    l, p = split.logp, split.price
    o = np.asarray(origins)
    tgt = o + h
    act_r = l[tgt] - l[o]
    pred_r = np.asarray(pred_logret, dtype=float)
    reg, rv, _ = headline_labels(split, o)
    df = pd.DataFrame({
        "ticker": split.ticker, "model": model, "test_window": split.window,
        "experiment": experiment, "config_id": config_id, "horizon": h,
        "origin_index": o, "forecast_origin": split.dates[o], "target_date": split.dates[tgt],
        "last_observed_price": p[o], "actual_price": p[tgt],
        "predicted_price": p[o] * np.exp(pred_r),
        "actual_return": act_r, "predicted_return": pred_r,
        "actual_direction": (act_r > 0).astype(int),       # zero change counts as down
        "predicted_direction": (pred_r > 0).astype(int),   # zero forecast counts as down
        "zero_direction_forecast": (pred_r == 0).astype(int),
        "volatility_regime": reg, "rv_origin": rv,
        "retrain": (np.zeros(len(o), int) if retrain_flag is None else np.asarray(retrain_flag, int)),
    })
    if extra:
        for k, v in extra.items():
            df[k] = v
    return df


def random_walk(split, h, drift=False):
    o = split.origins(h)
    if not drift:
        r = np.zeros(len(o))
    else:
        # drift = mean daily log-return of the initial training window (manuscript Sec. 3.4)
        n = split.n_train
        mu = (split.logp[n - 1] - split.logp[0]) / (n - 1)
        r = np.full(len(o), h * mu)
    return o, r


def neural_walk_forward(split, kind: str, hp: dict, h: int, tc, seed: int,
                        retrain_every: int, exog: str | None = None, ptcfg=None,
                        ckpt_path=None, log=print, max_origins=None, origins=None):
    """kind in {'lstm', 'patchtst'}; hp holds window (+ LSTM params or patch_length).

    `origins` restricts the run to a contiguous subset (used to checkpoint and
    resume long every-origin runs); retraining is aligned to that subset.
    """
    dev = device()
    W = int(hp["window"])
    if origins is None:
        origins = split.origins(h)
    if max_origins:
        origins = origins[:max_origins]
    preds = np.empty(len(origins))
    flags = np.zeros(len(origins), int)
    rlog, hist0 = [], None
    t_all = time.perf_counter()
    for start in range(0, len(origins), retrain_every):
        t = int(origins[start])
        avail = t + 1                                     # l[0..t] observed
        s = return_scale(split.logp[:avail])
        es = 1.0
        if exog:
            ex = split.vix_ret if exog == "vix" else split.vol_chg
            es = exog_scale(ex[1:avail])
        tr, va = train_val_anchors(avail, h, W, tc.val_frac)
        assert tr.max() + h <= va[0] and va.max() + h <= t, "leakage guard"
        path = kind == "patchtst"
        Xtr, ytr = build_xy(split, tr, W, h, s, exog, es, path=path)
        Xva, yva = build_xy(split, va, W, h, s, exog, es, path=path)
        if kind == "lstm":
            build = lambda: lstm_model.build(hp["hidden_units"], hp["num_layers"], hp["dropout"],
                                             in_channels=Xtr.shape[-1])
            fwd, lr = None, hp["learning_rate"]
        else:
            build = lambda: patchtst_model.build(W, hp["patch_length"], h, ptcfg)
            fwd, lr = patchtst_model.forward, ptcfg.learning_rate
        model, hist = fit(build, Xtr, ytr, Xva, yva, lr, tc, seed, dev, forward=fwd)
        flags[start] = 1
        rlog.append({"origin_index": t, "origin_date": str(split.dates[t].date()),
                     "best_epoch": hist["best_epoch"], "epochs_run": hist["epochs_run"],
                     "best_val_loss": hist["best_val_loss"], "n_train": hist["n_train"],
                     "n_val": hist["n_val"], "train_time_s": hist["train_time_s"],
                     "n_params": hist["n_params"], "scale": s, "exog_scale": es})
        if hist0 is None:
            hist0 = hist
            if ckpt_path is not None:
                torch().save(model.state_dict(), ckpt_path)
        blk = origins[start:start + retrain_every]
        X = input_at(split, blk, W, s, exog, es)
        out = predict(model, X, dev, forward=fwd)
        r = out * s * np.sqrt(h) if kind == "lstm" else out[:, -1] * s
        preds[start:start + len(blk)] = r
        del model
    total = time.perf_counter() - t_all
    return {"origins": origins, "pred_logret": preds, "retrain_flag": flags,
            "retrain_log": rlog, "history0": hist0, "total_time_s": total,
            "device": dev}


def save_history(hist, path):
    with open(path, "w") as f:
        json.dump(hist, f)
