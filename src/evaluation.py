"""Magnitude and directional metrics computed from prediction records.

All price errors are in the original (USD) price domain.
MASE: MAE / mean |p[k] - p[k-h]| over the initial training window of the same
test window (h-step in-sample naive scaling), so MASE < 1 means the model beats
the in-sample naive forecast; relative RMSE vs the out-of-sample random walk is
reported separately (rel_rmse_vs_rw).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .statistical_tests import pesaran_timmermann


def mase_scale(price_train: np.ndarray, h: int) -> float:
    return float(np.mean(np.abs(price_train[h:] - price_train[:-h])))


def magnitude(df: pd.DataFrame, scale: float | None = None) -> dict:
    e = df["predicted_price"].to_numpy() - df["actual_price"].to_numpy()
    a = df["actual_price"].to_numpy()
    rmse = float(np.sqrt(np.mean(e ** 2)))
    mae = float(np.mean(np.abs(e)))
    out = {"n": int(len(df)), "rmse": rmse, "mae": mae,
           "mape": float(100 * np.mean(np.abs(e) / a)),
           "nrmse_pct": float(100 * rmse / np.mean(a)),
           "mean_error": float(np.mean(e))}
    out["mase"] = mae / scale if scale else np.nan
    return out


def directional(df: pd.DataFrame) -> dict:
    x = df["predicted_direction"].to_numpy()
    y = df["actual_direction"].to_numpy()
    n = len(df)
    pt = pesaran_timmermann(x, y)
    return {"n_dir": n, "dir_acc": 100 * float(np.mean(x == y)) if n else np.nan,
            "pred_up_pct": 100 * float(x.mean()) if n else np.nan,
            "actual_up_pct": 100 * float(y.mean()) if n else np.nan,
            "pred_down_pct": 100 * float(1 - x.mean()) if n else np.nan,
            "actual_down_pct": 100 * float(1 - y.mean()) if n else np.nan,
            "tp_up_up": int(np.sum((x == 1) & (y == 1))), "fp_up_down": int(np.sum((x == 1) & (y == 0))),
            "fn_down_up": int(np.sum((x == 0) & (y == 1))), "tn_down_down": int(np.sum((x == 0) & (y == 0))),
            "zero_direction_pct": 100 * float(df["zero_direction_forecast"].mean()) if n else np.nan,
            "pt_stat": pt["pt_stat"], "pt_p": pt["p_two_sided"], "pt_p_one_sided": pt["p_one_sided"],
            "pt_defined": pt["defined"]}
