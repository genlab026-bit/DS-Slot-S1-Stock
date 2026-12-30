"""Calm / turbulent regime labels (manuscript Section 3.6).

Headline (ex-ante, real-time available):
    RV(t) = sample s.d. of the 21 daily log-returns r[t-20..t] ending at the
    forecast origin t (r[k] = l[k]-l[k-1]); threshold = median of RV over the
    origins inside the initial training window of the same test window.
    turbulent <=> RV(t) > threshold.
Sensitivity (original, outcome-conditioned, NOT real-time):
    RV includes the target-day return r[t+1] (window r[t-19..t+1]) and the
    threshold is the median over the test period.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def rv_series(logp: np.ndarray, window: int = C.VOL_WINDOW) -> np.ndarray:
    """rv[t] = std(r[t-window+1..t]); uses l[0..t] only."""
    r = pd.Series(np.concatenate([[np.nan], np.diff(logp)]))
    return r.rolling(window, min_periods=window).std(ddof=1).to_numpy()


def train_threshold(split, window: int = C.VOL_WINDOW) -> float:
    rv = rv_series(split.logp[: split.n_train], window)   # training data only
    return float(np.nanmedian(rv))


def headline_labels(split, origins: np.ndarray, window: int = C.VOL_WINDOW):
    rv = rv_series(split.logp, window)
    thr = train_threshold(split, window)
    v = rv[origins]
    return np.where(v > thr, "turbulent", "calm"), v, thr


def original_labels(split, origins: np.ndarray, window: int = C.VOL_WINDOW):
    """Outcome-conditioned definition: window ends on the target day t+1, test median."""
    rv = rv_series(split.logp, window)
    v = rv[origins + 1]
    thr = float(np.nanmedian(v))
    return np.where(v > thr, "turbulent", "calm"), v, thr
