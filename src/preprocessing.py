"""Preprocessing, chronological splits and supervised-window construction.

Index convention (used everywhere)
----------------------------------
p[0..n-1] adjusted closes, l = log(p). For a test window the initial training
window is l[0..n_train-1]. A forecast for horizon h made at origin t uses
l[0..t] only and targets index t+h. Origins run from t = n_train-1 to
t = n-1-h, so the one-step targets are exactly k = n_train..n-1.

Primary window   : n = full series, n_train = floor(0.8 n).
Secondary window : series truncated at 2020-12-31 (nothing later is ever
                   loaded), n_train = #obs dated <= 2017-12-31.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C


@dataclass
class Split:
    ticker: str
    window: str
    dates: pd.DatetimeIndex
    price: np.ndarray
    logp: np.ndarray
    n_train: int
    vix_ret: np.ndarray | None = None      # VIX log-return aligned to the stock's dates
    vol_chg: np.ndarray | None = None      # log(volume) change aligned to the stock's dates
    open_adj: np.ndarray | None = None     # adjusted open (backtest only)
    info: dict = field(default_factory=dict)

    @property
    def n(self):
        return len(self.price)

    def origins(self, h: int = 1) -> np.ndarray:
        return np.arange(self.n_train - 1, self.n - h)

    @property
    def log_returns(self):
        r = np.full(self.n, np.nan)
        r[1:] = np.diff(self.logp)
        return r


def _align_exog(stock: pd.DataFrame, vix: pd.DataFrame | None):
    """VIX log-returns on the stock's trading dates.

    VIX closes at 16:15 ET, i.e. it is observed at (essentially) the same end-of-day
    information time as the stock's 16:00 close. If a stock date has no VIX print,
    the most recent *earlier* VIX value is carried forward (never a later one);
    the number of such dates is recorded. No value is interpolated.
    """
    info = {}
    vr = None
    if vix is not None:
        v = vix["adj_close"].reindex(stock.index)
        info["vix_missing_on_stock_dates"] = int(v.isna().sum())
        v = v.ffill()
        vr = np.log(v.to_numpy(float))
        vr = np.concatenate([[np.nan], np.diff(vr)])
    vc = None
    if "volume" in stock:
        vol = stock["volume"].to_numpy(float)
        info["nonpositive_volume_days"] = int((vol <= 0).sum())
        lv = np.log(np.where(vol > 0, vol, np.nan))
        lv = pd.Series(lv).ffill().to_numpy()          # carry last valid volume forward
        vc = np.concatenate([[np.nan], np.diff(lv)])
    return vr, vc, info


def make_split(ticker: str, stock: pd.DataFrame, window: str, vix: pd.DataFrame | None = None) -> Split:
    s = stock.sort_index()
    if s.index.has_duplicates or not s.index.is_monotonic_increasing:
        raise ValueError("dates must be strictly increasing")
    if window == "primary":
        n_train = int(np.floor(C.TRAIN_FRAC * len(s)))
    elif window == "secondary":
        s = s.loc[: C.SECONDARY_TEST_END]                     # nothing after 2020 is loaded
        n_train = int((s.index <= pd.Timestamp(C.SECONDARY_TRAIN_END)).sum())
        if s.index[n_train] < pd.Timestamp(C.SECONDARY_TEST_START):
            raise ValueError("secondary split misaligned")
    else:
        raise ValueError(window)
    price = s["adj_close"].to_numpy(float)
    if np.any(price <= 0):
        raise ValueError("non-positive price")
    vr, vc, info = _align_exog(s, vix)
    open_adj = None
    if "open" in s and "close" in s:
        factor = s["adj_close"] / s["close"]
        open_adj = (s["open"] * factor).to_numpy(float)
    return Split(ticker, window, pd.DatetimeIndex(s.index), price, np.log(price), n_train,
                 vr, vc, open_adj, info)


# ------------------------------------------------------------------ scaling
def return_scale(logp_avail: np.ndarray) -> float:
    """Std of daily log-returns using only the data available at the origin."""
    s = float(np.std(np.diff(logp_avail), ddof=1))
    if not np.isfinite(s) or s <= 0:
        raise ValueError("degenerate returns")
    return s


def exog_scale(x_avail: np.ndarray) -> float:
    v = x_avail[np.isfinite(x_avail)]
    s = float(np.std(v, ddof=1))
    return s if np.isfinite(s) and s > 0 else 1.0


# ------------------------------------------------------- supervised windows
MAX_WINDOW = 120   # largest window in the search space; fixes the first anchor


def anchors(avail_end: int, h: int, first: int = MAX_WINDOW) -> np.ndarray:
    """Anchor indices j whose target l[j+h] is observed, given data l[0..avail_end-1]."""
    return np.arange(first, avail_end - h)


def train_val_anchors(avail_end: int, h: int, window: int, val_frac: float):
    """Chronological split of the anchors available at an origin.

    Validation = last `val_frac` of the anchors in [MAX_WINDOW, avail_end-h)
    (identical for every candidate window length, so Optuna trials are compared
    on exactly the same validation targets). Training anchors start at `window`
    and are purged so that no training *target* falls after the first validation
    anchor: j + h <= v0.
    """
    a = anchors(avail_end, h)
    n_val = max(1, int(round(val_frac * len(a))))
    va = a[-n_val:]
    v0 = va[0]
    tr = np.arange(window, v0 - h + 1)
    return tr, va


def build_xy(split: Split, js: np.ndarray, window: int, h: int, scale: float,
             exog: str | None = None, exog_scale_: float = 1.0, path: bool = False):
    """X (m, window, c) and y.

    Channel 0: log-prices relative to the last one in the window, / scale.
    Channel 1 (optional): VIX log-returns or log-volume changes, / exog_scale_.
    y: (l[j+h]-l[j]) / (scale*sqrt(h))      (LSTM, single direct target), or
       (l[j+1..j+h]-l[j]) / scale            (path=True, PatchTST native head).
    """
    l = split.logp
    idx = js[:, None] + np.arange(-window + 1, 1)[None, :]
    X = (l[idx] - l[js][:, None]) / scale
    X = X[..., None]
    if exog:
        e = split.vix_ret if exog == "vix" else split.vol_chg
        E = e[idx] / exog_scale_
        if np.any(~np.isfinite(E)):
            raise ValueError("non-finite exogenous input")
        X = np.concatenate([X, E[..., None]], axis=-1)
    if path:
        steps = np.arange(1, h + 1)
        y = (l[js[:, None] + steps[None, :]] - l[js][:, None]) / scale
    else:
        y = (l[js + h] - l[js]) / (scale * np.sqrt(h))
    return X.astype(np.float32), y.astype(np.float32)


def input_at(split: Split, origin: int, window: int, scale: float,
             exog: str | None = None, exog_scale_: float = 1.0):
    """Model inputs at one or several forecast origins; row i uses l[..origin_i] only."""
    js = np.atleast_1d(np.asarray(origin, dtype=int))
    l = split.logp
    idx = js[:, None] + np.arange(-window + 1, 1)[None, :]
    if idx.min() < 1:
        raise ValueError("not enough history")
    X = ((l[idx] - l[js][:, None]) / scale)[..., None]
    if exog:
        e = split.vix_ret if exog == "vix" else split.vol_chg
        X = np.concatenate([X, (e[idx] / exog_scale_)[..., None]], axis=-1)
    return X.astype(np.float32)
