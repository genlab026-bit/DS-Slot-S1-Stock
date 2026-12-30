"""Central experiment configuration (single source of truth).

Every value reported in the manuscript's configuration tables is defined here.
Paths default to $STOCK_ROOT (set to the Google Drive project folder in Colab).
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(os.environ.get("STOCK_ROOT", Path(__file__).resolve().parents[1]))
SEED = 42

# ------------------------------------------------------------------ data
TICKERS = ["AAPL", "MSFT", "AMZN", "GOOGL", "NVDA", "META", "JPM", "XOM", "WMT", "KO"]
VIX = "^VIX"
START_DATE = "2011-01-01"
END_DATE_EXCLUSIVE = "2026-01-01"   # yfinance `end` is exclusive -> includes 2025-12-31
MIN_YEARS = 10.0
MIN_OBS = 2400
MAX_GAP_CALENDAR_DAYS = 10

# ------------------------------------------------------------- windows
TRAIN_FRAC = 0.80
SECONDARY_TRAIN_END = "2017-12-31"
SECONDARY_TEST_START = "2018-01-01"
SECONDARY_TEST_END = "2020-12-31"
WINDOWS = ["primary", "secondary"]
HORIZONS = [1, 5, 21]

# ------------------------------------------------------------ regimes
VOL_WINDOW = 21
LATENCY_N = 1000

# ---------------------------------------------------------- backtest
COST_BPS_ONE_WAY = 5.0                   # 10 bps round trip (manuscript)
COST_SCENARIOS_ROUND_TRIP_BPS = [0, 2, 10, 25]
BORROW_BPS_PER_YEAR = 50.0               # fee on short notional, accrued per trading day held short
TRADING_DAYS = 252

# ----------------------------------------------------- cadence study
# Second ticker for the every-origin sensitivity. Pre-specified *before* any
# sensitivity result was inspected: MSFT is simply the next ticker in the
# manuscript's ticker list after AAPL.
CADENCE_TICKERS = ["AAPL", "MSFT"]


@dataclass
class ArimaConfig:
    start_p: int = 0
    start_q: int = 0
    max_p: int = 5
    max_q: int = 5
    max_d: int = 2
    test: str = "kpss"
    information_criterion: str = "aic"
    stepwise: bool = True
    seasonal: bool = False
    update_maxiter: int = 10      # likelihood re-optimisation per update() call


@dataclass
class ProphetConfig:
    name: str = "default"
    growth: str = "linear"
    daily_seasonality: bool = True
    weekly_seasonality: bool = False
    yearly_seasonality: bool = False
    changepoint_prior_scale: float = 0.05
    seasonality_prior_scale: float = 10.0
    n_changepoints: int = 25
    interval_width: float = 0.80
    refit_every: int = 5


def prophet_configs():
    return {
        "default": ProphetConfig(),
        "reconfigured": ProphetConfig(name="reconfigured", yearly_seasonality=True,
                                      changepoint_prior_scale=0.5),
    }


@dataclass
class LSTMSearchSpace:
    hidden_units: tuple = (32, 64, 128, 256)
    num_layers: tuple = (1, 2, 3)
    window: tuple = (30, 60, 90, 120)
    learning_rate: tuple = (1e-4, 3e-4, 1e-3, 3e-3)
    dropout: tuple = (0.0, 0.2, 0.4)
    n_trials: int = 25                     # manuscript: 25-50; minimum used


@dataclass
class TrainConfig:
    batch_size: int = 64
    max_epochs: int = 100
    patience: int = 10
    val_frac: float = 0.10
    grad_clip: float = 1.0
    retrain_every: int = 63


@dataclass
class PatchTSTConfig:
    max_window: int = 60
    patch_lengths: tuple = (4, 8, 16)
    num_layers: int = 3
    num_heads: int = 8
    ffn_dim: int = 128
    d_model: int = 64              # not specified in manuscript; 8 heads x 8 dims
    dropout: float = 0.2
    head_dropout: float = 0.0
    learning_rate: float = 1e-4    # official PatchTST default for small datasets
    norm_type: str = "batchnorm"   # official PatchTST encoder uses BatchNorm
    scaling: str = "std"           # RevIN-style instance normalisation


@dataclass
class ExperimentConfig:
    tickers: list = field(default_factory=lambda: list(TICKERS))
    seed: int = SEED
    arima: ArimaConfig = field(default_factory=ArimaConfig)
    lstm_space: LSTMSearchSpace = field(default_factory=LSTMSearchSpace)
    train: TrainConfig = field(default_factory=TrainConfig)
    patchtst: PatchTSTConfig = field(default_factory=PatchTSTConfig)

    def to_dict(self):
        d = asdict(self)
        d["prophet"] = {k: asdict(v) for k, v in prophet_configs().items()}
        return d


def paths(root: Path | None = None, smoke: bool = False) -> dict:
    r = Path(root) if root else ROOT
    if smoke:
        r = r / "smoke_test"
    p = {
        "root": r,
        "raw": r / "data" / "raw",
        "processed": r / "data" / "processed",
        "metadata": r / "data" / "metadata",
        "predictions": r / "results" / "predictions",
        "metrics": r / "results" / "metrics",
        "stats": r / "results" / "statistical_tests",
        "optuna": r / "results" / "optuna",
        "tables": r / "results" / "tables",
        "backtests": r / "results" / "backtests",
        "logs": r / "results" / "logs",
        "runs": r / "results" / "runs",
        "checkpoints": r / "checkpoints",
        "figures": r / "figures",
    }
    for v in p.values():
        os.makedirs(v, exist_ok=True)
    return p
