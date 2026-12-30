"""Leakage tests: perturbing data after an origin must not change anything
computed at or before that origin (inputs, scales, targets, predictions,
regime labels, hyperparameter-selection data)."""
import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.preprocessing import (
    build_xy,
    input_at,
    make_split,
    return_scale,
    train_val_anchors,
)
from src.volatility_regimes import headline_labels, train_threshold


def synthetic(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2011-01-03", periods=n)
    p = 50 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, n)))
    df = pd.DataFrame({"adj_close": p, "close": p, "open": p * (1 + rng.normal(0, .002, n)),
                       "volume": rng.integers(1e6, 2e6, n).astype(float)}, index=d)
    vix = pd.DataFrame({"adj_close": 15 * np.exp(np.cumsum(rng.normal(0, .05, n)))}, index=d)
    return df, vix


def psplit(df, vix, k, window="primary"):
    d2, v2 = perturbed_after(df, vix, k)
    return make_split("X", d2, window, v2)


def perturbed_after(df, vix, k):
    df2, vix2 = df.copy(), vix.copy()
    df2.iloc[k + 1:, :] *= 3.7
    vix2.iloc[k + 1:, :] *= 0.2
    return df2, vix2


@pytest.mark.parametrize("h", [1, 5, 21])
def test_windows_scales_targets_unchanged(h):
    df, vix = synthetic()
    a = make_split("X", df, "primary", vix)
    t = a.n_train + 40                       # an origin inside the test window
    b = psplit(df, vix, t)
    assert return_scale(a.logp[: t + 1]) == return_scale(b.logp[: t + 1])
    s = return_scale(a.logp[: t + 1])
    tr, va = train_val_anchors(t + 1, h, 60, 0.1)
    assert tr.max() + h <= va[0] and va.max() + h <= t
    for ex in (None, "vix", "volume"):
        Xa, ya = build_xy(a, np.concatenate([tr, va]), 60, h, s, ex)
        Xb, yb = build_xy(b, np.concatenate([tr, va]), 60, h, s, ex)
        np.testing.assert_array_equal(Xa, Xb)
        np.testing.assert_array_equal(ya, yb)
        np.testing.assert_array_equal(input_at(a, t, 60, s, ex), input_at(b, t, 60, s, ex))


def test_regime_labels_unchanged():
    df, vix = synthetic()
    a = make_split("X", df, "primary", vix)
    t = a.n_train + 100
    b = psplit(df, vix, t)
    oa = np.arange(a.n_train - 1, t + 1)
    la, va, ta = headline_labels(a, oa)
    lb, vb, tb = headline_labels(b, oa)
    assert ta == tb == train_threshold(a)
    np.testing.assert_array_equal(la, lb)
    np.testing.assert_allclose(va, vb)


def test_secondary_never_loads_after_2020():
    df, vix = synthetic(n=3000)
    s = make_split("X", df, "secondary", vix)
    assert s.dates.max() <= pd.Timestamp(C.SECONDARY_TEST_END)
    assert s.dates[s.n_train - 1] <= pd.Timestamp(C.SECONDARY_TRAIN_END) < s.dates[s.n_train]


def test_model_predictions_unchanged_by_future():
    """Neural walk-forward predictions up to origin t are identical when data after t change."""
    pytest.importorskip("torch")
    from src.walk_forward import neural_walk_forward
    tc = C.TrainConfig(max_epochs=2, retrain_every=10)
    hp = {"window": 30, "hidden_units": 8, "num_layers": 1, "dropout": 0.0, "learning_rate": 1e-3}
    df, vix = synthetic(n=900)
    a = make_split("X", df, "primary", vix)
    t = a.n_train + 25
    b = psplit(df, vix, t)
    o = a.origins(1)
    o = o[o <= t]
    ra = neural_walk_forward(a, "lstm", hp, 1, tc, 42, 10, origins=o, log=lambda *_: None)
    rb = neural_walk_forward(b, "lstm", hp, 1, tc, 42, 10, origins=o, log=lambda *_: None)
    np.testing.assert_allclose(ra["pred_logret"], rb["pred_logret"], rtol=0, atol=1e-6)


def test_hyperparameter_selection_data_unchanged():
    from src.hyperparameter_optimization import _data
    df, vix = synthetic()
    a = make_split("X", df, "primary", vix)
    b = psplit(df, vix, a.n_train - 1)
    for W in (30, 120):
        for x, y in zip(_data(a, W, 1, C.TrainConfig()), _data(b, W, 1, C.TrainConfig())):
            np.testing.assert_array_equal(x, y)
