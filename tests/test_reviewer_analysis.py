import numpy as np

from src.backtesting import strategy_returns
from src.reviewer_analysis import sb_indices
from src.statistical_tests import diebold_mariano, long_run_var, nw_lag


def test_stationary_bootstrap_blocks():
    n, L = 750, 10
    idx = sb_indices(n, L, b=400)
    assert idx.min() >= 0 and idx.max() < n
    cont = ((idx[:, 1:] - idx[:, :-1]) % n == 1).mean()
    assert abs(cont - (1 - 1 / L)) < 0.005                      # mean block length L
    assert np.abs(np.bincount(idx.ravel(), minlength=n) / 400 - 1).mean() < 0.3


def test_newey_west_by_hand():
    d = np.array([1.0, 3.0, 2.0, 5.0, 4.0])
    x = d - d.mean()
    g0, g1 = (x @ x) / 5, (x[1:] @ x[:-1]) / 5
    assert np.isclose(long_run_var(d, 1, "bartlett"), g0 + 2 * 0.5 * g1)
    assert nw_lag(1) == 0 and nw_lag(5) == 8 and nw_lag(21) == 40


def test_dm_undefined_for_identical_forecasts():
    e = np.random.default_rng(0).normal(size=100)
    assert np.isnan(diebold_mariano(e, e, 1)["p_value"])


def test_borrow_fee_on_short_days_only_and_flip_turnover():
    up, r = np.array([1, 0, 0, 1]), np.zeros(4)
    net, _, pos = strategy_returns(up, r, "long_short", 0.0, 50.0, 1)
    assert np.allclose(net, [0, -50e-4 / 252, -50e-4 / 252, 0])
    net, _, _ = strategy_returns(up, r, "long_short", 5.0)
    assert np.allclose(net * 1e4, [-5, -10, 0, -10])            # a flip trades 200 % of capital
