"""Unit tests for the offline backtest (no orders, no broker)."""
import numpy as np

from src.backtesting import asset_returns, perf, strategy_returns


def test_costs_charged_on_position_changes_only():
    up = np.array([1, 1, 0, 0, 1])
    r = np.array([0.01, -0.02, 0.03, -0.01, 0.02])
    net, gross, pos = strategy_returns(up, r, "long_short", cost_one_way_bps=5)
    assert np.allclose(pos, [1, 1, -1, -1, 1])
    assert np.allclose(gross, pos * r)
    # turnover: entry 1, flip 2, flip 2 -> costs 5bp, 0, 10bp, 0, 10bp
    assert np.allclose(gross - net, np.array([1, 0, 2, 0, 2]) * 5e-4)


def test_long_flat_and_buy_and_hold():
    up = np.array([1, 0, 1])
    r = np.array([0.01, 0.02, -0.01])
    net, gross, pos = strategy_returns(up, r, "long_flat", 0)
    assert np.allclose(pos, [1, 0, 1]) and np.allclose(net, [0.01, 0.0, -0.01])
    net, gross, pos = strategy_returns(up, r, "always_up", 5)
    assert np.allclose(pos, 1) and np.isclose((gross - net).sum(), 5e-4)  # single entry cost


def test_zero_cost_equals_gross():
    rng = np.random.default_rng(0)
    up, r = rng.integers(0, 2, 100), rng.normal(0, 0.01, 100)
    net, gross, _ = strategy_returns(up, r, "long_short", 0)
    assert np.allclose(net, gross)


def test_timing_conventions():
    price = np.array([100., 101., 102., 103., 104.])
    opn = np.array([99.5, 100.5, 101.5, 102.5, 103.5])
    o = np.array([0, 1, 2, 3])
    ideal, ok = asset_returns(price, opn, o, 1, "idealised")
    assert np.allclose(ideal, price[o + 1] / price[o] - 1) and ok.all()
    ex, ok = asset_returns(price, opn, o, 1, "executable")
    # entry open t+1, exit open t+2; origins 3 (needs index 5) is dropped
    assert ok.tolist() == [True, True, True, False]
    assert np.allclose(ex[ok], opn[o[ok] + 2] / opn[o[ok] + 1] - 1)


def test_perf_metrics():
    net = np.array([0.01, -0.02, 0.03])
    p = perf(net, net, np.ones(3), 252)
    assert np.isclose(p["cum_return_pct"], 100 * (np.prod(1 + net) - 1))
    eq = np.cumprod(1 + net)
    assert np.isclose(p["max_drawdown_pct"], 100 * (eq / np.maximum.accumulate(eq) - 1).min())
    assert p["n_periods"] == 3
