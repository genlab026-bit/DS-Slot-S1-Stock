import numpy as np

from src.preprocessing import make_split
from src.walk_forward import prediction_frame, random_walk
from tests.test_data_leakage import synthetic


def test_origins_and_targets():
    df, vix = synthetic()
    s = make_split("X", df, "primary", vix)
    for h in (1, 5, 21):
        o = s.origins(h)
        assert o[0] == s.n_train - 1 and o[-1] + h == s.n - 1
        o_, r_ = random_walk(s, h)
        f = prediction_frame(s, o_, h, r_, "rw", "t", "rw")
        assert (f["target_date"] > f["forecast_origin"]).all()
        np.testing.assert_allclose(f["predicted_price"], f["last_observed_price"])
        np.testing.assert_allclose(f["actual_return"], np.log(f["actual_price"] / f["last_observed_price"]))
        # zero-change forecasts are classified as down and flagged
        assert (f["predicted_direction"] == 0).all() and (f["zero_direction_forecast"] == 1).all()
    one = s.origins(1) + 1
    assert one[0] == s.n_train and one[-1] == s.n - 1


def test_drift_rw_uses_training_mean_only():
    """Drift = mean daily log-return of the initial training window (manuscript Sec. 3.4)."""
    df, vix = synthetic()
    s = make_split("X", df, "primary", vix)
    mu = np.mean(np.diff(s.logp[: s.n_train]))
    for h in (1, 5, 21):
        o, r = random_walk(s, h, drift=True)
        np.testing.assert_allclose(r, h * mu)
    # test-period prices must not affect the drift
    df2 = df.copy()
    df2.iloc[s.n_train:, :] *= 3.0
    s2 = make_split("X", df2, "primary", vix)
    np.testing.assert_allclose(random_walk(s2, 1, drift=True)[1], mu)
