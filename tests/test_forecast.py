import numpy as np
import pandas as pd
import pytest

from b3_analytics.data.b3_calendar import b3_holidays
from b3_analytics.forecast.bootstrap import simulate_bootstrap
from b3_analytics.forecast.monte_carlo import simulate_gbm, summarize_paths


def test_shape_and_future_dates(synthetic_close):
    paths = simulate_gbm(synthetic_close, horizon=30, n_sims=200)
    assert paths.shape == (30, 200)
    assert paths.index[0] > synthetic_close.index[-1]
    assert (paths.to_numpy() > 0).all()


def test_same_seed_is_reproducible(synthetic_close):
    a = simulate_gbm(synthetic_close, horizon=10, n_sims=50, seed=1)
    b = simulate_gbm(synthetic_close, horizon=10, n_sims=50, seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_bands_are_ordered(synthetic_close):
    bands = summarize_paths(simulate_gbm(synthetic_close, horizon=20, n_sims=500))
    assert (bands["lower"] <= bands["median"]).all()
    assert (bands["median"] <= bands["upper"]).all()


def test_zero_volatility_gives_deterministic_path():
    index = pd.bdate_range("2024-01-01", periods=60)
    close = pd.Series(100 * 1.001 ** np.arange(60), index=index)
    paths = simulate_gbm(close, horizon=5, n_sims=10)
    expected = close.iloc[-1] * 1.001 ** np.arange(1, 6)
    np.testing.assert_allclose(paths.iloc[:, 0].to_numpy(), expected, rtol=1e-6)


def test_too_little_data_raises():
    close = pd.Series([1.0] * 10, index=pd.bdate_range("2024-01-01", periods=10))
    with pytest.raises(ValueError):
        simulate_gbm(close, horizon=5)

def test_invalid_forecast_arguments_raise(synthetic_close):
    with pytest.raises(ValueError, match="horizon"):
        simulate_gbm(synthetic_close, horizon=0)
    with pytest.raises(ValueError, match="n_sims"):
        simulate_gbm(synthetic_close, horizon=5, n_sims=0)
    with pytest.raises(ValueError, match="positive"):
        close = pd.Series(
            [-1.0] * 30,
            index=pd.bdate_range("2024-01-01", periods=30),
        )
        simulate_gbm(close, horizon=5)

def test_b3_holidays_include_moving_and_fixed_dates():
    holidays = b3_holidays("2024-01-01", "2024-12-31")
    assert pd.Timestamp("2024-12-25") in holidays
    assert pd.Timestamp("2024-02-12") in holidays  # Carnival Monday
    assert pd.Timestamp("2024-03-29") in holidays  # Good Friday
    assert pd.Timestamp("2024-05-30") in holidays  # Corpus Christi


def test_bootstrap_is_reproducible(synthetic_close):
    a = simulate_bootstrap(synthetic_close, horizon=20, n_sims=100, seed=7)
    b = simulate_bootstrap(synthetic_close, horizon=20, n_sims=100, seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert a.shape == (20, 100)


def test_zero_drift_is_flat_without_volatility():
    index = pd.bdate_range("2024-01-01", periods=60)
    close = pd.Series(100 * 1.001 ** np.arange(60), index=index)
    paths = simulate_gbm(close, horizon=5, n_sims=10, drift="zero")
    np.testing.assert_allclose(paths.to_numpy(), close.iloc[-1], rtol=1e-9)


def test_zero_drift_removes_the_historical_trend(synthetic_close):
    trending = synthetic_close * np.exp(np.linspace(0, 4.0, len(synthetic_close)))
    hist = summarize_paths(simulate_gbm(trending, horizon=60, n_sims=2000, drift="historical"))
    zero = summarize_paths(simulate_gbm(trending, horizon=60, n_sims=2000, drift="zero"))
    last = trending.iloc[-1]
    assert hist["median"].iloc[-1] > last * 1.05
    assert zero["median"].iloc[-1] == pytest.approx(last, rel=0.03)


def test_bootstrap_zero_drift_and_lookback(synthetic_close):
    paths = simulate_bootstrap(synthetic_close, horizon=20, n_sims=500, drift="zero", lookback=252)
    assert paths.shape == (20, 500)
    with pytest.raises(ValueError, match="drift"):
        simulate_bootstrap(synthetic_close, horizon=5, drift="up")
    with pytest.raises(ValueError, match="drift"):
        simulate_gbm(synthetic_close, horizon=5, drift="up")
