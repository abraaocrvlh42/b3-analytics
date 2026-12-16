import pytest

from b3_analytics.backtest.backtester import backtest_forecast


def test_backtest_metrics_are_sane(synthetic_close):
    result = backtest_forecast(synthetic_close, horizon=60, n_windows=6, n_sims=500)
    assert len(result.windows) == 6
    assert 0.0 <= result.mape < 0.5
    # data comes from a GBM, so a GBM forecast should be roughly calibrated
    assert 0.6 <= result.coverage <= 1.0
    assert result.nominal_coverage == pytest.approx(0.90)


def test_windows_never_use_future_data(synthetic_close):
    result = backtest_forecast(synthetic_close, horizon=60, n_windows=4, n_sims=100)
    assert (result.windows["train_end"] < result.windows["forecast_start"]).all()


def test_not_enough_history_raises(synthetic_close):
    with pytest.raises(ValueError):
        backtest_forecast(synthetic_close.iloc[:200], horizon=60)

def test_custom_forecaster_shape_is_validated(synthetic_close):
    def bad_forecaster(*args, **kwargs):
        return __import__("pandas").DataFrame({"path": [1.0]})

    with pytest.raises(ValueError, match="returned 1 rows"):
        backtest_forecast(synthetic_close, horizon=60, n_windows=1, forecaster=bad_forecaster)


def test_backtest_reports_naive_baseline(synthetic_close):
    result = backtest_forecast(synthetic_close, horizon=30, n_windows=3, n_sims=100)
    assert "naive_mape" in result.windows
    assert result.naive_mape == pytest.approx(result.windows["naive_mape"].mean())
    assert result.naive_mape > 0
