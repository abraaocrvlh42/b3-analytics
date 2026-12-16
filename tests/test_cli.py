import json

import pandas as pd
import pytest

from b3_analytics.cli import build_parser, main
from b3_analytics.data.storage import DataStore
from b3_analytics.forecast.macro import accumulate_cdi, prob_beating_benchmark


def test_positive_int_rejects_zero():
    parser = build_parser()
    with_value_error = False
    try:
        parser.parse_args(["forecast", "PETR4", "--horizon", "0"])
    except SystemExit:
        with_value_error = True
    assert with_value_error


def test_forecast_json_output(tmp_path, capsys):
    store = DataStore(tmp_path)
    index = pd.bdate_range("2024-01-01", periods=60)
    store.save(
        "quotes_PETR4.SA",
        pd.DataFrame({"Close": 100 * 1.001**pd.Series(range(60)).to_numpy()}, index=index),
    )

    assert main(
        [
            "--data-dir",
            str(tmp_path),
            "forecast",
            "PETR4",
            "--horizon",
            "5",
            "--sims",
            "20",
            "--format",
            "json",
        ]
    ) == 0

    output = json.loads(capsys.readouterr().out)
    assert {row["metric"] for row in output} == {"lower", "median", "upper"}


def test_accumulate_cdi():
    index = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"], name="date")
    cdi = pd.Series([0.001, 0.002], index=pd.DatetimeIndex(["2024-01-02", "2024-01-04"]))
    benchmark = accumulate_cdi(cdi, 100.0, index)
    assert benchmark.iloc[0] == 100.1
    assert benchmark.iloc[1] == pytest.approx(100.2001)
    assert benchmark.iloc[2] == pytest.approx(100.4004)


def test_accumulate_cdi_counts_days_when_b3_is_closed():
    # Dec 24 is a CDI accrual day even though B3 does not trade
    index = pd.DatetimeIndex(["2025-12-23", "2025-12-26"], name="date")
    cdi = pd.Series([0.001], index=pd.DatetimeIndex(["2025-12-23"]))
    benchmark = accumulate_cdi(cdi, 100.0, index)
    # accrual on Dec 23, 24, 26 (Dec 25 is a holiday) -> 3 days
    assert benchmark.iloc[-1] == pytest.approx(100.0 * 1.001**3)


def test_prob_beating_benchmark_extremes():
    index = pd.bdate_range("2025-01-02", periods=3)
    line = pd.Series([100.0, 101.0, 102.0], index=index)
    above = pd.DataFrame(100.0 + 10, index=index, columns=range(10))
    below = pd.DataFrame(90.0, index=index, columns=range(10))
    assert prob_beating_benchmark(above, line) == 1.0
    assert prob_beating_benchmark(below, line) == 0.0


def _seed_store(tmp_path, synthetic_close, with_cdi=True):
    store = DataStore(tmp_path)
    frame = pd.DataFrame(
        {"Open": synthetic_close, "High": synthetic_close, "Low": synthetic_close,
         "Close": synthetic_close, "Volume": 1000.0}
    )
    store.save("quotes_TEST3.SA", frame)
    if with_cdi:
        cdi = pd.DataFrame({"cdi_daily": 0.00055}, index=synthetic_close.index)
        store.save("macro_cdi_daily", cdi)
    return store


def test_forecast_table_prints_cdi_once(tmp_path, synthetic_close, capsys):
    _seed_store(tmp_path, synthetic_close)
    code = main(["--data-dir", str(tmp_path), "forecast", "TEST3", "--horizon", "10",
                 "--sims", "50", "--benchmark", "cdi"])
    out = capsys.readouterr().out
    assert code == 0
    assert out.count("cdi:") == 1
    assert "P(end above CDI)" in out


def test_forecast_accepts_lookback_and_zero_drift(tmp_path, synthetic_close, capsys):
    _seed_store(tmp_path, synthetic_close, with_cdi=False)
    code = main(["--data-dir", str(tmp_path), "forecast", "TEST3", "--horizon", "10",
                 "--sims", "50", "--lookback", "252", "--drift", "zero", "--model", "bootstrap"])
    assert code == 0
    assert "median" in capsys.readouterr().out


def test_chart_command_writes_png(tmp_path, synthetic_close, capsys):
    _seed_store(tmp_path, synthetic_close)
    output = tmp_path / "chart.png"
    code = main(["--data-dir", str(tmp_path), "chart", "TEST3", "--horizon", "30",
                 "--sims", "200", "--output", str(output)])
    assert code == 0 and output.stat().st_size > 5_000
    assert "P(end above CDI)" in capsys.readouterr().out


def test_chart_without_cdi_fails_cleanly(tmp_path, synthetic_close, capsys):
    _seed_store(tmp_path, synthetic_close, with_cdi=False)
    output = tmp_path / "x.png"
    code = main(["--data-dir", str(tmp_path), "chart", "TEST3", "--output", str(output)])
    assert code == 1
    assert "CDI" in capsys.readouterr().err


def test_backtest_plot_and_naive_baseline(tmp_path, synthetic_close, capsys):
    _seed_store(tmp_path, synthetic_close, with_cdi=False)
    output = tmp_path / "bt.png"
    code = main(["--data-dir", str(tmp_path), "backtest", "TEST3", "--windows", "3",
                 "--sims", "100", "--plot", str(output)])
    assert code == 0 and output.stat().st_size > 5_000
    assert "naive flat-price baseline" in capsys.readouterr().out


def test_load_close_ignores_cached_placeholder_bars(tmp_path, synthetic_close):
    from b3_analytics.cli import _load_close

    store = DataStore(tmp_path)
    frame = pd.DataFrame({"Close": synthetic_close, "Volume": 1000.0})
    frame.iloc[5, frame.columns.get_loc("Volume")] = 0.0
    store.save("quotes_TEST3.SA", frame)
    assert len(_load_close(store, "TEST3")) == len(synthetic_close) - 1
