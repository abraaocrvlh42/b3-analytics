"""Rolling-origin backtest for price forecasts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from b3_analytics.forecast.monte_carlo import simulate_gbm, summarize_paths

Forecaster = Callable[..., pd.DataFrame]


@dataclass(frozen=True)
class BacktestResult:
    """Per-window metrics plus their averages."""

    windows: pd.DataFrame
    mape: float
    coverage: float
    nominal_coverage: float
    naive_mape: float = float("nan")

    def summary(self) -> dict[str, float]:
        return {
            "windows": float(len(self.windows)),
            "mape": self.mape,
            "coverage": self.coverage,
            "nominal_coverage": self.nominal_coverage,
            "naive_mape": self.naive_mape,
        }


def backtest_forecast(
    close: pd.Series,
    horizon: int = 60,
    n_windows: int = 8,
    step: int = 20,
    min_train: int = 252,
    n_sims: int = 1000,
    lower_q: float = 0.05,
    upper_q: float = 0.95,
    seed: int = 42,
    forecaster: Forecaster = simulate_gbm,
) -> BacktestResult:
    """Hide the last ``horizon`` days (then step back) and compare forecast vs reality.

    Forecast steps are compared with actual trading days by position, since the
    simulated calendar can differ from the real one around holidays.

    Metrics:
      * MAPE: mean absolute percentage error of the median path.
      * coverage: share of actual prices inside the [lower_q, upper_q] band.
        A calibrated model has coverage close to ``upper_q - lower_q``.
      * naive_mape: error of the trivial forecast "the price stays at the last
        close". A model whose MAPE is not below this adds no point accuracy.
    """
    if close is None or close.empty:
        raise ValueError("close must contain historical observations.")
    if horizon < 1:
        raise ValueError("horizon must be >= 1.")
    if n_windows < 1:
        raise ValueError("n_windows must be >= 1.")
    if step < 1:
        raise ValueError("step must be >= 1.")
    if min_train < 2:
        raise ValueError("min_train must be >= 2.")
    if n_sims < 1:
        raise ValueError("n_sims must be >= 1.")
    if not 0 < lower_q < upper_q < 1:
        raise ValueError("quantiles must satisfy 0 < lower_q < upper_q < 1.")

    prices = close.dropna().astype(float)
    if not np.isfinite(prices.to_numpy()).all() or (prices <= 0).any():
        raise ValueError("close must contain finite, positive values.")
    if not prices.index.is_monotonic_increasing:
        raise ValueError("close index must be sorted in ascending order.")

    rows = []
    for k in range(n_windows):
        cutoff = len(prices) - horizon - k * step
        if cutoff < min_train:
            break

        train = prices.iloc[:cutoff]
        actual = prices.iloc[cutoff : cutoff + horizon].to_numpy()
        paths = forecaster(train, horizon=horizon, n_sims=n_sims, seed=seed + k)
        if not isinstance(paths, pd.DataFrame):
            raise TypeError("forecaster must return a pandas.DataFrame.")
        if paths.shape[0] != horizon:
            raise ValueError(
                f"forecaster returned {paths.shape[0]} rows; expected horizon={horizon}."
            )
        if not np.isfinite(paths.to_numpy(dtype=float)).all():
            raise ValueError("forecaster returned non-finite values.")
        bands = summarize_paths(paths, lower_q, upper_q)

        median = bands["median"].to_numpy()
        inside = (actual >= bands["lower"].to_numpy()) & (actual <= bands["upper"].to_numpy())
        rows.append(
            {
                "window": k,
                "train_end": train.index[-1],
                "forecast_start": prices.index[cutoff],
                "mape": float(np.mean(np.abs(actual - median) / actual)),
                "naive_mape": float(np.mean(np.abs(actual - train.iloc[-1]) / actual)),
                "coverage": float(inside.mean()),
                "end_error": float(median[-1] / actual[-1] - 1),
            }
        )

    if not rows:
        raise ValueError(
            "Not enough history: need at least min_train + horizon observations "
            f"({min_train + horizon}), got {len(prices)}."
        )

    windows = pd.DataFrame(rows).set_index("window")
    return BacktestResult(
        windows=windows,
        mape=float(windows["mape"].mean()),
        coverage=float(windows["coverage"].mean()),
        nominal_coverage=upper_q - lower_q,
        naive_mape=float(windows["naive_mape"].mean()),
    )
