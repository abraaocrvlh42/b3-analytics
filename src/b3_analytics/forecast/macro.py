"""Macro benchmarks for forecasts."""

from __future__ import annotations

import pandas as pd

from b3_analytics.data.b3_calendar import national_bdate_range


def accumulate_cdi(
    cdi_daily: pd.Series,
    initial_value: float,
    target_index: pd.DatetimeIndex,
) -> pd.Series:
    """Compound the daily CDI (decimal rates) from ``initial_value`` over ``target_index``.

    The CDI accrues on national business days, which include days when B3 is closed
    (e.g. Dec 24). Accrual therefore runs on the national calendar and the result is
    sampled on the requested dates. Dates after the last known rate reuse that rate.
    """
    if cdi_daily is None or cdi_daily.empty:
        raise ValueError("CDI data is required.")
    if initial_value <= 0:
        raise ValueError("initial_value must be positive.")
    if len(target_index) == 0:
        raise ValueError("target_index must not be empty.")

    rates = cdi_daily.astype(float).sort_index()
    accrual_days = national_bdate_range(target_index.min(), target_index.max())
    daily = rates.reindex(accrual_days, method="ffill").fillna(0.0)
    growth = initial_value * (1.0 + daily).cumprod()
    result = growth.reindex(target_index, method="ffill").fillna(initial_value)
    result.index = target_index
    result.name = "cdi_benchmark"
    return result


def prob_beating_benchmark(paths: pd.DataFrame, benchmark: pd.Series) -> float:
    """Share of simulated paths that end above the benchmark on the last day."""
    return float((paths.iloc[-1].to_numpy() > benchmark.iloc[-1]).mean())
