"""Empirical-bootstrap price projections."""

from __future__ import annotations

import numpy as np
import pandas as pd

from b3_analytics.data.b3_calendar import b3_bdate_range
from b3_analytics.forecast.monte_carlo import MIN_OBSERVATIONS, validate_drift


def simulate_bootstrap(
    close: pd.Series,
    horizon: int,
    n_sims: int = 1000,
    seed: int = 42,
    lookback: int | None = None,
    drift: str = "historical",
) -> pd.DataFrame:
    """Simulate paths by resampling observed daily log-returns.

    With ``drift="zero"`` the returns are demeaned before resampling, so only the
    shape of the return distribution (fat tails, skew) is kept, not the past trend.
    """
    if close is None or close.empty:
        raise ValueError("close must contain at least 30 observations.")
    prices = close.dropna().astype(float)
    if not np.isfinite(prices.to_numpy()).all() or (prices <= 0).any():
        raise ValueError("close must contain finite, positive values.")
    if not prices.index.is_monotonic_increasing:
        raise ValueError("close index must be sorted in ascending order.")
    if horizon < 1:
        raise ValueError("horizon must be >= 1.")
    if n_sims < 1:
        raise ValueError("n_sims must be >= 1.")
    validate_drift(drift)
    if lookback is not None:
        if lookback < 1:
            raise ValueError("lookback must be >= 1.")
        prices = prices.iloc[-lookback:]
    if len(prices) < MIN_OBSERVATIONS:
        raise ValueError(f"At least {MIN_OBSERVATIONS} observations are required.")

    log_returns = np.log(prices / prices.shift(1)).dropna().to_numpy()
    if drift == "zero":
        log_returns = log_returns - log_returns.mean()
    rng = np.random.default_rng(seed)
    samples = rng.choice(log_returns, size=(horizon, n_sims), replace=True)
    paths = prices.iloc[-1] * np.exp(np.cumsum(samples, axis=0))
    index = b3_bdate_range(
        prices.index[-1] + pd.Timedelta(days=1),
        periods=horizon,
    )
    return pd.DataFrame(paths, index=index)
