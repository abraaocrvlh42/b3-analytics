"""Monte Carlo price projection with Geometric Brownian Motion (GBM)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from b3_analytics.data.b3_calendar import b3_bdate_range

MIN_OBSERVATIONS = 30
DRIFT_MODES = ("historical", "zero")


def validate_drift(drift: str) -> None:
    if drift not in DRIFT_MODES:
        raise ValueError(f"drift must be one of {DRIFT_MODES}.")


def simulate_gbm(
    close: pd.Series,
    horizon: int,
    n_sims: int = 1000,
    seed: int = 42,
    lookback: int | None = None,
    drift: str = "historical",
) -> pd.DataFrame:
    """Simulate future price paths from historical log-returns.

    Returns a DataFrame with one row per future B3 trading day and one column per
    simulation.

    ``lookback`` limits the history (in observations) used to estimate parameters.
    ``drift="historical"`` uses the sample mean return; ``"zero"`` assumes no
    expected log-return, which avoids extrapolating past rallies.
    """
    if close is None or close.empty:
        raise ValueError("close must contain at least 30 observations.")

    prices = close.dropna().astype(float)
    if not np.isfinite(prices.to_numpy()).all():
        raise ValueError("close must contain only finite values.")
    if (prices <= 0).any():
        raise ValueError("close values must be positive.")
    if horizon < 1:
        raise ValueError("horizon must be >= 1.")
    if n_sims < 1:
        raise ValueError("n_sims must be >= 1.")
    if lookback is not None and lookback < 1:
        raise ValueError("lookback must be >= 1.")
    validate_drift(drift)
    if not prices.index.is_monotonic_increasing:
        raise ValueError("close index must be sorted in ascending order.")
    if not isinstance(prices.index, pd.DatetimeIndex):
        raise ValueError("close index must be a pandas.DatetimeIndex.")

    if lookback is not None:
        prices = prices.iloc[-lookback:]
    if len(prices) < MIN_OBSERVATIONS:
        raise ValueError(f"At least {MIN_OBSERVATIONS} observations are required.")

    log_returns = np.log(prices / prices.shift(1)).dropna()
    mu = log_returns.mean() if drift == "historical" else 0.0
    sigma = log_returns.std(ddof=1)

    rng = np.random.default_rng(seed)
    shocks = rng.normal(mu, sigma, size=(horizon, n_sims))
    paths = prices.iloc[-1] * np.exp(np.cumsum(shocks, axis=0))

    index = b3_bdate_range(
        prices.index[-1] + pd.Timedelta(days=1),
        periods=horizon,
    )
    return pd.DataFrame(paths, index=index)


def summarize_paths(
    paths: pd.DataFrame, lower_q: float = 0.05, upper_q: float = 0.95
) -> pd.DataFrame:
    """Collapse simulated paths into lower band, median and upper band."""
    return pd.DataFrame(
        {
            "lower": paths.quantile(lower_q, axis=1),
            "median": paths.median(axis=1),
            "upper": paths.quantile(upper_q, axis=1),
        }
    )
