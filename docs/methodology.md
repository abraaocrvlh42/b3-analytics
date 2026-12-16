# Methodology

## Projection: Geometric Brownian Motion

Daily log-returns are computed from the closing price:

    r_t = ln(P_t / P_{t-1})

The sample mean (mu) and standard deviation (sigma) are estimated from the
history, and each simulated path follows:

    P_{t+1} = P_t * exp(z),   z ~ Normal(mu, sigma)

Thousands of paths are simulated; the 5th percentile, median and 95th
percentile at each day form the projection band.

**Assumptions and weaknesses**

- Constant drift and volatility over the horizon.
- Normally distributed returns (real returns have fat tails).
- Sample mean of returns is a noisy estimate; long horizons amplify this.

## Backtest: rolling origin

For each window `k`:

1. Cut the history at `len - horizon - k * step`.
2. Train only on data before the cut (no look-ahead).
3. Forecast `horizon` business days and compare with what really happened.

Windows overlap when `step < horizon`, so window metrics are **not independent**.
Treat the averages as indicative, not as a formal statistical test.

## Metrics

| Metric | Formula | Interpretation |
|---|---|---|
| MAPE | mean(abs(actual - median) / actual) | Typical percentage miss of the median path |
| Coverage | share of actual prices inside [lower, upper] | Calibration: should match the nominal band (90% for 5%-95%) |
| End error | median_last / actual_last - 1 | Bias at the end of the horizon |

## Reading results

- Coverage far **below** nominal: the model underestimates uncertainty.
- Coverage far **above** nominal: bands are wider than needed.
- Low MAPE with poor coverage: accurate center, unreliable risk estimate.

## Drift, lookback and the naive baseline

Estimating the average return from history extrapolates past rallies. Real-data test
(PETR4 and VALE3, 2018-2026, 60-day horizon, rolling windows):

| Variant | Effect observed |
|---|---|
| Historical drift (full history) | Positive bias at the end of the horizon (+5.5% PETR4, +2.7% VALE3); MAPE no better than the naive baseline |
| Zero drift | Bias near zero (about -1%); MAPE at or below the naive baseline |
| Shorter lookback (252 or 504 days) | Calibration depends on the period: about 90% coverage over the full history, but 73%-82% over the latest 20 windows (bands too narrow in a changing regime) |

Conclusion: `zero` drift is a consistent improvement. A lookback needs a volatility model
that adapts to regimes (EWMA or GARCH) rather than a fixed window. Windows overlap, so
treat these figures as indicative.

The naive baseline (the price stays at the last close) is hard to beat on point accuracy
in liquid stocks. The value of the projection is in the width of the band, not in the median.

## Calendars

| Calendar | Used for | Rule |
|---|---|---|
| B3 trading days | Dates of forecast steps | National holidays + Dec 24 + last business day of the year (+ observed historical exceptions) |
| National business days | CDI accrual | National holidays only; the CDI accrues on Dec 24 and Dec 31 even though B3 is closed |

Both were checked against real PETR4/VALE3 days and the BCB CDI series (zero mismatches, 2018-2026).
