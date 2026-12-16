# Changelog

## 0.3.0

- Added `b3 chart`: projection chart with the CDI benchmark and the simulated probability of beating it.
- Added `b3 backtest --plot`: per-window coverage and error chart.
- Added the naive flat-price baseline to the backtest (`naive_mape`).
- Added `--drift {historical,zero}` and `--lookback N` to GBM and bootstrap (defaults unchanged).
- Fixed the CLI printing the CDI line three times in `b3 forecast --benchmark cdi`.
- Fixed the B3 calendar: no trading on Dec 24 or on the last business day of the year, and the Nov 20 rule now matches observed history. Verified against real PETR4/VALE3 days (2018-2026).
- Fixed the CDI benchmark to accrue on national business days (it accrues on days B3 is closed).
- Fixed stale partial bars: updates now re-download the last 5 days (`overlap_days`).
- Fixed placeholder zero-volume bars returned for closed days (stocks only).
- Avoided a useless request on every update when `--start` is not a trading day.
- Normalized line endings to LF (`.gitattributes`).

## 0.2.0

- Added atomic parquet writes and missing-prefix cache backfills.
- Added input validation for GBM, backtests and custom forecasters.
- Added JSON/CSV CLI output, seed controls and friendly CLI errors.
- Added Ruff and coverage checks to CI.
- Added a B3 trading calendar for fixed and moving Brazilian market holidays.
- Added CDI accumulation benchmarks to forecasts.
- Added a bootstrap forecaster alongside GBM.

## 0.1.0

- Added local quote and BCB macro data cache.
- Added GBM forecast and rolling-origin backtester.
- Added the initial CLI, tests and documentation.
