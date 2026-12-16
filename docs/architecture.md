# Architecture

```
 Yahoo Finance ──► quotes.py ─┐
                              ├─► pipeline.py ─► storage.py ─► data/processed/*.parquet
 BCB SGS API ───► macro.py ───┘                                        │
                                                                       ▼
                                          forecast/monte_carlo.py ◄── cli.py
                                                    │
                                                    ▼
                                          backtest/backtester.py ─► plots.py
```

## Design decisions

| Decision | Reason |
|---|---|
| Local parquet cache | Avoids API rate limits, makes work reproducible and fast |
| Incremental updates | Only missing dates are requested; `--full-refresh` rebuilds everything |
| Fetchers injected into the pipeline | Tests run offline with fake fetchers |
| Forecaster injected into the backtester | New models (ARIMA, bootstrap) can be compared with the same metrics |
| Pure functions in `forecast/` and `backtest/` | Easy to test and reuse from a future dashboard |
| Decimal rates for macro series | 0.055% is stored as 0.00055 to avoid percent/decimal mistakes |

## Adding a new forecaster

A forecaster is any callable with this signature:

```python
def my_forecaster(close: pd.Series, horizon: int, n_sims: int, seed: int) -> pd.DataFrame:
    """Return one row per future day and one column per simulated path."""
```

Pass it with `backtest_forecast(close, forecaster=my_forecaster)`.
