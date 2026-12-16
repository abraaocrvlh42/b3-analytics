# b3-analytics

Real B3 (Brazilian stock exchange) market data, a local data layer and a
**forecast backtester**: price projections that come with proof of how well
the same method would have performed in the past.

> Educational and portfolio project. Nothing here is investment advice.

## Why this project

Most retail tools show quotes and fundamentals, but few show how reliable a
projection actually is. This project treats a forecast as a hypothesis to be
tested, not as a prediction to be trusted.

| Module | What it does | Status |
|---|---|---|
| Data layer | Downloads B3 quotes and BCB series (Selic, CDI, IPCA) into local parquet files, updating only missing dates | v0.1 |
| Forecast | GBM and bootstrap Monte Carlo projections with confidence bands | v0.2 |
| Backtester | Rolling-origin test reporting MAPE and band coverage | v0.1 |
| Macro-aware scenarios | Projection benchmarked against accumulated CDI | v0.2 |
| Charts | Projection vs CDI and backtest charts (PNG) | v0.3 |
| Dashboard | Streamlit app on top of the modules above | planned |

## Quick start

```bash
git clone <your-repo-url> b3-analytics && cd b3-analytics
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

pytest                                   # 1) tests must pass (offline)

b3 update PETR4 VALE3 --macro            # 2) download and cache data
b3 forecast PETR4 --horizon 60           # 3) projection with 5%-95% band
b3 backtest PETR4 --horizon 60           # 4) how good was it in the past?
b3 chart PETR4 --horizon 60 --drift zero # 5) projection chart vs CDI (PNG)
```

Python API:

```python
from b3_analytics.data.storage import DataStore
from b3_analytics.forecast.monte_carlo import simulate_gbm, summarize_paths
from b3_analytics.backtest.backtester import backtest_forecast

close = DataStore("data").load("quotes_PETR4.SA")["Close"]
bands = summarize_paths(simulate_gbm(close, horizon=60))
result = backtest_forecast(close, horizon=60)
print(result.summary())
```

## Charts

```bash
b3 chart PETR4 --horizon 60 --drift zero --output petr4.png
b3 backtest PETR4 --windows 20 --drift zero --plot petr4_backtest.png
```

`b3 chart` draws the price history, the projection band, the median path and a dashed
line with the last close compounded at the CDI. The title shows the simulated
probability of ending above that line.

## Model options

| Option | Meaning | Default |
|---|---|---|
| `--model gbm\|bootstrap` | Normal returns vs resampled historical returns | `gbm` |
| `--drift historical\|zero` | `zero` stops the model from extrapolating the past average return | `historical` |
| `--lookback N` | Estimate parameters from the last N observations only | all history |

On PETR4 and VALE3 (2018-2026), `--drift zero` removed an upward bias of about +3% to +6%
at 60 days and brought the median error below the naive baseline. Prefer it until a better
drift model exists. Lookback results depend on the period tested; see
[methodology](docs/methodology.md).

## How to read the backtest

| Metric | Meaning | Healthy value |
|---|---|---|
| MAPE | Average percentage error of the median path | Lower is better; compare across tickers |
| Coverage | Share of real prices inside the 5%-95% band | Close to 90%. Much lower means the model is overconfident |
| Naive MAPE | Error of "the price stays at the last close" | The model should beat it; if not, it adds no point accuracy |

## Project layout

```
src/b3_analytics/
├── config.py            # constants and BCB series codes
├── data/                # quotes, macro, parquet storage, incremental pipeline
├── forecast/            # GBM, bootstrap, CDI benchmark
├── plots.py             # projection and backtest charts
├── backtest/            # rolling-origin backtester
└── cli.py               # `b3` command
tests/                   # offline tests (no network required)
docs/                    # architecture, data sources, methodology, roadmap
```

## Documentation

- [Architecture](docs/architecture.md)
- [Data sources](docs/data_sources.md)
- [Methodology](docs/methodology.md)
- [Roadmap](docs/roadmap.md)

## Known limitations

- GBM assumes constant drift and volatility; real markets have regime changes and fat tails.
- The B3 calendar is rule-based and verified against real trading days for 2018-2026; B3 can change closures (review it each year) and years before 2018 are not verified.
- The CDI line holds the latest daily rate constant; it ignores future Selic changes.
- Adjusted prices change after dividends and splits, so incremental caching can drift. Use `b3 update --full-refresh` periodically.
- Yahoo Finance is an unofficial source and may change or throttle access.
