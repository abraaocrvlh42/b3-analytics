# Roadmap

| Version | Goal | Done when |
|---|---|---|
| 0.1 | Data layer, GBM forecast, backtester, CLI, tests | Tests pass; `b3 backtest` runs on real data |
| 0.2 | Macro-aware view: projection vs accumulated CDI | CLI shows band and CDI benchmark |
| 0.3 | Second forecaster (bootstrap or ARIMA) compared in the backtester | Bootstrap and GBM share the backtest interface |
| 0.3 (done) | Charts, naive baseline, drift/lookback options, calendar and cache fixes | `b3 chart` and `b3 backtest --plot` work |
| 0.4 | Adaptive volatility (EWMA/GARCH) and CVM fundamentals | Backtest coverage near 90% in every period tested |
| 0.5 | Streamlit dashboard | `streamlit run app.py` shows quotes, bands and backtest |
| 1.0 | Documentation, license, deployed demo | Public link on the README |

## Ideas

- Portfolio-level Monte Carlo with correlated assets.
- Real-return view (IPCA-adjusted).
- Probabilistic dividend projection.
