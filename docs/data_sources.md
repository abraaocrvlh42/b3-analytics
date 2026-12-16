# Data sources

| Data | Source | Access | Notes |
|---|---|---|---|
| B3 daily quotes (adjusted) | Yahoo Finance via `yfinance` | Free, unofficial | Tickers use the `.SA` suffix (`PETR4.SA`); `^BVSP` is the Ibovespa |
| Selic target | BCB SGS series 432 | Free, official | % per year |
| CDI daily | BCB SGS series 12 | Free, official | % per business day |
| IPCA monthly | BCB SGS series 433 | Free, official | % per month |

## Conventions

- Rates are stored as decimals (divide the API percentage by 100).
- Dates are timezone-naive and named `date`.
- Long BCB queries are split into windows of at most 5 years.
- Cached files live in `data/processed/` (ignored by git).

## Planned sources

- CVM open data (financial statements, DFP/ITR) for fundamentals.
- B3 historical quote files (COTAHIST) as an official alternative to Yahoo Finance.
- Focus Bulletin (BCB) expectations for macro scenarios.
