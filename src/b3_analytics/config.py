"""Project-wide constants."""

from pathlib import Path

TRADING_DAYS = 252
DEFAULT_DATA_DIR = Path("data")

# Central Bank of Brazil (BCB) SGS series codes used by the project.
BCB_SERIES = {
    "selic_target": 432,  # % per year
    "cdi_daily": 12,      # % per business day
    "ipca_monthly": 433,  # % per month
}
BCB_URL = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{code}/dados"

# Long date ranges are requested in chunks to stay within API window limits.
BCB_MAX_WINDOW_YEARS = 5
