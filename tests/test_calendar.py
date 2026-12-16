import pandas as pd
import pytest

from b3_analytics.data.b3_calendar import (
    b3_bdate_range,
    b3_holidays,
    national_bdate_range,
    national_holidays,
)


@pytest.mark.parametrize(
    "day",
    ["2024-12-24", "2024-12-31", "2025-12-24", "2025-12-31", "2026-12-24", "2026-12-31"],
)
def test_b3_is_closed_on_christmas_eve_and_last_business_day(day):
    assert pd.Timestamp(day) in b3_holidays("2024-01-01", "2026-12-31")


def test_last_business_day_moves_when_dec_31_is_weekend():
    holidays = b3_holidays("2022-01-01", "2023-12-31")
    assert pd.Timestamp("2022-12-30") in holidays  # Dec 31, 2022 is a Saturday
    assert pd.Timestamp("2023-12-29") in holidays  # Dec 31, 2023 is a Sunday


def test_november_20_rule_follows_observed_history():
    assert pd.Timestamp("2023-11-20") not in b3_holidays("2023-01-01", "2023-12-31")  # B3 traded
    assert pd.Timestamp("2024-11-20") in b3_holidays("2024-01-01", "2024-12-31")
    assert pd.Timestamp("2019-11-20") in b3_holidays("2019-01-01", "2019-12-31")


def test_cdi_calendar_accrues_on_days_b3_is_closed():
    national = national_bdate_range("2025-12-22", "2026-01-05")
    b3 = b3_bdate_range("2025-12-22", "2026-01-05")
    assert pd.Timestamp("2025-12-24") in national and pd.Timestamp("2025-12-24") not in b3
    assert pd.Timestamp("2025-12-31") in national and pd.Timestamp("2025-12-31") not in b3
    assert pd.Timestamp("2025-12-25") not in national
    assert pd.Timestamp("2023-11-20") not in national_holidays("2023-01-01", "2023-12-31")


def test_forecast_dates_skip_year_end_closures():
    index = b3_bdate_range("2026-12-22", periods=8)
    expected = ["2026-12-22", "2026-12-23", "2026-12-28", "2026-12-29", "2026-12-30"]
    assert [d.strftime("%Y-%m-%d") for d in index[:5]] == expected
    assert pd.Timestamp("2027-01-01") not in index
