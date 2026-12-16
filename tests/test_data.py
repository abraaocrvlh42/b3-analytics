import pandas as pd
import pytest

from b3_analytics.data.macro import fetch_bcb_series, parse_bcb_payload
from b3_analytics.data.pipeline import update_cached
from b3_analytics.data.quotes import clean_quotes, normalize_ticker
from b3_analytics.data.storage import DataStore


def test_normalize_ticker():
    assert normalize_ticker("petr4") == "PETR4.SA"
    assert normalize_ticker("VALE3.SA") == "VALE3.SA"
    assert normalize_ticker("^bvsp") == "^BVSP"


def test_parse_bcb_payload_converts_percent_to_decimal():
    payload = [
        {"data": "02/01/2025", "valor": "0.055131"},
        {"data": "03/01/2025", "valor": "0.055131"},
    ]
    series = parse_bcb_payload(payload, "cdi_daily")
    assert series.iloc[0] == pytest.approx(0.00055131)
    assert series.index[0] == pd.Timestamp("2025-01-02")
    assert series.name == "cdi_daily"


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self):
        self.calls = []

    def get(self, url, params, timeout):
        self.calls.append(params)
        return FakeResponse([{"data": params["dataInicial"], "valor": "1.0"}])


def test_fetch_bcb_series_splits_long_ranges():
    session = FakeSession()
    series = fetch_bcb_series("selic_target", "2010-01-01", "2024-12-31", session=session)
    assert len(session.calls) == 3  # 15 years in windows of at most 5 years
    assert series.is_monotonic_increasing
    with pytest.raises(KeyError):
        fetch_bcb_series("unknown", "2024-01-01", "2024-02-01", session=session)


def test_clean_quotes_flattens_columns_and_drops_missing_close():
    index = pd.DatetimeIndex(["2024-01-02", "2024-01-03"], tz="America/Sao_Paulo")
    columns = pd.MultiIndex.from_product(
        [["Open", "High", "Low", "Close", "Volume"], ["PETR4.SA"]]
    )
    raw = pd.DataFrame(
        [[1, 2, 0.5, 1.5, 100], [1, 2, 0.5, None, 100]], index=index, columns=columns
    )
    cleaned = clean_quotes(raw)
    assert list(cleaned.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert len(cleaned) == 1
    assert cleaned.index.tz is None


def _frame(dates, value):
    return pd.DataFrame(
        {"Close": value}, index=pd.DatetimeIndex(dates, name="date"), dtype=float
    )


def test_update_cached_is_incremental(tmp_path):
    store = DataStore(tmp_path)
    calls = []

    def fetcher(start, end):
        calls.append((start, end))
        dates = pd.bdate_range(start, end)
        return _frame(dates, 10.0)

    first = update_cached(store, "demo", fetcher, "2024-01-01", "2024-01-10", overlap_days=0)
    second = update_cached(store, "demo", fetcher, "2024-01-01", "2024-01-17", overlap_days=0)

    assert calls[1][0] == pd.Timestamp("2024-01-11")  # only missing dates requested
    assert len(second) > len(first)
    assert second.index.is_unique and second.index.is_monotonic_increasing

    update_cached(store, "demo", fetcher, "2024-01-01", "2024-01-17", overlap_days=0)
    assert len(calls) == 2  # nothing new to fetch


def test_update_cached_full_refresh_ignores_cache(tmp_path):
    store = DataStore(tmp_path)
    calls = []

    def fetcher(start, end):
        calls.append(start)
        return _frame(pd.bdate_range(start, end), 1.0)

    update_cached(store, "demo", fetcher, "2024-01-01", "2024-01-10")
    update_cached(store, "demo", fetcher, "2024-01-01", "2024-01-10", full_refresh=True)
    assert calls == [pd.Timestamp("2024-01-01")] * 2

def test_update_cached_backfills_before_cache(tmp_path):
    store = DataStore(tmp_path)
    calls = []

    def fetcher(start, end):
        calls.append((start, end))
        return _frame(pd.bdate_range(start, end), 1.0)

    store.save("demo", _frame(pd.bdate_range("2024-02-01", "2024-02-10"), 1.0))
    update_cached(store, "demo", fetcher, "2024-01-01", "2024-02-20")

    assert calls[0] == (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-31"))


def test_update_cached_replaces_partial_last_bar(tmp_path):
    store = DataStore(tmp_path)
    store.save("demo", _frame(pd.bdate_range("2024-01-02", "2024-01-10"), 10.0))  # last bar partial

    def fetcher(start, end):
        return _frame(pd.bdate_range(start, end), 11.0)  # final values

    merged = update_cached(store, "demo", fetcher, "2024-01-02", "2024-01-10")
    assert merged.loc["2024-01-10", "Close"] == 11.0
    assert merged.loc["2024-01-02", "Close"] == 10.0  # older history untouched
    assert merged.index.is_unique


def test_update_cached_skips_prefix_request_for_non_trading_start(tmp_path):
    store = DataStore(tmp_path)
    calls = []

    def fetcher(start, end):
        calls.append((start, end))
        return _frame(pd.bdate_range(start, end), 1.0)

    store.save("demo", _frame(pd.bdate_range("2024-01-02", "2024-01-10"), 1.0))
    # Jan 1 is a holiday, so the first trading day is Jan 2
    update_cached(store, "demo", fetcher, "2024-01-01", "2024-01-10", overlap_days=0)
    assert calls == []


def test_clean_quotes_drops_placeholder_bars_but_keeps_indices():
    index = pd.DatetimeIndex(["2024-01-02", "2024-01-03"])
    raw = pd.DataFrame(
        {"Open": [1, 1], "High": [1, 1], "Low": [1, 1], "Close": [1.0, 1.0], "Volume": [0, 500]},
        index=index,
    )
    assert len(clean_quotes(raw)) == 1
    assert len(clean_quotes(raw, drop_zero_volume_rows=False)) == 2
