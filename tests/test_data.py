"""
Contains tests for data fetching functions.
"""

import datetime
import subprocess
import sys
from typing import Any

import pandas as pd
import polars as pl
import pytest

from quant_trading_strategy_backtester import data as data_module
from quant_trading_strategy_backtester.data import (
    MAX_MARKET_CAP_WORKERS,
    REQUEST_TIMEOUT_SECONDS,
    clear_data_caches,
    clear_sp500_cik_cache,
    extract_pair_close_data,
    extract_ticker_close_data,
    get_full_company_name,
    get_last_sp500_constituents,
    get_sp500_company_ciks,
    get_ticker_market_cap,
    get_top_sp500_companies,
    is_same_company,
    load_yfinance_data_many_tickers,
    load_yfinance_data_one_ticker,
    load_yfinance_data_two_tickers,
    normalise_yfinance_ticker,
)
from quant_trading_strategy_backtester.optimiser import optimise_buy_and_hold_ticker


def test_load_yfinance_data_one_ticker(
    monkeypatch, mock_yfinance_data: pd.DataFrame
) -> None:
    def mock_download(*args, **kwargs):
        assert kwargs["auto_adjust"] is True
        assert kwargs["start"] == datetime.date(2020, 1, 1)
        assert kwargs["end"] == datetime.date(2020, 2, 1)
        data = mock_yfinance_data.copy()
        data["Close"] = data["Adj Close"]
        return data.drop(columns=["Adj Close"]).set_index("Date")

    monkeypatch.setattr("yfinance.download", mock_download)

    data = load_yfinance_data_one_ticker(
        "AAPL", datetime.date(2020, 1, 1), datetime.date(2020, 1, 31)
    )
    assert isinstance(data, pl.DataFrame)
    assert not data.is_empty()
    assert "Date" in data.columns
    assert "Close" in data.columns
    assert "Adj Close" not in data.columns
    assert len(data) == 31


def test_load_yfinance_data_two_tickers(
    monkeypatch, mock_yfinance_data: pd.DataFrame
) -> None:
    def mock_download(*args, **kwargs):
        assert kwargs["auto_adjust"] is True
        assert kwargs["start"] == datetime.date(2020, 1, 1)
        assert kwargs["end"] == datetime.date(2020, 2, 1)
        # yfinance returns MultiIndex columns when downloading multiple
        # tickers.
        base_data = mock_yfinance_data.set_index("Date")
        multi_index_data = pd.DataFrame(
            {
                ("Close", "AAPL"): base_data["Close"],
                ("Close", "MSFT"): base_data["Close"],
                ("Open", "AAPL"): base_data["Open"],
                ("Open", "MSFT"): base_data["Open"],
                ("High", "AAPL"): base_data["High"],
                ("High", "MSFT"): base_data["High"],
            }
        )
        # Pandas stubs lose tuple-key column types during DataFrame construction.
        multi_index_data.columns = pd.MultiIndex.from_tuples(
            list(multi_index_data.columns)  # pyrefly: ignore[bad-argument-type]
        )
        return multi_index_data

    monkeypatch.setattr("yfinance.download", mock_download)

    data = load_yfinance_data_two_tickers(
        "AAPL", "MSFT", datetime.date(2020, 1, 1), datetime.date(2020, 1, 31)
    )
    assert isinstance(data, pl.DataFrame)
    assert not data.is_empty()
    assert "Date" in data.columns
    assert "Close_1" in data.columns
    assert "Close_2" in data.columns
    assert len(data) == 31


@pytest.mark.parametrize(
    "start_date,end_date",
    [
        (datetime.date(2020, 1, 15), datetime.date(2020, 1, 15)),
        (datetime.date(2020, 1, 16), datetime.date(2020, 1, 15)),
    ],
)
def test_load_yfinance_data_rejects_invalid_date_ranges(
    monkeypatch,
    start_date: datetime.date,
    end_date: datetime.date,
) -> None:
    """Verify both yfinance loaders reject start_date >= end_date up front."""
    monkeypatch.setattr(
        "yfinance.download",
        lambda *_args, **_kwargs: pytest.fail("yf.download should not be called"),
    )

    with pytest.raises(ValueError, match="start_date must be earlier than end_date"):
        load_yfinance_data_one_ticker("AAPL", start_date, end_date)

    with pytest.raises(ValueError, match="start_date must be earlier than end_date"):
        load_yfinance_data_two_tickers("AAPL", "MSFT", start_date, end_date)


def test_load_yfinance_data_two_tickers_preserves_requested_order(
    monkeypatch,
) -> None:
    dates = pd.date_range(start="1/1/2020", end="1/3/2020")

    def mock_download(*args, **kwargs):
        assert args[0] == ["AAPL", "MSFT"]
        columns = pd.MultiIndex.from_tuples([("Close", "MSFT"), ("Close", "AAPL")])
        return pd.DataFrame(
            [[200.0, 100.0], [201.0, 101.0], [202.0, 102.0]],
            index=dates,
            columns=columns,
        )

    monkeypatch.setattr("yfinance.download", mock_download)

    data = load_yfinance_data_two_tickers(
        "AAPL", "MSFT", datetime.date(2020, 1, 1), datetime.date(2020, 1, 3)
    )

    assert data["Close_1"].to_list() == [100.0, 101.0, 102.0]
    assert data["Close_2"].to_list() == [200.0, 201.0, 202.0]


def test_load_yfinance_data_two_tickers_handles_ticker_first_columns(
    monkeypatch,
) -> None:
    dates = pd.date_range(start="1/1/2020", end="1/3/2020")

    def mock_download(*args, **kwargs):
        columns = pd.MultiIndex.from_tuples([("AAPL", "Close"), ("MSFT", "Close")])
        return pd.DataFrame(
            [[100.0, 200.0], [101.0, 201.0], [102.0, 202.0]],
            index=dates,
            columns=columns,
        )

    monkeypatch.setattr("yfinance.download", mock_download)

    data = load_yfinance_data_two_tickers(
        "AAPL", "MSFT", datetime.date(2020, 1, 1), datetime.date(2020, 1, 3)
    )

    assert data["Close_1"].to_list() == [100.0, 101.0, 102.0]
    assert data["Close_2"].to_list() == [200.0, 201.0, 202.0]


def test_load_yfinance_data_two_tickers_rejects_flat_response(
    monkeypatch,
) -> None:
    dates = pd.date_range(start="1/1/2020", end="1/3/2020")

    def mock_download(*args, **kwargs):
        return pd.DataFrame({"Close": [100.0, 101.0, 102.0]}, index=dates)

    monkeypatch.setattr("yfinance.download", mock_download)

    with pytest.raises(ValueError, match="Expected MultiIndex columns"):
        load_yfinance_data_two_tickers(
            "AAPL", "MSFT", datetime.date(2020, 1, 1), datetime.date(2020, 1, 3)
        )


def test_load_yfinance_data_two_tickers_requires_both_close_columns(
    monkeypatch,
) -> None:
    dates = pd.date_range(start="1/1/2020", end="1/3/2020")

    def mock_download(*args, **kwargs):
        columns = pd.MultiIndex.from_tuples([("Close", "AAPL"), ("Open", "MSFT")])
        return pd.DataFrame(
            [[100.0, 200.0], [101.0, 201.0], [102.0, 202.0]],
            index=dates,
            columns=columns,
        )

    monkeypatch.setattr("yfinance.download", mock_download)

    with pytest.raises(ValueError, match="Expected exactly one Close column for MSFT"):
        load_yfinance_data_two_tickers(
            "AAPL", "MSFT", datetime.date(2020, 1, 1), datetime.date(2020, 1, 3)
        )


def test_get_full_company_name_success(monkeypatch):
    def mock_ticker_info(*args, **kwargs):
        class MockTicker:
            @property
            def info(self):
                return {"longName": "Apple Inc."}

        return MockTicker()

    monkeypatch.setattr("yfinance.Ticker", mock_ticker_info)

    # Test successful retrieval
    assert get_full_company_name("AAPL") == "Apple Inc."


def test_get_full_company_name_failure(monkeypatch):
    # Test fallback to ticker when longName is not available
    def mock_ticker_info_no_long_name(*args, **kwargs):
        class MockTicker:
            @property
            def info(self):
                return {}

        return MockTicker()

    monkeypatch.setattr("yfinance.Ticker", mock_ticker_info_no_long_name)
    assert get_full_company_name("UNKNOWN") == "UNKNOWN"

    # Test error handling
    def mock_ticker_info_error(*args, **kwargs):
        raise RuntimeError("API Error")

    monkeypatch.setattr("yfinance.Ticker", mock_ticker_info_error)
    assert get_full_company_name("ERROR") is None


def test_is_same_company_check_success(monkeypatch):
    def mock_ticker_info(*args, **kwargs):
        class MockTicker:
            def __init__(self, ticker):
                self.ticker = ticker

            @property
            def info(self):
                if self.ticker == "GOOGL" or self.ticker == "GOOG":
                    return {"longName": "Alphabet Inc."}
                elif self.ticker == "AAPL":
                    return {"longName": "Apple Inc."}
                else:
                    return {}

        return MockTicker(args[0])

    monkeypatch.setattr("yfinance.Ticker", mock_ticker_info)

    # Test same company
    assert is_same_company("GOOGL", "GOOG") is True
    # Test different companies
    assert is_same_company("GOOGL", "AAPL") is False
    # Test with missing info
    assert is_same_company("UNKNOWN1", "UNKNOWN2") is False


def test_is_same_company_check_failure(monkeypatch):
    # Test error handling
    def mock_ticker_info_error(*args, **kwargs):
        raise RuntimeError("API Error")

    monkeypatch.setattr("yfinance.Ticker", mock_ticker_info_error)
    assert is_same_company("ERROR1", "ERROR2") is False


def test_importing_data_does_not_import_streamlit_or_warn() -> None:
    """Verify importing data outside Streamlit does not load it or warn."""
    script = (
        "import logging, sys, warnings\n"
        "log_records = []\n"
        "class CaptureHandler(logging.Handler):\n"
        "    def emit(self, record):\n"
        "        if record.levelno >= logging.WARNING:\n"
        "            log_records.append(record.getMessage())\n"
        "logging.getLogger().addHandler(CaptureHandler())\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    import quant_trading_strategy_backtester.data\n"
        "assert 'streamlit' not in sys.modules, 'streamlit was imported'\n"
        "assert not caught, f'Unexpected warnings: {caught}'\n"
        "assert not log_records, f'Unexpected log warnings: {log_records}'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "No runtime found" not in result.stderr
    assert "streamlit" not in result.stderr.lower()


def test_normalise_yfinance_ticker_converts_wikipedia_dot_tickers() -> None:
    """Verify Wikipedia share-class dots normalise to Yahoo Finance hyphens."""
    assert normalise_yfinance_ticker("BRK.B") == "BRK-B"
    assert normalise_yfinance_ticker(" bf.b ") == "BF-B"
    assert normalise_yfinance_ticker("aapl") == "AAPL"
    assert normalise_yfinance_ticker("BRK-B") == "BRK-B"


def test_get_top_sp500_companies_normalises_tickers_caps_workers_and_caches_ciks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Wikipedia fetch uses timeout, worker cap, dot norm, and CIKs."""
    html = """
    <table>
      <thead>
        <tr><th>Symbol</th><th>Security</th><th>CIK</th></tr>
      </thead>
      <tbody>
        <tr><td>BRK.B</td><td>Berkshire Hathaway</td><td>0001067983</td></tr>
        <tr><td>BF.B</td><td>Brown-Forman</td><td>0000014693</td></tr>
        <tr><td>GOOG</td><td>Alphabet Inc. (Class C)</td><td>0001652044</td></tr>
        <tr><td>GOOGL</td><td>Alphabet Inc. (Class A)</td><td>0001652044</td></tr>
        <tr><td>MSFT</td><td>Microsoft</td><td>0000789019</td></tr>
      </tbody>
    </table>
    """
    captured_requests: list[dict[str, object]] = []
    captured_max_workers: list[int | None] = []
    queried_tickers: list[str] = []

    class FakeResponse:
        text = html

        def raise_for_status(self) -> None:
            return None

    def mock_requests_get(url: str, **kwargs: object) -> FakeResponse:
        captured_requests.append({"url": url, **kwargs})
        return FakeResponse()

    real_executor = data_module.ThreadPoolExecutor

    class TrackingExecutor(real_executor):
        def __init__(self, max_workers: int | None = None, **kwargs: Any) -> None:
            captured_max_workers.append(max_workers)
            super().__init__(max_workers=max_workers, **kwargs)

    market_caps = {
        "BRK-B": 900.0,
        "BF-B": 100.0,
        "GOOG": 2000.0,
        "GOOGL": 1900.0,
        "MSFT": 3000.0,
    }

    def mock_ticker(symbol: str):
        queried_tickers.append(symbol)

        class MockTicker:
            @property
            def info(self) -> dict[str, object]:
                return {"marketCap": market_caps[symbol]}

        return MockTicker()

    monkeypatch.setattr("requests.get", mock_requests_get)
    monkeypatch.setattr(data_module, "ThreadPoolExecutor", TrackingExecutor)
    monkeypatch.setattr("yfinance.Ticker", mock_ticker)

    top_companies = get_top_sp500_companies(4)

    assert len(captured_requests) == 1
    assert captured_requests[0]["timeout"] == REQUEST_TIMEOUT_SECONDS
    assert captured_max_workers == [MAX_MARKET_CAP_WORKERS]
    assert set(queried_tickers) == {"BRK-B", "BF-B", "GOOG", "GOOGL", "MSFT"}
    assert top_companies == [
        ("MSFT", 3000.0),
        ("GOOG", 2000.0),
        ("GOOGL", 1900.0),
        ("BRK-B", 900.0),
    ]

    # Subsequent same-company checks must use cached CIKs (zero Yahoo calls).
    queried_tickers.clear()
    assert is_same_company("GOOG", "GOOGL") is True
    assert is_same_company("BRK.B", "MSFT") is False
    assert is_same_company("GOOG", "MSFT") is False
    assert queried_tickers == []


def test_get_sp500_company_ciks_fetches_once_with_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify get_sp500_company_ciks caches Wikipedia CIK mappings."""
    html = """
    <table>
      <thead>
        <tr><th>Symbol</th><th>CIK</th></tr>
      </thead>
      <tbody>
        <tr><td>FOX</td><td>1754301</td></tr>
        <tr><td>FOXA</td><td>0001754301</td></tr>
        <tr><td>NWS</td><td>1564708</td></tr>
        <tr><td>NWSA</td><td>1564708</td></tr>
        <tr><td>BRK.B</td><td>1067983</td></tr>
      </tbody>
    </table>
    """
    request_calls: list[dict[str, object]] = []

    class FakeResponse:
        text = html

        def raise_for_status(self) -> None:
            return None

    def mock_requests_get(url: str, **kwargs: object) -> FakeResponse:
        request_calls.append({"url": url, **kwargs})
        return FakeResponse()

    monkeypatch.setattr("requests.get", mock_requests_get)

    first_ciks = get_sp500_company_ciks()
    second_ciks = get_sp500_company_ciks()

    assert len(request_calls) == 1
    assert request_calls[0]["timeout"] == REQUEST_TIMEOUT_SECONDS
    assert first_ciks == second_ciks
    assert first_ciks["FOX"] == first_ciks["FOXA"] == "0001754301"
    assert first_ciks["NWS"] == first_ciks["NWSA"] == "0001564708"
    assert first_ciks["BRK-B"] == "0001067983"


def test_is_same_company_uses_explicit_ciks_without_yfinance_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify explicit company_ciks avoids all Yahoo Finance .info lookups."""
    monkeypatch.setattr(
        "yfinance.Ticker",
        lambda *_args, **_kwargs: pytest.fail("Yahoo Finance should not be called"),
    )
    ciks = {
        "FOX": "0001754301",
        "FOXA": "0001754301",
        "NWS": "0001564708",
        "NWSA": "0001564708",
        "AAPL": "0000320193",
    }

    assert is_same_company("FOX", "FOXA", company_ciks=ciks) is True
    assert is_same_company("NWS", "NWSA", company_ciks=ciks) is True
    assert is_same_company("FOX", "AAPL", company_ciks=ciks) is False


def test_is_same_company_caches_per_ticker_fallback_lookups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify fallback name lookups call Yahoo at most once per ticker."""
    names = {
        "GOOG": "Alphabet Inc.",
        "GOOGL": "Alphabet Inc.",
        "AAPL": "Apple Inc.",
        "MSFT": "Microsoft Corporation",
    }
    info_calls: list[str] = []

    def mock_ticker(symbol: str):
        class MockTicker:
            @property
            def info(self) -> dict[str, str]:
                info_calls.append(symbol)
                return {"longName": names[symbol]}

        return MockTicker()

    monkeypatch.setattr("yfinance.Ticker", mock_ticker)

    tickers = ["GOOG", "GOOGL", "AAPL", "MSFT"]
    matches = [
        (t1, t2)
        for idx, t1 in enumerate(tickers)
        for t2 in tickers[idx + 1 :]
        if is_same_company(t1, t2)
    ]

    assert matches == [("GOOG", "GOOGL")]
    # 6 pairs evaluated, but at most N = 4 Yahoo .info lookups.
    assert len(info_calls) == 4
    assert set(info_calls) == set(tickers)


def test_load_yfinance_data_many_tickers_and_extract_pair_close_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify batch download fetches once and drops nulls per pair only."""
    dates = pd.date_range(start="2020-01-01", periods=4)
    download_calls: list[list[str]] = []

    def mock_download(tickers, **kwargs):
        download_calls.append(list(tickers))
        assert kwargs["auto_adjust"] is True
        assert kwargs["start"] == datetime.date(2020, 1, 1)
        assert kwargs["end"] == datetime.date(2020, 1, 6)
        columns = pd.MultiIndex.from_tuples(
            [
                ("Close", "AAPL"),
                ("Close", "MSFT"),
                ("Close", "GOOGL"),
                ("Volume", "AAPL"),
            ]
        )
        return pd.DataFrame(
            [
                [100.0, 200.0, float("nan"), 1000.0],
                [101.0, 201.0, 301.0, 1100.0],
                [102.0, float("nan"), 302.0, 1200.0],
                [103.0, 203.0, 303.0, 1300.0],
            ],
            index=dates,
            columns=columns,
        )

    monkeypatch.setattr("yfinance.download", mock_download)

    batch = load_yfinance_data_many_tickers(
        ["aapl", " MSFT ", "GOOGL", "AAPL", "MISSING"],
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 5),
    )

    assert download_calls == [["AAPL", "MSFT", "GOOGL", "MISSING"]]
    assert batch.columns == ["Date", "AAPL", "MSFT", "GOOGL"]
    assert len(batch) == 4

    aapl_msft = extract_pair_close_data(batch, "AAPL", "MSFT")
    assert aapl_msft.columns == ["Date", "Close_1", "Close_2"]
    assert aapl_msft["Close_1"].to_list() == [100.0, 101.0, 103.0]
    assert aapl_msft["Close_2"].to_list() == [200.0, 201.0, 203.0]

    aapl_googl = extract_pair_close_data(batch, "AAPL", "GOOGL")
    assert aapl_googl["Close_1"].to_list() == [101.0, 102.0, 103.0]
    assert aapl_googl["Close_2"].to_list() == [301.0, 302.0, 303.0]

    missing_pair = extract_pair_close_data(batch, "AAPL", "MISSING")
    assert missing_pair.is_empty()
    assert missing_pair.columns == ["Date", "Close_1", "Close_2"]


def test_load_yfinance_data_many_tickers_handles_ticker_first_and_single_flat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify batch download handles ticker-first MultiIndex and flat data."""
    dates = pd.date_range(start="2020-01-01", periods=3)

    def mock_ticker_first(tickers, **kwargs):
        columns = pd.MultiIndex.from_tuples([("AAPL", "Close"), ("MSFT", "Close")])
        return pd.DataFrame(
            [[10.0, 20.0], [11.0, 21.0], [12.0, 22.0]],
            index=dates,
            columns=columns,
        )

    monkeypatch.setattr("yfinance.download", mock_ticker_first)
    batch = load_yfinance_data_many_tickers(
        ["AAPL", "MSFT"],
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 4),
    )
    assert batch["AAPL"].to_list() == [10.0, 11.0, 12.0]
    assert batch["MSFT"].to_list() == [20.0, 21.0, 22.0]

    def mock_single_flat(tickers, **kwargs):
        return pd.DataFrame({"Close": [50.0, 51.0, 52.0]}, index=dates)

    monkeypatch.setattr("yfinance.download", mock_single_flat)
    single_batch = load_yfinance_data_many_tickers(
        ["AAPL"],
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 4),
    )
    assert single_batch.columns == ["Date", "AAPL"]
    assert single_batch["AAPL"].to_list() == [50.0, 51.0, 52.0]


def test_exchange_suffixed_tickers_preserved_in_market_cap_and_batch_download(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exchange-suffixed tickers like VOD.L keep their dot suffix."""
    queried_tickers: list[str] = []
    downloaded_tickers: list[list[str]] = []

    class FakeTicker:
        def __init__(self, symbol: str) -> None:
            queried_tickers.append(symbol)
            self.info = {"marketCap": 25_000_000_000.0}

    def mock_download(tickers, **kwargs):
        downloaded_tickers.append(list(tickers))
        dates = pd.date_range(start="2020-01-01", periods=2)
        columns = pd.MultiIndex.from_tuples([("Close", "VOD.L"), ("Close", "RY.TO")])
        return pd.DataFrame([[1.5, 100.0], [1.6, 101.0]], index=dates, columns=columns)

    monkeypatch.setattr("yfinance.Ticker", FakeTicker)
    monkeypatch.setattr("yfinance.download", mock_download)

    symbol, market_cap = get_ticker_market_cap(" vod.l ")
    batch = load_yfinance_data_many_tickers(
        ["vod.l", "RY.TO"],
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 3),
    )

    assert symbol == "VOD.L"
    assert market_cap == 25_000_000_000.0
    assert queried_tickers == ["VOD.L"]
    assert downloaded_tickers == [["VOD.L", "RY.TO"]]
    assert batch.columns == ["Date", "VOD.L", "RY.TO"]


def test_load_yfinance_data_many_tickers_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify empty, MultiIndex, all-NaN, invalid-date, and malformed cases."""
    dates = pd.date_range(start="2020-01-01", periods=3)

    # Inverted or equal dates must fail before calling yfinance.
    monkeypatch.setattr(
        "yfinance.download",
        lambda *_a, **_k: pytest.fail("Should not call yf.download for invalid dates"),
    )
    with pytest.raises(ValueError, match="start_date must be earlier than end_date"):
        load_yfinance_data_many_tickers(
            ["AAPL"], datetime.date(2020, 1, 4), datetime.date(2020, 1, 4)
        )

    # Empty or whitespace-only ticker list should skip downloading.
    monkeypatch.setattr(
        "yfinance.download",
        lambda *_a, **_k: pytest.fail("Should not call yf.download for empty tickers"),
    )
    assert load_yfinance_data_many_tickers(
        [], datetime.date(2020, 1, 1), datetime.date(2020, 1, 4)
    ).is_empty()
    assert load_yfinance_data_many_tickers(
        ["  ", ""], datetime.date(2020, 1, 1), datetime.date(2020, 1, 4)
    ).is_empty()

    # Empty DataFrame or None response returns an empty frame.
    monkeypatch.setattr("yfinance.download", lambda *_a, **_k: pd.DataFrame())
    assert load_yfinance_data_many_tickers(
        ["AAPL"], datetime.date(2020, 1, 1), datetime.date(2020, 1, 4)
    ).is_empty()
    monkeypatch.setattr("yfinance.download", lambda *_a, **_k: None)
    assert load_yfinance_data_many_tickers(
        ["AAPL"], datetime.date(2020, 1, 1), datetime.date(2020, 1, 4)
    ).is_empty()

    # Single-ticker MultiIndex response works cleanly.
    monkeypatch.setattr(
        "yfinance.download",
        lambda *_a, **_k: pd.DataFrame(
            [[10.0], [11.0], [12.0]],
            index=dates,
            columns=pd.MultiIndex.from_tuples([("Close", "AAPL")]),
        ),
    )
    single_mi = load_yfinance_data_many_tickers(
        ["AAPL"], datetime.date(2020, 1, 1), datetime.date(2020, 1, 4)
    )
    assert single_mi["AAPL"].to_list() == [10.0, 11.0, 12.0]

    # All-NaN column produces an empty pair frame when extracted.
    monkeypatch.setattr(
        "yfinance.download",
        lambda *_a, **_k: pd.DataFrame(
            [
                [10.0, float("nan")],
                [11.0, float("nan")],
                [12.0, float("nan")],
            ],
            index=dates,
            columns=pd.MultiIndex.from_tuples([("Close", "AAPL"), ("Close", "DEAD")]),
        ),
    )
    nan_batch = load_yfinance_data_many_tickers(
        ["AAPL", "DEAD"], datetime.date(2020, 1, 1), datetime.date(2020, 1, 4)
    )
    assert extract_pair_close_data(nan_batch, "AAPL", "DEAD").is_empty()

    # Malformed flat single-ticker and multi-ticker responses raise ValueError.
    monkeypatch.setattr(
        "yfinance.download",
        lambda *_a, **_k: pd.DataFrame({"Open": [1.0, 2.0, 3.0]}, index=dates),
    )
    with pytest.raises(ValueError, match="Expected Close column for single-ticker"):
        load_yfinance_data_many_tickers(
            ["AAPL"], datetime.date(2020, 1, 1), datetime.date(2020, 1, 4)
        )
    with pytest.raises(ValueError, match="Expected MultiIndex columns"):
        load_yfinance_data_many_tickers(
            ["AAPL", "MSFT"], datetime.date(2020, 1, 1), datetime.date(2020, 1, 4)
        )


def test_load_yfinance_data_one_ticker_hardening(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify one-ticker loader normalises tickers, layouts, nulls, dates."""
    downloaded_tickers: list[str] = []

    # Guard None and empty DataFrame responses.
    monkeypatch.setattr("yfinance.download", lambda *_a, **_k: None)
    empty_none = load_yfinance_data_one_ticker(
        " aapl ", datetime.date(2020, 1, 1), datetime.date(2020, 1, 5)
    )
    assert empty_none.is_empty()
    assert empty_none.columns == ["Date", "Close"]

    monkeypatch.setattr("yfinance.download", lambda *_a, **_k: pd.DataFrame())
    empty_df = load_yfinance_data_one_ticker(
        "aapl", datetime.date(2020, 1, 1), datetime.date(2020, 1, 5)
    )
    assert empty_df.is_empty()

    with pytest.raises(ValueError, match="must not be empty"):
        load_yfinance_data_one_ticker(
            "   ", datetime.date(2020, 1, 1), datetime.date(2020, 1, 5)
        )

    # Ticker-first MultiIndex with unsorted, duplicated dates and NaN Close.
    unsorted_dates = pd.to_datetime(
        ["2020-01-03", "2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"]
    )

    def mock_ticker_first(ticker: str, **_kwargs: Any) -> pd.DataFrame:
        downloaded_tickers.append(ticker)
        columns = pd.MultiIndex.from_tuples([("AAPL", "Close"), ("AAPL", "Volume")])
        return pd.DataFrame(
            [
                [103.0, 1000.0],
                [101.0, 1100.0],
                [float("nan"), 1200.0],
                [103.5, 1300.0],
                [104.0, 1400.0],
            ],
            index=unsorted_dates,
            columns=columns,
        )

    monkeypatch.setattr("yfinance.download", mock_ticker_first)
    ticker_first = load_yfinance_data_one_ticker(
        " aapl ", datetime.date(2020, 1, 1), datetime.date(2020, 1, 5)
    )
    assert downloaded_tickers == ["AAPL"]
    assert ticker_first["Date"].dt.date().to_list() == [
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 3),
        datetime.date(2020, 1, 4),
    ]
    assert ticker_first["Close"].to_list() == [101.0, 103.5, 104.0]

    # Field-first MultiIndex also works cleanly.
    def mock_field_first(ticker: str, **_kwargs: Any) -> pd.DataFrame:
        columns = pd.MultiIndex.from_tuples([("Close", "AAPL"), ("Volume", "AAPL")])
        return pd.DataFrame(
            [[10.0, 100.0], [11.0, 200.0]],
            index=pd.to_datetime(["2020-01-02", "2020-01-01"]),
            columns=columns,
        )

    monkeypatch.setattr("yfinance.download", mock_field_first)
    field_first = load_yfinance_data_one_ticker(
        "aapl", datetime.date(2020, 1, 1), datetime.date(2020, 1, 5)
    )
    assert field_first["Date"].dt.date().to_list() == [
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 2),
    ]
    assert field_first["Close"].to_list() == [11.0, 10.0]


def test_load_yfinance_data_two_tickers_hardening(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify two-ticker loader guards None, drops NaN Close, sorts, dedups."""
    monkeypatch.setattr("yfinance.download", lambda *_a, **_k: None)
    empty_none = load_yfinance_data_two_tickers(
        "aapl", "msft", datetime.date(2020, 1, 1), datetime.date(2020, 1, 5)
    )
    assert empty_none.is_empty()
    assert empty_none.columns == ["Date", "Close_1", "Close_2"]

    unsorted_dates = pd.to_datetime(
        ["2020-01-03", "2020-01-01", "2020-01-02", "2020-01-03"]
    )

    def mock_download(tickers: list[str], **_kwargs: Any) -> pd.DataFrame:
        assert tickers == ["AAPL", "MSFT"]
        columns = pd.MultiIndex.from_tuples([("AAPL", "Close"), ("MSFT", "Close")])
        return pd.DataFrame(
            [
                [103.0, 203.0],
                [101.0, 201.0],
                [102.0, float("nan")],
                [103.5, 203.5],
            ],
            index=unsorted_dates,
            columns=columns,
        )

    monkeypatch.setattr("yfinance.download", mock_download)
    frame = load_yfinance_data_two_tickers(
        " aapl ", " msft ", datetime.date(2020, 1, 1), datetime.date(2020, 1, 5)
    )
    assert frame["Date"].dt.date().to_list() == [
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 3),
    ]
    assert frame["Close_1"].to_list() == [101.0, 103.5]
    assert frame["Close_2"].to_list() == [201.0, 203.5]


def test_extract_ticker_close_data_drops_nulls_and_deduplicates() -> None:
    """Verify single-ticker batch extraction cleans nulls, NaNs, and order."""
    batch = pl.DataFrame(
        {
            "Date": [
                datetime.date(2020, 1, 3),
                datetime.date(2020, 1, 1),
                datetime.date(2020, 1, 2),
                datetime.date(2020, 1, 3),
            ],
            "AAPL": [103.0, 101.0, float("nan"), 103.5],
            "MSFT": [203.0, None, 202.0, 204.0],
        }
    )

    aapl = extract_ticker_close_data(batch, " aapl ")
    assert aapl["Date"].to_list() == [
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 3),
    ]
    assert aapl["Close"].to_list() == [101.0, 103.5]

    missing = extract_ticker_close_data(batch, "NVDA")
    assert missing.is_empty()
    assert missing.columns == ["Date", "Close"]


def test_get_ticker_market_cap_prefers_fast_info_with_info_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify fast_info is queried first and .info is only a fallback."""
    info_calls: list[str] = []

    def mock_ticker(symbol: str) -> object:
        class MockTicker:
            @property
            def fast_info(self) -> dict[str, Any]:
                if symbol == "FAST":
                    return {"marketCap": 1_500_000_000.0}
                if symbol == "FALLBACK":
                    return {}
                raise RuntimeError("fast_info failed")

            @property
            def info(self) -> dict[str, Any]:
                info_calls.append(symbol)
                if symbol in ("FALLBACK", "ERRFAST"):
                    return {"marketCap": 750_000_000.0}
                return {"marketCap": 999.0}

        return MockTicker()

    monkeypatch.setattr("yfinance.Ticker", mock_ticker)

    assert get_ticker_market_cap(" fast ") == ("FAST", 1_500_000_000.0)
    assert info_calls == []

    assert get_ticker_market_cap("FALLBACK") == ("FALLBACK", 750_000_000.0)
    assert get_ticker_market_cap("ERRFAST") == ("ERRFAST", 750_000_000.0)
    assert info_calls == ["FALLBACK", "ERRFAST"]


def test_get_top_sp500_companies_selects_symbol_table_and_raises_on_low_coverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Wikipedia table matching by Symbol and missing-cap errors."""
    html_with_banner_table = """
    <table>
      <tr><th>Notice</th><th>Details</th></tr>
      <tr><td>Banner</td><td>Not the constituents table</td></tr>
    </table>
    <table>
      <thead>
        <tr><th>Symbol</th><th>Security</th><th>CIK</th></tr>
      </thead>
      <tbody>
        <tr><td>AAPL</td><td>Apple</td><td>0000320193</td></tr>
        <tr><td>MSFT</td><td>Microsoft</td><td>0000789019</td></tr>
        <tr><td>NVDA</td><td>NVIDIA</td><td>0001045810</td></tr>
        <tr><td>AMZN</td><td>Amazon</td><td>0001018724</td></tr>
      </tbody>
    </table>
    """

    class FakeResponse:
        def __init__(self, text: str) -> None:
            self.text = text

        def raise_for_status(self) -> None:
            return None

    monkeypatch.setattr(
        "requests.get", lambda *_a, **_k: FakeResponse(html_with_banner_table)
    )

    caps = {"AAPL": 3.0, "MSFT": 4.0, "NVDA": 2.0, "AMZN": 1.0}

    class FastCapTicker:
        def __init__(self, symbol: str) -> None:
            self.fast_info = {"marketCap": caps.get(symbol)}
            self.info: dict[str, Any] = {}

    monkeypatch.setattr("yfinance.Ticker", FastCapTicker)
    top_two = get_top_sp500_companies(2)
    assert top_two == [("MSFT", 4.0), ("AAPL", 3.0)]

    # Zero market caps retrieved raises RuntimeError.
    caps.clear()
    with pytest.raises(RuntimeError, match="Failed to retrieve market cap data"):
        get_top_sp500_companies(2)

    # Fewer retrieved than requested raises RuntimeError.
    caps["AAPL"] = 3.0
    with pytest.raises(RuntimeError, match="fewer than requested"):
        get_top_sp500_companies(2)

    # Fewer than 50% coverage raises RuntimeError even when >= num_companies.
    with pytest.raises(RuntimeError, match="insufficient coverage"):
        get_top_sp500_companies(1)

    # Missing Symbol table raises ValueError.
    html_without_symbol = "<table><tr><th>Other</th></tr><tr><td>X</td></tr></table>"
    monkeypatch.setattr(
        "requests.get", lambda *_a, **_k: FakeResponse(html_without_symbol)
    )
    with pytest.raises(ValueError, match="'Symbol' column"):
        get_top_sp500_companies(1)


def test_normalise_single_ticker_columns_rejects_malformed_layouts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify all malformed single-ticker column layouts raise ValueError."""
    dates = pd.date_range(start="2020-01-01", periods=2)
    start = datetime.date(2020, 1, 1)
    end = datetime.date(2020, 1, 5)

    # 1. Field-first MultiIndex missing requested ticker with multiple tickers.
    monkeypatch.setattr(
        "yfinance.download",
        lambda *_a, **_k: pd.DataFrame(
            [[10.0, 20.0], [11.0, 21.0]],
            index=dates,
            columns=pd.MultiIndex.from_tuples([("Close", "MSFT"), ("Close", "GOOGL")]),
        ),
    )
    with pytest.raises(ValueError, match="Expected Close column for single-ticker"):
        load_yfinance_data_one_ticker("AAPL", start, end)

    # 2. Ticker-first MultiIndex missing requested ticker with multiple tickers.
    monkeypatch.setattr(
        "yfinance.download",
        lambda *_a, **_k: pd.DataFrame(
            [[10.0, 20.0], [11.0, 21.0]],
            index=dates,
            columns=pd.MultiIndex.from_tuples([("MSFT", "Close"), ("GOOGL", "Close")]),
        ),
    )
    with pytest.raises(ValueError, match="Expected Close column for single-ticker"):
        load_yfinance_data_one_ticker("AAPL", start, end)

    # 2b. Field-first MultiIndex with a single mismatched ticker.
    monkeypatch.setattr(
        "yfinance.download",
        lambda *_a, **_k: pd.DataFrame(
            [[10.0, 100.0], [11.0, 200.0]],
            index=dates,
            columns=pd.MultiIndex.from_tuples([("Close", "MSFT"), ("Volume", "MSFT")]),
        ),
    )
    with pytest.raises(ValueError, match="Expected Close column for single-ticker"):
        load_yfinance_data_one_ticker("AAPL", start, end)

    # 2c. Ticker-first MultiIndex with a single mismatched ticker.
    monkeypatch.setattr(
        "yfinance.download",
        lambda *_a, **_k: pd.DataFrame(
            [[10.0, 100.0], [11.0, 200.0]],
            index=dates,
            columns=pd.MultiIndex.from_tuples([("MSFT", "Close"), ("MSFT", "Volume")]),
        ),
    )
    with pytest.raises(ValueError, match="Expected Close column for single-ticker"):
        load_yfinance_data_one_ticker("AAPL", start, end)

    # 3. MultiIndex with no Close column in either level.
    monkeypatch.setattr(
        "yfinance.download",
        lambda *_a, **_k: pd.DataFrame(
            [[10.0, 100.0], [11.0, 200.0]],
            index=dates,
            columns=pd.MultiIndex.from_tuples([("Open", "AAPL"), ("Volume", "AAPL")]),
        ),
    )
    with pytest.raises(ValueError, match="Expected Close column for single-ticker"):
        load_yfinance_data_one_ticker("AAPL", start, end)

    # 4a. Flat response missing Close column.
    monkeypatch.setattr(
        "yfinance.download",
        lambda *_a, **_k: pd.DataFrame(
            {"Open": [10.0, 11.0], "Volume": [100.0, 200.0]},
            index=dates,
        ),
    )
    with pytest.raises(
        ValueError, match="Expected exactly one Close column for AAPL, found 0"
    ):
        load_yfinance_data_one_ticker("AAPL", start, end)

    # 4b. Flat response with duplicate Close columns.
    monkeypatch.setattr(
        "yfinance.download",
        lambda *_a, **_k: pd.DataFrame(
            [[10.0, 10.5], [11.0, 11.5]],
            index=dates,
            columns=["Close", "Close"],
        ),
    )
    with pytest.raises(
        ValueError, match="Expected exactly one Close column for AAPL, found 2"
    ):
        load_yfinance_data_one_ticker("AAPL", start, end)


@pytest.mark.parametrize(
    "ticker1,ticker2,match",
    [
        ("   ", "MSFT", "Ticker symbols must not be empty"),
        ("AAPL", "", "Ticker symbols must not be empty"),
        ("AAPL", " aapl ", "Ticker symbols must be different"),
    ],
)
def test_load_yfinance_data_two_tickers_rejects_blank_or_identical_tickers(
    monkeypatch: pytest.MonkeyPatch,
    ticker1: str,
    ticker2: str,
    match: str,
) -> None:
    """Verify two-ticker loader validates ticker symbols before downloading."""
    monkeypatch.setattr(
        "yfinance.download",
        lambda *_a, **_k: pytest.fail("yf.download should not be called"),
    )

    with pytest.raises(ValueError, match=match):
        load_yfinance_data_two_tickers(
            ticker1,
            ticker2,
            datetime.date(2020, 1, 1),
            datetime.date(2020, 1, 5),
        )


def test_batch_and_pair_dedup_preserve_last_duplicate_date_deterministically(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify batch loader preserves duplicate dates and extractors dedup last."""
    duplicate_dates = pd.to_datetime(
        ["2020-01-03", "2020-01-01", "2020-01-03", "2020-01-02"]
    )
    columns = pd.MultiIndex.from_tuples([("Close", "AAPL"), ("Close", "MSFT")])
    monkeypatch.setattr(
        "yfinance.download",
        lambda *_a, **_k: pd.DataFrame(
            [
                [103.0, 203.0],
                [101.0, 201.0],
                [103.5, 203.5],
                [102.0, 202.0],
            ],
            index=duplicate_dates,
            columns=columns,
        ),
    )

    batch = load_yfinance_data_many_tickers(
        ["AAPL", "MSFT"],
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 5),
    )
    assert batch["Date"].dt.date().to_list() == [
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 2),
        datetime.date(2020, 1, 3),
        datetime.date(2020, 1, 3),
    ]
    assert batch["AAPL"].to_list() == [101.0, 102.0, 103.0, 103.5]
    assert batch["MSFT"].to_list() == [201.0, 202.0, 203.0, 203.5]

    aapl = extract_ticker_close_data(batch, "AAPL")
    assert aapl["Date"].dt.date().to_list() == [
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 2),
        datetime.date(2020, 1, 3),
    ]
    assert aapl["Close"].to_list() == [101.0, 102.0, 103.5]

    extracted_pair = extract_pair_close_data(batch, "AAPL", "MSFT")
    assert extracted_pair["Date"].dt.date().to_list() == [
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 2),
        datetime.date(2020, 1, 3),
    ]
    assert extracted_pair["Close_1"].to_list() == [101.0, 102.0, 103.5]
    assert extracted_pair["Close_2"].to_list() == [201.0, 202.0, 203.5]

    unsorted_batch = pl.DataFrame(
        {
            "Date": [
                datetime.date(2020, 1, 3),
                datetime.date(2020, 1, 1),
                datetime.date(2020, 1, 3),
            ],
            "AAPL": [103.0, 101.0, 103.5],
            "MSFT": [203.0, 201.0, 203.5],
        }
    )
    pair = extract_pair_close_data(unsorted_batch, "AAPL", "MSFT")
    assert pair["Date"].to_list() == [
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 3),
    ]
    assert pair["Close_1"].to_list() == [101.0, 103.5]
    assert pair["Close_2"].to_list() == [201.0, 203.5]


def test_batch_loader_matches_sequential_when_duplicate_date_has_trailing_null(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify wide batch loading does not drop valid closes on duplicate dates."""
    raw_dates = pd.to_datetime(
        [
            "2020-01-01",
            "2020-01-02",
            "2020-01-03",
            "2020-01-04",
            "2020-01-05",
            "2020-01-06",
            "2020-01-07",
            "2020-01-07",
            "2020-01-08",
            "2020-01-09",
            "2020-01-10",
        ]
    )
    a_closes = [
        100.0,
        101.0,
        102.0,
        102.5,
        103.0,
        104.0,
        120.0,
        float("nan"),
        121.0,
        122.0,
        123.0,
    ]
    b_closes = [
        100.0,
        101.0,
        102.0,
        103.0,
        104.0,
        105.0,
        106.0,
        106.0,
        107.0,
        108.0,
        109.0,
    ]

    def mock_download(tickers: str | list[str], **_kwargs: Any) -> pd.DataFrame:
        if isinstance(tickers, str):
            series = a_closes if tickers == "A" else b_closes
            return pd.DataFrame({"Close": series}, index=raw_dates)

        columns = pd.MultiIndex.from_tuples([("Close", "A"), ("Close", "B")])
        return pd.DataFrame(
            list(zip(a_closes, b_closes, strict=True)),
            index=raw_dates,
            columns=columns,
        )

    monkeypatch.setattr("yfinance.download", mock_download)

    start = datetime.date(2020, 1, 1)
    end = datetime.date(2020, 1, 10)
    batch = load_yfinance_data_many_tickers(["A", "B"], start, end)

    batch_a = extract_ticker_close_data(batch, "A")
    seq_a = load_yfinance_data_one_ticker("A", start, end)
    assert batch_a.equals(seq_a)
    assert 120.0 in batch_a["Close"].to_list()

    batch_b = extract_ticker_close_data(batch, "B")
    seq_b = load_yfinance_data_one_ticker("B", start, end)
    assert batch_b.equals(seq_b)

    batch_pair = extract_pair_close_data(batch, "A", "B")
    seq_pair = load_yfinance_data_two_tickers("A", "B", start, end)
    assert batch_pair.equals(seq_pair)
    assert 120.0 in batch_pair["Close_1"].to_list()

    # Batch and sequential Buy and Hold selection must choose the same winner.
    top_companies = [("A", 2.0), ("B", 1.0)]
    batch_winner, _, batch_metrics = optimise_buy_and_hold_ticker(
        top_companies,
        start,
        end,
        load_many_tickers=load_yfinance_data_many_tickers,
    )
    seq_winner, _, seq_metrics = optimise_buy_and_hold_ticker(
        top_companies,
        start,
        end,
        load_one_ticker=load_yfinance_data_one_ticker,
    )
    assert batch_winner == seq_winner == "A"
    assert batch_metrics == pytest.approx(seq_metrics, nan_ok=True)


def test_get_last_sp500_constituents_and_clear_sp500_cik_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify constituent tracking populates on fetch and clears cleanly."""
    html = """
    <table>
      <thead>
        <tr><th>Symbol</th><th>Security</th><th>CIK</th></tr>
      </thead>
      <tbody>
        <tr><td>BRK.B</td><td>Berkshire Hathaway</td><td>0001067983</td></tr>
        <tr><td>AAPL</td><td>Apple</td><td>0000320193</td></tr>
        <tr><td>MSFT</td><td>Microsoft</td><td></td></tr>
      </tbody>
    </table>
    """

    class FakeResponse:
        text = html

        def raise_for_status(self) -> None:
            return None

    caps = {"BRK-B": 900.0, "AAPL": 3000.0, "MSFT": 2800.0}

    class FastCapTicker:
        def __init__(self, symbol: str) -> None:
            self.fast_info = {"marketCap": caps.get(symbol)}
            self.info: dict[str, Any] = {}

    monkeypatch.setattr("requests.get", lambda *_a, **_k: FakeResponse())
    monkeypatch.setattr("yfinance.Ticker", FastCapTicker)

    assert get_last_sp500_constituents() == set()
    companies = get_top_sp500_companies(2)
    assert len(companies) == 2

    # Constituent set contains all normalised Wikipedia symbols, independent
    # of num_companies slicing and CIK availability.
    constituents = get_last_sp500_constituents()
    assert constituents == {"BRK-B", "AAPL", "MSFT"}
    # Returned set must be a defensive copy.
    constituents.add("FAKE")
    assert get_last_sp500_constituents() == {"BRK-B", "AAPL", "MSFT"}

    clear_sp500_cik_cache()
    assert get_last_sp500_constituents() == set()
    assert data_module._SP500_CIK_CACHE == {}

    # Re-populate and verify clear_data_caches clears constituents too.
    get_top_sp500_companies(0)
    assert get_last_sp500_constituents() == {"BRK-B", "AAPL", "MSFT"}
    clear_data_caches()
    assert get_last_sp500_constituents() == set()
    assert data_module._SP500_CIK_CACHE == {}


def test_get_sp500_company_ciks_force_refresh_and_failure_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify force_refresh bypasses cache and never serves stale CIKs."""
    html_v1 = """
    <table>
      <thead><tr><th>Symbol</th><th>CIK</th></tr></thead>
      <tbody>
        <tr><td>GOOG</td><td>0001652044</td></tr>
        <tr><td>AAPL</td><td>0000320193</td></tr>
      </tbody>
    </table>
    """
    html_v2 = """
    <table>
      <thead><tr><th>Symbol</th><th>CIK</th></tr></thead>
      <tbody>
        <tr><td>GOOG</td><td>0001652044</td></tr>
        <tr><td>GOOGL</td><td>0001652044</td></tr>
      </tbody>
    </table>
    """
    html_no_cik_col = """
    <table>
      <thead><tr><th>Symbol</th><th>Security</th></tr></thead>
      <tbody>
        <tr><td>GOOG</td><td>Alphabet</td></tr>
      </tbody>
    </table>
    """
    responses: list[str | Exception] = [
        RuntimeError("initial transient outage"),
        html_no_cik_col,
        html_v1,
        html_v2,
        html_no_cik_col,
        html_v2,
        RuntimeError("network down"),
    ]
    call_count = 0

    class FakeResponse:
        def __init__(self, text: str) -> None:
            self.text = text

        def raise_for_status(self) -> None:
            return None

    def mock_get(*_args: Any, **_kwargs: Any) -> FakeResponse:
        nonlocal call_count
        item = responses[call_count]
        call_count += 1
        if isinstance(item, Exception):
            raise item
        return FakeResponse(item)

    monkeypatch.setattr("requests.get", mock_get)

    # Default force_refresh=False handles transient fetch failures and missing
    # CIK columns cleanly without populating the cache.
    assert get_sp500_company_ciks() == {}
    assert get_sp500_company_ciks() == {}
    assert call_count == 2

    # Initial fetch populates cache; default call reuses it without fetching.
    assert get_sp500_company_ciks() == {"GOOG": "0001652044", "AAPL": "0000320193"}
    assert get_sp500_company_ciks() == {"GOOG": "0001652044", "AAPL": "0000320193"}
    assert call_count == 3

    # force_refresh=True bypasses cache and replaces stale entries.
    refreshed = get_sp500_company_ciks(force_refresh=True)
    assert call_count == 4
    assert refreshed == {"GOOG": "0001652044", "GOOGL": "0001652044"}
    assert get_sp500_company_ciks() == refreshed
    assert call_count == 4

    # Missing CIK column under force_refresh=True clears stale cache -> {}.
    assert get_sp500_company_ciks(force_refresh=True) == {}
    assert call_count == 5
    assert data_module._SP500_CIK_CACHE == {}

    # Re-populate, then verify failed fetch under force_refresh=True returns {}
    # and does not serve stale cached CIKs.
    assert get_sp500_company_ciks() == {"GOOG": "0001652044", "GOOGL": "0001652044"}
    assert call_count == 6
    assert get_sp500_company_ciks(force_refresh=True) == {}
    assert call_count == 7
    assert data_module._SP500_CIK_CACHE == {}


def test_load_yfinance_data_one_ticker_include_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify single-ticker include_open validates, casts, and filters Open."""
    start = datetime.date(2020, 1, 1)
    end = datetime.date(2020, 1, 5)

    # Empty response returns typed schema with Open column.
    monkeypatch.setattr("yfinance.download", lambda *_a, **_k: pd.DataFrame())
    empty_frame = load_yfinance_data_one_ticker("AAPL", start, end, include_open=True)
    assert empty_frame.is_empty()
    assert empty_frame.columns == ["Date", "Open", "Close"]
    assert isinstance(empty_frame.schema["Date"], pl.Datetime)
    assert empty_frame.schema["Open"] == pl.Float64
    assert empty_frame.schema["Close"] == pl.Float64

    # Flat DataFrame missing Open raises ValueError when include_open=True.
    dates = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03"])
    monkeypatch.setattr(
        "yfinance.download",
        lambda *_a, **_k: pd.DataFrame({"Close": [100.0, 101.0, 102.0]}, index=dates),
    )
    with pytest.raises(ValueError, match="Expected exactly one Open column for AAPL"):
        load_yfinance_data_one_ticker("AAPL", start, end, include_open=True)

    # MultiIndex with NaN Open drops the corrupt row and casts Open to Float64.
    mi_cols = pd.MultiIndex.from_tuples([("Open", "AAPL"), ("Close", "AAPL")])
    monkeypatch.setattr(
        "yfinance.download",
        lambda *_a, **_k: pd.DataFrame(
            [[99, 100], [float("nan"), 101], [101, 102]],
            index=dates,
            columns=mi_cols,
        ),
    )
    frame = load_yfinance_data_one_ticker("AAPL", start, end, include_open=True)
    assert frame.schema["Open"] == pl.Float64
    assert frame.schema["Close"] == pl.Float64
    assert frame["Open"].to_list() == [99.0, 101.0]
    assert frame["Close"].to_list() == [100.0, 102.0]
    assert frame["Date"].dt.date().to_list() == [
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 3),
    ]


def test_load_yfinance_data_two_tickers_include_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify two-ticker include_open validates, casts, and filters Open legs."""
    start = datetime.date(2020, 1, 1)
    end = datetime.date(2020, 1, 5)

    # Empty response returns typed schema with Open_1 and Open_2.
    monkeypatch.setattr("yfinance.download", lambda *_a, **_k: None)
    empty_frame = load_yfinance_data_two_tickers(
        "AAPL", "MSFT", start, end, include_open=True
    )
    assert empty_frame.is_empty()
    assert empty_frame.columns == ["Date", "Open_1", "Open_2", "Close_1", "Close_2"]
    assert isinstance(empty_frame.schema["Date"], pl.Datetime)
    for col in ("Open_1", "Open_2", "Close_1", "Close_2"):
        assert empty_frame.schema[col] == pl.Float64

    dates = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"])
    # Missing Open for one ticker raises ValueError.
    missing_open_cols = pd.MultiIndex.from_tuples(
        [("Close", "AAPL"), ("Close", "MSFT"), ("Open", "AAPL")]
    )
    monkeypatch.setattr(
        "yfinance.download",
        lambda *_a, **_k: pd.DataFrame(
            [[100, 200, 99]] * len(dates),
            index=dates,
            columns=missing_open_cols,
        ),
    )
    with pytest.raises(ValueError, match="Expected exactly one Open column for MSFT"):
        load_yfinance_data_two_tickers("AAPL", "MSFT", start, end, include_open=True)

    # Ticker-first MultiIndex with null/NaN Open drops bad rows and casts cleanly.
    full_cols = pd.MultiIndex.from_tuples(
        [
            ("AAPL", "Open"),
            ("MSFT", "Open"),
            ("AAPL", "Close"),
            ("MSFT", "Close"),
        ]
    )
    monkeypatch.setattr(
        "yfinance.download",
        lambda *_a, **_k: pd.DataFrame(
            [
                [99, 198, 100, 200],
                [float("nan"), 200, 101, 202],
                [101, None, 102, 204],
                [102, 203, 103, 205],
            ],
            index=dates,
            columns=full_cols,
        ),
    )
    frame = load_yfinance_data_two_tickers(
        "AAPL", "MSFT", start, end, include_open=True
    )
    assert frame.columns == ["Date", "Open_1", "Open_2", "Close_1", "Close_2"]
    for col in ("Open_1", "Open_2", "Close_1", "Close_2"):
        assert frame.schema[col] == pl.Float64
    assert frame["Open_1"].to_list() == [99.0, 102.0]
    assert frame["Open_2"].to_list() == [198.0, 203.0]
    assert frame["Close_1"].to_list() == [100.0, 103.0]
    assert frame["Close_2"].to_list() == [200.0, 205.0]
    assert frame["Date"].dt.date().to_list() == [
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 4),
    ]

    # Default include_open=False excludes Open columns for backwards compatibility.
    close_only = load_yfinance_data_two_tickers("AAPL", "MSFT", start, end)
    assert close_only.columns == ["Date", "Close_1", "Close_2"]
    assert len(close_only) == 4


def test_load_many_tickers_and_extractors_include_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify batched loader and extractors support optional Open columns."""
    start = datetime.date(2020, 1, 1)
    end = datetime.date(2020, 1, 5)
    dates = pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-03"])

    # MultiIndex with AAPL + MSFT having Open & Close, and NVDA missing Open.
    mi_cols = pd.MultiIndex.from_tuples(
        [
            ("Close", "AAPL"),
            ("Open", "AAPL"),
            ("Close", "MSFT"),
            ("Open", "MSFT"),
            ("Close", "NVDA"),
        ]
    )
    monkeypatch.setattr(
        "yfinance.download",
        lambda *_a, **_k: pd.DataFrame(
            [
                [100.0, 99.0, 200.0, 198.0, 50.0],
                [101.0, float("nan"), 202.0, 201.0, 51.0],
                [103.0, 102.0, 204.0, 203.0, 52.0],
                [103.5, 102.5, 204.5, 203.5, 52.5],
            ],
            index=dates,
            columns=mi_cols,
        ),
    )

    batch_open = load_yfinance_data_many_tickers(
        ["AAPL", "MSFT", "NVDA"], start, end, include_open=True
    )
    assert "AAPL" in batch_open.columns
    assert "Open__AAPL" in batch_open.columns
    assert "MSFT" in batch_open.columns
    assert "Open__MSFT" in batch_open.columns
    # NVDA lacked Open so it is skipped when include_open=True.
    assert "NVDA" not in batch_open.columns

    # Default close-only extractors stay backwards-compatible on open batches.
    aapl_close = extract_ticker_close_data(batch_open, "AAPL")
    assert aapl_close.columns == ["Date", "Close"]
    assert len(aapl_close) == 3

    # include_open=True drops NaN Open row and deduplicates last by Date.
    aapl_open = extract_ticker_close_data(batch_open, "AAPL", include_open=True)
    assert aapl_open.columns == ["Date", "Open", "Close"]
    assert aapl_open["Date"].dt.date().to_list() == [
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 3),
    ]
    assert aapl_open["Open"].to_list() == [99.0, 102.5]
    assert aapl_open["Close"].to_list() == [100.0, 103.5]

    pair_open = extract_pair_close_data(batch_open, "AAPL", "MSFT", include_open=True)
    assert pair_open.columns == ["Date", "Open_1", "Open_2", "Close_1", "Close_2"]
    assert pair_open["Date"].dt.date().to_list() == [
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 3),
    ]
    assert pair_open["Open_1"].to_list() == [99.0, 102.5]
    assert pair_open["Open_2"].to_list() == [198.0, 203.5]
    assert pair_open["Close_1"].to_list() == [100.0, 103.5]
    assert pair_open["Close_2"].to_list() == [200.0, 204.5]

    # Missing Open column returns typed empty frames.
    close_only_batch = load_yfinance_data_many_tickers(["AAPL", "MSFT"], start, end)
    empty_single = extract_ticker_close_data(
        close_only_batch, "AAPL", include_open=True
    )
    assert empty_single.is_empty()
    assert empty_single.columns == ["Date", "Open", "Close"]
    empty_pair = extract_pair_close_data(
        close_only_batch, "AAPL", "MSFT", include_open=True
    )
    assert empty_pair.is_empty()
    assert empty_pair.columns == ["Date", "Open_1", "Open_2", "Close_1", "Close_2"]

    # Single-ticker flat DataFrame supports include_open=True and validates Open.
    monkeypatch.setattr(
        "yfinance.download",
        lambda *_a, **_k: pd.DataFrame(
            {"Open": [99.0, 100.0], "Close": [100.0, 101.0]},
            index=dates[:2],
        ),
    )
    flat_batch = load_yfinance_data_many_tickers(
        ["AAPL"], start, end, include_open=True
    )
    assert extract_ticker_close_data(flat_batch, "AAPL", include_open=True)[
        "Open"
    ].to_list() == [99.0, 100.0]

    monkeypatch.setattr(
        "yfinance.download",
        lambda *_a, **_k: pd.DataFrame({"Close": [100.0, 101.0]}, index=dates[:2]),
    )
    with pytest.raises(ValueError, match="Expected Open column for single-ticker"):
        load_yfinance_data_many_tickers(["AAPL"], start, end, include_open=True)

    # Duplicate Open columns raise ValueError.
    dup_open_cols = pd.MultiIndex.from_tuples(
        [("Close", "AAPL"), ("Open", "AAPL"), ("Open", "AAPL")]
    )
    monkeypatch.setattr(
        "yfinance.download",
        lambda *_a, **_k: pd.DataFrame(
            [[100.0, 99.0, 99.5], [101.0, 100.0, 100.5]],
            index=dates[:2],
            columns=dup_open_cols,
        ),
    )
    with pytest.raises(ValueError, match="Expected at most one Open column for AAPL"):
        load_yfinance_data_many_tickers(["AAPL"], start, end, include_open=True)
