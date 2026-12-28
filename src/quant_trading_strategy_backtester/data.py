"""
Contains functions to fetch financial data from external sources such as
Yahoo Finance and Wikipedia.
"""

import datetime
import math
import threading
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import StringIO
from typing import Any, cast

import pandas as pd
import polars as pl
import requests
import yfinance as yf

from quant_trading_strategy_backtester.utils import logger

SP500_WIKIPEDIA_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
SP500_REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}
REQUEST_TIMEOUT_SECONDS = 10
MAX_MARKET_CAP_WORKERS = 8
MIN_MARKET_CAP_COVERAGE = 0.5

_CACHE_LOCK = threading.Lock()
_SP500_CIK_CACHE: dict[str, str] = {}
_SP500_LAST_CONSTITUENTS: set[str] = set()
_COMPANY_NAME_CACHE: dict[str, str] = {}


def normalise_yfinance_ticker(ticker: str) -> str:
    """Normalise a Wikipedia S&P 500 ticker symbol for Yahoo Finance.

    Strip surrounding whitespace, convert to uppercase, and replace dots
    with hyphens so share-class tickers such as BRK.B and BF.B match Yahoo
    Finance symbols (BRK-B, BF-B).

    Args:
        ticker: The raw ticker symbol.

    Returns:
        The normalised Yahoo Finance ticker symbol.
    """
    return ticker.strip().upper().replace(".", "-")


def get_last_sp500_constituents() -> set[str]:
    """Return the normalised ticker set from the latest S&P 500 fetch."""
    with _CACHE_LOCK:
        return set(_SP500_LAST_CONSTITUENTS)


def clear_sp500_cik_cache() -> None:
    """Clear in-memory S&P 500 CIK mappings and last constituent symbols."""
    with _CACHE_LOCK:
        _SP500_CIK_CACHE.clear()
        _SP500_LAST_CONSTITUENTS.clear()


def clear_data_caches() -> None:
    """Clear in-memory S&P 500 CIK, constituent, and company-name caches."""
    clear_sp500_cik_cache()
    with _CACHE_LOCK:
        _COMPANY_NAME_CACHE.clear()


def _validate_date_range(start_date: datetime.date, end_date: datetime.date) -> None:
    """Validate that start_date precedes end_date.

    Args:
        start_date: Inclusive start date for historical data.
        end_date: Inclusive end date for historical data.

    Raises:
        ValueError: If start_date is on or after end_date.
    """
    if start_date >= end_date:
        raise ValueError("start_date must be earlier than end_date")


def _normalise_single_ticker_columns(
    data: pd.DataFrame, ticker: str, *, include_open: bool = False
) -> pd.DataFrame:
    """Flatten flat or MultiIndex yfinance columns for a single ticker."""
    frame = data.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        level_0 = frame.columns.get_level_values(0)
        level_1 = frame.columns.get_level_values(1)
        if "Close" in level_0:
            if ticker not in level_1:
                raise ValueError(
                    f"Expected Close column for single-ticker yfinance data ({ticker})"
                )
            frame = frame.loc[:, level_1 == ticker].copy()
            frame.columns = frame.columns.get_level_values(0)
        elif "Close" in level_1:
            if ticker not in level_0:
                raise ValueError(
                    f"Expected Close column for single-ticker yfinance data ({ticker})"
                )
            frame = frame.loc[:, level_0 == ticker].copy()
            frame.columns = frame.columns.get_level_values(1)
        else:
            raise ValueError(
                f"Expected Close column for single-ticker yfinance data ({ticker})"
            )

    close_count = sum(1 for col in frame.columns if col == "Close")
    if close_count != 1:
        raise ValueError(
            f"Expected exactly one Close column for {ticker}, found {close_count}"
        )

    if include_open:
        open_count = sum(1 for col in frame.columns if col == "Open")
        if open_count != 1:
            raise ValueError(
                f"Expected exactly one Open column for {ticker}, found {open_count}"
            )

    return frame


def _empty_one_ticker_data(*, include_open: bool = False) -> pl.DataFrame:
    """Return the empty schema expected by single-ticker callers."""
    schema: dict[str, pl.DataType | type[pl.DataType]] = {
        "Date": pl.Datetime,
        "Close": pl.Float64,
    }
    if include_open:
        schema = {
            "Date": pl.Datetime,
            "Open": pl.Float64,
            "Close": pl.Float64,
        }
    return pl.DataFrame(schema=schema)


def load_yfinance_data_one_ticker(
    ticker: str,
    start_date: datetime.date,
    end_date: datetime.date,
    *,
    include_open: bool = False,
) -> pl.DataFrame:
    """Fetch adjusted historical stock data for one ticker from Yahoo Finance.

    Advance end_date by one day when calling yfinance because Yahoo Finance
    treats its end bound as exclusive, keeping end_date inclusive for callers.

    Args:
        ticker: The stock ticker symbol.
        start_date: Inclusive start date for the data.
        end_date: Inclusive end date for the data.
        include_open: If True, require and validate a non-null, non-NaN
            Float64 ``Open`` column alongside ``Close``.

    Returns:
        A chronologically sorted, date-deduplicated Polars DataFrame
        containing adjusted historical stock data with valid Close (and
        optionally Open) values.

    Raises:
        ValueError: If start_date is on or after end_date, ticker is empty,
            or yfinance returns malformed or missing required columns.
    """
    _validate_date_range(start_date, end_date)
    normalised_ticker = ticker.strip().upper()
    if not normalised_ticker:
        raise ValueError("Ticker symbol must not be empty")

    exclusive_end = end_date + datetime.timedelta(days=1)
    raw_data = yf.download(
        normalised_ticker,
        start=start_date,
        end=exclusive_end,
        auto_adjust=True,
    )
    data = cast(pd.DataFrame | None, raw_data)
    if data is None or data.empty:
        return _empty_one_ticker_data(include_open=include_open)

    frame = _normalise_single_ticker_columns(
        data, normalised_ticker, include_open=include_open
    )
    if "Date" not in frame.columns:
        frame.index.name = "Date"
        frame = frame.reset_index()

    result = pl.from_pandas(frame)
    cast_exprs = [pl.col("Close").cast(pl.Float64)]
    valid_mask = (
        pl.col("Date").is_not_null()
        & pl.col("Close").is_not_null()
        & pl.col("Close").is_not_nan()
    )
    if include_open:
        cast_exprs.append(pl.col("Open").cast(pl.Float64))
        valid_mask = (
            valid_mask & pl.col("Open").is_not_null() & pl.col("Open").is_not_nan()
        )
    result = result.with_columns(cast_exprs).filter(valid_mask)
    return result.sort("Date", maintain_order=True).unique(
        subset=["Date"], keep="last", maintain_order=True
    )


def load_yfinance_data_two_tickers(
    ticker1: str,
    ticker2: str,
    start_date: datetime.date,
    end_date: datetime.date,
    *,
    include_open: bool = False,
) -> pl.DataFrame:
    """Fetch adjusted historical stock data for two tickers from Yahoo Finance.

    Advance end_date by one day when calling yfinance because Yahoo Finance
    treats its end bound as exclusive, keeping end_date inclusive for callers.

    Args:
        ticker1: The first stock ticker symbol.
        ticker2: The second stock ticker symbol.
        start_date: Inclusive start date for the data.
        end_date: Inclusive end date for the data.
        include_open: If True, also include validated Float64 ``Open_1`` and
            ``Open_2`` columns alongside ``Close_1`` and ``Close_2``.

    Returns:
        A chronologically sorted, date-deduplicated Polars DataFrame
        containing adjusted historical close (and optionally open) prices for
        both tickers.

    Raises:
        ValueError: If start_date is on or after end_date, if either ticker is
            empty, if both tickers are identical, or if yfinance returns
            malformed or missing required columns.
    """
    _validate_date_range(start_date, end_date)
    ticker1 = ticker1.strip().upper()
    ticker2 = ticker2.strip().upper()
    if not ticker1 or not ticker2:
        raise ValueError("Ticker symbols must not be empty")
    if ticker1 == ticker2:
        raise ValueError("Ticker symbols must be different")

    # Download both tickers in one call for better performance.
    exclusive_end = end_date + datetime.timedelta(days=1)
    raw_data = yf.download(
        [ticker1, ticker2], start=start_date, end=exclusive_end, auto_adjust=True
    )
    data = cast(pd.DataFrame | None, raw_data)
    if data is None or data.empty:
        return _empty_two_ticker_data(include_open=include_open)

    if not isinstance(data.columns, pd.MultiIndex):
        # Treat malformed provider data as an invalid response value.
        raise ValueError(  # noqa: TRY004
            "Expected MultiIndex columns for two-ticker yfinance data"
        )

    close_1 = _select_price_series(data, ticker1, "Close")
    close_2 = _select_price_series(data, ticker2, "Close")
    frame_columns: dict[str, Any] = {
        "Date": data.index,
        "Close_1": close_1.to_numpy(),
        "Close_2": close_2.to_numpy(),
    }
    cast_exprs = [
        pl.col("Close_1").cast(pl.Float64),
        pl.col("Close_2").cast(pl.Float64),
    ]
    valid_mask = (
        pl.col("Date").is_not_null()
        & pl.col("Close_1").is_not_null()
        & pl.col("Close_2").is_not_null()
        & pl.col("Close_1").is_not_nan()
        & pl.col("Close_2").is_not_nan()
    )
    if include_open:
        open_1 = _select_price_series(data, ticker1, "Open")
        open_2 = _select_price_series(data, ticker2, "Open")
        frame_columns = {
            "Date": data.index,
            "Open_1": open_1.to_numpy(),
            "Open_2": open_2.to_numpy(),
            "Close_1": close_1.to_numpy(),
            "Close_2": close_2.to_numpy(),
        }
        cast_exprs = [
            pl.col("Open_1").cast(pl.Float64),
            pl.col("Open_2").cast(pl.Float64),
            *cast_exprs,
        ]
        valid_mask = (
            valid_mask
            & pl.col("Open_1").is_not_null()
            & pl.col("Open_2").is_not_null()
            & pl.col("Open_1").is_not_nan()
            & pl.col("Open_2").is_not_nan()
        )

    price_data = pd.DataFrame(frame_columns)

    # Convert to Polars and remove rows with null or NaN required prices.
    combined_data = (
        pl.from_pandas(price_data).with_columns(cast_exprs).filter(valid_mask)
    )

    return combined_data.sort("Date", maintain_order=True).unique(
        subset=["Date"], keep="last", maintain_order=True
    )


def _select_price_series(
    data: pd.DataFrame, ticker: str, field: str = "Close"
) -> pd.Series:
    """Select a ticker's price series from either yfinance MultiIndex layout.

    Args:
        data: The yfinance response for multiple tickers.
        ticker: The ticker whose price series should be selected.
        field: OHLC field name to match (e.g. ``Close`` or ``Open``).

    Returns:
        The ticker's requested price series.

    Raises:
        ValueError: If the response does not contain exactly one matching
            column for the ticker and field.
    """
    matches = [
        column
        for column in data.columns
        if isinstance(column, tuple) and field in column and ticker in column
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one {field} column for {ticker}, found {len(matches)}"
        )

    return data[matches[0]]


def _select_close_series(data: pd.DataFrame, ticker: str) -> pd.Series:
    """Select a ticker's close series from either yfinance MultiIndex layout."""
    return _select_price_series(data, ticker, "Close")


def _empty_two_ticker_data(*, include_open: bool = False) -> pl.DataFrame:
    """Return the empty schema expected by pairs-trading callers."""
    if include_open:
        return pl.DataFrame(
            schema={
                "Date": pl.Datetime,
                "Open_1": pl.Float64,
                "Open_2": pl.Float64,
                "Close_1": pl.Float64,
                "Close_2": pl.Float64,
            }
        )
    return pl.DataFrame(
        schema={
            "Date": pl.Datetime,
            "Close_1": pl.Float64,
            "Close_2": pl.Float64,
        }
    )


_BATCH_OPEN_COLUMN_PREFIX = "Open__"


def _batch_open_column_name(ticker: str) -> str:
    """Return the wide-batch column name for a ticker's Open price series."""
    return f"{_BATCH_OPEN_COLUMN_PREFIX}{ticker}"


def _empty_many_ticker_data() -> pl.DataFrame:
    """Return the empty schema for batched multi-ticker close prices."""
    return pl.DataFrame(schema={"Date": pl.Datetime})


def load_yfinance_data_many_tickers(
    tickers: Sequence[str],
    start_date: datetime.date,
    end_date: datetime.date,
    *,
    include_open: bool = False,
) -> pl.DataFrame:
    """Fetch adjusted prices for many tickers in one Yahoo Finance call.

    Preserve missing observations and duplicate date rows in chronological
    order so per-ticker and pairwise extraction can filter invalid prices
    independently before deduplicating by date. Advance end_date by one day
    when calling yfinance because Yahoo Finance treats its end bound as
    exclusive, keeping end_date inclusive for callers.

    Args:
        tickers: Ticker symbols to download in a single batch.
        start_date: Inclusive start date for the historical price data.
        end_date: Inclusive end date for the historical price data.
        include_open: If True, also include ``Open__<TICKER>`` columns
            alongside ``<TICKER>`` close columns for each ticker with both
            Open and Close series available.

    Returns:
        A Polars DataFrame containing a ``Date`` column, one close-price
        column per available normalised ticker symbol, and (when
        ``include_open`` is True) matching ``Open__<TICKER>`` columns.

    Raises:
        ValueError: If start_date is on or after end_date, or if Yahoo Finance
            returns malformed columns or duplicate price columns for one
            ticker.
    """
    _validate_date_range(start_date, end_date)
    normalised_tickers = list(
        dict.fromkeys(
            cleaned for ticker in tickers if (cleaned := ticker.strip().upper())
        )
    )
    if not normalised_tickers:
        return _empty_many_ticker_data()

    exclusive_end = end_date + datetime.timedelta(days=1)
    data = yf.download(
        normalised_tickers,
        start=start_date,
        end=exclusive_end,
        auto_adjust=True,
    )
    data = cast(pd.DataFrame | None, data)
    if data is None or data.empty:
        return _empty_many_ticker_data()

    price_columns: dict[str, object] = {}
    if isinstance(data.columns, pd.MultiIndex):
        for ticker in normalised_tickers:
            close_matches = [
                column
                for column in data.columns
                if isinstance(column, tuple) and "Close" in column and ticker in column
            ]
            if not close_matches:
                logger.warning(f"No Close column returned for {ticker}; skipping")
                continue
            if len(close_matches) > 1:
                raise ValueError(
                    f"Expected at most one Close column for {ticker}, "
                    f"found {len(close_matches)}"
                )
            if include_open:
                open_matches = [
                    column
                    for column in data.columns
                    if isinstance(column, tuple)
                    and "Open" in column
                    and ticker in column
                ]
                if not open_matches:
                    logger.warning(f"No Open column returned for {ticker}; skipping")
                    continue
                if len(open_matches) > 1:
                    raise ValueError(
                        f"Expected at most one Open column for {ticker}, "
                        f"found {len(open_matches)}"
                    )
                price_columns[_batch_open_column_name(ticker)] = data[
                    open_matches[0]
                ].to_numpy()
            price_columns[ticker] = data[close_matches[0]].to_numpy()
    elif len(normalised_tickers) == 1:
        if "Close" not in data.columns:
            raise ValueError(
                f"Expected Close column for single-ticker yfinance data "
                f"({normalised_tickers[0]})"
            )
        if include_open:
            if "Open" not in data.columns:
                raise ValueError(
                    f"Expected Open column for single-ticker yfinance data "
                    f"({normalised_tickers[0]})"
                )
            price_columns[_batch_open_column_name(normalised_tickers[0])] = data[
                "Open"
            ].to_numpy()
        price_columns[normalised_tickers[0]] = data["Close"].to_numpy()
    else:
        raise ValueError("Expected MultiIndex columns for multi-ticker yfinance data")

    if not price_columns:
        return _empty_many_ticker_data()

    price_frame = pd.DataFrame({"Date": data.index, **price_columns})
    result = pl.from_pandas(price_frame).filter(pl.col("Date").is_not_null())
    return result.sort("Date", maintain_order=True)


def extract_ticker_close_data(
    batch_data: pl.DataFrame,
    ticker: str,
    *,
    include_open: bool = False,
) -> pl.DataFrame:
    """Extract a single ticker's price DataFrame from a batched price table.

    Select ``Date`` and the ticker's close column (plus ``Open__<TICKER>``
    when ``include_open`` is True), rename them to ``Close`` (and ``Open``),
    drop null or NaN rows for this ticker only, and sort/deduplicate by
    ``Date``.

    Args:
        batch_data: Wide Polars DataFrame returned by
            ``load_yfinance_data_many_tickers``.
        ticker: Ticker symbol to extract as ``Close``.
        include_open: If True, also extract ``Open__<TICKER>`` as ``Open``
            and drop rows with null or NaN Open prices.

    Returns:
        A Polars DataFrame with columns ``Date`` and ``Close`` (plus ``Open``
        when ``include_open`` is True), or an empty single-ticker DataFrame
        if required columns are missing.
    """
    normalised = ticker.strip().upper()
    open_col = _batch_open_column_name(normalised)
    if (
        not normalised
        or batch_data.is_empty()
        or "Date" not in batch_data.columns
        or normalised not in batch_data.columns
        or (include_open and open_col not in batch_data.columns)
    ):
        return _empty_one_ticker_data(include_open=include_open)

    select_exprs = [pl.col("Date")]
    valid_mask = (
        pl.col("Date").is_not_null()
        & pl.col("Close").is_not_null()
        & pl.col("Close").is_not_nan()
    )
    if include_open:
        select_exprs.append(pl.col(open_col).cast(pl.Float64).alias("Open"))
        valid_mask = (
            valid_mask & pl.col("Open").is_not_null() & pl.col("Open").is_not_nan()
        )
    select_exprs.append(pl.col(normalised).cast(pl.Float64).alias("Close"))

    ticker_data = batch_data.select(select_exprs).filter(valid_mask)
    return ticker_data.sort("Date", maintain_order=True).unique(
        subset=["Date"], keep="last", maintain_order=True
    )


def extract_pair_close_data(
    batch_data: pl.DataFrame,
    ticker1: str,
    ticker2: str,
    *,
    include_open: bool = False,
) -> pl.DataFrame:
    """Assemble a pairwise price DataFrame from a batched price table.

    Select ``Date`` and both tickers' close columns (plus ``Open__<TICKER>``
    columns when ``include_open`` is True), rename them to ``Close_1`` and
    ``Close_2`` (and ``Open_1``, ``Open_2``), and drop rows with null or NaN
    values for this pair only.

    Args:
        batch_data: Wide Polars DataFrame returned by
            ``load_yfinance_data_many_tickers``.
        ticker1: First ticker symbol, mapped to ``Close_1`` (and ``Open_1``).
        ticker2: Second ticker symbol, mapped to ``Close_2`` (and ``Open_2``).
        include_open: If True, also extract ``Open_1`` and ``Open_2`` and
            drop rows with null or NaN Open prices.

    Returns:
        A Polars DataFrame with columns ``Date``, ``Close_1``, and
        ``Close_2`` (plus ``Open_1`` and ``Open_2`` when ``include_open`` is
        True), or an empty pairs DataFrame if required columns are missing.

    Raises:
        ValueError: If both ticker symbols normalise to the same value.
    """
    normalised_1 = ticker1.strip().upper()
    normalised_2 = ticker2.strip().upper()
    if normalised_1 == normalised_2:
        raise ValueError("Ticker symbols must be different")

    open_1 = _batch_open_column_name(normalised_1)
    open_2 = _batch_open_column_name(normalised_2)
    if (
        batch_data.is_empty()
        or "Date" not in batch_data.columns
        or normalised_1 not in batch_data.columns
        or normalised_2 not in batch_data.columns
        or (
            include_open
            and (open_1 not in batch_data.columns or open_2 not in batch_data.columns)
        )
    ):
        return _empty_two_ticker_data(include_open=include_open)

    select_exprs = [pl.col("Date")]
    valid_mask = (
        pl.col("Date").is_not_null()
        & pl.col("Close_1").is_not_null()
        & pl.col("Close_2").is_not_null()
        & pl.col("Close_1").is_not_nan()
        & pl.col("Close_2").is_not_nan()
    )
    if include_open:
        select_exprs.extend(
            [
                pl.col(open_1).cast(pl.Float64).alias("Open_1"),
                pl.col(open_2).cast(pl.Float64).alias("Open_2"),
            ]
        )
        valid_mask = (
            valid_mask
            & pl.col("Open_1").is_not_null()
            & pl.col("Open_2").is_not_null()
            & pl.col("Open_1").is_not_nan()
            & pl.col("Open_2").is_not_nan()
        )
    select_exprs.extend(
        [
            pl.col(normalised_1).cast(pl.Float64).alias("Close_1"),
            pl.col(normalised_2).cast(pl.Float64).alias("Close_2"),
        ]
    )

    pair_data = batch_data.select(select_exprs).filter(valid_mask)
    return pair_data.sort("Date", maintain_order=True).unique(
        subset=["Date"], keep="last", maintain_order=True
    )


def _fetch_sp500_constituents() -> pd.DataFrame:
    """Fetch and parse the Wikipedia S&P 500 constituents table."""
    response = requests.get(
        SP500_WIKIPEDIA_URL,
        headers=SP500_REQUEST_HEADERS,
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    tables = pd.read_html(StringIO(response.text))
    for table in tables:
        if "Symbol" in table.columns:
            return table

    raise ValueError(
        "Wikipedia S&P 500 page did not contain a table with a 'Symbol' column"
    )


def _normalise_cik(value: Any) -> str | None:
    """Normalise a Wikipedia CIK cell into a canonical 10-digit string."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, float):
        if pd.isna(value) or not value.is_integer():
            return None
        digits = str(int(value))
    elif isinstance(value, int):
        digits = str(value)
    else:
        if bool(pd.isna(value)):
            return None
        digits = str(value).strip()
        if not digits:
            return None

    return digits.zfill(10) if digits.isdigit() else digits


def _extract_sp500_ciks(sp500_constituents: pd.DataFrame) -> dict[str, str]:
    """Extract normalised ticker-to-CIK mappings from the Wikipedia table."""
    if (
        "Symbol" not in sp500_constituents.columns
        or "CIK" not in sp500_constituents.columns
    ):
        return {}

    ciks: dict[str, str] = {}
    for symbol, cik in zip(
        sp500_constituents["Symbol"],
        sp500_constituents["CIK"],
        strict=True,
    ):
        if pd.isna(symbol):
            continue
        ticker = normalise_yfinance_ticker(str(symbol))
        normalised_cik = _normalise_cik(cik)
        if ticker and normalised_cik is not None:
            ciks[ticker] = normalised_cik

    return ciks


def get_sp500_company_ciks(*, force_refresh: bool = False) -> dict[str, str]:
    """Return a cached mapping of normalised S&P 500 tickers to SEC CIKs.

    Reuse the mapping already populated by ``get_top_sp500_companies`` when
    available, or fetch the Wikipedia S&P 500 table on demand. Pass
    ``force_refresh=True`` to bypass the in-memory cache and re-fetch without
    falling back to stale cached entries.

    Args:
        force_refresh: If True, bypass the in-memory CIK cache and re-fetch
            from Wikipedia.

    Returns:
        A dictionary mapping normalised ticker symbols to canonical CIK
        strings, or an empty dictionary if the table cannot be fetched or
        contains no CIK entries.
    """
    if not force_refresh:
        with _CACHE_LOCK:
            if _SP500_CIK_CACHE:
                return dict(_SP500_CIK_CACHE)

    try:
        sp500_constituents = _fetch_sp500_constituents()
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Failed to fetch S&P 500 CIK table: {exc}")
        if force_refresh:
            with _CACHE_LOCK:
                _SP500_CIK_CACHE.clear()
        return {}

    ciks = _extract_sp500_ciks(sp500_constituents)
    with _CACHE_LOCK:
        if force_refresh or ciks:
            _SP500_CIK_CACHE.clear()
            _SP500_CIK_CACHE.update(ciks)
        return dict(ciks) if force_refresh else dict(_SP500_CIK_CACHE)


def _valid_market_cap(value: Any) -> float | None:
    """Return a positive finite market cap as float, or None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if math.isfinite(numeric) and numeric > 0 else None


def get_ticker_market_cap(ticker: str) -> tuple[str, float | None]:
    """Fetch market cap data for a single ticker from Yahoo Finance.

    Prefer ``yf.Ticker(ticker).fast_info.get("marketCap")`` and fall back to
    ``.info.get("marketCap")`` only when ``fast_info`` does not supply a
    positive finite market cap.

    Args:
        ticker: The stock ticker symbol.

    Returns:
        A tuple containing the stripped, uppercased ticker symbol and market
        cap if available.
    """
    normalised_ticker = ticker.strip().upper()
    try:
        ticker_obj = yf.Ticker(normalised_ticker)
    except Exception as exc:  # noqa: BLE001
        logger.error(f"Failed to fetch market cap for {normalised_ticker}: {exc}")
        return normalised_ticker, None

    market_cap: float | None = None
    try:
        fast_info = getattr(ticker_obj, "fast_info", None)
        if fast_info is not None:
            raw_fast_cap = (
                fast_info.get("marketCap")
                if hasattr(fast_info, "get")
                else fast_info["marketCap"]
            )
            market_cap = _valid_market_cap(raw_fast_cap)
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"fast_info market cap unavailable for {normalised_ticker}: {exc}")

    if market_cap is None:
        try:
            data = ticker_obj.info
            if isinstance(data, Mapping):
                market_cap = _valid_market_cap(data.get("marketCap"))
        except Exception as exc:  # noqa: BLE001
            logger.error(f"Failed to fetch market cap for {normalised_ticker}: {exc}")
            return normalised_ticker, None

    if market_cap is None:
        logger.error(f"Market cap data for {normalised_ticker} is unavailable")
        return normalised_ticker, None

    return normalised_ticker, market_cap


def get_top_sp500_companies(num_companies: int) -> list[tuple[str, float]]:
    """Fetch the top X companies in the S&P 500 index by market cap.

    Normalise Wikipedia dot-tickers (such as BRK.B and BF.B) to Yahoo
    Finance symbols before querying market caps, and cache the Wikipedia
    CIK column for same-company pair filtering.

    Args:
        num_companies: The number of top companies to fetch. Pass 0 to return
            all retrieved companies.

    Returns:
        A list of tuples containing normalised ticker symbols and market caps
        of the top X S&P 500 companies, sorted descending by market cap.

    Raises:
        ValueError: If ``num_companies`` is negative or the Wikipedia table
            contains no valid symbols.
        RuntimeError: If zero or too few market caps are retrieved to build a
            reliable ranking.
    """
    if num_companies < 0:
        raise ValueError("num_companies must be non-negative")

    sp500_constituents = _fetch_sp500_constituents()
    ciks = _extract_sp500_ciks(sp500_constituents)

    tickers = list(
        dict.fromkeys(
            normalised
            for symbol in sp500_constituents["Symbol"].to_list()
            if not pd.isna(symbol)
            and (normalised := normalise_yfinance_ticker(str(symbol)))
        )
    )
    if not tickers:
        raise ValueError("Wikipedia S&P 500 table contained no valid ticker symbols")

    with _CACHE_LOCK:
        _SP500_LAST_CONSTITUENTS.clear()
        _SP500_LAST_CONSTITUENTS.update(tickers)
        _SP500_CIK_CACHE.clear()
        _SP500_CIK_CACHE.update(ciks)

    # Fetch market cap data with bounded concurrency to limit rate-limiting.
    sp500_companies: list[tuple[str, float]] = []
    with ThreadPoolExecutor(max_workers=MAX_MARKET_CAP_WORKERS) as executor:
        future_to_ticker = {
            executor.submit(get_ticker_market_cap, ticker): ticker for ticker in tickers
        }
        for future in as_completed(future_to_ticker):
            ticker, market_cap = future.result()
            if market_cap is not None:
                sp500_companies.append((ticker, market_cap))

    if not sp500_companies:
        raise RuntimeError(
            "Failed to retrieve market cap data for any S&P 500 companies"
        )
    if num_companies > 0 and len(sp500_companies) < num_companies:
        raise RuntimeError(
            f"Retrieved market caps for only {len(sp500_companies)} of "
            f"{len(tickers)} S&P 500 companies, fewer than requested "
            f"{num_companies}"
        )
    if len(sp500_companies) / len(tickers) < MIN_MARKET_CAP_COVERAGE:
        raise RuntimeError(
            f"Retrieved market caps for only {len(sp500_companies)} of "
            f"{len(tickers)} S&P 500 companies; insufficient coverage for a "
            "reliable market-cap ranking"
        )

    # Sort companies by market cap (descending) and take the top X companies.
    sorted_companies = sorted(sp500_companies, key=lambda x: x[1], reverse=True)
    top_companies = (
        sorted_companies[:num_companies] if num_companies > 0 else sorted_companies
    )

    return top_companies


def get_full_company_name(ticker: str) -> str | None:
    """Fetch the full company name for a given ticker symbol.

    Args:
        ticker: The stock ticker symbol.

    Returns:
        The full company name if available, otherwise None.
    """
    try:
        company_info = yf.Ticker(ticker).info
        return company_info.get("longName", ticker)
    except Exception as exc:  # noqa: BLE001
        logger.error(f"Failed to fetch company name for {ticker}: {exc}")
        return None


def _lookup_cik(company_ciks: Mapping[str, str], ticker: str) -> str | None:
    """Look up a ticker's CIK using stripped and Yahoo-normalised keys."""
    stripped = ticker.strip().upper()
    if stripped in company_ciks:
        return company_ciks[stripped]
    normalised = normalise_yfinance_ticker(stripped)
    return company_ciks.get(normalised)


def _get_cached_company_name(ticker: str) -> str | None:
    """Fetch and cache the lowercased Yahoo Finance longName for one ticker."""
    normalised = ticker.strip().upper()
    with _CACHE_LOCK:
        if normalised in _COMPANY_NAME_CACHE:
            return _COMPANY_NAME_CACHE[normalised]

    try:
        raw_name = yf.Ticker(normalised).info.get("longName", "")
    except Exception as exc:  # noqa: BLE001
        logger.error(f"Error fetching company info for {normalised}: {exc}")
        return None

    company_name = str(raw_name or "").strip().lower()
    with _CACHE_LOCK:
        _COMPANY_NAME_CACHE[normalised] = company_name
    return company_name


def is_same_company(
    ticker1: str,
    ticker2: str,
    company_ciks: Mapping[str, str] | None = None,
) -> bool:
    """Determine if two tickers represent the same underlying company.

    Prefer Wikipedia SEC CIK equality when both tickers have known CIKs
    (making zero Yahoo Finance calls). Otherwise fall back to cached
    per-ticker Yahoo Finance ``longName`` lookups so N tickers trigger at
    most N metadata requests.

    Args:
        ticker1: The first ticker symbol.
        ticker2: The second ticker symbol.
        company_ciks: Optional ticker-to-CIK mapping overriding the cached
            S&P 500 CIK table.

    Returns:
        True if the tickers likely represent the same company, False
        otherwise.
    """
    if company_ciks is not None:
        ciks: Mapping[str, str] = company_ciks
    else:
        with _CACHE_LOCK:
            ciks = dict(_SP500_CIK_CACHE)

    cik1 = _lookup_cik(ciks, ticker1)
    cik2 = _lookup_cik(ciks, ticker2)
    if cik1 is not None and cik2 is not None:
        return cik1 == cik2

    company1 = _get_cached_company_name(ticker1)
    company2 = _get_cached_company_name(ticker2)
    return bool(company1 and company2 and company1 == company2)
