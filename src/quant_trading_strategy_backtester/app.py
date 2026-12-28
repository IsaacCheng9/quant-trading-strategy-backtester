"""
Implements a Streamlit web application for backtesting quantitative trading
strategies.

The application allows users to input a stock ticker, date range, and
parameters for a strategy to backtest it. It displays performance metrics,
equity curve, and strategy returns using interactive Plotly charts.

For instructions on how to run the application, refer to the README.md.
"""

import datetime
import functools
import ipaddress
import json
import math
import os
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict, cast
from urllib.parse import urlparse

import numpy as np
import polars as pl
import streamlit as st

from quant_trading_strategy_backtester.backtester import (
    DEFAULT_EXECUTION_PRICE,
    DEFAULT_OPTIMISATION_METRIC,
    TRADING_DAYS_PER_YEAR,
    build_trade_ledger,
    calculate_round_trip_trade_analytics,
)
from quant_trading_strategy_backtester.benchmark import (
    BENCHMARK_TICKER,
    calculate_benchmark_relative_metrics,
    calculate_deflated_sharpe_ratio,
)
from quant_trading_strategy_backtester.cointegration import evaluate_cointegration
from quant_trading_strategy_backtester.data import (
    clear_sp500_cik_cache,
    extract_pair_close_data,
    get_full_company_name,
    get_last_sp500_constituents,
    get_sp500_company_ciks,
    get_top_sp500_companies,
    is_same_company,
    load_yfinance_data_many_tickers,
    load_yfinance_data_one_ticker,
    load_yfinance_data_two_tickers,
    normalise_yfinance_ticker,
)
from quant_trading_strategy_backtester.optimiser import (
    TRAIN_RATIO as DEFAULT_TRAIN_RATIO,
)
from quant_trading_strategy_backtester.optimiser import (
    WALK_FORWARD_FOLDS,
    CutoffCallback,
    ProgressCallback,
    _first_valid_parameter_combination,
    create_strategy,
    evaluate_validation_period,
    get_training_data,
    get_validation_data,
    get_walk_forward_oos_data,
    optimise_buy_and_hold_ticker,
    optimise_pairs_trading_tickers,
    optimise_single_ticker_strategy_ticker,
    run_backtest,
    run_optimisation,
    run_walk_forward_optimisation,
)
from quant_trading_strategy_backtester.storage import (
    InMemoryStrategyStore,
    SQLiteStrategyStore,
    StrategyRecord,
    StrategyStore,
)
from quant_trading_strategy_backtester.strategy_params import (
    validate_strategy_params,
)
from quant_trading_strategy_backtester.streamlit_ui import (
    BacktestConfig,
    get_sidebar_inputs,
)
from quant_trading_strategy_backtester.utils import (
    DEFAULT_INITIAL_CAPITAL,
    DEFAULT_SLIPPAGE_BPS,
    DEFAULT_TRANSACTION_COST_BPS,
    NUM_TOP_COMPANIES_ONE_TICKER,
    NUM_TOP_COMPANIES_TWO_TICKERS,
)
from quant_trading_strategy_backtester.visualisation import (
    display_benchmark_metrics,
    display_performance_metrics,
    display_returns_by_month,
    display_trade_analytics,
    display_trade_ledger,
    display_walk_forward_results,
    plot_equity_curve,
    plot_pairs_spread,
    plot_parameter_sensitivity_heatmap,
    plot_strategy_returns,
    plot_underwater_drawdown,
)

HISTORICAL_RESULTS_LIMIT = 25
MARKET_DATA_CACHE_TTL_SECONDS = 3600
STATIC_METADATA_CACHE_TTL_SECONDS = 86400
_MIN_CACHED_SP500_COMPANIES = 1
_STREAMLIT_CLOUD_MOUNT_DIR = Path("/mount/src")
_STREAMLIT_CLOUD_HOME_DIRS = frozenset({"/home/appuser", "/home/adminuser"})
_LOCALHOST_HOSTNAMES = frozenset({"localhost", "localhost."})

_ACTIVE_UI_LOG: ContextVar[list[tuple[str, Any]] | None] = ContextVar(
    "_ACTIVE_UI_LOG", default=None
)
_ACTIVE_PAIR_BATCH_CAPTURE: ContextVar[list[pl.DataFrame] | None] = ContextVar(
    "_ACTIVE_PAIR_BATCH_CAPTURE", default=None
)
_ACTIVE_BENCHMARK_DATA_CAPTURE: ContextVar[list[pl.DataFrame] | None] = ContextVar(
    "_ACTIVE_BENCHMARK_DATA_CAPTURE", default=None
)
_ACTIVE_GRID_RESULTS_CAPTURE: ContextVar[list[list[dict[str, Any]]] | None] = (
    ContextVar("_ACTIVE_GRID_RESULTS_CAPTURE", default=None)
)


@dataclass
class _FailedCompanyLookupScope:
    """Track per-run failed company identity lookups without global caching."""

    failed_names: set[str] = field(default_factory=set)
    cik_fetch_failed: bool = False


_ACTIVE_FAILED_COMPANY_LOOKUPS: ContextVar[_FailedCompanyLookupScope | None] = (
    ContextVar("_ACTIVE_FAILED_COMPANY_LOOKUPS", default=None)
)


@contextmanager
def _failed_company_lookup_scope() -> Generator[_FailedCompanyLookupScope]:
    """Scope failed company-identity memoisation to a single selection run."""
    existing = _ACTIVE_FAILED_COMPANY_LOOKUPS.get()
    if existing is not None:
        yield existing
        return

    scope = _FailedCompanyLookupScope()
    token = _ACTIVE_FAILED_COMPANY_LOOKUPS.set(scope)
    try:
        yield scope
    finally:
        _ACTIVE_FAILED_COMPANY_LOOKUPS.reset(token)


class _BacktestRunBundle(TypedDict):
    """Cached outputs from executing an active backtest configuration."""

    config_key: str
    data: pl.DataFrame
    backtest_data: pl.DataFrame
    ticker_display: str
    tickers: str | list[str]
    strategy_params: dict[str, Any]
    results: pl.DataFrame
    metrics: dict[str, float]
    company_display: str
    benchmark_ticker: str
    benchmark_data: pl.DataFrame | None
    benchmark_metrics: dict[str, float] | None
    benchmark_warning: str | None
    trade_analytics: dict[str, float] | None
    grid_results: list[dict[str, Any]] | None
    deflated_sharpe: float | None
    optimisation_metric: str
    ui_events: tuple[tuple[str, Any], ...]


def _normalise_benchmark_ticker(ticker: str | None) -> str:
    """Strip and uppercase benchmark ticker, defaulting to BENCHMARK_TICKER."""
    cleaned = (ticker or "").strip().upper()
    return cleaned or BENCHMARK_TICKER


def _record_ui_event(kind: str, payload: Any) -> None:
    """Append a UI event to the active run-bundle capture buffer if enabled."""
    log = _ACTIVE_UI_LOG.get()
    if log is not None:
        log.append((kind, payload))


def _emit_info(message: str) -> None:
    """Display an info banner and capture it for session-state replay."""
    st.info(message)
    _record_ui_event("info", message)


def _emit_warning(message: str) -> None:
    """Display a warning banner and capture it for session-state replay."""
    st.warning(message)
    _record_ui_event("warning", message)


def _emit_success(message: str) -> None:
    """Display a success banner and capture it for session-state replay."""
    st.success(message)
    _record_ui_event("success", message)


def _emit_header(title: str) -> None:
    """Display a section header and capture it for session-state replay."""
    st.header(title)
    _record_ui_event("header", title)


def _emit_write(payload: Any) -> None:
    """Display structured content and capture it for session-state replay."""
    st.write(payload)
    _record_ui_event("write", payload)


def _emit_walk_forward_results(fold_results: list[dict[str, Any]]) -> None:
    """Display walk-forward fold details and capture them for replay."""
    display_walk_forward_results(fold_results)
    _record_ui_event("walk_forward_folds", fold_results)


def _replay_ui_events(events: Sequence[tuple[str, Any]]) -> None:
    """Replay captured diagnostic banners and optimisation summaries."""
    for kind, payload in events:
        if kind == "info":
            st.info(payload)
        elif kind == "warning":
            st.warning(payload)
        elif kind == "success":
            st.success(payload)
        elif kind == "header":
            st.header(payload)
        elif kind == "write":
            st.write(payload)
        elif kind == "walk_forward_folds":
            display_walk_forward_results(payload)


def _valid_close_expr(df: pl.DataFrame, col: str) -> pl.Expr | None:
    """Return a boolean expression matching finite positive close values."""
    if col not in df.columns:
        return None
    dtype = df[col].dtype
    if dtype.is_float():
        return pl.col(col).is_not_null() & pl.col(col).is_finite() & (pl.col(col) > 0.0)
    if dtype.is_numeric():
        return pl.col(col).is_not_null() & (pl.col(col) > 0)
    return None


def _has_valid_date_column(df: pl.DataFrame) -> bool:
    """Return True if df has a non-null Date or Datetime column."""
    if "Date" not in df.columns:
        return False
    date_col = df["Date"]
    dtype = date_col.dtype
    if dtype != pl.Date and not isinstance(dtype, pl.Datetime):
        return False
    return date_col.null_count() == 0


def _has_valid_one_ticker_frame(
    df: pl.DataFrame, *, include_open: bool = False
) -> bool:
    """Return True if df has valid temporal Date and finite positive prices."""
    if df.is_empty() or not _has_valid_date_column(df):
        return False
    close_expr = _valid_close_expr(df, "Close")
    if close_expr is None:
        return False
    if include_open:
        open_expr = _valid_close_expr(df, "Open")
        if open_expr is None:
            return False
        return bool(df.select((close_expr & open_expr).all()).item())
    return bool(df.select(close_expr.all()).item())


def _has_valid_two_ticker_frame(
    df: pl.DataFrame, *, include_open: bool = False
) -> bool:
    """Return True if df has valid temporal Date and finite positive prices."""
    if df.is_empty() or not _has_valid_date_column(df):
        return False
    expr_1 = _valid_close_expr(df, "Close_1")
    expr_2 = _valid_close_expr(df, "Close_2")
    if expr_1 is None or expr_2 is None:
        return False
    combined = expr_1 & expr_2
    if include_open:
        open_1 = _valid_close_expr(df, "Open_1")
        open_2 = _valid_close_expr(df, "Open_2")
        if open_1 is None or open_2 is None:
            return False
        combined = combined & open_1 & open_2
    return bool(df.select(combined.all()).item())


def _has_valid_batch_ticker_column(df: pl.DataFrame, col: str) -> bool:
    """Return True if a batch column has valid positive finite close prices.

    Allow legitimate null exchange-calendar gaps, while rejecting missing,
    non-numeric, all-null, NaN, infinite, or non-positive values.
    """
    if df.is_empty() or col not in df.columns:
        return False
    series = df[col]
    dtype = series.dtype
    if not dtype.is_numeric():
        return False
    non_null = series.drop_nulls()
    if non_null.is_empty():
        return False
    if dtype.is_float():
        return (non_null.is_finite() & (non_null > 0.0)).all()
    return (non_null > 0).all()


def _has_valid_many_ticker_frame(
    df: pl.DataFrame,
    requested_tickers: Sequence[str],
) -> bool:
    """Return True if df is a complete, valid multi-ticker batch frame."""
    normalised = tuple(
        dict.fromkeys(
            cleaned
            for ticker in requested_tickers
            if (cleaned := ticker.strip().upper())
        )
    )
    if not normalised or df.is_empty() or not _has_valid_date_column(df):
        return False
    return all(_has_valid_batch_ticker_column(df, ticker) for ticker in normalised)


def _sanitise_many_ticker_result(
    result: pl.DataFrame,
    requested_tickers: Sequence[str],
) -> pl.DataFrame:
    """Drop ticker columns with corrupt training prices without look-ahead.

    Validate each requested ticker column strictly on the training-period
    prefix (matching the 70% unique-date split boundary) so held-out
    validation corruption never alters training-period winner selection.
    """
    if result.is_empty() or not _has_valid_date_column(result):
        return pl.DataFrame()

    normalised_tickers = tuple(
        dict.fromkeys(
            cleaned
            for ticker in requested_tickers
            if (cleaned := ticker.strip().upper())
        )
    )
    if not normalised_tickers:
        return pl.DataFrame()

    unique_dates = result["Date"].dt.date().unique().sort()
    split_idx = int(len(unique_dates) * DEFAULT_TRAIN_RATIO)
    if split_idx > 0:
        cutoff_date = unique_dates[split_idx]
        training_rows = result.filter(pl.col("Date").dt.date() < cutoff_date)
    else:
        training_rows = result

    valid_columns = [
        ticker
        for ticker in normalised_tickers
        if _has_valid_batch_ticker_column(training_rows, ticker)
    ]
    if not valid_columns:
        return pl.DataFrame()

    return result.select(["Date", *valid_columns])


def _valid_company_name(name: str | None, ticker: str) -> str | None:
    """Return a stripped resolved company name, or None on missing/fallback."""
    if not isinstance(name, str):
        return None
    cleaned = name.strip()
    normalised_ticker = ticker.strip().upper()
    if not cleaned or cleaned.upper() == normalised_ticker:
        return None
    return cleaned


class _EmptyCachedResultError(Exception):
    """Signal an empty or invalid loader output that must not be cached."""

    def __init__(self, value: Any) -> None:
        super().__init__("Refusing to cache empty or invalid loader result")
        self.value = value


class _CachedCall[**P, R]:
    """Wrap a cached loader callable while exposing a compatible .clear()."""

    def __init__(
        self,
        func: Callable[P, R],
        clear_fn: Callable[..., None],
    ) -> None:
        self._func = func
        self._clear_fn = clear_fn
        functools.update_wrapper(self, func)

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        return self._func(*args, **kwargs)

    def clear(self, *args: Any, **kwargs: Any) -> None:
        """Evict cached entries for the wrapped loader."""
        self._clear_fn(*args, **kwargs)


def _has_held_out_validation_rows(
    data: pl.DataFrame,
    cutoff_date: datetime.date | None,
) -> bool:
    """Return True if data contains at least one held-out validation row."""
    return not get_validation_data(
        data, walk_forward=False, cutoff_date=cutoff_date
    ).is_empty()


def _clear_ticker_download_cache(
    strategy_type: str,
    tickers: str | Sequence[str],
    start_date: datetime.date,
    end_date: datetime.date,
    *,
    include_open: bool = False,
) -> None:
    """Evict the cached Yahoo Finance entry for the rejected request."""
    if strategy_type == "Pairs Trading":
        if not isinstance(tickers, str) and len(tickers) == 2:
            if include_open:
                _cached_load_yfinance_data_two_tickers.clear(
                    tickers[0], tickers[1], start_date, end_date, include_open=True
                )
            else:
                _cached_load_yfinance_data_two_tickers.clear(
                    tickers[0], tickers[1], start_date, end_date
                )
    elif isinstance(tickers, str):
        if include_open:
            _cached_load_yfinance_data_one_ticker.clear(
                tickers, start_date, end_date, include_open=True
            )
        else:
            _cached_load_yfinance_data_one_ticker.clear(tickers, start_date, end_date)


@st.cache_data(ttl=MARKET_DATA_CACHE_TTL_SECONDS, max_entries=128)
def _load_yfinance_data_one_ticker_cached_impl(
    ticker: str,
    start_date: datetime.date,
    end_date: datetime.date,
    include_open: bool = False,
) -> pl.DataFrame:
    """Cache valid single-ticker Yahoo Finance downloads across reruns."""
    if include_open:
        result = load_yfinance_data_one_ticker(
            ticker, start_date, end_date, include_open=True
        )
    else:
        result = load_yfinance_data_one_ticker(ticker, start_date, end_date)
    if not _has_valid_one_ticker_frame(result, include_open=include_open):
        raise _EmptyCachedResultError(result)
    return result


def _load_yfinance_data_one_ticker_uncached_empty(
    ticker: str,
    start_date: datetime.date,
    end_date: datetime.date,
    *,
    include_open: bool = False,
) -> pl.DataFrame:
    """Return single-ticker data without caching empty or invalid frames."""
    try:
        return _load_yfinance_data_one_ticker_cached_impl(
            ticker, start_date, end_date, include_open
        )
    except _EmptyCachedResultError as exc:
        return cast(pl.DataFrame, exc.value)


def _clear_load_yfinance_data_one_ticker_cache(*args: Any, **kwargs: Any) -> None:
    """Normalise targeted arguments before evicting single-ticker cache."""
    if not args and not kwargs:
        _load_yfinance_data_one_ticker_cached_impl.clear()
        return
    if len(args) == 3 and "include_open" in kwargs:
        include_open = bool(kwargs.pop("include_open"))
        _load_yfinance_data_one_ticker_cached_impl.clear(*args, include_open, **kwargs)
        return
    if len(args) == 3 and not kwargs:
        _load_yfinance_data_one_ticker_cached_impl.clear(*args, False)
        return
    _load_yfinance_data_one_ticker_cached_impl.clear(*args, **kwargs)


_cached_load_yfinance_data_one_ticker = _CachedCall(
    _load_yfinance_data_one_ticker_uncached_empty,
    _clear_load_yfinance_data_one_ticker_cache,
)


@st.cache_data(ttl=MARKET_DATA_CACHE_TTL_SECONDS, max_entries=128)
def _load_yfinance_data_two_tickers_cached_impl(
    ticker1: str,
    ticker2: str,
    start_date: datetime.date,
    end_date: datetime.date,
    include_open: bool = False,
) -> pl.DataFrame:
    """Cache valid two-ticker Yahoo Finance downloads across reruns."""
    if include_open:
        result = load_yfinance_data_two_tickers(
            ticker1, ticker2, start_date, end_date, include_open=True
        )
    else:
        result = load_yfinance_data_two_tickers(ticker1, ticker2, start_date, end_date)
    if not _has_valid_two_ticker_frame(result, include_open=include_open):
        raise _EmptyCachedResultError(result)
    return result


def _load_yfinance_data_two_tickers_uncached_empty(
    ticker1: str,
    ticker2: str,
    start_date: datetime.date,
    end_date: datetime.date,
    *,
    include_open: bool = False,
) -> pl.DataFrame:
    """Return two-ticker data without caching empty or invalid frames."""
    try:
        return _load_yfinance_data_two_tickers_cached_impl(
            ticker1, ticker2, start_date, end_date, include_open
        )
    except _EmptyCachedResultError as exc:
        return cast(pl.DataFrame, exc.value)


def _clear_load_yfinance_data_two_tickers_cache(*args: Any, **kwargs: Any) -> None:
    """Normalise targeted arguments before evicting two-ticker cache."""
    if not args and not kwargs:
        _load_yfinance_data_two_tickers_cached_impl.clear()
        return
    if len(args) == 4 and "include_open" in kwargs:
        include_open = bool(kwargs.pop("include_open"))
        _load_yfinance_data_two_tickers_cached_impl.clear(*args, include_open, **kwargs)
        return
    if len(args) == 4 and not kwargs:
        _load_yfinance_data_two_tickers_cached_impl.clear(*args, False)
        return
    _load_yfinance_data_two_tickers_cached_impl.clear(*args, **kwargs)


_cached_load_yfinance_data_two_tickers = _CachedCall(
    _load_yfinance_data_two_tickers_uncached_empty,
    _clear_load_yfinance_data_two_tickers_cache,
)


@st.cache_data(ttl=MARKET_DATA_CACHE_TTL_SECONDS, max_entries=32)
def _load_yfinance_data_many_tickers_cached_impl(
    tickers: tuple[str, ...],
    start_date: datetime.date,
    end_date: datetime.date,
) -> pl.DataFrame:
    """Cache complete, valid batched multi-ticker Yahoo Finance downloads."""
    result = load_yfinance_data_many_tickers(tickers, start_date, end_date)
    if not _has_valid_many_ticker_frame(result, tickers):
        raise _EmptyCachedResultError(result)
    return result


def _normalise_many_tickers(tickers: Sequence[str]) -> tuple[str, ...]:
    """Strip, uppercase, and deduplicate ticker symbols preserving order."""
    return tuple(
        dict.fromkeys(
            cleaned for ticker in tickers if (cleaned := ticker.strip().upper())
        )
    )


def _load_yfinance_data_many_tickers_uncached_empty(
    tickers: Sequence[str],
    start_date: datetime.date,
    end_date: datetime.date,
) -> pl.DataFrame:
    """Return multi-ticker data without caching incomplete or corrupt batches."""
    normalised_tickers = _normalise_many_tickers(tickers)
    try:
        result = _load_yfinance_data_many_tickers_cached_impl(
            normalised_tickers, start_date, end_date
        )
    except _EmptyCachedResultError as exc:
        return _sanitise_many_ticker_result(
            cast(pl.DataFrame, exc.value), normalised_tickers
        )

    captured_batches = _ACTIVE_PAIR_BATCH_CAPTURE.get()
    if captured_batches is not None:
        captured_batches.append(result)
    return result


def _clear_load_yfinance_data_many_tickers_cache(*args: Any, **kwargs: Any) -> None:
    """Normalise targeted ticker arguments before evicting batch cache."""
    if args:
        args = (_normalise_many_tickers(args[0]), *args[1:])
    elif "tickers" in kwargs:
        kwargs = {**kwargs, "tickers": _normalise_many_tickers(kwargs["tickers"])}
    _load_yfinance_data_many_tickers_cached_impl.clear(*args, **kwargs)


_cached_load_yfinance_data_many_tickers = _CachedCall(
    _load_yfinance_data_many_tickers_uncached_empty,
    _clear_load_yfinance_data_many_tickers_cache,
)


@st.cache_data(ttl=MARKET_DATA_CACHE_TTL_SECONDS, max_entries=4)
def _get_all_sp500_companies_cached_impl() -> list[tuple[str, float]]:
    """Cache the full S&P 500 market-cap ranking only when complete."""
    companies = get_top_sp500_companies(0)
    expected_constituents = get_last_sp500_constituents()
    _clear_streamlit_sp500_cik_cache()
    normalised_companies = {ticker.strip().upper() for ticker, _ in companies}
    normalised_expected = {ticker.strip().upper() for ticker in expected_constituents}
    if (
        len(companies) < _MIN_CACHED_SP500_COMPANIES
        or not normalised_expected
        or normalised_companies != normalised_expected
    ):
        raise _EmptyCachedResultError((companies, len(normalised_expected)))
    return companies


def _get_top_sp500_companies_uncached_empty(
    num_companies: int,
) -> list[tuple[str, float]]:
    """Return top S&P 500 companies without caching incomplete rankings."""
    if num_companies < 0:
        raise ValueError("num_companies must be non-negative")
    try:
        companies = _get_all_sp500_companies_cached_impl()
        expected_count = len(companies)
    except _EmptyCachedResultError as exc:
        companies, expected_count = cast(tuple[list[tuple[str, float]], int], exc.value)
    if expected_count > 0 and num_companies > 0 and len(companies) < num_companies:
        raise RuntimeError(
            f"Retrieved market caps for only {len(companies)} of "
            f"{expected_count} S&P 500 companies, fewer than requested "
            f"{num_companies}"
        )
    return companies[:num_companies] if num_companies > 0 else list(companies)


_cached_get_top_sp500_companies = _CachedCall(
    _get_top_sp500_companies_uncached_empty,
    _get_all_sp500_companies_cached_impl.clear,
)


@st.cache_data(ttl=STATIC_METADATA_CACHE_TTL_SECONDS, max_entries=512)
def _get_full_company_name_cached_impl(ticker: str) -> str:
    """Cache resolved Yahoo Finance company names across Streamlit reruns."""
    raw_name = get_full_company_name(ticker)
    resolved = _valid_company_name(raw_name, ticker)
    if resolved is None:
        raise _EmptyCachedResultError(raw_name)
    return resolved


def _get_full_company_name_uncached_empty(ticker: str) -> str | None:
    """Return a company name without caching failed or fallback lookups."""
    normalised = ticker.strip().upper()
    if not normalised:
        return None
    try:
        return _get_full_company_name_cached_impl(normalised)
    except _EmptyCachedResultError as exc:
        return cast(str | None, exc.value)


def _clear_full_company_name_cache(*args: Any, **kwargs: Any) -> None:
    """Evict company-name cache entries and reset scoped lookup failures."""
    normalised: str | None = None
    if args:
        normalised = str(args[0]).strip().upper()
        args = (normalised, *args[1:])
    elif "ticker" in kwargs:
        normalised = str(kwargs["ticker"]).strip().upper()
        kwargs = {**kwargs, "ticker": normalised}
    _get_full_company_name_cached_impl.clear(*args, **kwargs)
    scope = _ACTIVE_FAILED_COMPANY_LOOKUPS.get()
    if scope is not None:
        if normalised is not None:
            scope.failed_names.discard(normalised)
        elif not args and not kwargs:
            scope.failed_names.clear()


_cached_get_full_company_name = _CachedCall(
    _get_full_company_name_uncached_empty,
    _clear_full_company_name_cache,
)


@st.cache_data(ttl=STATIC_METADATA_CACHE_TTL_SECONDS, max_entries=4)
def _get_sp500_company_ciks_cached_impl() -> dict[str, str]:
    """Cache non-empty Wikipedia S&P 500 ticker-to-CIK mappings."""
    ciks = get_sp500_company_ciks(force_refresh=True)
    if not ciks:
        raise _EmptyCachedResultError({})
    return ciks


def _get_sp500_company_ciks_uncached_empty() -> dict[str, str]:
    """Return cached S&P 500 CIKs without retaining transient empty results."""
    scope = _ACTIVE_FAILED_COMPANY_LOOKUPS.get()
    if scope is not None and scope.cik_fetch_failed:
        return {}
    try:
        return _get_sp500_company_ciks_cached_impl()
    except _EmptyCachedResultError:
        if scope is not None:
            scope.cik_fetch_failed = True
        return {}


def _clear_streamlit_sp500_cik_cache(*args: Any, **kwargs: Any) -> None:
    """Clear the Streamlit S&P 500 CIK cache and reset scoped failure."""
    _get_sp500_company_ciks_cached_impl.clear(*args, **kwargs)
    scope = _ACTIVE_FAILED_COMPANY_LOOKUPS.get()
    if scope is not None:
        scope.cik_fetch_failed = False


def _clear_sp500_company_ciks_cache(*args: Any, **kwargs: Any) -> None:
    """Clear both Streamlit and data-module S&P 500 CIK caches."""
    _clear_streamlit_sp500_cik_cache(*args, **kwargs)
    clear_sp500_cik_cache()


_cached_get_sp500_company_ciks = _CachedCall(
    _get_sp500_company_ciks_uncached_empty,
    _clear_sp500_company_ciks_cache,
)


def _get_sp500_company_ciks_cached() -> dict[str, str]:
    """Return cached S&P 500 CIKs without retaining transient empty results."""
    return _cached_get_sp500_company_ciks()


def _lookup_cik_in_mapping(
    company_ciks: Mapping[str, str],
    ticker: str,
) -> str | None:
    """Look up a ticker's CIK using stripped and Yahoo-normalised keys."""
    stripped = ticker.strip().upper()
    if stripped in company_ciks:
        return company_ciks[stripped]
    return company_ciks.get(normalise_yfinance_ticker(stripped))


def _lookup_company_name_for_identity(ticker: str) -> str | None:
    """Resolve a ticker's company name while memoising per-run failures."""
    normalised = ticker.strip().upper()
    if not normalised:
        return None

    scope = _ACTIVE_FAILED_COMPANY_LOOKUPS.get()
    if scope is not None and normalised in scope.failed_names:
        return None

    resolved = _valid_company_name(
        _cached_get_full_company_name(normalised), normalised
    )
    if resolved is None:
        if scope is not None:
            scope.failed_names.add(normalised)
        return None
    return resolved


def _is_same_company_uncached(ticker1: str, ticker2: str) -> bool:
    """Determine whether two tickers represent the same underlying company."""
    t1 = ticker1.strip().upper()
    t2 = ticker2.strip().upper()
    if not t1 or not t2:
        return False
    if t1 == t2:
        return True

    company_ciks = _cached_get_sp500_company_ciks()
    cik1 = _lookup_cik_in_mapping(company_ciks, t1)
    cik2 = _lookup_cik_in_mapping(company_ciks, t2)
    if cik1 is not None and cik2 is not None:
        return is_same_company(t1, t2, company_ciks=company_ciks)

    name1 = _lookup_company_name_for_identity(t1)
    name2 = _lookup_company_name_for_identity(t2)
    return bool(name1 and name2 and name1.lower() == name2.lower())


def _clear_same_company_caches(*_args: Any, **_kwargs: Any) -> None:
    """Clear CIK and company-name caches backing same-company checks."""
    _cached_get_sp500_company_ciks.clear()
    _cached_get_full_company_name.clear()


_cached_is_same_company = _CachedCall(
    _is_same_company_uncached,
    _clear_same_company_caches,
)


@contextmanager
def _streamlit_progress() -> Generator[ProgressCallback]:
    """Yield a progress callback backed by Streamlit progress widgets."""
    progress_bar = st.progress(0)
    status_text = st.empty()

    def update(current: int, total: int, message: str) -> None:
        status_text.text(message)
        if total > 0:
            progress_bar.progress(min(max(current / total, 0.0), 1.0))

    try:
        yield update
    finally:
        progress_bar.empty()
        status_text.empty()


def _display_status_message(message: str) -> None:
    """Display an informational optimisation status message in Streamlit."""
    _emit_info(message)


def _run_optimisation_with_ui(
    data: pl.DataFrame,
    strategy_type: str,
    strategy_params: dict[str, Any],
    start_date: datetime.date,
    end_date: datetime.date,
    tickers: str | list[str],
    walk_forward: bool = False,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    *,
    cutoff_date: datetime.date | None = None,
    optimisation_metric: str = DEFAULT_OPTIMISATION_METRIC,
    min_trades: int = 0,
    execution_price: str = DEFAULT_EXECUTION_PRICE,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Run optimisation with Streamlit progress and summary widgets."""
    st.info("Optimising strategy. This may take a while...")
    start_time = time.time()

    captured_grid_results = _ACTIVE_GRID_RESULTS_CAPTURE.get()
    grid_results_callback = (
        captured_grid_results.append if captured_grid_results is not None else None
    )

    extra_kwargs: dict[str, Any] = {}
    if optimisation_metric != DEFAULT_OPTIMISATION_METRIC:
        extra_kwargs["optimisation_metric"] = optimisation_metric
    if min_trades != 0:
        extra_kwargs["min_trades"] = min_trades
    if execution_price != DEFAULT_EXECUTION_PRICE:
        extra_kwargs["execution_price"] = execution_price

    with _streamlit_progress() as progress_callback:
        optimised_params, metrics = run_optimisation(
            data,
            strategy_type,
            strategy_params,
            start_date,
            end_date,
            tickers,
            walk_forward=walk_forward,
            progress_callback=progress_callback,
            status_callback=_display_status_message,
            fold_results_callback=_emit_walk_forward_results,
            load_many_tickers=_cached_load_yfinance_data_many_tickers,
            get_top_companies=_cached_get_top_sp500_companies,
            initial_capital=initial_capital,
            transaction_cost_bps=transaction_cost_bps,
            slippage_bps=slippage_bps,
            cutoff_date=cutoff_date,
            grid_results_callback=grid_results_callback,
            **extra_kwargs,
        )

    duration = time.time() - start_time
    _emit_success(f"Optimisation complete! Time taken: {duration:.4f} seconds")
    _emit_header("Optimal Parameters")
    _emit_write(optimised_params)
    return optimised_params, metrics


def _run_walk_forward_optimisation_with_ui(
    data: pl.DataFrame,
    strategy_type: str,
    strategy_params: dict[str, Any],
    tickers: str | list[str],
    n_folds: int = WALK_FORWARD_FOLDS,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    *,
    optimisation_metric: str = DEFAULT_OPTIMISATION_METRIC,
    min_trades: int = 0,
    execution_price: str = DEFAULT_EXECUTION_PRICE,
) -> tuple[dict[str, int | float], pl.DataFrame, dict[str, float]]:
    """Run walk-forward optimisation with Streamlit progress and widgets."""
    st.info("Optimising strategy. This may take a while...")
    start_time = time.time()

    captured_grid_results = _ACTIVE_GRID_RESULTS_CAPTURE.get()
    grid_results_callback = (
        captured_grid_results.append if captured_grid_results is not None else None
    )

    extra_kwargs: dict[str, Any] = {}
    if optimisation_metric != DEFAULT_OPTIMISATION_METRIC:
        extra_kwargs["optimisation_metric"] = optimisation_metric
    if min_trades != 0:
        extra_kwargs["min_trades"] = min_trades
    if execution_price != DEFAULT_EXECUTION_PRICE:
        extra_kwargs["execution_price"] = execution_price

    with _streamlit_progress() as progress_callback:
        best_params, stitched_results, stitched_metrics = run_walk_forward_optimisation(
            data,
            strategy_type,
            strategy_params,
            tickers,
            n_folds=n_folds,
            progress_callback=progress_callback,
            status_callback=_display_status_message,
            fold_results_callback=_emit_walk_forward_results,
            initial_capital=initial_capital,
            transaction_cost_bps=transaction_cost_bps,
            slippage_bps=slippage_bps,
            grid_results_callback=grid_results_callback,
            **extra_kwargs,
        )

    duration = time.time() - start_time
    _emit_success(f"Optimisation complete! Time taken: {duration:.4f} seconds")
    _emit_header("Optimal Parameters")
    _emit_write(best_params)
    return best_params, stitched_results, stitched_metrics


@st.cache_data(max_entries=128)
def _cached_run_backtest(
    data: pl.DataFrame,
    strategy_type: str,
    strategy_params: dict[str, Any],
    tickers: str | list[str],
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    execution_price: str = DEFAULT_EXECUTION_PRICE,
) -> tuple[pl.DataFrame, dict]:
    """Cache run_backtest results across Streamlit reruns."""
    if execution_price != DEFAULT_EXECUTION_PRICE:
        return run_backtest(
            data,
            strategy_type,
            strategy_params,
            tickers,
            initial_capital=initial_capital,
            transaction_cost_bps=transaction_cost_bps,
            slippage_bps=slippage_bps,
            execution_price=execution_price,
        )
    return run_backtest(
        data,
        strategy_type,
        strategy_params,
        tickers,
        initial_capital=initial_capital,
        transaction_cost_bps=transaction_cost_bps,
        slippage_bps=slippage_bps,
    )


@st.cache_data(max_entries=128)
def _cached_evaluate_validation_period(
    context_data: pl.DataFrame,
    validation_data: pl.DataFrame,
    strategy_type: str,
    strategy_params: dict[str, Any],
    tickers: str | list[str],
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    execution_price: str = DEFAULT_EXECUTION_PRICE,
) -> tuple[pl.DataFrame, dict[str, float]]:
    """Cache context-aware validation evaluation across Streamlit reruns."""
    if execution_price != DEFAULT_EXECUTION_PRICE:
        return evaluate_validation_period(
            context_data,
            validation_data,
            strategy_type,
            strategy_params,
            tickers,
            initial_capital=initial_capital,
            transaction_cost_bps=transaction_cost_bps,
            slippage_bps=slippage_bps,
            execution_price=execution_price,
        )
    return evaluate_validation_period(
        context_data,
        validation_data,
        strategy_type,
        strategy_params,
        tickers,
        initial_capital=initial_capital,
        transaction_cost_bps=transaction_cost_bps,
        slippage_bps=slippage_bps,
    )


def _get_final_backtest_data(
    data: pl.DataFrame,
    use_validation_data: bool,
    walk_forward: bool,
    walk_forward_results: pl.DataFrame | None = None,
    selection_cutoff_date: datetime.date | None = None,
) -> pl.DataFrame:
    """Return the data used for the displayed and saved final backtest.

    Args:
        data: Full historical price data.
        use_validation_data: Whether ticker selection or parameter optimisation
            has already used the training period.
        walk_forward: Whether parameter optimisation used walk-forward
            validation.
        walk_forward_results: Optional stitched walk-forward out-of-sample
            results used to align raw price data by date.
        selection_cutoff_date: Optional shared calendar cutoff date (first
            validation date, inclusive) captured from multi-candidate
            selection.

    Returns:
        Full data for plain backtests, stitched out-of-sample data for
        walk-forward optimisation, or held-out validation data for standard
        optimised backtests.
    """
    if not use_validation_data:
        _emit_info(
            f"Displaying full-period backtest results over {len(data)} rows. "
            "No ticker-selection or parameter-optimisation split was applied."
        )
        return data

    if walk_forward:
        if (
            walk_forward_results is not None
            and "Date" in data.columns
            and "Date" in walk_forward_results.columns
        ):
            oos_data = data.join(
                walk_forward_results.select("Date").unique(),
                on="Date",
                how="semi",
            )
        else:
            oos_data = get_walk_forward_oos_data(data)
        initial_train_rows = len(data) - len(oos_data)
        _emit_info(
            "Displaying stitched walk-forward out-of-sample backtest results "
            f"over {len(oos_data)} rows across {WALK_FORWARD_FOLDS} expanding "
            f"folds (initial training window: {initial_train_rows} rows)."
        )
        return oos_data

    validation_data = get_validation_data(
        data, walk_forward=False, cutoff_date=selection_cutoff_date
    )
    training_data = get_training_data(
        data, walk_forward=False, cutoff_date=selection_cutoff_date
    )
    if not validation_data.is_empty():
        _emit_info(
            "Displaying held-out test-period backtest results over "
            f"{len(validation_data)} rows after selection or optimisation "
            f"on {len(training_data)} training rows."
        )
    return validation_data


def _display_cointegration_result(data: pl.DataFrame, context: str) -> None:
    """
    Display an Engle-Granger cointegration diagnostic for a selected pair.

    Args:
        data: Pair price data to test.
        context: Description of the data period being tested.
    """
    result = evaluate_cointegration(data)
    if result.is_cointegrated:
        _emit_success(
            "Cointegration filter passed "
            f"({context}; Engle-Granger p-value: {result.p_value:.4f})."
        )
        return

    reason = f" {result.reason}." if result.reason else ""
    _emit_warning(
        "Cointegration filter failed "
        f"({context}; Engle-Granger p-value: {_format_p_value(result.p_value)})."
        f"{reason} Manual pairs are still allowed, but the relationship may "
        "not be mean-reverting."
    )


def _format_p_value(value: float) -> str:
    """Format p-values for Streamlit diagnostics."""
    if math.isnan(value):
        return "N/A"

    return f"{value:.4f}"


def _get_prior_date(
    full_data: pl.DataFrame,
    backtest_data: pl.DataFrame,
) -> datetime.date | datetime.datetime | None:
    """Return the last trading date strictly before the backtest period.

    Args:
        full_data: Full historical price data containing a Date column.
        backtest_data: Displayed backtest slice containing a Date column.

    Returns:
        The latest Date in full_data strictly before backtest_data's first
        Date, or None when backtest_data starts at the beginning of full_data.
    """
    if (
        full_data.is_empty()
        or backtest_data.is_empty()
        or "Date" not in full_data.columns
        or "Date" not in backtest_data.columns
    ):
        return None

    backtest_start = backtest_data.select(pl.col("Date").min()).item()
    if backtest_start is None:
        return None

    prior_dates = full_data.filter(
        pl.col("Date") < pl.lit(backtest_start, dtype=full_data["Date"].dtype)
    )
    if prior_dates.is_empty():
        return None

    prior_date = prior_dates.select(pl.col("Date").max()).item()
    return cast(datetime.date | datetime.datetime | None, prior_date)


def _get_benchmark_date_range(
    backtest_data: pl.DataFrame,
    prior_date: datetime.date | datetime.datetime | None = None,
) -> tuple[datetime.date, datetime.date]:
    """Return inclusive start and end dates for benchmark loading.

    Args:
        backtest_data: Backtest data containing a Date column.
        prior_date: Optional trading date immediately preceding backtest_data
            to include when computing day-0 benchmark returns.

    Returns:
        Inclusive start and end dates for load_yfinance_data_one_ticker.
    """
    backtest_start = _to_date(backtest_data["Date"].min())
    start_date = (
        min(_to_date(prior_date), backtest_start)
        if prior_date is not None
        else backtest_start
    )
    end_date = _to_date(backtest_data["Date"].max())
    return start_date, end_date


def _to_date(value: Any) -> datetime.date:
    """Convert Polars scalar date values to Python dates."""
    if isinstance(value, datetime.datetime):
        return value.date()
    if isinstance(value, datetime.date):
        return value
    if hasattr(value, "date"):
        date_value = value.date()
        if isinstance(date_value, datetime.date):
            return date_value

    raise TypeError(f"Expected date-like value, got {type(value).__name__}")


def _compute_benchmark_comparison(
    results: pl.DataFrame,
    backtest_data: pl.DataFrame,
    full_data: pl.DataFrame | None = None,
    benchmark_ticker: str = BENCHMARK_TICKER,
) -> tuple[dict[str, float] | None, str | None]:
    """Compute strategy metrics relative to the configured benchmark ticker.

    Args:
        results: Backtest results for the displayed period.
        backtest_data: Price data for the displayed period.
        full_data: Optional full historical price data used to locate the
            trading date immediately before a validation slice.
        benchmark_ticker: Benchmark ticker symbol (defaults to SPY).

    Returns:
        A tuple of (benchmark_metrics, benchmark_warning) where at most one
        entry is populated.
    """
    resolved_benchmark = _normalise_benchmark_ticker(benchmark_ticker)
    prior_date = (
        _get_prior_date(full_data, backtest_data) if full_data is not None else None
    )
    try:
        benchmark_start_date, benchmark_end_date = _get_benchmark_date_range(
            backtest_data, prior_date=prior_date
        )
        if benchmark_start_date >= benchmark_end_date:
            return (
                None,
                "Benchmark comparison unavailable: requires at least two trading days.",
            )
        benchmark_data = _cached_load_yfinance_data_one_ticker(
            resolved_benchmark, benchmark_start_date, benchmark_end_date
        )
        if not _has_valid_one_ticker_frame(benchmark_data):
            return (
                None,
                "Benchmark comparison unavailable: no benchmark data "
                f"for {resolved_benchmark}.",
            )
        benchmark_metrics = calculate_benchmark_relative_metrics(
            results, benchmark_data, prior_date=prior_date
        )
    except Exception as exc:  # noqa: BLE001
        return None, f"Benchmark comparison unavailable: {exc}"

    if benchmark_metrics["Benchmark Observations"] == 0:
        return (
            None,
            "Benchmark comparison unavailable: no overlapping benchmark data "
            f"for {resolved_benchmark}.",
        )

    captured_benchmark = _ACTIVE_BENCHMARK_DATA_CAPTURE.get()
    if captured_benchmark is not None:
        captured_benchmark.append(benchmark_data)

    return benchmark_metrics, None


def _render_benchmark_comparison(
    benchmark_metrics: dict[str, float] | None,
    benchmark_warning: str | None,
    benchmark_ticker: str = BENCHMARK_TICKER,
) -> None:
    """Render precomputed benchmark metrics or warning without recalculating."""
    if benchmark_warning is not None:
        st.warning(benchmark_warning)
        return
    if benchmark_metrics is not None:
        display_benchmark_metrics(
            benchmark_metrics, _normalise_benchmark_ticker(benchmark_ticker)
        )


def _display_benchmark_comparison(
    results: pl.DataFrame,
    backtest_data: pl.DataFrame,
    full_data: pl.DataFrame | None = None,
    benchmark_ticker: str = BENCHMARK_TICKER,
) -> None:
    """Display strategy metrics relative to the configured benchmark ticker.

    Args:
        results: Backtest results for the displayed period.
        backtest_data: Price data for the displayed period.
        full_data: Optional full historical price data used to locate the
            trading date immediately before a validation slice.
        benchmark_ticker: Benchmark ticker symbol (defaults to SPY).
    """
    resolved_benchmark = _normalise_benchmark_ticker(benchmark_ticker)
    benchmark_metrics, benchmark_warning = _compute_benchmark_comparison(
        results,
        backtest_data,
        full_data=full_data,
        benchmark_ticker=resolved_benchmark,
    )
    _render_benchmark_comparison(
        benchmark_metrics, benchmark_warning, benchmark_ticker=resolved_benchmark
    )


def _compute_deflated_sharpe_from_results(
    results: pl.DataFrame,
    grid_results: list[dict[str, Any]] | None,
    *,
    include_initial_period: bool,
) -> float | None:
    """Compute Deflated Sharpe Ratio from displayed returns and grid trials."""
    if (
        not grid_results
        or len(grid_results) <= 1
        or results.is_empty()
        or "strategy_returns" not in results.columns
    ):
        return None

    strat_returns = results["strategy_returns"].cast(pl.Float64)
    is_bankrupt = False
    if "cumulative_returns" in results.columns:
        cum_series = results["cumulative_returns"].cast(pl.Float64)
        bankrupt_mask = (cum_series.is_finite() & (cum_series <= 0.0)).fill_null(False)
        is_bankrupt = bankrupt_mask.any()
        dead = bankrupt_mask.cum_max().shift(1, fill_value=False)
        effective_df = pl.DataFrame({"ret": strat_returns, "dead": dead}).select(
            pl.when(~pl.col("dead"))
            .then(pl.col("ret").clip(lower_bound=-1.0))
            .otherwise(0.0)
            .alias("ret")
        )
        effective = effective_df["ret"]
    else:
        effective = strat_returns.clip(lower_bound=-1.0)

    period_returns = effective if include_initial_period else effective.slice(1)
    returns_array = (
        period_returns.fill_null(float("nan")).to_numpy().astype(np.float64, copy=False)
    )
    if is_bankrupt:
        finite_returns = returns_array[np.isfinite(returns_array)]
        if finite_returns.size > 0:
            with np.errstate(over="ignore", invalid="ignore"):
                mean_return = float(np.mean(finite_returns))
            if math.isfinite(mean_return) and mean_return >= 0.0:
                return float("nan")

    finite_grid_sharpes = [
        float(row["Sharpe Ratio"])
        for row in grid_results
        if row.get("Sharpe Ratio") is not None
        and math.isfinite(float(row["Sharpe Ratio"]))
    ]
    sharpe_variance = (
        float(np.var(finite_grid_sharpes, ddof=1)) / TRADING_DAYS_PER_YEAR
        if len(finite_grid_sharpes) >= 2
        else None
    )
    return calculate_deflated_sharpe_ratio(
        returns_array,
        n_trials=len(grid_results),
        annualisation_factor=float(TRADING_DAYS_PER_YEAR),
        sharpe_variance=sharpe_variance,
    )


def _render_parameter_sensitivity_diagnostics(
    grid_results: list[dict[str, Any]] | None,
    deflated_sharpe: float | None,
    strategy_type: str,
    best_params: Mapping[str, Any],
    *,
    optimisation_metric: str = DEFAULT_OPTIMISATION_METRIC,
) -> None:
    """Render Deflated Sharpe Ratio and parameter sensitivity heatmap."""
    if not grid_results or len(grid_results) <= 1:
        return

    st.subheader("Parameter Sensitivity & Overfitting Diagnostics")
    dsr_col, trials_col = st.columns(2)
    dsr_text = (
        f"{deflated_sharpe:.2%}"
        if deflated_sharpe is not None and math.isfinite(deflated_sharpe)
        else "N/A"
    )
    dsr_col.metric("Deflated Sharpe Ratio", dsr_text)
    trials_col.metric("Evaluated Parameter Trials", f"{len(grid_results)}")

    heatmap_fig = plot_parameter_sensitivity_heatmap(
        grid_results,
        strategy_type=strategy_type,
        metric=optimisation_metric,
        best_params=best_params,
    )
    if heatmap_fig is not None:
        st.plotly_chart(heatmap_fig)


def _render_csv_exports(results: pl.DataFrame) -> None:
    """Render CSV download buttons for backtest results and trade ledger."""
    if results.is_empty():
        return

    st.subheader("Export Data")
    results_col, ledger_col = st.columns(2)
    results_csv = results.write_csv().encode("utf-8")
    results_col.download_button(
        label="Download Backtest Results (CSV)",
        data=results_csv,
        file_name="backtest_results.csv",
        mime="text/csv",
    )
    try:
        ledger = build_trade_ledger(results)
    except ValueError:
        return
    ledger_csv = ledger.write_csv().encode("utf-8")
    ledger_col.download_button(
        label="Download Trade Ledger (CSV)",
        data=ledger_csv,
        file_name="trade_ledger.csv",
        mime="text/csv",
    )


# Trading strategy preparation functions


def _validate_automatic_selection_mode(walk_forward: bool) -> None:
    """Reject walk-forward reporting after automatic ticker selection."""
    if walk_forward:
        raise ValueError(
            "Walk-forward validation cannot be combined with automatic ticker "
            "selection because the selection window overlaps early test folds"
        )


def _display_current_universe_warning() -> None:
    """Warn that automatic selection does not use point-in-time universes."""
    _emit_warning(
        "Exploratory selection only: candidates use today's S&P 500 "
        "constituents and current market caps. Historical results therefore "
        "contain survivorship and future-information bias and are not "
        "point-in-time evidence."
    )


def prepare_buy_and_hold_strategy_with_optimisation(
    start_date: datetime.date,
    end_date: datetime.date,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    *,
    cutoff_callback: CutoffCallback | None = None,
    optimisation_metric: str = "Total Return",
    execution_price: str = DEFAULT_EXECUTION_PRICE,
) -> tuple[pl.DataFrame, str, dict[str, Any]]:
    """Prepare the Buy and Hold strategy with automatic ticker selection.

    Select the best ticker from the top S&P 500 companies.

    Args:
        start_date: The start date for historical data.
        end_date: The end date for historical data.
        initial_capital: Starting capital for the backtest.
        transaction_cost_bps: Transaction cost per trade in basis points.
        slippage_bps: Slippage per trade in basis points.
        cutoff_callback: Optional callback invoked with the shared calendar
            cutoff date (first validation date, inclusive) used during ticker
            selection.
        optimisation_metric: Metric used to rank candidate tickers.
        execution_price: Execution price mode (``close`` or ``next_open``).

    Returns:
        A tuple containing:
            - Historical data for the selected ticker.
            - The selected ticker symbol.
            - An empty dictionary (no strategy parameters for Buy and Hold).
    """
    _display_current_universe_warning()
    include_open = execution_price == "next_open"
    if include_open:
        _emit_info(
            "Candidate screening uses close-price batch data; the selected "
            "ticker is loaded with Open prices for next-open backtesting."
        )
    st.info(
        f"Ranking today's top {NUM_TOP_COMPANIES_ONE_TICKER} S&P 500 "
        "constituents. This may take a while..."
    )

    start_time = time.time()

    # Fetch the top S&P 500 companies.
    with st.spinner("Fetching top S&P 500 companies..."):
        top_companies = _cached_get_top_sp500_companies(NUM_TOP_COMPANIES_ONE_TICKER)

    selection_cutoff_date: datetime.date | None = None

    def _capture_cutoff(cutoff_date: datetime.date) -> None:
        nonlocal selection_cutoff_date
        selection_cutoff_date = cutoff_date
        if cutoff_callback is not None:
            cutoff_callback(cutoff_date)

    # Optimise ticker selection.
    bh_extra: dict[str, Any] = {}
    if optimisation_metric != "Total Return":
        bh_extra["optimisation_metric"] = optimisation_metric
    with _streamlit_progress() as progress_callback:
        best_ticker, _, _ = optimise_buy_and_hold_ticker(
            top_companies,
            start_date,
            end_date,
            progress_callback=progress_callback,
            status_callback=_display_status_message,
            load_many_tickers=_cached_load_yfinance_data_many_tickers,
            initial_capital=initial_capital,
            transaction_cost_bps=transaction_cost_bps,
            slippage_bps=slippage_bps,
            cutoff_callback=_capture_cutoff,
            **bh_extra,
        )

    # Load historical data for the selected ticker.
    if include_open:
        data = _cached_load_yfinance_data_one_ticker(
            best_ticker, start_date, end_date, include_open=True
        )
    else:
        data = _cached_load_yfinance_data_one_ticker(best_ticker, start_date, end_date)
    if not _has_valid_one_ticker_frame(
        data, include_open=include_open
    ) or not _has_held_out_validation_rows(data, selection_cutoff_date):
        return data, best_ticker, {}

    # Calculate and display the time taken for optimisation.
    end_time = time.time()
    duration = end_time - start_time
    _emit_success(f"Optimisation complete! Time taken: {duration:.4f} seconds")

    _emit_header("Exploratory Current-Universe Result")
    _emit_write(f"Selected ticker: {best_ticker}")

    return data, best_ticker, {}


def prepare_single_ticker_strategy_with_optimisation(
    start_date: datetime.date,
    end_date: datetime.date,
    strategy_type: str,
    strategy_params: dict[str, Any],
    optimise: bool,
    walk_forward: bool = False,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    *,
    cutoff_callback: CutoffCallback | None = None,
    optimisation_metric: str = DEFAULT_OPTIMISATION_METRIC,
    min_trades: int = 0,
    execution_price: str = DEFAULT_EXECUTION_PRICE,
) -> tuple[pl.DataFrame, str, dict[str, Any]]:
    """Prepare a single-ticker strategy with automatic ticker selection.

    Select the best ticker from the top S&P 500 companies and optimise
    strategy parameters if requested.

    Args:
        start_date: The start date for historical data.
        end_date: The end date for historical data.
        strategy_type: The type of strategy being used.
        strategy_params: Initial strategy parameters.
        optimise: Whether to optimise strategy parameters.
        walk_forward: Whether to use walk-forward validation.
        initial_capital: Starting capital for the backtest.
        transaction_cost_bps: Transaction cost per trade in basis points.
        slippage_bps: Slippage per trade in basis points.
        cutoff_callback: Optional callback invoked with the shared calendar
            cutoff date (first validation date, inclusive) used during ticker
            selection.
        optimisation_metric: Metric used to rank candidates and parameters.
        min_trades: Minimum number of trade events required per candidate.
        execution_price: Execution price mode (``close`` or ``next_open``).

    Returns:
        A tuple containing:
            - Historical data for the selected ticker.
            - The selected ticker symbol.
            - Optimised strategy parameters.
    """
    _validate_automatic_selection_mode(walk_forward)
    _display_current_universe_warning()
    include_open = execution_price == "next_open"
    if include_open:
        _emit_info(
            "Candidate screening uses close-price batch data; the selected "
            "ticker is loaded with Open prices for next-open backtesting."
        )
    st.info(
        f"Ranking today's top {NUM_TOP_COMPANIES_ONE_TICKER} S&P 500 "
        "constituents. This may take a while..."
    )

    start_time = time.time()

    # Fetch the top S&P 500 companies.
    with st.spinner("Fetching top S&P 500 companies..."):
        top_companies = _cached_get_top_sp500_companies(NUM_TOP_COMPANIES_ONE_TICKER)

    selection_cutoff_date: datetime.date | None = None

    def _capture_cutoff(cutoff_date: datetime.date) -> None:
        nonlocal selection_cutoff_date
        selection_cutoff_date = cutoff_date
        if cutoff_callback is not None:
            cutoff_callback(cutoff_date)

    # Optimise ticker selection.
    # For next-open execution with optimise=True (non-Buy-and-Hold), screen
    # tickers on close-price batch data without rejecting candidates on
    # close-only trade counts, then re-optimise the selected ticker under
    # next_open execution once Open prices are loaded.
    single_extra: dict[str, Any] = {}
    if optimisation_metric != DEFAULT_OPTIMISATION_METRIC:
        single_extra["optimisation_metric"] = optimisation_metric
    if min_trades != 0 and not (
        include_open and optimise and strategy_type != "Buy and Hold"
    ):
        single_extra["min_trades"] = min_trades
    with _streamlit_progress() as progress_callback:
        best_ticker = optimise_single_ticker_strategy_ticker(
            top_companies,
            start_date,
            end_date,
            strategy_type,
            strategy_params,
            progress_callback=progress_callback,
            status_callback=_display_status_message,
            load_many_tickers=_cached_load_yfinance_data_many_tickers,
            optimise=optimise,
            initial_capital=initial_capital,
            transaction_cost_bps=transaction_cost_bps,
            slippage_bps=slippage_bps,
            cutoff_callback=_capture_cutoff,
            **single_extra,
        )

    # Load historical data for the selected ticker.
    if include_open:
        data = _cached_load_yfinance_data_one_ticker(
            best_ticker, start_date, end_date, include_open=True
        )
    else:
        data = _cached_load_yfinance_data_one_ticker(best_ticker, start_date, end_date)
    if not _has_valid_one_ticker_frame(
        data, include_open=include_open
    ) or not _has_held_out_validation_rows(data, selection_cutoff_date):
        return (
            data,
            best_ticker,
            _first_valid_parameter_combination(strategy_type, strategy_params),
        )

    # Optimise strategy parameters if requested.
    if optimise and strategy_type != "Buy and Hold":
        _emit_warning(
            "Parameter optimisation without walk-forward validation "
            "uses a single 70/30 train/test split. Results may still "
            "be partially in-sample. Enable walk-forward validation "
            "for more robust out-of-sample evaluation."
        )
        best_params, _ = _run_optimisation_with_ui(
            data,
            strategy_type,
            strategy_params,
            start_date,
            end_date,
            best_ticker,
            walk_forward=False,
            initial_capital=initial_capital,
            transaction_cost_bps=transaction_cost_bps,
            slippage_bps=slippage_bps,
            cutoff_date=selection_cutoff_date,
            optimisation_metric=optimisation_metric,
            min_trades=min_trades,
            execution_price=execution_price,
        )
    else:
        best_params = _first_valid_parameter_combination(strategy_type, strategy_params)

    # Calculate and display the time taken for optimisation.
    end_time = time.time()
    duration = end_time - start_time
    _emit_success(f"Optimisation complete! Time taken: {duration:.4f} seconds")

    _emit_header("Exploratory Current-Universe Result")
    if optimise:
        result = {
            "ticker": best_ticker,
            **best_params,
        }
    else:
        result = {
            "ticker": best_ticker,
        }
    _emit_write(result)

    return data, best_ticker, best_params


def prepare_pairs_trading_strategy_with_optimisation(
    start_date: datetime.date,
    end_date: datetime.date,
    strategy_params: dict[str, Any],
    optimise: bool,
    walk_forward: bool = False,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    *,
    cutoff_callback: CutoffCallback | None = None,
    optimisation_metric: str = DEFAULT_OPTIMISATION_METRIC,
    min_trades: int = 0,
    execution_price: str = DEFAULT_EXECUTION_PRICE,
) -> tuple[pl.DataFrame, str, dict[str, int | float]]:
    """Prepare the pairs trading strategy with automatic pair selection.

    Select the best pair of tickers from the top S&P 500 companies and
    optimise the strategy parameters if requested.

    Args:
        start_date: The start date for historical data.
        end_date: The end date for historical data.
        strategy_params: Initial strategy parameters.
        optimise: Whether to optimise strategy parameters.
        walk_forward: Whether to use walk-forward validation.
        initial_capital: Starting capital for the backtest.
        transaction_cost_bps: Transaction cost per trade in basis points.
        slippage_bps: Slippage per trade in basis points.
        cutoff_callback: Optional callback invoked with the shared calendar
            cutoff date (first validation date, inclusive) used during pair
            selection.
        optimisation_metric: Metric used to rank candidate pairs and
            parameters.
        min_trades: Minimum number of trade events required per candidate.
        execution_price: Execution price mode (``close`` or ``next_open``).

    Returns:
        A tuple containing:
            - Historical data for the selected pair.
            - A string representation of the selected pair.
            - Optimised strategy parameters.
    """
    _validate_automatic_selection_mode(walk_forward)
    _display_current_universe_warning()
    include_open = execution_price == "next_open"
    if include_open:
        _emit_info(
            "Candidate pair screening uses close-price batch data; the "
            "selected pair is loaded with Open prices for next-open backtesting."
        )
    # Inform the user that the optimisation process is starting.
    st.info(
        f"Ranking pairs from today's top {NUM_TOP_COMPANIES_TWO_TICKERS} S&P 500 "
        "constituents. This may take a while..."
    )

    start_time = time.time()

    # Fetch the top S&P 500 companies.
    with st.spinner("Fetching top S&P 500 companies..."):
        top_companies = _cached_get_top_sp500_companies(NUM_TOP_COMPANIES_TWO_TICKERS)

    selection_cutoff_date: datetime.date | None = None

    def _capture_cutoff(cutoff_date: datetime.date) -> None:
        nonlocal selection_cutoff_date
        selection_cutoff_date = cutoff_date
        if cutoff_callback is not None:
            cutoff_callback(cutoff_date)

    # Optimise ticker pair selection and strategy parameters.
    # For next-open execution with optimise=True, screen pairs on close-price
    # batch data without capturing the close-price grid or rejecting pairs on
    # close-only trade counts, then re-optimise the winning pair's parameters
    # under next_open execution once Open prices are loaded.
    captured_pair_batches: list[pl.DataFrame] = []
    captured_grid_results = _ACTIVE_GRID_RESULTS_CAPTURE.get()
    grid_results_callback = (
        captured_grid_results.append
        if optimise and not include_open and captured_grid_results is not None
        else None
    )
    pair_extra: dict[str, Any] = {}
    if optimisation_metric != DEFAULT_OPTIMISATION_METRIC:
        pair_extra["optimisation_metric"] = optimisation_metric
    if min_trades != 0 and not (include_open and optimise):
        pair_extra["min_trades"] = min_trades
    pair_batch_token = _ACTIVE_PAIR_BATCH_CAPTURE.set(captured_pair_batches)
    try:
        with _failed_company_lookup_scope(), _streamlit_progress() as progress_callback:
            ticker, selected_strategy_params, _ = optimise_pairs_trading_tickers(
                top_companies,
                start_date,
                end_date,
                strategy_params,
                optimise,
                progress_callback=progress_callback,
                status_callback=_display_status_message,
                load_many_tickers=_cached_load_yfinance_data_many_tickers,
                same_company_check=_cached_is_same_company,
                initial_capital=initial_capital,
                transaction_cost_bps=transaction_cost_bps,
                slippage_bps=slippage_bps,
                cutoff_callback=_capture_cutoff,
                grid_results_callback=grid_results_callback,
                **pair_extra,
            )
    finally:
        _ACTIVE_PAIR_BATCH_CAPTURE.reset(pair_batch_token)
    ticker1, ticker2 = ticker

    # Reuse the validated pair batch for close-price runs; load Open prices
    # directly when next-open execution is requested.
    if include_open:
        data = _cached_load_yfinance_data_two_tickers(
            ticker1, ticker2, start_date, end_date, include_open=True
        )
    else:
        data = (
            extract_pair_close_data(captured_pair_batches[-1], ticker1, ticker2)
            if captured_pair_batches
            else pl.DataFrame()
        )
        if not _has_valid_two_ticker_frame(data):
            data = _cached_load_yfinance_data_two_tickers(
                ticker1, ticker2, start_date, end_date
            )
    ticker_display = f"{ticker1} vs. {ticker2}"
    if not _has_valid_two_ticker_frame(
        data, include_open=include_open
    ) or not _has_held_out_validation_rows(data, selection_cutoff_date):
        return data, ticker_display, selected_strategy_params

    _display_cointegration_result(
        get_training_data(data, walk_forward=False, cutoff_date=selection_cutoff_date),
        "training split used for pair selection",
    )

    if optimise:
        _emit_warning(
            "Parameter optimisation without walk-forward validation "
            "uses a single 70/30 train/test split. Results may still "
            "be partially in-sample. Enable walk-forward validation "
            "for more robust out-of-sample evaluation."
        )
        if include_open:
            next_open_params, _ = _run_optimisation_with_ui(
                data,
                "Pairs Trading",
                strategy_params,
                start_date,
                end_date,
                [ticker1, ticker2],
                walk_forward=False,
                initial_capital=initial_capital,
                transaction_cost_bps=transaction_cost_bps,
                slippage_bps=slippage_bps,
                cutoff_date=selection_cutoff_date,
                optimisation_metric=optimisation_metric,
                min_trades=min_trades,
                execution_price=execution_price,
            )
            selected_strategy_params = cast(dict[str, int | float], next_open_params)

    strategy_params = selected_strategy_params

    # Calculate and display the time taken for optimisation.
    end_time = time.time()
    duration = end_time - start_time
    _emit_success(f"Optimisation complete! Time taken: {duration:.4f} seconds")

    _emit_header("Exploratory Current-Universe Result")
    tickers_and_strategy_params = {
        "ticker1": ticker1,
        "ticker2": ticker2,
    } | strategy_params
    _emit_write(tickers_and_strategy_params)

    return data, ticker_display, strategy_params


def prepare_pairs_trading_strategy_without_optimisation(
    ticker: tuple[str, str],
    start_date: datetime.date,
    end_date: datetime.date,
    strategy_params: dict[str, Any],
    optimise: bool,
    walk_forward: bool = False,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    *,
    optimisation_metric: str = DEFAULT_OPTIMISATION_METRIC,
    min_trades: int = 0,
    execution_price: str = DEFAULT_EXECUTION_PRICE,
) -> tuple[
    pl.DataFrame,
    str,
    dict[str, Any],
    tuple[pl.DataFrame, dict[str, float]] | None,
]:
    """Prepare the pairs trading strategy for user-selected tickers.

    Load historical data for the user-selected pair of tickers and optimise
    strategy parameters if requested.

    Args:
        ticker: A tuple containing two ticker symbols.
        start_date: The start date for historical data.
        end_date: The end date for historical data.
        strategy_params: Initial strategy parameters.
        optimise: Whether to optimise strategy parameters.
        walk_forward: Whether to use walk-forward validation.
        initial_capital: Starting capital for the backtest.
        transaction_cost_bps: Transaction cost per trade in basis points.
        slippage_bps: Slippage per trade in basis points.
        optimisation_metric: Metric used to rank candidate combinations.
        min_trades: Minimum number of trade events required per candidate.
        execution_price: Execution price mode (``close`` or ``next_open``).

    Returns:
        A tuple containing:
            - Historical data for the selected pair.
            - A string representation of the selected pair.
            - Optimised strategy parameters if optimise is True,
              otherwise the initial strategy parameters.
            - Stitched walk-forward (results, metrics) when optimise and
              walk_forward are True, otherwise None.

    Raises:
        ValueError: If walk-forward optimisation does not have enough data for
            the configured folds.
    """
    ticker1, ticker2 = ticker
    include_open = execution_price == "next_open"
    if include_open:
        data = _cached_load_yfinance_data_two_tickers(
            ticker1, ticker2, start_date, end_date, include_open=True
        )
    else:
        data = _cached_load_yfinance_data_two_tickers(
            ticker1, ticker2, start_date, end_date
        )
    ticker_display = f"{ticker1} vs. {ticker2}"
    if not _has_valid_two_ticker_frame(data, include_open=include_open):
        return data, ticker_display, strategy_params, None

    if optimise and walk_forward:
        segment_size = len(data) // (WALK_FORWARD_FOLDS + 1)
        if segment_size < 2:
            raise ValueError(
                f"Not enough data for {WALK_FORWARD_FOLDS} folds: "
                f"{len(data)} rows, need at least {2 * (WALK_FORWARD_FOLDS + 1)}"
            )
        cointegration_data = data[:segment_size]
        cointegration_context = "initial walk-forward training window"
    elif optimise:
        cointegration_data = get_training_data(data, walk_forward=False)
        cointegration_context = "training split"
    else:
        cointegration_data = data
        cointegration_context = "selected date range"
    _display_cointegration_result(cointegration_data, cointegration_context)

    walk_forward_oos: tuple[pl.DataFrame, dict[str, float]] | None = None
    if optimise and walk_forward:
        strategy_params, oos_results, oos_metrics = (
            _run_walk_forward_optimisation_with_ui(
                data,
                "Pairs Trading",
                strategy_params,
                [ticker1, ticker2],
                initial_capital=initial_capital,
                transaction_cost_bps=transaction_cost_bps,
                slippage_bps=slippage_bps,
                optimisation_metric=optimisation_metric,
                min_trades=min_trades,
                execution_price=execution_price,
            )
        )
        walk_forward_oos = (oos_results, oos_metrics)
    elif optimise:
        strategy_params, _ = _run_optimisation_with_ui(
            data,
            "Pairs Trading",
            strategy_params,
            start_date,
            end_date,
            [ticker1, ticker2],
            walk_forward=False,
            initial_capital=initial_capital,
            transaction_cost_bps=transaction_cost_bps,
            slippage_bps=slippage_bps,
            optimisation_metric=optimisation_metric,
            min_trades=min_trades,
            execution_price=execution_price,
        )

    return data, ticker_display, strategy_params, walk_forward_oos


def prepare_single_ticker_strategy(
    ticker: str,
    start_date: datetime.date,
    end_date: datetime.date,
    strategy_type: str,
    strategy_params: dict[str, Any],
    optimise: bool,
    walk_forward: bool = False,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    *,
    optimisation_metric: str = DEFAULT_OPTIMISATION_METRIC,
    min_trades: int = 0,
    execution_price: str = DEFAULT_EXECUTION_PRICE,
) -> tuple[
    pl.DataFrame,
    str,
    dict[str, Any],
    tuple[pl.DataFrame, dict[str, float]] | None,
]:
    """Prepare a strategy for a single user-selected ticker.

    Load historical data for a single ticker and optimise the strategy
    parameters if requested.

    Args:
        ticker: The ticker symbol.
        start_date: The start date for historical data.
        end_date: The end date for historical data.
        strategy_type: The type of strategy being used.
        strategy_params: Initial strategy parameters.
        optimise: Whether to optimise strategy parameters.
        walk_forward: Whether to use walk-forward validation.
        initial_capital: Starting capital for the backtest.
        transaction_cost_bps: Transaction cost per trade in basis points.
        slippage_bps: Slippage per trade in basis points.
        optimisation_metric: Metric used to rank candidate combinations.
        min_trades: Minimum number of trade events required per candidate.
        execution_price: Execution price mode (``close`` or ``next_open``).

    Returns:
        A tuple containing:
            - Historical data for the selected ticker.
            - The ticker symbol.
            - Optimised strategy parameters if optimise is True,
              otherwise the initial strategy parameters.
            - Stitched walk-forward (results, metrics) when optimise and
              walk_forward are True for a parameterised strategy, else None.
    """
    include_open = execution_price == "next_open"
    if include_open:
        data = _cached_load_yfinance_data_one_ticker(
            ticker, start_date, end_date, include_open=True
        )
    else:
        data = _cached_load_yfinance_data_one_ticker(ticker, start_date, end_date)
    ticker_display = ticker
    walk_forward_oos: tuple[pl.DataFrame, dict[str, float]] | None = None
    if not _has_valid_one_ticker_frame(data, include_open=include_open):
        return data, ticker_display, strategy_params, None

    if optimise and strategy_type != "Buy and Hold":
        if walk_forward:
            strategy_params, oos_results, oos_metrics = (
                _run_walk_forward_optimisation_with_ui(
                    data,
                    strategy_type,
                    strategy_params,
                    ticker,
                    initial_capital=initial_capital,
                    transaction_cost_bps=transaction_cost_bps,
                    slippage_bps=slippage_bps,
                    optimisation_metric=optimisation_metric,
                    min_trades=min_trades,
                    execution_price=execution_price,
                )
            )
            walk_forward_oos = (oos_results, oos_metrics)
        else:
            strategy_params, _ = _run_optimisation_with_ui(
                data,
                strategy_type,
                strategy_params,
                start_date,
                end_date,
                ticker,
                walk_forward=False,
                initial_capital=initial_capital,
                transaction_cost_bps=transaction_cost_bps,
                slippage_bps=slippage_bps,
                optimisation_metric=optimisation_metric,
                min_trades=min_trades,
                execution_price=execution_price,
            )

    return data, ticker_display, strategy_params, walk_forward_oos


def _has_non_local_streamlit_url() -> bool:
    """Return True when Streamlit reports a non-loopback request URL."""
    try:
        context = getattr(st, "context", None)
        url = getattr(context, "url", None) if context is not None else None
    except Exception:  # noqa: BLE001
        return False

    if not isinstance(url, str) or not url.strip():
        return False

    try:
        hostname = urlparse(url).hostname
    except ValueError:
        return False
    if not hostname:
        return False
    normalised_host = hostname.strip().lower()
    if normalised_host in _LOCALHOST_HOSTNAMES:
        return False
    try:
        return not ipaddress.ip_address(normalised_host).is_loopback
    except ValueError:
        return True


def _is_streamlit_cloud() -> bool:
    """Return True when running on Streamlit Cloud or remote multi-user host."""
    if os.environ.get("STREAMLIT_SHARING_MODE") or os.environ.get("STREAMLIT_CLOUD"):
        return True

    cwd = Path.cwd()
    if (
        cwd.is_relative_to(_STREAMLIT_CLOUD_MOUNT_DIR)
        or _STREAMLIT_CLOUD_MOUNT_DIR.exists()
    ):
        return True
    if os.environ.get("HOME") in _STREAMLIT_CLOUD_HOME_DIRS:
        return True
    if _has_non_local_streamlit_url():
        return True
    return not os.access(cwd, os.W_OK)


def _get_strategy_store() -> StrategyStore:
    """Select an in-memory store on Streamlit Cloud or SQLite locally."""
    if _is_streamlit_cloud():
        records = cast(
            list[dict[str, Any]],
            st.session_state.setdefault("strategy_results", []),
        )
        return InMemoryStrategyStore(records)
    return SQLiteStrategyStore()


def _persist_strategy_record(
    strategy_store: StrategyStore,
    record: StrategyRecord,
) -> bool:
    """Persist a strategy record via upsert when supported, else save."""
    upsert = getattr(strategy_store, "upsert", None)
    if callable(upsert):
        return bool(upsert(record))
    return strategy_store.save(record)


def _build_save_key(
    strategy_type: str,
    strategy_params: dict[str, Any],
    tickers: str | list[str],
    start_date: datetime.date,
    end_date: datetime.date,
    optimise: bool,
    walk_forward: bool,
    auto_select_tickers: bool,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    training_start_date: datetime.date | None = None,
    execution_price: str = DEFAULT_EXECUTION_PRICE,
    optimisation_metric: str = DEFAULT_OPTIMISATION_METRIC,
    min_trades: int = 0,
) -> str:
    """Build a canonical deduplication key for Streamlit session reruns."""
    payload = {
        "strategy_type": strategy_type,
        "strategy_params": strategy_params,
        "tickers": tickers,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "training_start_date": (
            training_start_date.isoformat() if training_start_date is not None else None
        ),
        "optimise": optimise,
        "walk_forward": walk_forward,
        "auto_select_tickers": auto_select_tickers,
        "initial_capital": initial_capital,
        "transaction_cost_bps": transaction_cost_bps,
        "slippage_bps": slippage_bps,
        "execution_price": execution_price,
        "optimisation_metric": optimisation_metric,
        "min_trades": min_trades,
    }
    return json.dumps(payload, sort_keys=True, default=str)


def _build_config_key(config: BacktestConfig) -> str:
    """Build a canonical JSON key for caching a BacktestConfig run bundle."""
    serialised_params = {
        key: list(value) if isinstance(value, range) else value
        for key, value in sorted(config.strategy_params.items())
    }
    payload = {
        "ticker": (
            list(config.ticker) if isinstance(config.ticker, tuple) else config.ticker
        ),
        "start_date": config.start_date.isoformat(),
        "end_date": config.end_date.isoformat(),
        "strategy_type": config.strategy_type,
        "auto_select_tickers": config.auto_select_tickers,
        "optimise": config.optimise,
        "walk_forward": config.walk_forward,
        "strategy_params": serialised_params,
        "initial_capital": config.initial_capital,
        "transaction_cost_bps": config.transaction_cost_bps,
        "slippage_bps": config.slippage_bps,
        "benchmark_ticker": _normalise_benchmark_ticker(config.benchmark_ticker),
        "execution_price": config.execution_price,
        "optimisation_metric": config.optimisation_metric,
        "min_trades": config.min_trades,
    }
    return json.dumps(payload, sort_keys=True, default=str)


def _resolve_company_name(ticker: str) -> str:
    """Return the full company name for ticker, falling back to the ticker."""
    company_name = _cached_get_full_company_name(ticker)
    if company_name and company_name.strip():
        return company_name.strip()
    return ticker


def _validate_and_normalise_manual_tickers(
    strategy_type: str,
    ticker: str | tuple[str, str] | None,
) -> str | tuple[str, str]:
    """Validate and normalise user-entered ticker inputs.

    Args:
        strategy_type: Selected strategy name.
        ticker: Raw ticker string or pair tuple from sidebar config.

    Returns:
        Normalised uppercase ticker string or pair of distinct tickers.

    Raises:
        ValueError: If any required ticker is blank or a pair is identical.
    """
    if strategy_type == "Pairs Trading":
        if not isinstance(ticker, tuple) or len(ticker) != 2:
            raise ValueError("Please enter both ticker symbols.")
        ticker1 = ticker[0].strip().upper()
        ticker2 = ticker[1].strip().upper()
        if not ticker1 or not ticker2:
            raise ValueError("Please enter both ticker symbols.")
        if ticker1 == ticker2:
            raise ValueError("Ticker symbols must be different for Pairs Trading.")
        return (ticker1, ticker2)

    normalised = str(ticker or "").strip().upper()
    if not normalised:
        raise ValueError("Please enter a ticker symbol.")
    return normalised


def _build_app_strategy_record(
    strategy_type: str,
    strategy_params: dict[str, Any],
    metrics: dict[str, float],
    tickers: str | list[str],
    backtest_data: pl.DataFrame,
    *,
    optimise: bool,
    walk_forward: bool,
    auto_select_tickers: bool,
    full_data: pl.DataFrame | None = None,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    execution_price: str = DEFAULT_EXECUTION_PRICE,
    optimisation_metric: str = DEFAULT_OPTIMISATION_METRIC,
    min_trades: int = 0,
) -> StrategyRecord:
    """Build a StrategyRecord directly from the exact displayed metrics.

    Preserve non-default trading assumptions and evaluation-mode metadata in
    parameters so Historical Strategy Results accurately labels held-out and
    walk-forward runs and SQLite deduplication keeps distinct modes separate.

    Args:
        strategy_type: Display name of the strategy.
        strategy_params: Resolved strategy parameters.
        metrics: Exact performance metrics displayed to the user.
        tickers: Ticker symbol or list of pair ticker symbols.
        backtest_data: Displayed price data slice with a Date column.
        optimise: Whether parameter optimisation was enabled.
        walk_forward: Whether walk-forward validation was used.
        auto_select_tickers: Whether automatic S&P 500 selection was used.
        full_data: Optional full historical price data used to record the
            training window start date for split evaluations.
        initial_capital: Starting capital for the backtest.
        transaction_cost_bps: Transaction cost per trade in basis points.
        slippage_bps: Slippage per trade in basis points.
        execution_price: Execution price mode (``close`` or ``next_open``).
        optimisation_metric: Metric used during optimisation or selection.
        min_trades: Minimum trade filter used during parameter optimisation.

    Returns:
        A StrategyRecord matching the displayed metrics and run metadata.
    """
    strategy_name = create_strategy(strategy_type, strategy_params).__class__.__name__
    persisted_params = dict(strategy_params)
    if initial_capital != DEFAULT_INITIAL_CAPITAL:
        persisted_params["initial_capital"] = initial_capital
    if transaction_cost_bps != DEFAULT_TRANSACTION_COST_BPS:
        persisted_params["transaction_cost_bps"] = transaction_cost_bps
    if slippage_bps != DEFAULT_SLIPPAGE_BPS:
        persisted_params["slippage_bps"] = slippage_bps
    if execution_price != DEFAULT_EXECUTION_PRICE:
        persisted_params["execution_price"] = execution_price
    default_metric = (
        "Total Return"
        if strategy_type == "Buy and Hold"
        else DEFAULT_OPTIMISATION_METRIC
    )
    if (optimise or auto_select_tickers) and optimisation_metric != default_metric:
        persisted_params["optimisation_metric"] = optimisation_metric
    if optimise and min_trades > 0:
        persisted_params["min_trades"] = min_trades

    if walk_forward and optimise:
        persisted_params["evaluation_mode"] = "walk_forward"
        persisted_params["walk_forward_folds"] = WALK_FORWARD_FOLDS
    elif optimise or auto_select_tickers:
        persisted_params["evaluation_mode"] = "held_out_validation"

    if (
        "evaluation_mode" in persisted_params
        and full_data is not None
        and not full_data.is_empty()
        and "Date" in full_data.columns
    ):
        persisted_params["training_start_date"] = _to_date(
            full_data["Date"][0]
        ).isoformat()

    if auto_select_tickers:
        persisted_params["auto_selected"] = True

    start_date = _to_date(backtest_data["Date"][0])
    end_date = _to_date(backtest_data["Date"][-1])
    sharpe_ratio = float(metrics["Sharpe Ratio"])
    normalised_sharpe = sharpe_ratio if math.isfinite(sharpe_ratio) else None

    return StrategyRecord(
        name=strategy_name,
        parameters=persisted_params,
        total_return=float(metrics["Total Return"]),
        sharpe_ratio=normalised_sharpe,
        max_drawdown=float(metrics["Max Drawdown"]),
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
    )


def _format_historical_sharpe(sharpe_ratio: float | None) -> str:
    """Format a historical Sharpe ratio for display in the results list."""
    if sharpe_ratio is not None and math.isfinite(sharpe_ratio):
        return f"{sharpe_ratio:.2f}"
    return "N/A"


def display_historical_results(
    store: StrategyStore | None = None,
    limit: int | None = HISTORICAL_RESULTS_LIMIT,
) -> None:
    """Display historical strategy results from the active strategy store.

    Args:
        store: Strategy store to read from. Defaults to the environment store.
        limit: Maximum number of recent records to render. Defaults to
            HISTORICAL_RESULTS_LIMIT.
    """
    target_store = store if store is not None else _get_strategy_store()
    strategies = target_store.list_recent(limit=limit)

    if not strategies:
        st.info("No historical strategy results available.")
        return

    if isinstance(target_store, InMemoryStrategyStore):
        st.info(
            """
            **Note about Results History:**
            - Strategy results are saved within your current session
            - Results will be available as long as you keep this tab open
            - Results are reset when you refresh the page or start a new session
            """
        )

    st.header("Historical Strategy Results")
    if limit is not None and len(strategies) == limit:
        st.caption(f"Showing up to the {limit} most recent saved runs.")

    # Display stored strategy records newest first.
    for strategy in strategies:
        ticker_display = (
            " vs. ".join(strategy.tickers)
            if isinstance(strategy.tickers, list)
            else strategy.tickers
        )
        timestamp_display = strategy.date_created.strftime("%Y-%m-%d %H:%M:%S")

        with st.expander(f"{strategy.name} - {ticker_display} - {timestamp_display}"):
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Strategy Details")
                st.write(f"**Strategy Type:** {strategy.name}")
                st.write(f"**Ticker(s):** {ticker_display}")
                st.write(f"**Date Created:** {timestamp_display}")
                st.write(f"**Start Date:** {strategy.start_date}")
                st.write(f"**End Date:** {strategy.end_date}")

                st.subheader("Parameters")
                for key, value in (strategy.parameters or {}).items():
                    st.write(f"**{key}:** {value}")

            with col2:
                st.subheader("Performance Metrics")
                st.write(f"**Total Return:** {strategy.total_return:.2%}")
                st.write(
                    f"**Sharpe Ratio:** "
                    f"{_format_historical_sharpe(strategy.sharpe_ratio)}"
                )
                st.write(f"**Max Drawdown:** {strategy.max_drawdown:.2%}")

            st.write("---")


def _execute_active_config(
    active_config: BacktestConfig,
    config_key: str,
    normalised_ticker: str | tuple[str, str] | None,
) -> _BacktestRunBundle | None:
    """Prepare data, run optimisation/backtest, and return a cacheable bundle."""
    start_date = active_config.start_date
    end_date = active_config.end_date
    strategy_type = active_config.strategy_type
    auto_select_tickers = active_config.auto_select_tickers
    optimise = active_config.optimise
    walk_forward = active_config.walk_forward
    strategy_params = active_config.strategy_params
    initial_capital = active_config.initial_capital
    transaction_cost_bps = active_config.transaction_cost_bps
    slippage_bps = active_config.slippage_bps
    benchmark_ticker = _normalise_benchmark_ticker(active_config.benchmark_ticker)
    execution_price = active_config.execution_price
    optimisation_metric = active_config.optimisation_metric
    min_trades = active_config.min_trades
    include_open = execution_price == "next_open"

    ui_events: list[tuple[str, Any]] = []
    captured_grid_results: list[list[dict[str, Any]]] = []
    captured_benchmark_data: list[pl.DataFrame] = []
    log_token = _ACTIVE_UI_LOG.set(ui_events)
    grid_token = _ACTIVE_GRID_RESULTS_CAPTURE.set(captured_grid_results)
    benchmark_token = _ACTIVE_BENCHMARK_DATA_CAPTURE.set(captured_benchmark_data)
    failed_lookups_token = _ACTIVE_FAILED_COMPANY_LOOKUPS.set(
        _FailedCompanyLookupScope()
    )
    try:
        walk_forward_oos: tuple[pl.DataFrame, dict[str, float]] | None = None
        selection_cutoff_date: datetime.date | None = None

        def _capture_selection_cutoff(cutoff_date: datetime.date) -> None:
            nonlocal selection_cutoff_date
            selection_cutoff_date = cutoff_date

        if strategy_type == "Pairs Trading" and auto_select_tickers:
            data, ticker_display, strategy_params = (
                prepare_pairs_trading_strategy_with_optimisation(
                    start_date,
                    end_date,
                    strategy_params,
                    optimise,
                    walk_forward,
                    initial_capital=initial_capital,
                    transaction_cost_bps=transaction_cost_bps,
                    slippage_bps=slippage_bps,
                    cutoff_callback=_capture_selection_cutoff,
                    optimisation_metric=optimisation_metric,
                    min_trades=min_trades,
                    execution_price=execution_price,
                )
            )
        elif strategy_type == "Pairs Trading":
            pair_tickers = cast(tuple[str, str], normalised_ticker)
            data, ticker_display, strategy_params, walk_forward_oos = (
                prepare_pairs_trading_strategy_without_optimisation(
                    pair_tickers,
                    start_date,
                    end_date,
                    strategy_params,
                    optimise,
                    walk_forward,
                    initial_capital=initial_capital,
                    transaction_cost_bps=transaction_cost_bps,
                    slippage_bps=slippage_bps,
                    optimisation_metric=optimisation_metric,
                    min_trades=min_trades,
                    execution_price=execution_price,
                )
            )
        elif strategy_type == "Buy and Hold" and auto_select_tickers:
            _validate_automatic_selection_mode(walk_forward)
            data, ticker_display, strategy_params = (
                prepare_buy_and_hold_strategy_with_optimisation(
                    start_date,
                    end_date,
                    initial_capital=initial_capital,
                    transaction_cost_bps=transaction_cost_bps,
                    slippage_bps=slippage_bps,
                    cutoff_callback=_capture_selection_cutoff,
                    optimisation_metric=optimisation_metric,
                    execution_price=execution_price,
                )
            )
        elif (
            strategy_type in ["Mean Reversion", "Moving Average Crossover"]
            and auto_select_tickers
        ):
            data, ticker_display, strategy_params = (
                prepare_single_ticker_strategy_with_optimisation(
                    start_date,
                    end_date,
                    strategy_type,
                    strategy_params,
                    optimise,
                    walk_forward,
                    initial_capital=initial_capital,
                    transaction_cost_bps=transaction_cost_bps,
                    slippage_bps=slippage_bps,
                    cutoff_callback=_capture_selection_cutoff,
                    optimisation_metric=optimisation_metric,
                    min_trades=min_trades,
                    execution_price=execution_price,
                )
            )
        else:
            data, ticker_display, strategy_params, walk_forward_oos = (
                prepare_single_ticker_strategy(
                    cast(str, normalised_ticker),
                    start_date,
                    end_date,
                    strategy_type,
                    strategy_params,
                    optimise,
                    walk_forward,
                    initial_capital=initial_capital,
                    transaction_cost_bps=transaction_cost_bps,
                    slippage_bps=slippage_bps,
                    optimisation_metric=optimisation_metric,
                    min_trades=min_trades,
                    execution_price=execution_price,
                )
            )

        tickers: str | list[str] = (
            ticker_display.split(" vs. ")
            if strategy_type == "Pairs Trading"
            else ticker_display
        )

        if data is None or data.is_empty():
            _clear_ticker_download_cache(
                strategy_type,
                tickers,
                start_date,
                end_date,
                include_open=include_open,
            )
            st.write("No data available for the selected ticker and date range")
            return None

        is_valid_data = (
            _has_valid_two_ticker_frame(data, include_open=include_open)
            if strategy_type == "Pairs Trading"
            else _has_valid_one_ticker_frame(data, include_open=include_open)
        )
        if not is_valid_data:
            _clear_ticker_download_cache(
                strategy_type,
                tickers,
                start_date,
                end_date,
                include_open=include_open,
            )
            st.error(
                "Downloaded price data contains missing or invalid dates or "
                "prices. Please try again."
            )
            return None

        use_validation_data = auto_select_tickers or optimise
        walk_forward_results = (
            walk_forward_oos[0] if walk_forward_oos is not None else None
        )
        backtest_data = _get_final_backtest_data(
            data,
            use_validation_data,
            walk_forward=walk_forward,
            walk_forward_results=walk_forward_results,
            selection_cutoff_date=selection_cutoff_date,
        )
        if backtest_data.is_empty():
            _clear_ticker_download_cache(
                strategy_type,
                tickers,
                start_date,
                end_date,
                include_open=include_open,
            )
            st.error(
                "No validation data available for the selected ticker and date range."
            )
            return None

        if strategy_type == "Pairs Trading":
            ticker1, ticker2 = cast(list[str], tickers)
            company_display = (
                f"{_resolve_company_name(ticker1)} vs. {_resolve_company_name(ticker2)}"
            )
        else:
            company_display = _resolve_company_name(ticker_display)

        exec_kwargs: dict[str, Any] = {}
        if execution_price != DEFAULT_EXECUTION_PRICE:
            exec_kwargs["execution_price"] = execution_price

        if walk_forward_oos is not None:
            results, metrics = walk_forward_oos
        elif use_validation_data and strategy_type != "Buy and Hold":
            results, metrics = _cached_evaluate_validation_period(
                data,
                backtest_data,
                strategy_type,
                strategy_params,
                tickers,
                initial_capital=initial_capital,
                transaction_cost_bps=transaction_cost_bps,
                slippage_bps=slippage_bps,
                **exec_kwargs,
            )
        else:
            # Evaluate Buy and Hold validation directly on the held-out slice
            # so entry cost is charged once on day 0 rather than inheriting an
            # open training position with zero validation trades.
            results, metrics = _cached_run_backtest(
                backtest_data,
                strategy_type,
                strategy_params,
                tickers,
                initial_capital=initial_capital,
                transaction_cost_bps=transaction_cost_bps,
                slippage_bps=slippage_bps,
                **exec_kwargs,
            )

        benchmark_full_data = (
            data
            if walk_forward_oos is not None
            or (use_validation_data and strategy_type != "Buy and Hold")
            else None
        )
        if benchmark_ticker == BENCHMARK_TICKER:
            benchmark_metrics, benchmark_warning = _compute_benchmark_comparison(
                results, backtest_data, full_data=benchmark_full_data
            )
        else:
            benchmark_metrics, benchmark_warning = _compute_benchmark_comparison(
                results,
                backtest_data,
                full_data=benchmark_full_data,
                benchmark_ticker=benchmark_ticker,
            )

        benchmark_data = (
            captured_benchmark_data[-1] if captured_benchmark_data else None
        )
        trade_analytics: dict[str, float] | None = (
            calculate_round_trip_trade_analytics(
                results, initial_capital=initial_capital
            )
            if not results.is_empty()
            and {"signal", "equity_curve", "cumulative_returns"}.issubset(
                results.columns
            )
            else None
        )
        grid_results: list[dict[str, Any]] | None = (
            captured_grid_results[-1] if optimise and captured_grid_results else None
        )
        include_initial_period = walk_forward_oos is not None or (
            use_validation_data and strategy_type != "Buy and Hold"
        )
        deflated_sharpe = (
            _compute_deflated_sharpe_from_results(
                results,
                grid_results,
                include_initial_period=include_initial_period,
            )
            if optimise
            else None
        )

        return {
            "config_key": config_key,
            "data": data,
            "backtest_data": backtest_data,
            "ticker_display": ticker_display,
            "tickers": tickers,
            "strategy_params": strategy_params,
            "results": results,
            "metrics": metrics,
            "company_display": company_display,
            "benchmark_ticker": benchmark_ticker,
            "benchmark_data": benchmark_data,
            "benchmark_metrics": benchmark_metrics,
            "benchmark_warning": benchmark_warning,
            "trade_analytics": trade_analytics,
            "grid_results": grid_results,
            "deflated_sharpe": deflated_sharpe,
            "optimisation_metric": optimisation_metric,
            "ui_events": tuple(ui_events),
        }
    finally:
        _ACTIVE_FAILED_COMPANY_LOOKUPS.reset(failed_lookups_token)
        _ACTIVE_BENCHMARK_DATA_CAPTURE.reset(benchmark_token)
        _ACTIVE_GRID_RESULTS_CAPTURE.reset(grid_token)
        _ACTIVE_UI_LOG.reset(log_token)


def main() -> None:
    """Orchestrate the Streamlit backtesting application flow.

    Collect sidebar inputs, run the active configuration when submitted or on
    first load, reuse cached session-state outputs across unrelated sidebar
    toggles, and display performance metrics, charts, and historical runs.
    """
    st.title("Quant Trading Strategy Backtester")

    # Collect sidebar inputs and persist the active submitted configuration.
    current_config, submitted = get_sidebar_inputs()
    active_config = cast(
        BacktestConfig | None, st.session_state.get("active_backtest_config")
    )
    if submitted or active_config is None:
        active_config = current_config
        st.session_state["active_backtest_config"] = active_config
        if submitted:
            st.session_state.pop("cached_backtest_bundle", None)
    elif current_config != active_config:
        st.sidebar.info("Click 'Run Backtest' to apply your updated settings.")

    start_date = active_config.start_date
    end_date = active_config.end_date
    strategy_type = active_config.strategy_type
    auto_select_tickers = active_config.auto_select_tickers
    optimise = active_config.optimise
    walk_forward = active_config.walk_forward
    initial_capital = active_config.initial_capital
    transaction_cost_bps = active_config.transaction_cost_bps
    slippage_bps = active_config.slippage_bps
    execution_price = active_config.execution_price
    optimisation_metric = active_config.optimisation_metric
    min_trades = active_config.min_trades

    if start_date is None or end_date is None:
        st.error("Please select both a start date and an end date.")
        return

    if start_date >= end_date:
        st.error("Start date must be earlier than end date.")
        return

    normalised_ticker: str | tuple[str, str] | None = None
    if not auto_select_tickers:
        try:
            normalised_ticker = _validate_and_normalise_manual_tickers(
                strategy_type, active_config.ticker
            )
        except ValueError as exc:
            st.error(str(exc))
            return

    if not optimise:
        try:
            validate_strategy_params(strategy_type, active_config.strategy_params)
        except ValueError as exc:
            st.error(str(exc))
            return

    active_config_key = _build_config_key(active_config)
    cached_bundle = st.session_state.get("cached_backtest_bundle")
    replayed = False
    if (
        not submitted
        and isinstance(cached_bundle, dict)
        and cached_bundle.get("config_key") == active_config_key
    ):
        bundle = cast(_BacktestRunBundle, cached_bundle)
        _replay_ui_events(bundle["ui_events"])
        replayed = True
    else:
        try:
            computed_bundle = _execute_active_config(
                active_config, active_config_key, normalised_ticker
            )
        except ValueError as exc:
            st.error(str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            st.error(f"Failed to run backtest: {exc}")
            return

        if computed_bundle is None:
            return
        bundle = computed_bundle
        st.session_state["cached_backtest_bundle"] = bundle

    data = bundle["data"]
    backtest_data = bundle["backtest_data"]
    ticker_display = bundle["ticker_display"]
    tickers = bundle["tickers"]
    strategy_params = bundle["strategy_params"]
    results = bundle["results"]
    metrics = bundle["metrics"]
    company_display = bundle["company_display"]
    use_validation_data = auto_select_tickers or optimise

    # Persist fresh executions and skip redundant writes when replaying an
    # unchanged cached bundle across Streamlit reruns.
    strategy_store = _get_strategy_store()
    actual_start_date = _to_date(backtest_data["Date"][0])
    actual_end_date = _to_date(backtest_data["Date"][-1])
    training_start_date = _to_date(data["Date"][0]) if use_validation_data else None
    _save_key = _build_save_key(
        strategy_type,
        strategy_params,
        tickers,
        actual_start_date,
        actual_end_date,
        optimise,
        walk_forward,
        auto_select_tickers,
        initial_capital=initial_capital,
        transaction_cost_bps=transaction_cost_bps,
        slippage_bps=slippage_bps,
        training_start_date=training_start_date,
        execution_price=execution_price,
        optimisation_metric=optimisation_metric,
        min_trades=min_trades,
    )
    if not replayed or st.session_state.get("_last_saved_key") != _save_key:
        record = _build_app_strategy_record(
            strategy_type,
            strategy_params,
            metrics,
            tickers,
            backtest_data,
            optimise=optimise,
            walk_forward=walk_forward,
            auto_select_tickers=auto_select_tickers,
            full_data=data,
            initial_capital=initial_capital,
            transaction_cost_bps=transaction_cost_bps,
            slippage_bps=slippage_bps,
            execution_price=execution_price,
            optimisation_metric=optimisation_metric,
            min_trades=min_trades,
        )
        try:
            _persist_strategy_record(strategy_store, record)
            st.session_state["_last_saved_key"] = _save_key
        except ValueError as exc:
            st.warning(f"Unable to save strategy result: {exc}")

    if use_validation_data and metrics.get("Trade Events", 1.0) == 0:
        st.warning(
            "The selected strategy produced no trades over the displayed "
            "validation period, so risk-adjusted metrics may be undefined."
        )

    display_performance_metrics(metrics, company_display)
    trade_analytics = bundle["trade_analytics"]
    if trade_analytics is not None:
        display_trade_analytics(trade_analytics)
    benchmark_ticker = bundle["benchmark_ticker"]
    benchmark_data = bundle["benchmark_data"]
    _render_benchmark_comparison(
        bundle["benchmark_metrics"],
        bundle["benchmark_warning"],
        benchmark_ticker=benchmark_ticker,
    )
    plot_equity_curve(
        results,
        ticker_display,
        company_display,
        is_pairs=strategy_type == "Pairs Trading",
        benchmark_data=benchmark_data,
        benchmark_ticker=benchmark_ticker,
        initial_capital=initial_capital,
    )
    if not results.is_empty() and {"Date", "equity_curve"}.issubset(results.columns):
        st.subheader("Underwater Drawdown")
        st.plotly_chart(
            plot_underwater_drawdown(
                results,
                initial_capital=initial_capital,
                ticker_label=ticker_display,
            )
        )
    if optimise:
        _render_parameter_sensitivity_diagnostics(
            bundle["grid_results"],
            bundle["deflated_sharpe"],
            strategy_type,
            strategy_params,
            optimisation_metric=bundle.get(
                "optimisation_metric", DEFAULT_OPTIMISATION_METRIC
            ),
        )
    if strategy_type == "Pairs Trading":
        plot_pairs_spread(
            results,
            ticker_display,
            company_display,
            entry_z_score=float(strategy_params.get("entry_z_score", 2.0)),
            exit_z_score=float(strategy_params.get("exit_z_score", 0.5)),
        )
    plot_strategy_returns(results, ticker_display, company_display)
    display_returns_by_month(results)
    display_trade_ledger(results)
    _render_csv_exports(results)

    # Display the raw data from Yahoo Finance for the backtest period
    st.header(f"Raw Data for {company_display}")
    st.dataframe(
        backtest_data.to_pandas(),
        width="stretch",
        hide_index=True,
    )

    # Display historical results
    display_historical_results(store=strategy_store)


if __name__ == "__main__":
    main()
