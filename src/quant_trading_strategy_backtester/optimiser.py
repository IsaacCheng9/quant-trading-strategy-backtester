"""
Contains functions related to optimisation and backtesting for strategy
parameters and ticker pairs.
"""

import datetime
import inspect
import itertools
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import polars as pl

from quant_trading_strategy_backtester import backtester as _backtester
from quant_trading_strategy_backtester.backtester import (
    DEFAULT_EXECUTION_PRICE as DEFAULT_EXECUTION_PRICE,
)
from quant_trading_strategy_backtester.backtester import (
    DEFAULT_OPTIMISATION_METRIC as DEFAULT_OPTIMISATION_METRIC,
)
from quant_trading_strategy_backtester.backtester import (
    EXECUTION_PRICE_MODES as EXECUTION_PRICE_MODES,
)
from quant_trading_strategy_backtester.backtester import (
    OPTIMISATION_METRICS as OPTIMISATION_METRICS,
)
from quant_trading_strategy_backtester.backtester import (
    Backtester,
    freeze_post_bankruptcy_results,
    simulate_pairs_positions,
    simulate_single_asset_positions,
)
from quant_trading_strategy_backtester.backtester import (
    validate_execution_price as validate_execution_price,
)
from quant_trading_strategy_backtester.backtester import (
    validate_optimisation_options as validate_optimisation_options,
)

if TYPE_CHECKING:
    from quant_trading_strategy_backtester.backtester import (
        PrecomputedPairsAssetReturns,
        PrecomputedSingleAssetReturns,
    )
from quant_trading_strategy_backtester.cointegration import (
    COINTEGRATION_P_VALUE_THRESHOLD,
    evaluate_cointegration,
)
from quant_trading_strategy_backtester.data import (
    _batch_open_column_name,
    extract_pair_close_data,
    extract_ticker_close_data,
    get_top_sp500_companies,
    is_same_company,
    load_yfinance_data_many_tickers,
)
from quant_trading_strategy_backtester.data import (
    load_yfinance_data_one_ticker as load_yfinance_data_one_ticker,
)
from quant_trading_strategy_backtester.strategies.base import (
    TRADING_STRATEGIES,
    BaseStrategy,
)
from quant_trading_strategy_backtester.strategies.buy_and_hold import BuyAndHoldStrategy
from quant_trading_strategy_backtester.strategies.mean_reversion import (
    MeanReversionIndicatorCache,
    MeanReversionStrategy,
)
from quant_trading_strategy_backtester.strategies.moving_average_crossover import (
    MovingAverageCrossoverStrategy,
    MovingAverageIndicatorCache,
)
from quant_trading_strategy_backtester.strategies.pairs_trading import (
    PairsIndicatorCache,
    PairsTradingStrategy,
)
from quant_trading_strategy_backtester.strategy_params import (
    is_valid_strategy_params,
    validate_strategy_params,
)
from quant_trading_strategy_backtester.utils import (
    DEFAULT_INITIAL_CAPITAL,
    DEFAULT_SLIPPAGE_BPS,
    DEFAULT_TRANSACTION_COST_BPS,
    NUM_TOP_COMPANIES_ONE_TICKER,
)

TRAIN_RATIO = 0.7
WALK_FORWARD_FOLDS = 5
MIN_CANDIDATE_TRAIN_ROWS = 2
MIN_CANDIDATE_VALIDATION_ROWS = 1
MIN_CANDIDATE_HISTORY_FRACTION = 0.5


class _MinTradesNotMetError(ValueError):
    """Signal that no candidate met the minimum trade requirement."""


def _supports_keyword_arg(func: Callable[..., Any], keyword: str) -> bool:
    """Return True when ``func`` accepts the named keyword argument."""
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False
    if keyword in params:
        return params[keyword].kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    return any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values())


def _meets_min_trades(metrics: Mapping[str, float], min_trades: int) -> bool:
    """Return True when candidate metrics satisfy the minimum trade count."""
    if min_trades <= 0:
        return True
    trade_events = metrics.get("Trade Events")
    if trade_events is None or not math.isfinite(trade_events):
        return False
    return trade_events >= min_trades


def _build_grid_result_row(
    params: Mapping[str, Any],
    metrics: Mapping[str, float],
    optimisation_metric: str = DEFAULT_OPTIMISATION_METRIC,
) -> dict[str, Any]:
    """Build one grid-search record with parameters and ranking metrics."""
    row: dict[str, Any] = {
        **params,
        "Total Return": float(metrics.get("Total Return", float("nan"))),
        "Sharpe Ratio": float(metrics.get("Sharpe Ratio", float("nan"))),
    }
    if optimisation_metric not in row:
        row[optimisation_metric] = float(metrics.get(optimisation_metric, float("nan")))
    return row


ProgressCallback = Callable[[int, int, str], None]
StatusCallback = Callable[[str], None]
CutoffCallback = Callable[[datetime.date], None]
GridResultsCallback = Callable[[list[dict[str, Any]]], None]


@dataclass(frozen=True)
class PortfolioPosition:
    """Represent a portfolio's closing position at a fold boundary.

    Attributes:
        signal: Directional position signal (-1.0, 0.0, or 1.0).
        leg_1_weight: Optional entry-locked weight for asset 1 in pairs
            trading.
        leg_2_weight: Optional entry-locked weight for asset 2 in pairs
            trading.
        effective_weight: Optional drifted end-of-fold weight for single-asset
            positions. Defaults to ``signal`` when omitted.
        effective_leg_1_weight: Optional drifted end-of-fold weight for asset 1
            in pairs trading. Defaults to ``leg_1_weight`` when omitted.
        effective_leg_2_weight: Optional drifted end-of-fold weight for asset 2
            in pairs trading. Defaults to ``leg_2_weight`` when omitted.
    """

    signal: float
    leg_1_weight: float | None = None
    leg_2_weight: float | None = None
    effective_weight: float | None = None
    effective_leg_1_weight: float | None = None
    effective_leg_2_weight: float | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.signal):
            raise ValueError("PortfolioPosition signal must be finite")
        if (self.leg_1_weight is None) != (self.leg_2_weight is None):
            raise ValueError(
                "PortfolioPosition leg_1_weight and leg_2_weight must both be "
                "set or both be None"
            )
        if self.leg_1_weight is not None and not math.isfinite(self.leg_1_weight):
            raise ValueError("PortfolioPosition leg_1_weight must be finite")
        if self.leg_2_weight is not None and not math.isfinite(self.leg_2_weight):
            raise ValueError("PortfolioPosition leg_2_weight must be finite")
        if (self.effective_leg_1_weight is None) != (
            self.effective_leg_2_weight is None
        ):
            raise ValueError(
                "PortfolioPosition effective_leg_1_weight and "
                "effective_leg_2_weight must both be set or both be None"
            )
        if self.effective_weight is not None and not math.isfinite(
            self.effective_weight
        ):
            raise ValueError("PortfolioPosition effective_weight must be finite")
        if self.effective_leg_1_weight is not None and not math.isfinite(
            self.effective_leg_1_weight
        ):
            raise ValueError("PortfolioPosition effective_leg_1_weight must be finite")
        if self.effective_leg_2_weight is not None and not math.isfinite(
            self.effective_leg_2_weight
        ):
            raise ValueError("PortfolioPosition effective_leg_2_weight must be finite")

        if self.leg_1_weight is not None and self.leg_2_weight is not None:
            if self.effective_weight is not None:
                raise ValueError(
                    "Pairs PortfolioPosition cannot set single-asset effective_weight"
                )
            if self.effective_leg_1_weight is None:
                object.__setattr__(
                    self, "effective_leg_1_weight", float(self.leg_1_weight)
                )
                object.__setattr__(
                    self, "effective_leg_2_weight", float(self.leg_2_weight)
                )
        else:
            if self.effective_leg_1_weight is not None:
                raise ValueError(
                    "Single-asset PortfolioPosition cannot set "
                    "effective_leg_1_weight or effective_leg_2_weight"
                )
            if self.effective_weight is None:
                object.__setattr__(self, "effective_weight", float(self.signal))


def _position_is_active(position: PortfolioPosition) -> bool:
    """Return True when a carried position holds non-zero exposure."""
    return any(
        value is not None and value != 0.0
        for value in (
            position.signal,
            position.effective_weight,
            position.leg_1_weight,
            position.leg_2_weight,
            position.effective_leg_1_weight,
            position.effective_leg_2_weight,
        )
    )


def _split_data(
    data: pl.DataFrame, train_ratio: float = TRAIN_RATIO
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Split a DataFrame into training and test sets by row count.

    Args:
        data: The full dataset to split.
        train_ratio: Fraction of rows to use for training (default 0.7).

    Returns:
        A tuple of (train_data, test_data).
    """
    split_idx = int(len(data) * train_ratio)
    return data[:split_idx], data[split_idx:]


def _valid_price_expr(column: str) -> pl.Expr:
    """Return a boolean expression matching non-null, non-NaN close prices."""
    return pl.col(column).is_not_null() & pl.col(column).cast(pl.Float64).is_not_nan()


def _batch_calendar_frame(
    batch_data: pl.DataFrame | None,
    candidate_tickers: Sequence[str],
    *,
    include_open: bool = False,
) -> pl.DataFrame | None:
    """Return a single-column Date frame for active rows in a batched table."""
    if batch_data is None or batch_data.is_empty() or "Date" not in batch_data.columns:
        return None

    available_columns = set(batch_data.columns)
    normalised_columns = list(
        dict.fromkeys(
            cleaned
            for ticker in candidate_tickers
            if (cleaned := ticker.strip().upper()) in available_columns
            and (
                not include_open
                or _batch_open_column_name(cleaned) in available_columns
            )
        )
    )
    if not normalised_columns:
        return None

    if include_open:
        has_any_price = pl.any_horizontal(
            [
                _valid_price_expr(column)
                & _valid_price_expr(_batch_open_column_name(column))
                for column in normalised_columns
            ]
        )
    else:
        has_any_price = pl.any_horizontal(
            [_valid_price_expr(column) for column in normalised_columns]
        )
    active_dates = batch_data.filter(
        pl.col("Date").is_not_null() & has_any_price
    ).select(["Date"])
    return active_dates if not active_dates.is_empty() else None


def _batch_pair_calendar_frame(
    batch_data: pl.DataFrame | None,
    ticker_pairs: Sequence[tuple[str, str]],
    *,
    include_open: bool = False,
) -> pl.DataFrame | None:
    """Return a single-column Date frame for rows valid for any candidate pair.

    Filter ``batch_data`` to rows where ``Date`` is non-null and at least one
    candidate pair ``(ticker1, ticker2)`` has both normalised close columns
    (and open columns when ``include_open`` is True) present and
    non-null/non-NaN on the same row.

    Args:
        batch_data: Wide batched price table containing ``Date`` and
            per-ticker close (and optional open) columns, or None.
        ticker_pairs: Candidate ``(ticker1, ticker2)`` pairs.
        include_open: If True, also require valid ``Open__<TICKER>`` columns
            for both legs of a pair on each active row.

    Returns:
        A single-column ``Date`` DataFrame of active pair rows, or None when
        no candidate pair has valid simultaneous prices.
    """
    if batch_data is None or batch_data.is_empty() or "Date" not in batch_data.columns:
        return None

    available_columns = set(batch_data.columns)
    valid_pairs = list(
        dict.fromkeys(
            (col1, col2)
            for ticker1, ticker2 in ticker_pairs
            if (col1 := ticker1.strip().upper()) in available_columns
            and (col2 := ticker2.strip().upper()) in available_columns
            and col1 != col2
            and (
                not include_open
                or (
                    _batch_open_column_name(col1) in available_columns
                    and _batch_open_column_name(col2) in available_columns
                )
            )
        )
    )
    if not valid_pairs:
        return None

    pair_columns = list(
        dict.fromkeys(column for pair in valid_pairs for column in pair)
    )
    if include_open:
        valid_exprs = {
            column: (
                _valid_price_expr(column)
                & _valid_price_expr(_batch_open_column_name(column))
            )
            for column in pair_columns
        }
    else:
        valid_exprs = {column: _valid_price_expr(column) for column in pair_columns}
    has_any_pair = pl.any_horizontal(
        [valid_exprs[col1] & valid_exprs[col2] for col1, col2 in valid_pairs]
    )
    active_dates = batch_data.filter(
        pl.col("Date").is_not_null() & has_any_pair
    ).select(["Date"])
    return active_dates if not active_dates.is_empty() else None


@dataclass(frozen=True)
class _SharedCalendarSplit:
    """Store one shared calendar cutoff and scaled candidate row minimums."""

    cutoff_date: datetime.date
    min_train_rows: int
    min_test_rows: int


def _shared_calendar_split(
    frames: Sequence[pl.DataFrame],
    train_ratio: float = TRAIN_RATIO,
    min_train_rows: int = MIN_CANDIDATE_TRAIN_ROWS,
    min_test_rows: int = MIN_CANDIDATE_VALIDATION_ROWS,
    min_history_fraction: float = MIN_CANDIDATE_HISTORY_FRACTION,
) -> _SharedCalendarSplit | None:
    """Compute one shared calendar cutoff and scaled minimum row counts.

    Build the sorted unique union of available trading dates across all
    candidate DataFrames and take the date at ``int(n * train_ratio)`` as the
    first validation date so every candidate trains strictly before the cutoff
    and validates on or after it. Scale candidate minimum training and
    validation row counts to ``min_history_fraction`` of the shared calendar
    splits so recent listings with only a handful of observations cannot
    compete against full-history candidates.

    Args:
        frames: Candidate DataFrames containing a ``Date`` column.
        train_ratio: Fraction of union calendar dates assigned to training.
        min_train_rows: Minimum training dates required in the union calendar.
        min_test_rows: Minimum validation dates required in the union calendar.
        min_history_fraction: Minimum fraction of shared training and
            validation calendar dates each candidate must cover.

    Returns:
        A ``_SharedCalendarSplit`` with the first validation date (inclusive)
        and scaled minimum row counts, or None if the union calendar cannot
        satisfy the minimum train and validation date counts.
    """
    date_series_list = [
        frame.select(pl.col("Date").dt.date().alias("Date"))
        .drop_nulls()
        .get_column("Date")
        for frame in frames
        if not frame.is_empty() and "Date" in frame.columns
    ]
    if not date_series_list:
        return None

    calendar_dates = pl.concat(date_series_list).unique().sort()
    n_dates = len(calendar_dates)
    shared_train_rows = int(n_dates * train_ratio)
    shared_val_rows = n_dates - shared_train_rows
    if shared_train_rows < min_train_rows or shared_val_rows < min_test_rows:
        return None

    required_train_rows = max(
        min_train_rows,
        math.ceil(shared_train_rows * min_history_fraction),
    )
    val_floor = max(min_test_rows, 2) if shared_val_rows >= 2 else min_test_rows
    required_val_rows = max(
        val_floor,
        math.ceil(shared_val_rows * min_history_fraction),
    )
    return _SharedCalendarSplit(
        cutoff_date=cast(datetime.date, calendar_dates[shared_train_rows]),
        min_train_rows=required_train_rows,
        min_test_rows=required_val_rows,
    )


def split_data_by_cutoff_date(
    data: pl.DataFrame,
    cutoff_date: datetime.date,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split a DataFrame into training and validation sets at a cutoff date.

    Assign rows with ``Date < cutoff_date`` to training and rows with
    ``Date >= cutoff_date`` to validation, matching ``_split_data_by_cutoff``
    so callers evaluate the exact held-out period used during multi-candidate
    selection. Handles both ``pl.Date`` and ``pl.Datetime`` ``Date`` columns.

    Args:
        data: Historical price DataFrame containing a ``Date`` column.
        cutoff_date: First validation date (inclusive).

    Returns:
        A tuple of ``(train_data, validation_data)``.

    Raises:
        ValueError: If ``data`` does not contain a ``Date`` column.
    """
    if "Date" not in data.columns:
        raise ValueError("DataFrame must contain a 'Date' column")
    if data.is_empty():
        return data.clone(), data.clone()

    cutoff = (
        cutoff_date.date()
        if isinstance(cutoff_date, datetime.datetime)
        else cutoff_date
    )
    date_expr = pl.col("Date").dt.date()
    train_data = data.filter(date_expr < cutoff)
    validation_data = data.filter(date_expr >= cutoff)
    return train_data, validation_data


def _split_data_by_cutoff(
    data: pl.DataFrame,
    calendar_split: _SharedCalendarSplit | None,
) -> tuple[pl.DataFrame, pl.DataFrame] | None:
    """Split a candidate DataFrame around a shared calendar cutoff.

    Args:
        data: Candidate price DataFrame containing a ``Date`` column.
        calendar_split: Shared calendar cutoff and scaled minimum row counts.
            Training uses rows strictly earlier than ``cutoff_date``;
            validation uses rows on or after ``cutoff_date``.

    Returns:
        A tuple of ``(train_data, test_data)``, or None when the candidate
        lacks enough training or validation rows.
    """
    if calendar_split is None or data.is_empty() or "Date" not in data.columns:
        return None

    train_data, test_data = split_data_by_cutoff_date(data, calendar_split.cutoff_date)
    if (
        len(train_data) < calendar_split.min_train_rows
        or len(test_data) < calendar_split.min_test_rows
    ):
        return None

    return train_data, test_data


def get_validation_data(
    data: pl.DataFrame,
    walk_forward: bool = False,
    n_folds: int = WALK_FORWARD_FOLDS,
    cutoff_date: datetime.date | None = None,
) -> pl.DataFrame:
    """Return the held-out data used for final validation display.

    Args:
        data: Historical price data.
        walk_forward: Whether the optimisation used walk-forward validation.
        n_folds: Number of walk-forward test folds.
        cutoff_date: Optional first validation date (inclusive) from
            multi-candidate selection. When set and ``walk_forward`` is False,
            split by date via ``split_data_by_cutoff_date``.

    Returns:
        The test split for standard optimisation, or the final test fold
        (including any trailing remainder rows) for walk-forward optimisation.
    """
    if walk_forward:
        segment_size = len(data) // (n_folds + 1)
        if segment_size < 2:
            raise ValueError(
                f"Not enough data for {n_folds} folds: "
                f"{len(data)} rows, need at least {2 * (n_folds + 1)}"
            )
        return data[segment_size * n_folds :]

    if cutoff_date is not None:
        _, test_data = split_data_by_cutoff_date(data, cutoff_date)
        return test_data

    _, test_data = _split_data(data)
    return test_data


def get_walk_forward_oos_data(
    data: pl.DataFrame, n_folds: int = WALK_FORWARD_FOLDS
) -> pl.DataFrame:
    """Return the combined out-of-sample rows across walk-forward folds.

    Args:
        data: Historical price data.
        n_folds: Number of walk-forward test folds.

    Returns:
        All rows evaluated out of sample across the walk-forward folds,
        including any trailing remainder rows assigned to the final fold.

    Raises:
        ValueError: If there are too few rows for the requested folds.
    """
    segment_size = len(data) // (n_folds + 1)
    if segment_size < 2:
        raise ValueError(
            f"Not enough data for {n_folds} folds: "
            f"{len(data)} rows, need at least {2 * (n_folds + 1)}"
        )
    return data[segment_size:]


def get_training_data(
    data: pl.DataFrame,
    walk_forward: bool = False,
    n_folds: int = WALK_FORWARD_FOLDS,
    cutoff_date: datetime.date | None = None,
) -> pl.DataFrame:
    """Return the training data used for ticker or parameter optimisation.

    Args:
        data: Historical price data.
        walk_forward: Whether the optimisation used walk-forward validation.
        n_folds: Number of walk-forward test folds.
        cutoff_date: Optional first validation date (inclusive) from
            multi-candidate selection. When set and ``walk_forward`` is False,
            split by date via ``split_data_by_cutoff_date``.

    Returns:
        The standard training split, or the final walk-forward training
        context.
    """
    if walk_forward:
        segment_size = len(data) // (n_folds + 1)
        if segment_size < 2:
            raise ValueError(
                f"Not enough data for {n_folds} folds: "
                f"{len(data)} rows, need at least {2 * (n_folds + 1)}"
            )
        return data[: segment_size * n_folds]

    if cutoff_date is not None:
        train_data, _ = split_data_by_cutoff_date(data, cutoff_date)
        return train_data

    train_data, _ = _split_data(data)
    return train_data


class _SeededStatefulStrategy(BaseStrategy):
    """Wrap a stateful strategy to seed initial state at a row index."""

    def __init__(
        self,
        strategy: MeanReversionStrategy | PairsTradingStrategy,
        initial_state: Any,
        state_start_index: int,
    ) -> None:
        super().__init__(strategy.get_parameters())
        self._strategy = strategy
        self._initial_state = initial_state
        self._state_start_index = state_start_index

    def generate_signals(self, data: pl.DataFrame) -> pl.DataFrame:
        """Generate signals with seeded state at ``state_start_index``."""
        return self._strategy.generate_signals(
            data,
            initial_state=self._initial_state,
            state_start_index=self._state_start_index,
        )


_NAN_ROW_KEY = object()
_STRUCT_ROW_KEY = object()
_SEQ_ROW_KEY = object()


def _normalise_key_value(value: Any) -> Any:
    """Return a canonical, hashable representation of a Polars cell value."""
    if isinstance(value, float):
        if math.isnan(value):
            return _NAN_ROW_KEY
        return 0.0 if value == 0.0 else value
    if isinstance(value, dict):
        return (
            _STRUCT_ROW_KEY,
            tuple(
                (key, _normalise_key_value(item)) for key, item in sorted(value.items())
            ),
        )
    if isinstance(value, (list, tuple)):
        return (_SEQ_ROW_KEY, tuple(_normalise_key_value(item) for item in value))
    return value


def _normalise_row_key(row: tuple[Any, ...]) -> tuple[Any, ...]:
    """Return a hashable row key handling NaN, -0.0, and nested values."""
    return tuple(_normalise_key_value(value) for value in row)


def _finest_time_unit(
    left_unit: str | None, right_unit: str | None
) -> Literal["ms", "us", "ns"]:
    """Return the finest Polars time unit shared by two temporal dtypes."""
    if left_unit == "ns" or right_unit == "ns":
        return "ns"
    if left_unit == "us" or right_unit == "us":
        return "us"
    return "ms"


def _normalise_dtype_expr(
    expr: pl.Expr,
    ctx_dtype: pl.DataType | pl.datatypes.DataTypeClass,
    val_dtype: pl.DataType | pl.datatypes.DataTypeClass,
) -> tuple[pl.Expr, pl.Expr, bool]:
    """Build matching Polars expressions for temporal and nested dtypes.

    Convert temporal leaves (``Datetime``, ``Date``, ``Time``, ``Duration``)
    to physical integers (or timezone-awareness-tagged strings when naive and
    aware ``Datetime`` columns are compared) recursively through ``Struct``,
    ``List``, and ``Array`` containers so ``iter_rows()`` preserves full
    nanosecond and DST fold precision.

    Args:
        expr: Base Polars expression (column or nested field/element).
        ctx_dtype: Data type in ``context_frame``.
        val_dtype: Data type in ``validation_data``.

    Returns:
        Tuple of ``(ctx_expr, val_expr, changed)`` where ``changed`` indicates
        whether either expression transformed a temporal leaf.
    """
    if isinstance(ctx_dtype, pl.Datetime) and isinstance(val_dtype, pl.Datetime):
        common_unit = _finest_time_unit(ctx_dtype.time_unit, val_dtype.time_unit)
        ctx_phys = expr.dt.cast_time_unit(common_unit).to_physical()
        val_phys = expr.dt.cast_time_unit(common_unit).to_physical()
        if (ctx_dtype.time_zone is None) == (val_dtype.time_zone is None):
            return ctx_phys, val_phys, True
        ctx_tag = "naive:" if ctx_dtype.time_zone is None else "aware:"
        val_tag = "naive:" if val_dtype.time_zone is None else "aware:"
        return (
            pl.lit(ctx_tag) + ctx_phys.cast(pl.String),
            pl.lit(val_tag) + val_phys.cast(pl.String),
            True,
        )
    if (ctx_dtype == pl.Date and val_dtype == pl.Date) or (
        ctx_dtype == pl.Time and val_dtype == pl.Time
    ):
        phys = expr.to_physical()
        return phys, phys, True
    if isinstance(ctx_dtype, pl.Duration) and isinstance(val_dtype, pl.Duration):
        common_unit = _finest_time_unit(ctx_dtype.time_unit, val_dtype.time_unit)
        phys = expr.cast(pl.Duration(common_unit)).to_physical()
        return phys, phys, True
    if isinstance(ctx_dtype, pl.Struct) and isinstance(val_dtype, pl.Struct):
        ctx_fields = {field.name: field.dtype for field in ctx_dtype.fields}
        val_fields = {field.name: field.dtype for field in val_dtype.fields}
        if ctx_fields and ctx_fields.keys() == val_fields.keys():
            ctx_struct_fields: list[pl.Expr] = []
            val_struct_fields: list[pl.Expr] = []
            any_changed = False
            for field_name, ctx_field_dtype in ctx_fields.items():
                field_ctx, field_val, field_changed = _normalise_dtype_expr(
                    expr.struct.field(field_name),
                    ctx_field_dtype,
                    val_fields[field_name],
                )
                ctx_struct_fields.append(field_ctx.alias(field_name))
                val_struct_fields.append(field_val.alias(field_name))
                any_changed = any_changed or field_changed
            if any_changed:
                ctx_struct = (
                    pl.when(expr.is_null())
                    .then(pl.lit(None))
                    .otherwise(pl.struct(ctx_struct_fields))
                )
                val_struct = (
                    pl.when(expr.is_null())
                    .then(pl.lit(None))
                    .otherwise(pl.struct(val_struct_fields))
                )
                return ctx_struct, val_struct, True
    if isinstance(ctx_dtype, (pl.List, pl.Array)) and isinstance(
        val_dtype, (pl.List, pl.Array)
    ):
        inner_ctx, inner_val, inner_changed = _normalise_dtype_expr(
            pl.element(),
            cast(pl.DataType, ctx_dtype.inner),
            cast(pl.DataType, val_dtype.inner),
        )
        if inner_changed:
            ctx_eval = (
                expr.list.eval(inner_ctx)
                if isinstance(ctx_dtype, pl.List)
                else expr.arr.eval(inner_ctx)
            )
            val_eval = (
                expr.list.eval(inner_val)
                if isinstance(val_dtype, pl.List)
                else expr.arr.eval(inner_val)
            )
            return ctx_eval, val_eval, True

    return expr, expr, False


def _prepare_matching_frames(
    context_frame: pl.DataFrame,
    validation_data: pl.DataFrame,
    shared_cols: list[str],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Project shared columns with physical integers for temporal types.

    Converting Polars temporal columns (including those nested inside
    ``Struct``, ``List``, and ``Array`` columns) to physical integers avoids
    Python ``datetime`` truncation of nanoseconds and DST fold collisions in
    ``iter_rows()``, while aligning compatible time units across both the
    suffix fast path and fallback subsequence matching.

    Args:
        context_frame: Context DataFrame to project.
        validation_data: Validation DataFrame to project.
        shared_cols: Shared column names present in both DataFrames.

    Returns:
        Tuple of ``(prepared_context, prepared_validation)`` projected to
        ``shared_cols``.
    """
    ctx_exprs: list[pl.Expr] = []
    val_exprs: list[pl.Expr] = []

    for col in shared_cols:
        ctx_expr, val_expr, changed = _normalise_dtype_expr(
            pl.col(col),
            context_frame.schema[col],
            validation_data.schema[col],
        )
        ctx_exprs.append(ctx_expr.alias(col) if changed else ctx_expr)
        val_exprs.append(val_expr.alias(col) if changed else val_expr)

    return context_frame.select(ctx_exprs), validation_data.select(val_exprs)


def _resolve_validation_row_indices(
    context_frame: pl.DataFrame, validation_data: pl.DataFrame
) -> list[int]:
    """Resolve exact 0-based row indices in context_frame for validation_data.

    Match on all shared columns between ``validation_data`` and
    ``context_frame``. Prefer the trailing suffix fast path, then fall back to
    right-to-left subsequence matching so duplicate rows at a training and
    validation boundary resolve to the later validation occurrence rather than
    an earlier training row. If only a subset of validation rows appears in
    ``context_frame``, match each existing row once without duplicating
    indices.

    Args:
        context_frame: Context DataFrame containing at least one column shared
            with ``validation_data``.
        validation_data: Validation rows to locate within ``context_frame``.

    Returns:
        Sorted ascending 0-based row indices into ``context_frame``.

    Raises:
        ValueError: If no row in ``context_frame`` matches ``validation_data``.
    """
    shared_cols = [
        col for col in validation_data.columns if col in context_frame.columns
    ]
    if not shared_cols or context_frame.is_empty() or validation_data.is_empty():
        raise ValueError("Validation dates produced no backtest results")

    prepared_context, prepared_validation = _prepare_matching_frames(
        context_frame, validation_data, shared_cols
    )

    if prepared_context.height >= prepared_validation.height:
        context_tail = prepared_context.tail(prepared_validation.height)
        if context_tail.schema == prepared_validation.schema and context_tail.equals(
            prepared_validation
        ):
            start_idx = prepared_context.height - prepared_validation.height
            return list(range(start_idx, prepared_context.height))

    context_keys = [_normalise_row_key(row) for row in prepared_context.iter_rows()]
    val_keys = [_normalise_row_key(row) for row in prepared_validation.iter_rows()]

    val_idx = len(val_keys) - 1
    matched_reversed: list[int] = []
    for ctx_idx in range(len(context_keys) - 1, -1, -1):
        if context_keys[ctx_idx] == val_keys[val_idx]:
            matched_reversed.append(ctx_idx)
            val_idx -= 1
            if val_idx < 0:
                matched_reversed.reverse()
                return matched_reversed

    indices_by_key: dict[tuple[Any, ...], list[int]] = {}
    for ctx_idx, key in enumerate(context_keys):
        indices_by_key.setdefault(key, []).append(ctx_idx)

    partial_matches: list[int] = []
    upper_bound = len(context_keys)
    for key in reversed(val_keys):
        candidates = indices_by_key.get(key)
        if not candidates:
            continue
        chosen_pos = next(
            (
                pos
                for pos in range(len(candidates) - 1, -1, -1)
                if candidates[pos] < upper_bound
            ),
            len(candidates) - 1,
        )
        chosen_idx = candidates.pop(chosen_pos)
        partial_matches.append(chosen_idx)
        if chosen_idx < upper_bound:
            upper_bound = chosen_idx

    if not partial_matches:
        raise ValueError("Validation dates produced no backtest results")

    partial_matches.sort()
    return partial_matches


def _run_seeded_stateful_backtest(
    context_data: pl.DataFrame,
    state_start_index: int,
    strategy_type: str,
    strategy_params: dict[str, Any],
    tickers: str | list[str],
    prior_position: PortfolioPosition,
    initial_capital: float,
    transaction_cost_bps: float,
    slippage_bps: float,
    *,
    execution_price: str = DEFAULT_EXECUTION_PRICE,
) -> pl.DataFrame:
    """Run a stateful strategy over context_data seeded at validation start."""
    validate_execution_price(execution_price)
    if strategy_type == "Pairs Trading":
        if prior_position.leg_1_weight is None or prior_position.leg_2_weight is None:
            raise ValueError(
                "Pairs fold transition requires leg_1_weight and leg_2_weight "
                "on prior_position"
            )
        strategy: MeanReversionStrategy | PairsTradingStrategy = PairsTradingStrategy(
            strategy_params
        )
        initial_state: Any = (
            prior_position.signal,
            prior_position.leg_1_weight,
            prior_position.leg_2_weight,
        )
    else:
        if (
            prior_position.leg_1_weight is not None
            or prior_position.leg_2_weight is not None
        ):
            raise ValueError(
                "Single-asset fold transition cannot accept leg_1_weight or "
                "leg_2_weight on prior_position"
            )
        strategy = MeanReversionStrategy(strategy_params)
        initial_state = prior_position.signal

    # In next_open mode, bar state_start_index executes the signal decided on
    # Close_{state_start_index - 1}, so seed state one bar earlier.
    effective_state_start = (
        max(state_start_index - 1, 0)
        if execution_price == "next_open"
        else state_start_index
    )
    seeded_strategy = _SeededStatefulStrategy(
        strategy,
        initial_state=initial_state,
        state_start_index=effective_state_start,
    )
    bt_kwargs: dict[str, Any] = {
        "initial_capital": initial_capital,
        "transaction_cost_bps": transaction_cost_bps,
        "slippage_bps": slippage_bps,
        "tickers": tickers,
    }
    if execution_price != DEFAULT_EXECUTION_PRICE:
        bt_kwargs["execution_price"] = execution_price
    backtester = Backtester(context_data, seeded_strategy, **bt_kwargs)
    return backtester.run(freeze_post_bankruptcy=False)


def _gather_non_contiguous_validation_results(
    contiguous_frozen: pl.DataFrame,
    relative_indices: list[int],
    initial_capital: float,
) -> pl.DataFrame:
    """Gather non-contiguous validation rows while preserving omitted wipeouts.

    Args:
        contiguous_frozen: Contiguous validation span already frozen for
            post-bankruptcy activity.
        relative_indices: Sorted 0-based indices into ``contiguous_frozen``.
        initial_capital: Starting capital for cumulative validation metrics.

    Returns:
        Gathered validation results with recomputed cumulative columns and
        preserved bankruptcy attribution if an omitted bar hit zero equity.
    """
    gathered = contiguous_frozen[relative_indices]
    contiguous_cum = contiguous_frozen["cumulative_returns"].cast(pl.Float64).to_list()
    first_dead_rel_idx = next(
        (
            idx
            for idx, value in enumerate(contiguous_cum)
            if value is not None and math.isfinite(value) and value <= 0.0
        ),
        None,
    )

    if first_dead_rel_idx is not None and first_dead_rel_idx not in relative_indices:
        first_dead_pos = next(
            (
                pos
                for pos, rel_idx in enumerate(relative_indices)
                if rel_idx > first_dead_rel_idx
            ),
            None,
        )
        if first_dead_pos is not None:
            # Carry the omitted wipeout bar's return, cost, turnover,
            # open-phase return, and signal attribution onto the first
            # gathered post-bankruptcy row while keeping exposures frozen.
            attribution_cols = (
                "gross_strategy_returns",
                "transaction_costs",
                "strategy_returns",
                "trade_turnover",
                "pair_turnover",
                "open_pre_trade_returns",
                "open_exit_returns",
                "open_post_trade_returns",
            )
            updates: list[pl.Series] = []
            for col in attribution_cols:
                if col not in gathered.columns:
                    continue
                values = gathered[col].cast(pl.Float64).to_list()
                values[first_dead_pos] = contiguous_frozen[col].cast(pl.Float64)[
                    first_dead_rel_idx
                ]
                updates.append(pl.Series(col, values, dtype=pl.Float64))
            omitted_flags = [False] * gathered.height
            omitted_flags[first_dead_pos] = True
            updates.append(
                pl.Series(
                    "_omitted_bankruptcy_attribution",
                    omitted_flags,
                    dtype=pl.Boolean,
                )
            )
            omitted_signals: list[float | None] = [None] * gathered.height
            if "signal" in contiguous_frozen.columns:
                raw_omitted_signal = contiguous_frozen["signal"].cast(pl.Float64)[
                    first_dead_rel_idx
                ]
                if raw_omitted_signal is not None and math.isfinite(
                    float(raw_omitted_signal)
                ):
                    omitted_signals[first_dead_pos] = float(raw_omitted_signal)
            updates.append(
                pl.Series(
                    "_omitted_bankruptcy_signal",
                    omitted_signals,
                    dtype=pl.Float64,
                )
            )
            gathered = gathered.with_columns(updates)

    return _reset_cumulative_result_columns(gathered, initial_capital)


def evaluate_validation_period(
    context_data: pl.DataFrame,
    validation_data: pl.DataFrame,
    strategy_type: str,
    strategy_params: dict[str, Any],
    tickers: str | list[str],
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    prior_position: PortfolioPosition | None = None,
    *,
    execution_price: str = DEFAULT_EXECUTION_PRICE,
) -> tuple[pl.DataFrame, dict[str, float]]:
    """Evaluate validation rows while preserving prior strategy state.

    Run the strategy over all data available through the validation period,
    retain only validation dates, optionally seed stateful strategies and
    reconcile row 0 against the prior fold's closing position so boundary
    signals, returns, turnover, and costs reflect actual portfolio carry, and
    reset cumulative metrics at the validation boundary.

    Args:
        context_data: Price data through the end of the validation period.
        validation_data: Exact rows to score as out of sample.
        strategy_type: The type of strategy to evaluate.
        strategy_params: Scalar parameters for the selected strategy.
        tickers: The ticker or tickers used in the backtest.
        initial_capital: Capital used to reset the validation equity curve.
        transaction_cost_bps: Transaction cost per trade in basis points.
        slippage_bps: Slippage per trade in basis points.
        prior_position: Optional closing position carried from the preceding
            walk-forward fold. When provided, stateful strategies are seeded
            from this position at the start of the validation slice and row
            0's overnight gross return, position/leg weight changes, turnover,
            and transaction costs are reconciled from it.
        execution_price: Execution price mode (``close`` or ``next_open``).

    Returns:
        Validation-period results and performance metrics.

    Raises:
        ValueError: If validation data is empty, produces no result rows,
            uses an unsupported execution price, or lacks columns required for
            fold-transition reconciliation.
    """
    validate_execution_price(execution_price)
    if validation_data.is_empty():
        raise ValueError("Validation data must not be empty")

    # Resolve validation row indices once against context_data so extra columns
    # such as Volume disambiguate duplicate dates before strategy outputs drop
    # them.
    selected_indices = _resolve_validation_row_indices(context_data, validation_data)

    if prior_position is not None and strategy_type in (
        "Mean Reversion",
        "Pairs Trading",
    ):
        context_results = _run_seeded_stateful_backtest(
            context_data,
            selected_indices[0],
            strategy_type,
            strategy_params,
            tickers,
            prior_position,
            initial_capital=initial_capital,
            transaction_cost_bps=transaction_cost_bps,
            slippage_bps=slippage_bps,
            execution_price=execution_price,
        )
    else:
        run_kwargs: dict[str, Any] = {
            "initial_capital": initial_capital,
            "transaction_cost_bps": transaction_cost_bps,
            "slippage_bps": slippage_bps,
            "freeze_post_bankruptcy": False,
        }
        if execution_price != DEFAULT_EXECUTION_PRICE:
            run_kwargs["execution_price"] = execution_price
        context_results, _ = run_backtest(
            context_data,
            strategy_type,
            strategy_params,
            tickers,
            **run_kwargs,
        )

    if context_results.height != context_data.height:
        selected_indices = _resolve_validation_row_indices(
            context_results, validation_data
        )

    reconcile_start = selected_indices[0]
    reconcile_end = selected_indices[-1] + 1
    contiguous_slice = context_results.slice(
        reconcile_start, reconcile_end - reconcile_start
    )
    if prior_position is not None:
        # Replay fixed-share accounting over the contiguous interval from the
        # seeded boundary through the final selected row before gathering
        # validation rows so intervening trades are never dropped.
        contiguous_results = _reconcile_fold_transition(
            contiguous_slice,
            prior_position,
            transaction_cost_bps=transaction_cost_bps,
            slippage_bps=slippage_bps,
            execution_price=execution_price,
            has_prior_context=reconcile_start > 0,
        )
    else:
        contiguous_results = _normalise_transition_column_dtypes(contiguous_slice)

    # Establish solvency and post-bankruptcy freezes across the full contiguous
    # validation interval before gathering non-contiguous rows so an omitted
    # wipeout bar cannot resurrect the portfolio.
    contiguous_frozen = _reset_cumulative_result_columns(
        contiguous_results,
        initial_capital,
    )
    relative_indices = [idx - reconcile_start for idx in selected_indices]
    if relative_indices == list(range(contiguous_frozen.height)):
        validation_results = contiguous_frozen
    else:
        validation_results = _gather_non_contiguous_validation_results(
            contiguous_frozen,
            relative_indices,
            initial_capital,
        )

    strategy = create_strategy(strategy_type, strategy_params)
    bt_kwargs: dict[str, Any] = {
        "initial_capital": initial_capital,
        "transaction_cost_bps": transaction_cost_bps,
        "slippage_bps": slippage_bps,
        "tickers": tickers,
    }
    if execution_price != DEFAULT_EXECUTION_PRICE:
        bt_kwargs["execution_price"] = execution_price
    backtester = Backtester(validation_data, strategy, **bt_kwargs)
    backtester.results = validation_results
    has_carried_next_open_return = (
        execution_price == "next_open"
        and prior_position is not None
        and _position_is_active(prior_position)
    )
    include_initial_period = (selected_indices[0] > 0) or has_carried_next_open_return
    metrics = backtester.get_performance_metrics(
        include_initial_period=include_initial_period
    )
    if metrics is None:
        raise ValueError("Validation period produced no performance metrics")

    return validation_results, metrics


def _finite_float(value: Any) -> float:
    """Return value as a finite float, falling back to 0.0."""
    if value is None:
        return 0.0

    numeric = float(value)
    return numeric if math.isfinite(numeric) else 0.0


def _extract_closing_position(results: pl.DataFrame) -> PortfolioPosition:
    """Extract the closing portfolio position from the final result row.

    Args:
        results: Non-empty backtest results DataFrame.

    Returns:
        The closing signal, optional pairs target leg weights, and drifted
        effective weights.

    Raises:
        ValueError: If results is empty or lacks a signal column.
    """
    if results.is_empty():
        raise ValueError("Cannot extract closing position from empty results")
    if "signal" not in results.columns:
        raise ValueError("Backtest results must contain a 'signal' column")

    signal = _finite_float(results["signal"][-1])
    if "leg_1_weight" in results.columns and "leg_2_weight" in results.columns:
        leg_1_weight = _finite_float(results["leg_1_weight"][-1])
        leg_2_weight = _finite_float(results["leg_2_weight"][-1])
        has_effective_legs = (
            "effective_leg_1_weight" in results.columns
            and "effective_leg_2_weight" in results.columns
        )
        effective_leg_1_weight = (
            _finite_float(results["effective_leg_1_weight"][-1])
            if has_effective_legs
            else leg_1_weight
        )
        effective_leg_2_weight = (
            _finite_float(results["effective_leg_2_weight"][-1])
            if has_effective_legs
            else leg_2_weight
        )
        return PortfolioPosition(
            signal=signal,
            leg_1_weight=leg_1_weight,
            leg_2_weight=leg_2_weight,
            effective_leg_1_weight=effective_leg_1_weight,
            effective_leg_2_weight=effective_leg_2_weight,
        )

    effective_weight = (
        _finite_float(results["effective_weight"][-1])
        if "effective_weight" in results.columns
        else signal
    )
    return PortfolioPosition(signal=signal, effective_weight=effective_weight)


def _normalise_transition_column_dtypes(results: pl.DataFrame) -> pl.DataFrame:
    """Cast fold-transition numeric columns to Float64 for uniform schemas."""
    transition_columns = (
        "gross_strategy_returns",
        "position_change",
        "leg_1_weight_change",
        "leg_2_weight_change",
        "trade_turnover",
        "pair_turnover",
        "transaction_costs",
        "strategy_returns",
        "effective_weight",
        "effective_leg_1_weight",
        "effective_leg_2_weight",
        "net_exposure",
        "gross_exposure",
        "open_pre_trade_returns",
        "open_exit_returns",
        "open_post_trade_returns",
    )
    casts = [
        pl.col(column).cast(pl.Float64)
        for column in transition_columns
        if column in results.columns and results.schema[column] != pl.Float64
    ]
    if not casts:
        return results
    return results.with_columns(casts)


def _reconcile_fold_transition(
    validation_results: pl.DataFrame,
    prior_position: PortfolioPosition,
    transaction_cost_bps: float,
    slippage_bps: float,
    *,
    execution_price: str = DEFAULT_EXECUTION_PRICE,
    has_prior_context: bool = True,
) -> pl.DataFrame:
    """Reconcile validation results against the prior fold's drifted position.

    Reconcile row 0's target signal and leg-weight changes against
    ``prior_position``, then replay fixed-share accounting across the
    validation slice from the prior fold's drifted effective weights so
    carried positions continue seamlessly without a phantom boundary rebalance
    and subsequent exits or flips unwind the true drifted weights. Under
    ``next_open`` when ``has_prior_context`` is False (validation starts at
    context row 0 with no prior-bar close decision), carry ``prior_position``
    unchanged across bar 0 and apply bar 0's close decision at ``Open_1``.

    Args:
        validation_results: Validation-period backtest results.
        prior_position: Actual closing position from the preceding fold.
        transaction_cost_bps: Transaction cost per trade in basis points.
        slippage_bps: Slippage per trade in basis points.
        execution_price: Execution price mode (``close`` or ``next_open``).
        has_prior_context: Whether a preceding context bar exists before
            validation row 0.

    Returns:
        Validation results reconciled with Float64 dtypes preserved.

    Raises:
        ValueError: If required columns or pairs leg weights are missing.
    """
    validate_execution_price(execution_price)
    cost_rate = (transaction_cost_bps + slippage_bps) / 10_000
    is_pairs = (
        "leg_1_weight" in validation_results.columns
        and "leg_2_weight" in validation_results.columns
    )

    if is_pairs:
        if (
            prior_position.leg_1_weight is None
            or prior_position.leg_2_weight is None
            or prior_position.effective_leg_1_weight is None
            or prior_position.effective_leg_2_weight is None
        ):
            raise ValueError(
                "Pairs fold transition requires leg_1_weight and leg_2_weight "
                "on prior_position"
            )
        required_columns = {
            "signal",
            "leg_1_weight",
            "leg_2_weight",
            "asset_1_returns",
            "asset_2_returns",
            "gross_strategy_returns",
            "position_change",
            "leg_1_weight_change",
            "leg_2_weight_change",
            "trade_turnover",
            "transaction_costs",
            "strategy_returns",
        }
        if execution_price == "next_open":
            required_columns.update(
                {
                    "overnight_1_returns",
                    "overnight_2_returns",
                    "intraday_1_returns",
                    "intraday_2_returns",
                }
            )
        missing_columns = required_columns - set(validation_results.columns)
        if missing_columns:
            raise ValueError(
                "Pairs validation results missing required columns for fold "
                f"transition: {sorted(missing_columns)}"
            )

        signals_list = validation_results["signal"].cast(pl.Float64).to_list()
        pos_changes = validation_results["position_change"].cast(pl.Float64).to_list()
        leg_1_weights = validation_results["leg_1_weight"].cast(pl.Float64).to_list()
        leg_2_weights = validation_results["leg_2_weight"].cast(pl.Float64).to_list()
        leg_1_changes = (
            validation_results["leg_1_weight_change"].cast(pl.Float64).to_list()
        )
        leg_2_changes = (
            validation_results["leg_2_weight_change"].cast(pl.Float64).to_list()
        )

        if execution_price == "next_open" and not has_prior_context:
            signals_list[0] = prior_position.signal
            leg_1_weights[0] = prior_position.leg_1_weight
            leg_2_weights[0] = prior_position.leg_2_weight
            pos_changes[0] = 0.0
            leg_1_changes[0] = 0.0
            leg_2_changes[0] = 0.0
            if (
                len(signals_list) >= 2
                and leg_1_weights[1] is not None
                and leg_2_weights[1] is not None
            ):
                pos_changes[1] = _finite_float(signals_list[1]) - prior_position.signal
                leg_1_changes[1] = (
                    _finite_float(leg_1_weights[1]) - prior_position.leg_1_weight
                )
                leg_2_changes[1] = (
                    _finite_float(leg_2_weights[1]) - prior_position.leg_2_weight
                )
        else:
            pos_changes[0] = _finite_float(signals_list[0]) - prior_position.signal
            leg_1_changes[0] = (
                _finite_float(leg_1_weights[0]) - prior_position.leg_1_weight
            )
            leg_2_changes[0] = (
                _finite_float(leg_2_weights[0]) - prior_position.leg_2_weight
            )

        if execution_price == "next_open":
            pairs_accounting = _backtester.simulate_pairs_next_open_positions(
                leg_1_weights,
                leg_2_weights,
                leg_1_changes,
                leg_2_changes,
                validation_results["overnight_1_returns"].cast(pl.Float64).to_list(),
                validation_results["overnight_2_returns"].cast(pl.Float64).to_list(),
                validation_results["intraday_1_returns"].cast(pl.Float64).to_list(),
                validation_results["intraday_2_returns"].cast(pl.Float64).to_list(),
                cost_rate,
                close_1_returns=(
                    validation_results["asset_1_returns"].cast(pl.Float64).to_list()
                ),
                close_2_returns=(
                    validation_results["asset_2_returns"].cast(pl.Float64).to_list()
                ),
                initial_effective_weights=(
                    prior_position.effective_leg_1_weight,
                    prior_position.effective_leg_2_weight,
                ),
                signals_already_shifted=True,
                freeze_post_bankruptcy=False,
            )
        else:
            asset_1_rets = (
                validation_results["asset_1_returns"].cast(pl.Float64).to_list()
            )
            asset_2_rets = (
                validation_results["asset_2_returns"].cast(pl.Float64).to_list()
            )
            pairs_accounting = simulate_pairs_positions(
                leg_1_weights,
                leg_2_weights,
                leg_1_changes,
                leg_2_changes,
                asset_1_rets,
                asset_2_rets,
                cost_rate,
                initial_effective_weights=(
                    prior_position.effective_leg_1_weight,
                    prior_position.effective_leg_2_weight,
                ),
                freeze_post_bankruptcy=False,
            )

        updates: list[pl.Series] = [
            pl.Series(
                "gross_strategy_returns",
                pairs_accounting.gross_strategy_returns,
                dtype=pl.Float64,
            ),
            pl.Series("position_change", pos_changes, dtype=pl.Float64),
            pl.Series("leg_1_weight_change", leg_1_changes, dtype=pl.Float64),
            pl.Series("leg_2_weight_change", leg_2_changes, dtype=pl.Float64),
            pl.Series(
                "trade_turnover",
                pairs_accounting.trade_turnover,
                dtype=pl.Float64,
            ),
            pl.Series(
                "transaction_costs",
                pairs_accounting.transaction_costs,
                dtype=pl.Float64,
            ),
            pl.Series(
                "strategy_returns",
                pairs_accounting.strategy_returns,
                dtype=pl.Float64,
            ),
        ]
        if execution_price == "next_open" and not has_prior_context:
            updates.extend(
                [
                    pl.Series("signal", signals_list, dtype=pl.Float64),
                    pl.Series("leg_1_weight", leg_1_weights, dtype=pl.Float64),
                    pl.Series("leg_2_weight", leg_2_weights, dtype=pl.Float64),
                ]
            )
        if "pair_turnover" in validation_results.columns:
            updates.append(
                pl.Series(
                    "pair_turnover",
                    pairs_accounting.trade_turnover,
                    dtype=pl.Float64,
                )
            )
        if "effective_leg_1_weight" in validation_results.columns:
            updates.append(
                pl.Series(
                    "effective_leg_1_weight",
                    pairs_accounting.effective_leg_1_weight,
                    dtype=pl.Float64,
                )
            )
        if "effective_leg_2_weight" in validation_results.columns:
            updates.append(
                pl.Series(
                    "effective_leg_2_weight",
                    pairs_accounting.effective_leg_2_weight,
                    dtype=pl.Float64,
                )
            )
        if "net_exposure" in validation_results.columns:
            updates.append(
                pl.Series(
                    "net_exposure",
                    pairs_accounting.net_exposure,
                    dtype=pl.Float64,
                )
            )
        if "gross_exposure" in validation_results.columns:
            updates.append(
                pl.Series(
                    "gross_exposure",
                    pairs_accounting.gross_exposure,
                    dtype=pl.Float64,
                )
            )
        if (
            execution_price == "next_open"
            and pairs_accounting.open_pre_trade_returns is not None
            and pairs_accounting.open_exit_returns is not None
            and pairs_accounting.open_post_trade_returns is not None
        ):
            updates.extend(
                [
                    pl.Series(
                        "open_pre_trade_returns",
                        pairs_accounting.open_pre_trade_returns,
                        dtype=pl.Float64,
                    ),
                    pl.Series(
                        "open_exit_returns",
                        pairs_accounting.open_exit_returns,
                        dtype=pl.Float64,
                    ),
                    pl.Series(
                        "open_post_trade_returns",
                        pairs_accounting.open_post_trade_returns,
                        dtype=pl.Float64,
                    ),
                ]
            )
        return validation_results.with_columns(updates)

    if (
        prior_position.leg_1_weight is not None
        or prior_position.leg_2_weight is not None
    ):
        raise ValueError(
            "Single-asset fold transition cannot accept leg_1_weight or "
            "leg_2_weight on prior_position"
        )
    required_columns = {
        "signal",
        "asset_returns",
        "gross_strategy_returns",
        "position_change",
        "trade_turnover",
        "transaction_costs",
        "strategy_returns",
    }
    if execution_price == "next_open":
        required_columns.update({"overnight_returns", "intraday_returns"})
    missing_columns = required_columns - set(validation_results.columns)
    if missing_columns:
        raise ValueError(
            "Validation results missing required columns for fold "
            f"transition: {sorted(missing_columns)}"
        )

    signals_list = validation_results["signal"].cast(pl.Float64).to_list()
    pos_changes = validation_results["position_change"].cast(pl.Float64).to_list()

    if execution_price == "next_open" and not has_prior_context:
        signals_list[0] = prior_position.signal
        pos_changes[0] = 0.0
        if len(signals_list) >= 2 and signals_list[1] is not None:
            pos_changes[1] = _finite_float(signals_list[1]) - prior_position.signal
    else:
        pos_changes[0] = _finite_float(signals_list[0]) - prior_position.signal

    prior_effective_weight = (
        prior_position.effective_weight
        if prior_position.effective_weight is not None
        else prior_position.signal
    )
    if execution_price == "next_open":
        single_accounting = _backtester.simulate_single_asset_next_open_positions(
            signals_list,
            pos_changes,
            validation_results["overnight_returns"].cast(pl.Float64).to_list(),
            validation_results["intraday_returns"].cast(pl.Float64).to_list(),
            cost_rate,
            close_returns=(
                validation_results["asset_returns"].cast(pl.Float64).to_list()
            ),
            initial_effective_weight=prior_effective_weight,
            signals_already_shifted=True,
            freeze_post_bankruptcy=False,
        )
    else:
        asset_rets = validation_results["asset_returns"].cast(pl.Float64).to_list()
        single_accounting = simulate_single_asset_positions(
            signals_list,
            pos_changes,
            asset_rets,
            cost_rate,
            initial_effective_weight=prior_effective_weight,
            freeze_post_bankruptcy=False,
        )

    single_updates: list[pl.Series] = [
        pl.Series(
            "gross_strategy_returns",
            single_accounting.gross_strategy_returns,
            dtype=pl.Float64,
        ),
        pl.Series("position_change", pos_changes, dtype=pl.Float64),
        pl.Series(
            "trade_turnover",
            single_accounting.trade_turnover,
            dtype=pl.Float64,
        ),
        pl.Series(
            "transaction_costs",
            single_accounting.transaction_costs,
            dtype=pl.Float64,
        ),
        pl.Series(
            "strategy_returns",
            single_accounting.strategy_returns,
            dtype=pl.Float64,
        ),
    ]
    if execution_price == "next_open" and not has_prior_context:
        single_updates.append(pl.Series("signal", signals_list, dtype=pl.Float64))
    if "effective_weight" in validation_results.columns:
        single_updates.append(
            pl.Series(
                "effective_weight",
                single_accounting.effective_weight,
                dtype=pl.Float64,
            )
        )
    if "net_exposure" in validation_results.columns:
        single_updates.append(
            pl.Series(
                "net_exposure",
                single_accounting.net_exposure,
                dtype=pl.Float64,
            )
        )
    if "gross_exposure" in validation_results.columns:
        single_updates.append(
            pl.Series(
                "gross_exposure",
                single_accounting.gross_exposure,
                dtype=pl.Float64,
            )
        )
    if (
        execution_price == "next_open"
        and single_accounting.open_pre_trade_returns is not None
        and single_accounting.open_exit_returns is not None
        and single_accounting.open_post_trade_returns is not None
    ):
        single_updates.extend(
            [
                pl.Series(
                    "open_pre_trade_returns",
                    single_accounting.open_pre_trade_returns,
                    dtype=pl.Float64,
                ),
                pl.Series(
                    "open_exit_returns",
                    single_accounting.open_exit_returns,
                    dtype=pl.Float64,
                ),
                pl.Series(
                    "open_post_trade_returns",
                    single_accounting.open_post_trade_returns,
                    dtype=pl.Float64,
                ),
            ]
        )
    return validation_results.with_columns(single_updates)


def _reset_cumulative_result_columns(
    results: pl.DataFrame, initial_capital: float
) -> pl.DataFrame:
    """Reset cumulative returns and costs and freeze post-bankruptcy activity."""
    return freeze_post_bankruptcy_results(results, initial_capital)


def _optimisation_score(
    metrics: dict[str, float], metric_name: str = "Sharpe Ratio"
) -> float | None:
    """Return a finite optimisation score, or None for invalid metrics."""
    score = metrics.get(metric_name)
    if score is None or not math.isfinite(score):
        return None

    return score


def _optimisation_rank_key(
    metrics: dict[str, float], metric_name: str = "Sharpe Ratio"
) -> tuple[int, float] | None:
    """Return a rank key ordering solvent runs strictly above bankrupt ones.

    Args:
        metrics: Performance metrics dictionary for one candidate backtest.
        metric_name: Primary ranking metric name.

    Returns:
        A ``(solvency_tier, score)`` tuple where solvent candidates have tier
        ``1`` and bankrupt candidates have tier ``0``, or ``None`` when a
        solvent candidate lacks a finite score.
    """
    total_return = metrics.get("Total Return")
    is_bankrupt = (
        total_return is not None
        and math.isfinite(total_return)
        and total_return <= -1.0
    )
    score = _optimisation_score(metrics, metric_name)
    if not is_bankrupt:
        return (1, score) if score is not None else None

    return (0, score if score is not None else float("-inf"))


def _can_use_cached_grid_search(
    strategy_type: str,
    data: pl.DataFrame,
    execution_price: str = DEFAULT_EXECUTION_PRICE,
) -> bool:
    """Return whether grid search can use the cached indicator fast path.

    Falls back to ``run_backtest`` whenever tests monkeypatch ``run_backtest``,
    ``Backtester``, or ``create_strategy``, when ``execution_price`` is not
    ``close``, or when ``data`` is empty.
    """
    return (
        execution_price == DEFAULT_EXECUTION_PRICE
        and not data.is_empty()
        and run_backtest is _DEFAULT_RUN_BACKTEST
        and Backtester is _DEFAULT_BACKTESTER
        and create_strategy is _DEFAULT_CREATE_STRATEGY
        and strategy_type
        in (
            "Moving Average Crossover",
            "Mean Reversion",
            "Pairs Trading",
        )
    )


def _validate_trading_assumptions(
    initial_capital: float,
    transaction_cost_bps: float,
    slippage_bps: float,
) -> None:
    """Validate capital and cost assumptions identically to ``Backtester``."""
    if not math.isfinite(initial_capital) or initial_capital <= 0:
        raise ValueError("initial_capital must be finite and greater than 0")
    if not math.isfinite(transaction_cost_bps) or transaction_cost_bps < 0:
        raise ValueError("transaction_cost_bps must be finite and non-negative")
    if not math.isfinite(slippage_bps) or slippage_bps < 0:
        raise ValueError("slippage_bps must be finite and non-negative")


class _CachedGridEvaluator:
    """Evaluate grid-search parameter combinations with cached indicators."""

    def __init__(
        self,
        strategy_type: str,
        cost_rate: float,
        *,
        ma_cache: MovingAverageIndicatorCache | None = None,
        mr_cache: MeanReversionIndicatorCache | None = None,
        pairs_cache: PairsIndicatorCache | None = None,
        single_returns: "PrecomputedSingleAssetReturns | None" = None,
        pairs_returns: "PrecomputedPairsAssetReturns | None" = None,
    ) -> None:
        self.strategy_type = strategy_type
        self.cost_rate = cost_rate
        self.ma_cache = ma_cache
        self.mr_cache = mr_cache
        self.pairs_cache = pairs_cache
        self.single_returns = single_returns
        self.pairs_returns = pairs_returns

    @classmethod
    def build(
        cls,
        data: pl.DataFrame,
        strategy_type: str,
        param_combinations: Sequence[Mapping[str, Any]],
        *,
        initial_capital: float,
        transaction_cost_bps: float,
        slippage_bps: float,
        execution_price: str = DEFAULT_EXECUTION_PRICE,
    ) -> "_CachedGridEvaluator | None":
        """Build a cached evaluator, or return None to fall back to uncached.

        Args:
            data: Price DataFrame covering all rows to evaluate.
            strategy_type: Strategy name.
            param_combinations: Valid scalar parameter combinations.
            initial_capital: Starting capital for validation parity.
            transaction_cost_bps: Transaction cost in basis points.
            slippage_bps: Slippage in basis points.
            execution_price: Execution price mode (``close`` or ``next_open``).

        Returns:
            A configured ``_CachedGridEvaluator``, or None when uncached
            execution should be used instead.

        Raises:
            ValueError: If trading assumptions, chronological ``Date`` order,
                or required pair columns are invalid.
        """
        if not _can_use_cached_grid_search(
            strategy_type, data, execution_price=execution_price
        ):
            return None

        _validate_trading_assumptions(
            initial_capital, transaction_cost_bps, slippage_bps
        )
        if "Date" not in data.columns:
            return None
        if not data["Date"].is_sorted():
            raise ValueError(
                "'Date' column must be sorted in ascending chronological order"
            )

        cost_rate = (transaction_cost_bps + slippage_bps) / 10_000

        if strategy_type == "Moving Average Crossover":
            if "Close" not in data.columns:
                return None
            windows = [
                int(params[key])
                for params in param_combinations
                for key in ("short_window", "long_window")
            ]
            return cls(
                strategy_type,
                cost_rate,
                ma_cache=MovingAverageCrossoverStrategy.precompute_indicators(
                    data, windows
                ),
                single_returns=_backtester.precompute_single_asset_returns(data),
            )

        if strategy_type == "Mean Reversion":
            if "Close" not in data.columns:
                return None
            windows = [int(params["window"]) for params in param_combinations]
            return cls(
                strategy_type,
                cost_rate,
                mr_cache=MeanReversionStrategy.precompute_indicators(data, windows),
                single_returns=_backtester.precompute_single_asset_returns(data),
            )

        if strategy_type == "Pairs Trading":
            if "Close_1" not in data.columns or "Close_2" not in data.columns:
                raise ValueError("Data must contain 'Close_1' and 'Close_2' columns")
            windows = [int(params["window"]) for params in param_combinations]
            return cls(
                strategy_type,
                cost_rate,
                pairs_cache=PairsTradingStrategy.precompute_indicators(data, windows),
                pairs_returns=_backtester.precompute_pairs_asset_returns(data),
            )

        return None

    def is_long_only_solvent(self, *, end: int | None = None) -> bool | None:
        """Pre-check binary long-only solvency once per grid or fold."""
        if (
            self.strategy_type == "Moving Average Crossover"
            and self.single_returns is not None
        ):
            return self.single_returns.is_long_only_solvent(self.cost_rate, end=end)
        return None

    def score(
        self,
        params: dict[str, Any],
        *,
        end: int | None = None,
        long_only_solvent: bool | None = None,
        optimisation_metric: str = DEFAULT_OPTIMISATION_METRIC,
    ) -> dict[str, float]:
        """Score one parameter combination for the requested objective."""
        if (
            self.strategy_type == "Moving Average Crossover"
            and self.ma_cache is not None
            and self.single_returns is not None
        ):
            strategy = MovingAverageCrossoverStrategy(params)
            signals, pos_changes = strategy.generate_signals_from_cache(
                self.ma_cache, end=end
            )
            return _backtester.score_binary_long_only_signals(
                signals,
                pos_changes,
                self.single_returns,
                self.cost_rate,
                end=end,
                long_only_solvent=long_only_solvent,
                optimisation_metric=optimisation_metric,
            )

        if (
            self.strategy_type == "Mean Reversion"
            and self.mr_cache is not None
            and self.single_returns is not None
        ):
            strategy = MeanReversionStrategy(params)
            signals, pos_changes = strategy.generate_signals_from_cache(
                self.mr_cache, end=end
            )
            return _backtester.score_single_asset_signals(
                signals,
                pos_changes,
                self.single_returns,
                self.cost_rate,
                end=end,
                optimisation_metric=optimisation_metric,
            )

        if (
            self.strategy_type == "Pairs Trading"
            and self.pairs_cache is not None
            and self.pairs_returns is not None
        ):
            strategy = PairsTradingStrategy(params)
            _, w1, w2, dw1, dw2 = strategy.generate_signals_from_cache(
                self.pairs_cache, end=end
            )
            return _backtester.score_pairs_signals(
                w1,
                w2,
                dw1,
                dw2,
                self.pairs_returns,
                self.cost_rate,
                end=end,
                optimisation_metric=optimisation_metric,
            )

        raise ValueError(f"Unsupported cached strategy type: {self.strategy_type}")


def _optimise_strategy_params_for_ranking(
    data: pl.DataFrame,
    strategy_type: str,
    parameter_ranges: dict[str, range | list[int | float]],
    tickers: str | list[str],
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    grid_results_callback: GridResultsCallback | None = None,
    *,
    optimisation_metric: str = DEFAULT_OPTIMISATION_METRIC,
    min_trades: int = 0,
    execution_price: str = DEFAULT_EXECUTION_PRICE,
) -> tuple[dict[str, int | float], dict[str, float]]:
    """Run grid search returning winning params and lightweight ranking metrics."""
    validate_optimisation_options(optimisation_metric, min_trades)
    validate_execution_price(execution_price)
    if optimise_strategy_params is not _DEFAULT_OPTIMISE_STRATEGY_PARAMS:
        extra_kwargs: dict[str, Any] = {}
        if grid_results_callback is not None:
            extra_kwargs["grid_results_callback"] = grid_results_callback
        if optimisation_metric != DEFAULT_OPTIMISATION_METRIC:
            extra_kwargs["optimisation_metric"] = optimisation_metric
        if min_trades != 0:
            extra_kwargs["min_trades"] = min_trades
        if execution_price != DEFAULT_EXECUTION_PRICE:
            extra_kwargs["execution_price"] = execution_price
        return optimise_strategy_params(
            data,
            strategy_type,
            parameter_ranges,
            tickers,
            initial_capital=initial_capital,
            transaction_cost_bps=transaction_cost_bps,
            slippage_bps=slippage_bps,
            **extra_kwargs,
        )

    param_combinations = _valid_parameter_combinations(strategy_type, parameter_ranges)
    if not param_combinations:
        raise ValueError(f"No valid parameter combinations for {strategy_type}")

    evaluator = _CachedGridEvaluator.build(
        data,
        strategy_type,
        param_combinations,
        initial_capital=initial_capital,
        transaction_cost_bps=transaction_cost_bps,
        slippage_bps=slippage_bps,
        execution_price=execution_price,
    )
    if evaluator is None:
        return optimise_strategy_params(
            data,
            strategy_type,
            parameter_ranges,
            tickers,
            initial_capital=initial_capital,
            transaction_cost_bps=transaction_cost_bps,
            slippage_bps=slippage_bps,
            grid_results_callback=grid_results_callback,
            optimisation_metric=optimisation_metric,
            min_trades=min_trades,
            execution_price=execution_price,
        )

    long_only_solvent = evaluator.is_long_only_solvent()
    best_params: dict[str, int | float] | None = None
    best_metrics: dict[str, float] | None = None
    best_rank: tuple[int, float] | None = None
    qualified_candidates = 0
    grid_results: list[dict[str, Any]] | None = (
        [] if grid_results_callback is not None else None
    )

    for current_params in param_combinations:
        metrics = evaluator.score(
            current_params,
            long_only_solvent=long_only_solvent,
            optimisation_metric=optimisation_metric,
        )
        if grid_results is not None:
            grid_results.append(
                _build_grid_result_row(current_params, metrics, optimisation_metric)
            )
        if not _meets_min_trades(metrics, min_trades):
            continue
        qualified_candidates += 1
        rank = _optimisation_rank_key(metrics, optimisation_metric)
        if rank is not None and (best_rank is None or rank > best_rank):
            best_rank = rank
            best_params = current_params
            best_metrics = metrics

    if min_trades > 0 and qualified_candidates == 0:
        raise _MinTradesNotMetError(
            "No valid parameter combinations met the minimum trade "
            f"requirement ({min_trades})"
        )
    if best_params is None or best_metrics is None:
        raise ValueError("Parameter optimisation failed")

    if grid_results_callback is not None and grid_results is not None:
        grid_results_callback(grid_results)

    return best_params, best_metrics


def _score_single_candidate_for_ranking(
    data: pl.DataFrame,
    strategy_type: str,
    strategy_params: dict[str, Any],
    tickers: str | list[str],
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    *,
    optimisation_metric: str = DEFAULT_OPTIMISATION_METRIC,
    include_trade_events: bool = False,
    execution_price: str = DEFAULT_EXECUTION_PRICE,
) -> dict[str, float]:
    """Score a single fixed-parameter candidate using lightweight metrics."""
    validate_optimisation_options(optimisation_metric)
    validate_execution_price(execution_price)
    if not _can_use_cached_grid_search(
        strategy_type, data, execution_price=execution_price
    ):
        run_kwargs: dict[str, Any] = {
            "initial_capital": initial_capital,
            "transaction_cost_bps": transaction_cost_bps,
            "slippage_bps": slippage_bps,
        }
        if execution_price != DEFAULT_EXECUTION_PRICE:
            run_kwargs["execution_price"] = execution_price
        _, train_metrics = run_backtest(
            data,
            strategy_type,
            strategy_params,
            tickers,
            **run_kwargs,
        )
        return train_metrics

    strategy = create_strategy(strategy_type, strategy_params)
    backtester = Backtester(
        data,
        strategy,
        initial_capital=initial_capital,
        transaction_cost_bps=transaction_cost_bps,
        slippage_bps=slippage_bps,
        tickers=tickers,
    )
    backtester.run()
    metrics = backtester.get_optimisation_metrics(
        optimisation_metric=optimisation_metric,
        include_trade_events=include_trade_events,
    )
    if metrics is None:
        raise ValueError("No results available for the selected ticker and date range")
    return metrics


def count_valid_parameter_combinations(
    strategy_type: str,
    parameter_ranges: Mapping[str, range | list[int | float] | int | float],
) -> int:
    """Return the number of valid scalar parameter combinations."""
    return len(_valid_parameter_combinations(strategy_type, parameter_ranges))


def count_candidate_pairs(
    top_companies: list[tuple[str, float]],
    same_company_check: Callable[[str, str], bool] | None = None,
    company_ciks: Mapping[str, str] | None = None,
) -> int:
    """Return pair candidates after same-company filtering."""
    return len(
        _candidate_pairs(
            top_companies,
            same_company_check=same_company_check,
            company_ciks=company_ciks,
        )
    )


def run_walk_forward_optimisation(
    data: pl.DataFrame,
    strategy_type: str,
    strategy_params: dict[str, Any],
    tickers: str | list[str],
    n_folds: int = WALK_FORWARD_FOLDS,
    progress_callback: ProgressCallback | None = None,
    status_callback: StatusCallback | None = None,
    fold_results_callback: Callable[[list[dict[str, Any]]], None] | None = None,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    *,
    grid_results_callback: GridResultsCallback | None = None,
    optimisation_metric: str = DEFAULT_OPTIMISATION_METRIC,
    min_trades: int = 0,
    execution_price: str = DEFAULT_EXECUTION_PRICE,
) -> tuple[dict[str, int | float], pl.DataFrame, dict[str, float]]:
    """Run walk-forward optimisation and return stitched OOS results.

    Args:
        data: Historical price data.
        strategy_type: The type of strategy being optimised.
        strategy_params: Parameter ranges to test across walk-forward folds.
        tickers: The ticker or tickers used in the backtest.
        n_folds: Number of out-of-sample test folds.
        progress_callback: Optional callback invoked as
            (current, total, message) for each fold combination evaluation.
        status_callback: Optional callback invoked with informational status
            messages.
        fold_results_callback: Optional callback invoked with per-fold
            walk-forward results.
        initial_capital: Starting capital for the backtest and equity curve.
        transaction_cost_bps: Transaction cost per trade in basis points.
        slippage_bps: Slippage per trade in basis points.
        grid_results_callback: Optional callback invoked with the final fold's
            strictly in-sample grid evaluation records.
        optimisation_metric: Metric used to rank candidate combinations.
        min_trades: Minimum number of trade events required per candidate.
        execution_price: Execution price mode (``close`` or ``next_open``).

    Returns:
        A tuple containing the final-fold optimal parameters, stitched
        out-of-sample results DataFrame, and stitched performance metrics.
    """
    validate_optimisation_options(optimisation_metric, min_trades)
    validate_execution_price(execution_price)
    best_params, _, fold_results = walk_forward_optimise(
        data,
        strategy_type,
        cast(dict[str, range | list[int | float]], strategy_params),
        tickers,
        n_folds=n_folds,
        progress_callback=progress_callback,
        status_callback=status_callback,
        initial_capital=initial_capital,
        transaction_cost_bps=transaction_cost_bps,
        slippage_bps=slippage_bps,
        grid_results_callback=grid_results_callback,
        optimisation_metric=optimisation_metric,
        min_trades=min_trades,
        execution_price=execution_price,
    )
    stitched_results, stitched_metrics = stitch_walk_forward_oos_results(
        fold_results,
        initial_capital=initial_capital,
        transaction_cost_bps=transaction_cost_bps,
        slippage_bps=slippage_bps,
    )
    if fold_results_callback is not None:
        fold_results_callback(fold_results)

    return best_params, stitched_results, stitched_metrics


def run_optimisation(
    data: pl.DataFrame,
    strategy_type: str,
    strategy_params: dict[str, Any],
    start_date: datetime.date,
    end_date: datetime.date,
    tickers: str | list[str],
    walk_forward: bool = False,
    progress_callback: ProgressCallback | None = None,
    status_callback: StatusCallback | None = None,
    fold_results_callback: Callable[[list[dict[str, Any]]], None] | None = None,
    load_one_ticker: Callable[[str, datetime.date, datetime.date], pl.DataFrame | None]
    | None = None,
    get_top_companies: Callable[[int], list[tuple[str, float]]] | None = None,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    load_many_tickers: Callable[
        [Sequence[str], datetime.date, datetime.date], pl.DataFrame | None
    ]
    | None = None,
    *,
    cutoff_date: datetime.date | None = None,
    cutoff_callback: CutoffCallback | None = None,
    grid_results_callback: GridResultsCallback | None = None,
    optimisation_metric: str | None = None,
    min_trades: int = 0,
    execution_price: str = DEFAULT_EXECUTION_PRICE,
) -> tuple[dict[str, Any], dict[str, float]]:
    """Run optimisation for strategy parameters or ticker selection.

    Args:
        data: Historical price data.
        strategy_type: The type of strategy being optimised.
        strategy_params: Initial strategy parameters or parameter ranges.
        start_date: Start date for historical data.
        end_date: End date for historical data.
        tickers: The ticker or tickers used in the backtest.
        walk_forward: Whether to use walk-forward validation.
        progress_callback: Optional callback invoked as
            (current, total, message) during candidate evaluation.
        status_callback: Optional callback invoked with informational status
            messages.
        fold_results_callback: Optional callback invoked with per-fold
            walk-forward results when walk_forward is True.
        load_one_ticker: Optional single-ticker loader override (for caching).
        get_top_companies: Optional top-companies loader override (for
            caching).
        initial_capital: Starting capital for the backtest and equity curve.
        transaction_cost_bps: Transaction cost per trade in basis points.
        slippage_bps: Slippage per trade in basis points.
        load_many_tickers: Optional batched multi-ticker loader override.
        cutoff_date: Optional first validation date (inclusive) for standard
            parameter optimisation. When set and ``walk_forward`` is False,
            split ``data`` via ``split_data_by_cutoff_date``.
        cutoff_callback: Optional callback forwarded to Buy and Hold ticker
            selection to capture its shared calendar cutoff date.
        grid_results_callback: Optional callback invoked once with the
            in-sample parameter grid evaluation records.
        optimisation_metric: Metric used to rank candidates. Defaults to
            ``Total Return`` for Buy and Hold and ``Sharpe Ratio`` otherwise.
        min_trades: Minimum number of trade events required per candidate.
        execution_price: Execution price mode (``close`` or ``next_open``).

    Returns:
        A tuple containing:
            - Optimised strategy parameters or selected ticker parameters.
            - Performance metrics for the optimised strategy.
    """
    resolved_metric = (
        optimisation_metric
        if optimisation_metric is not None
        else (
            "Total Return"
            if strategy_type == "Buy and Hold"
            else DEFAULT_OPTIMISATION_METRIC
        )
    )
    validate_optimisation_options(resolved_metric, min_trades)
    validate_execution_price(execution_price)
    if strategy_type == "Buy and Hold":
        top_companies_loader = (
            get_top_companies
            if get_top_companies is not None
            else get_top_sp500_companies
        )
        top_companies = top_companies_loader(NUM_TOP_COMPANIES_ONE_TICKER)
        bh_kwargs: dict[str, Any] = {
            "progress_callback": progress_callback,
            "status_callback": status_callback,
            "load_one_ticker": load_one_ticker,
            "initial_capital": initial_capital,
            "transaction_cost_bps": transaction_cost_bps,
            "slippage_bps": slippage_bps,
            "load_many_tickers": load_many_tickers,
            "cutoff_callback": cutoff_callback,
            "optimisation_metric": resolved_metric,
            "min_trades": min_trades,
        }
        if execution_price != DEFAULT_EXECUTION_PRICE:
            bh_kwargs["execution_price"] = execution_price
        best_ticker, strategy_params, metrics = optimise_buy_and_hold_ticker(
            top_companies,
            start_date,
            end_date,
            **bh_kwargs,
        )
        if status_callback is not None:
            status_callback(f"Best ticker for Buy and Hold: {best_ticker}")
    elif walk_forward:
        strategy_params, metrics, fold_results = walk_forward_optimise(
            data,
            strategy_type,
            cast(dict[str, range | list[int | float]], strategy_params),
            tickers,
            progress_callback=progress_callback,
            status_callback=status_callback,
            initial_capital=initial_capital,
            transaction_cost_bps=transaction_cost_bps,
            slippage_bps=slippage_bps,
            grid_results_callback=grid_results_callback,
            optimisation_metric=resolved_metric,
            min_trades=min_trades,
            execution_price=execution_price,
        )
        if fold_results_callback is not None:
            fold_results_callback(fold_results)
    else:
        if cutoff_date is not None:
            train_data = get_training_data(
                data, walk_forward=False, cutoff_date=cutoff_date
            )
            test_data = get_validation_data(
                data, walk_forward=False, cutoff_date=cutoff_date
            )
        else:
            train_data, test_data = _split_data(data)
        strategy_params, metrics = optimise_strategy_params(
            train_data,
            strategy_type,
            cast(dict[str, range | list[int | float]], strategy_params),
            tickers,
            test_data=test_data,
            progress_callback=progress_callback,
            status_callback=status_callback,
            initial_capital=initial_capital,
            transaction_cost_bps=transaction_cost_bps,
            slippage_bps=slippage_bps,
            grid_results_callback=grid_results_callback,
            optimisation_metric=resolved_metric,
            min_trades=min_trades,
            execution_price=execution_price,
        )

    return strategy_params, metrics


def _load_single_ticker_candidates(
    top_companies: list[tuple[str, float]],
    start_date: datetime.date,
    end_date: datetime.date,
    load_one_ticker: Callable[[str, datetime.date, datetime.date], pl.DataFrame | None]
    | None = None,
    load_many_tickers: Callable[
        [Sequence[str], datetime.date, datetime.date], pl.DataFrame | None
    ]
    | None = None,
    progress_callback: ProgressCallback | None = None,
    *,
    include_open: bool = False,
) -> tuple[dict[str, pl.DataFrame | None], _SharedCalendarSplit | None]:
    """Load single-ticker candidates and compute a shared calendar split."""
    unique_tickers = tuple(dict.fromkeys(ticker for ticker, _ in top_companies))
    if not unique_tickers:
        return {}, None

    if load_one_ticker is not None:
        total_unique = len(unique_tickers)
        one_supports_open = include_open and _supports_keyword_arg(
            load_one_ticker, "include_open"
        )
        loaded: dict[str, pl.DataFrame | None] = {}
        for i, ticker in enumerate(unique_tickers):
            if progress_callback is not None:
                progress_callback(
                    i + 1,
                    total_unique,
                    f"Loading ticker {i + 1} / {total_unique}: {ticker}",
                )
            if one_supports_open:
                loaded[ticker] = cast(Any, load_one_ticker)(
                    ticker, start_date, end_date, include_open=True
                )
            else:
                loaded[ticker] = load_one_ticker(ticker, start_date, end_date)
        non_empty = [
            frame
            for frame in loaded.values()
            if frame is not None and not frame.is_empty()
        ]
        calendar_split = _shared_calendar_split(non_empty)
        return loaded, calendar_split

    batch_loader = (
        load_many_tickers
        if load_many_tickers is not None
        else load_yfinance_data_many_tickers
    )
    if include_open and _supports_keyword_arg(batch_loader, "include_open"):
        batch_data = cast(Any, batch_loader)(
            unique_tickers, start_date, end_date, include_open=True
        )
    else:
        batch_data = batch_loader(unique_tickers, start_date, end_date)
    if batch_data is None or batch_data.is_empty():
        return dict.fromkeys(unique_tickers, None), None

    if include_open and not any(
        _batch_open_column_name(ticker.strip().upper()) in batch_data.columns
        for ticker in unique_tickers
    ):
        raise ValueError("Next-open execution requires 'Open' column in price data")

    calendar_frame = _batch_calendar_frame(
        batch_data, unique_tickers, include_open=include_open
    )
    calendar_split = (
        _shared_calendar_split([calendar_frame]) if calendar_frame is not None else None
    )
    loaded_batch: dict[str, pl.DataFrame | None] = {
        ticker: extract_ticker_close_data(batch_data, ticker, include_open=include_open)
        for ticker in unique_tickers
    }
    return loaded_batch, calendar_split


def optimise_buy_and_hold_ticker(
    top_companies: list[tuple[str, float]],
    start_date: datetime.date,
    end_date: datetime.date,
    progress_callback: ProgressCallback | None = None,
    status_callback: StatusCallback | None = None,
    load_one_ticker: Callable[[str, datetime.date, datetime.date], pl.DataFrame | None]
    | None = None,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    load_many_tickers: Callable[
        [Sequence[str], datetime.date, datetime.date], pl.DataFrame | None
    ]
    | None = None,
    *,
    cutoff_callback: CutoffCallback | None = None,
    optimisation_metric: str = "Total Return",
    min_trades: int = 0,
    execution_price: str = DEFAULT_EXECUTION_PRICE,
) -> tuple[str, dict[str, Any], dict[str, float]]:
    """Optimise ticker selection for the Buy and Hold strategy.

    Split all candidate tickers using one shared 70/30 calendar cutoff date
    and require each candidate to cover at least half of the shared training
    and validation calendars. Rank eligible candidates by
    ``optimisation_metric`` (default ``Total Return``) on training data, then
    re-evaluate the winner on test data.

    Args:
        top_companies: List of tuples containing ticker symbols and market
            caps of top companies.
        start_date: Start date for historical data.
        end_date: End date for historical data.
        progress_callback: Optional callback invoked as
            (current, total, message) for each candidate ticker.
        status_callback: Optional callback invoked with summary messages.
        load_one_ticker: Optional per-ticker loader override. When omitted,
            all candidate tickers are batch-downloaded once.
        initial_capital: Starting capital for the backtest and equity curve.
        transaction_cost_bps: Transaction cost per trade in basis points.
        slippage_bps: Slippage per trade in basis points.
        load_many_tickers: Optional batched multi-ticker loader override
            (for caching). Ignored when ``load_one_ticker`` is provided.
        cutoff_callback: Optional keyword-only callback invoked with the
            shared calendar cutoff date (first validation date, inclusive)
            once computed.
        optimisation_metric: Metric used to rank candidates (defaults to
            ``Total Return``).
        min_trades: Minimum number of trade events required per candidate.
        execution_price: Execution price mode (``close`` or ``next_open``).

    Returns:
        A tuple containing the best ticker, strategy parameters, and
        out-of-sample performance metrics.
    """
    validate_optimisation_options(optimisation_metric, min_trades)
    validate_execution_price(execution_price)
    best_ticker = None
    best_test_data = None
    best_rank: tuple[int, float] | None = None
    evaluated_tickers = 0
    qualified_tickers = 0
    min_trades_rejections = 0
    last_candidate_error: ValueError | None = None
    total_tickers = len(top_companies)

    candidate_data, calendar_split = _load_single_ticker_candidates(
        top_companies,
        start_date,
        end_date,
        load_one_ticker=load_one_ticker,
        load_many_tickers=load_many_tickers,
        progress_callback=progress_callback,
        include_open=execution_price == "next_open",
    )
    if cutoff_callback is not None and calendar_split is not None:
        cutoff_callback(calendar_split.cutoff_date)

    for i, (ticker, _) in enumerate(top_companies):
        if progress_callback is not None:
            progress_callback(
                i + 1,
                total_tickers,
                f"Evaluating ticker {i + 1} / {total_tickers}: {ticker}",
            )

        data = candidate_data.get(ticker)
        if data is None or data.is_empty():
            continue

        split = _split_data_by_cutoff(data, calendar_split)
        if split is None:
            continue
        train_data, test_data = split

        evaluated_tickers += 1
        try:
            bt_kwargs: dict[str, Any] = {
                "initial_capital": initial_capital,
                "transaction_cost_bps": transaction_cost_bps,
                "slippage_bps": slippage_bps,
                "tickers": ticker,
            }
            if execution_price != DEFAULT_EXECUTION_PRICE:
                bt_kwargs["execution_price"] = execution_price
            backtester = Backtester(train_data, BuyAndHoldStrategy({}), **bt_kwargs)
            backtester.run()
            train_metrics = (
                backtester.get_optimisation_metrics(
                    optimisation_metric=optimisation_metric,
                    include_trade_events=min_trades > 0,
                )
                if Backtester is _DEFAULT_BACKTESTER
                else backtester.get_performance_metrics()
            )
        except ValueError as exc:
            last_candidate_error = exc
            continue

        if train_metrics is None:
            continue
        if not _meets_min_trades(train_metrics, min_trades):
            min_trades_rejections += 1
            continue
        qualified_tickers += 1

        rank = _optimisation_rank_key(train_metrics, optimisation_metric)
        if rank is not None and (best_rank is None or rank > best_rank):
            best_rank = rank
            best_ticker = ticker
            best_test_data = test_data

    if status_callback is not None:
        status_callback(
            f"Ticker selection evaluated {evaluated_tickers} of {total_tickers} "
            "candidates. Ranking used the training split and final metrics use "
            "the held-out test split."
        )

    if min_trades > 0 and min_trades_rejections > 0 and qualified_tickers == 0:
        raise _MinTradesNotMetError(
            "No valid parameter combinations met the minimum trade "
            f"requirement ({min_trades})"
        )
    if not best_ticker or best_test_data is None:
        if last_candidate_error is not None:
            raise ValueError(
                f"Buy and Hold optimisation failed: {last_candidate_error}"
            ) from last_candidate_error
        raise ValueError("Buy and Hold optimisation failed")

    eval_bt_kwargs: dict[str, Any] = {
        "initial_capital": initial_capital,
        "transaction_cost_bps": transaction_cost_bps,
        "slippage_bps": slippage_bps,
        "tickers": best_ticker,
    }
    if execution_price != DEFAULT_EXECUTION_PRICE:
        eval_bt_kwargs["execution_price"] = execution_price
    backtester = Backtester(best_test_data, BuyAndHoldStrategy({}), **eval_bt_kwargs)
    backtester.run()
    best_test_metrics = backtester.get_performance_metrics()
    if best_test_metrics is None:
        raise ValueError("Buy and Hold optimisation failed")

    return best_ticker, {}, best_test_metrics


def optimise_single_ticker_strategy_ticker(
    top_companies: list[tuple[str, float]],
    start_date: datetime.date,
    end_date: datetime.date,
    strategy_type: str,
    strategy_params: dict[str, Any],
    progress_callback: ProgressCallback | None = None,
    status_callback: StatusCallback | None = None,
    load_one_ticker: Callable[[str, datetime.date, datetime.date], pl.DataFrame | None]
    | None = None,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    load_many_tickers: Callable[
        [Sequence[str], datetime.date, datetime.date], pl.DataFrame | None
    ]
    | None = None,
    optimise: bool | None = None,
    *,
    cutoff_callback: CutoffCallback | None = None,
    optimisation_metric: str = DEFAULT_OPTIMISATION_METRIC,
    min_trades: int = 0,
    execution_price: str = DEFAULT_EXECUTION_PRICE,
) -> str:
    """Optimise ticker selection for single-ticker strategies.

    Split all candidate tickers using one shared 70/30 calendar cutoff date
    and require each candidate to cover at least half of the shared training
    and validation calendars. Rank eligible candidates by
    ``optimisation_metric`` on training data. When ``optimise`` is True (or
    omitted with a multi-combination parameter grid), fit parameters on each
    candidate's training split; when scalar parameters are supplied or
    ``optimise`` is False, evaluate the first valid parameter combination
    directly.

    Args:
        top_companies: List of tuples containing ticker symbols and market
            caps of top companies.
        start_date: Start date for historical data.
        end_date: End date for historical data.
        strategy_type: The type of strategy being used.
        strategy_params: Strategy parameters or parameter ranges.
        progress_callback: Optional callback invoked as
            (current, total, message) for each candidate ticker.
        status_callback: Optional callback invoked with summary messages.
        load_one_ticker: Optional per-ticker loader override. When omitted,
            all candidate tickers are batch-downloaded once.
        initial_capital: Starting capital for the backtest and equity curve.
        transaction_cost_bps: Transaction cost per trade in basis points.
        slippage_bps: Slippage per trade in basis points.
        load_many_tickers: Optional batched multi-ticker loader override
            (for caching). Ignored when ``load_one_ticker`` is provided.
        optimise: Whether to optimise strategy parameters per candidate
            ticker on the training split. When None, auto-detect based on
            whether ``strategy_params`` defines more than one valid
            combination.
        cutoff_callback: Optional keyword-only callback invoked with the
            shared calendar cutoff date (first validation date, inclusive)
            once computed.
        optimisation_metric: Metric used to rank candidates.
        min_trades: Minimum number of trade events required per candidate.
        execution_price: Execution price mode (``close`` or ``next_open``).

    Returns:
        The best ticker.

    Raises:
        ValueError: If strategy_params yields no valid parameter combination,
            options are invalid, or no candidate qualifies.
    """
    validate_optimisation_options(optimisation_metric, min_trades)
    validate_execution_price(execution_price)
    valid_combinations = _valid_parameter_combinations(strategy_type, strategy_params)
    if not valid_combinations:
        raise ValueError(f"No valid parameter combinations for {strategy_type}")

    should_optimise = optimise if optimise is not None else len(valid_combinations) > 1
    optimisation_parameter_ranges: dict[str, range | list[int | float]] | None = None
    fixed_params = valid_combinations[0]
    if should_optimise:
        optimisation_parameter_ranges = {
            k: [v] if isinstance(v, (int, float)) else v
            for k, v in strategy_params.items()
        }

    best_ticker = None
    best_rank: tuple[int, float] | None = None
    evaluated_tickers = 0
    qualified_tickers = 0
    min_trades_rejections = 0
    last_candidate_error: ValueError | None = None
    total_tickers = len(top_companies)

    candidate_data, calendar_split = _load_single_ticker_candidates(
        top_companies,
        start_date,
        end_date,
        load_one_ticker=load_one_ticker,
        load_many_tickers=load_many_tickers,
        progress_callback=progress_callback,
        include_open=execution_price == "next_open",
    )
    if cutoff_callback is not None and calendar_split is not None:
        cutoff_callback(calendar_split.cutoff_date)

    for i, (ticker, _) in enumerate(top_companies):
        if progress_callback is not None:
            progress_callback(
                i + 1,
                total_tickers,
                f"Evaluating ticker {i + 1} / {total_tickers}: {ticker}",
            )

        data = candidate_data.get(ticker)
        if data is None or data.is_empty():
            continue

        split = _split_data_by_cutoff(data, calendar_split)
        if split is None:
            continue
        train_data, _ = split

        evaluated_tickers += 1
        try:
            if should_optimise:
                _, train_metrics = _optimise_strategy_params_for_ranking(
                    train_data,
                    strategy_type,
                    cast(
                        dict[str, range | list[int | float]],
                        optimisation_parameter_ranges,
                    ),
                    ticker,
                    initial_capital=initial_capital,
                    transaction_cost_bps=transaction_cost_bps,
                    slippage_bps=slippage_bps,
                    optimisation_metric=optimisation_metric,
                    min_trades=min_trades,
                    execution_price=execution_price,
                )
            else:
                train_metrics = _score_single_candidate_for_ranking(
                    train_data,
                    strategy_type,
                    fixed_params,
                    ticker,
                    initial_capital=initial_capital,
                    transaction_cost_bps=transaction_cost_bps,
                    slippage_bps=slippage_bps,
                    optimisation_metric=optimisation_metric,
                    include_trade_events=min_trades > 0,
                    execution_price=execution_price,
                )
        except _MinTradesNotMetError:
            min_trades_rejections += 1
            continue
        except ValueError as exc:
            last_candidate_error = exc
            continue

        if not _meets_min_trades(train_metrics, min_trades):
            min_trades_rejections += 1
            continue
        qualified_tickers += 1

        rank = _optimisation_rank_key(train_metrics, optimisation_metric)
        if rank is not None and (best_rank is None or rank > best_rank):
            best_rank = rank
            best_ticker = ticker

    if status_callback is not None:
        status_callback(
            f"Ticker selection evaluated {evaluated_tickers} of {total_tickers} "
            "candidates. Ranking used the training split; displayed results use "
            "the validation split."
        )

    if min_trades > 0 and min_trades_rejections > 0 and qualified_tickers == 0:
        raise _MinTradesNotMetError(
            "No valid parameter combinations met the minimum trade "
            f"requirement ({min_trades})"
        )
    if not best_ticker:
        if last_candidate_error is not None:
            raise ValueError(
                "Single ticker strategy ticker optimisation failed: "
                f"{last_candidate_error}"
            ) from last_candidate_error
        raise ValueError("Single ticker strategy ticker optimisation failed")

    return best_ticker


def optimise_strategy_params(
    data: pl.DataFrame,
    strategy_type: str,
    parameter_ranges: dict[str, range | list[int | float]],
    tickers: str | list[str],
    test_data: pl.DataFrame | None = None,
    progress_callback: ProgressCallback | None = None,
    status_callback: StatusCallback | None = None,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    grid_results_callback: GridResultsCallback | None = None,
    *,
    optimisation_metric: str = DEFAULT_OPTIMISATION_METRIC,
    min_trades: int = 0,
    execution_price: str = DEFAULT_EXECUTION_PRICE,
) -> tuple[dict[str, int | float], dict[str, float]]:
    """Optimise strategy parameters across all valid grid combinations.

    Run grid search on `data` (training set). If `test_data` is provided,
    evaluate the best parameters on it and return out-of-sample metrics.
    Otherwise, return in-sample metrics.

    Args:
        data: Training price data for grid search.
        strategy_type: The type of strategy to optimise.
        parameter_ranges: A dictionary of parameters and their possible values
            to test.
        tickers: The ticker or tickers used in the backtest.
        test_data: Optional held-out test data for out-of-sample evaluation.
        progress_callback: Optional callback invoked as
            (current, total, message) for each parameter combination.
        status_callback: Optional callback invoked with search context
            messages.
        initial_capital: Starting capital for the backtest and equity curve.
        transaction_cost_bps: Transaction cost per trade in basis points.
        slippage_bps: Slippage per trade in basis points.
        grid_results_callback: Optional callback invoked once after grid
            evaluation with parameter and metric records for every evaluated
            in-sample combination.
        optimisation_metric: Metric used to rank candidate combinations.
        min_trades: Minimum number of trade events required per candidate.
        execution_price: Execution price mode (``close`` or ``next_open``).

    Returns:
        A tuple containing the best parameters and their performance metrics.
    """
    validate_optimisation_options(optimisation_metric, min_trades)
    validate_execution_price(execution_price)
    best_params = None
    best_metrics = None
    best_rank: tuple[int, float] | None = None
    qualified_candidates = 0
    grid_results: list[dict[str, Any]] | None = (
        [] if grid_results_callback is not None else None
    )

    param_combinations = _valid_parameter_combinations(strategy_type, parameter_ranges)
    total_combinations = len(param_combinations)
    if total_combinations == 0:
        raise ValueError(f"No valid parameter combinations for {strategy_type}")

    if status_callback is not None:
        if test_data is not None:
            status_callback(
                "Parameter optimisation tests "
                f"{total_combinations} valid combinations on {len(data)} "
                f"training rows. Displayed optimisation metrics use "
                f"{len(test_data)} held-out test rows."
            )
        else:
            status_callback(
                "Parameter optimisation tests "
                f"{total_combinations} valid combinations on {len(data)} "
                "training rows."
            )

    evaluator = _CachedGridEvaluator.build(
        data,
        strategy_type,
        param_combinations,
        initial_capital=initial_capital,
        transaction_cost_bps=transaction_cost_bps,
        slippage_bps=slippage_bps,
        execution_price=execution_price,
    )
    if evaluator is not None:
        long_only_solvent = evaluator.is_long_only_solvent()
        for i, current_params in enumerate(param_combinations):
            if progress_callback is not None:
                progress_callback(
                    i + 1,
                    total_combinations,
                    f"Evaluating parameter combination {i + 1} / {total_combinations}",
                )

            score_metrics = evaluator.score(
                current_params,
                long_only_solvent=long_only_solvent,
                optimisation_metric=optimisation_metric,
            )
            if grid_results is not None:
                grid_results.append(
                    _build_grid_result_row(
                        current_params, score_metrics, optimisation_metric
                    )
                )
            if not _meets_min_trades(score_metrics, min_trades):
                continue
            qualified_candidates += 1
            rank = _optimisation_rank_key(score_metrics, optimisation_metric)
            if rank is not None and (best_rank is None or rank > best_rank):
                best_rank = rank
                best_params = current_params

        if min_trades > 0 and qualified_candidates == 0:
            raise _MinTradesNotMetError(
                "No valid parameter combinations met the minimum trade "
                f"requirement ({min_trades})"
            )
        if best_params is None:
            raise ValueError("Parameter optimisation failed")

        if grid_results_callback is not None and grid_results is not None:
            grid_results_callback(grid_results)

        # Evaluate best params on held-out test data if provided.
        if test_data is not None:
            context_data = pl.concat([data, test_data], how="vertical")
            _, test_metrics = evaluate_validation_period(
                context_data,
                test_data,
                strategy_type,
                best_params,
                tickers,
                initial_capital=initial_capital,
                transaction_cost_bps=transaction_cost_bps,
                slippage_bps=slippage_bps,
            )
            return best_params, test_metrics

        _, best_metrics = run_backtest(
            data,
            strategy_type,
            best_params,
            tickers,
            initial_capital=initial_capital,
            transaction_cost_bps=transaction_cost_bps,
            slippage_bps=slippage_bps,
        )
        return best_params, best_metrics

    run_kwargs: dict[str, Any] = {
        "initial_capital": initial_capital,
        "transaction_cost_bps": transaction_cost_bps,
        "slippage_bps": slippage_bps,
    }
    if execution_price != DEFAULT_EXECUTION_PRICE:
        run_kwargs["execution_price"] = execution_price

    for i, current_params in enumerate(param_combinations):
        if progress_callback is not None:
            progress_callback(
                i + 1,
                total_combinations,
                f"Evaluating parameter combination {i + 1} / {total_combinations}",
            )

        _, metrics = run_backtest(
            data,
            strategy_type,
            current_params,
            tickers,
            **run_kwargs,
        )
        if grid_results is not None:
            grid_results.append(
                _build_grid_result_row(current_params, metrics, optimisation_metric)
            )
        if not _meets_min_trades(metrics, min_trades):
            continue
        qualified_candidates += 1

        rank = _optimisation_rank_key(metrics, optimisation_metric)
        if rank is not None and (best_rank is None or rank > best_rank):
            best_rank = rank
            best_params = current_params
            best_metrics = metrics

    if min_trades > 0 and qualified_candidates == 0:
        raise _MinTradesNotMetError(
            "No valid parameter combinations met the minimum trade "
            f"requirement ({min_trades})"
        )
    if best_params is None or best_metrics is None:
        raise ValueError("Parameter optimisation failed")

    if grid_results_callback is not None and grid_results is not None:
        grid_results_callback(grid_results)

    # Evaluate best params on held-out test data if provided.
    if test_data is not None:
        context_data = pl.concat([data, test_data], how="vertical")
        _, test_metrics = evaluate_validation_period(
            context_data,
            test_data,
            strategy_type,
            best_params,
            tickers,
            **run_kwargs,
        )
        return best_params, test_metrics

    return best_params, best_metrics


def optimise_pairs_trading_tickers(
    top_companies: list[tuple[str, float]],
    start_date: datetime.date,
    end_date: datetime.date,
    strategy_params: dict[str, Any],
    optimise: bool,
    cointegration_p_value_threshold: float = COINTEGRATION_P_VALUE_THRESHOLD,
    progress_callback: ProgressCallback | None = None,
    status_callback: StatusCallback | None = None,
    load_two_tickers: Callable[
        [str, str, datetime.date, datetime.date], pl.DataFrame | None
    ]
    | None = None,
    load_many_tickers: Callable[
        [Sequence[str], datetime.date, datetime.date], pl.DataFrame | None
    ]
    | None = None,
    same_company_check: Callable[[str, str], bool] | None = None,
    company_ciks: Mapping[str, str] | None = None,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    *,
    cutoff_callback: CutoffCallback | None = None,
    grid_results_callback: GridResultsCallback | None = None,
    optimisation_metric: str = DEFAULT_OPTIMISATION_METRIC,
    min_trades: int = 0,
    execution_price: str = DEFAULT_EXECUTION_PRICE,
) -> tuple[tuple[str, str], dict[str, Any], dict[str, float]]:
    """Optimise ticker pair selection and parameters for pairs trading.

    Split all candidate pairs using one shared 70/30 calendar cutoff date and
    require each pair to cover at least half of the shared training and
    validation calendars. Rank eligible cointegrated pairs by
    ``optimisation_metric`` on training data. When ``optimise`` is True, fit
    parameters on training data and evaluate the winning pair on test data.

    Args:
        top_companies: List of tuples containing ticker symbols and market
            caps of top companies.
        start_date: Start date for historical data.
        end_date: End date for historical data.
        strategy_params: Strategy parameters or parameter ranges.
        optimise: Whether to optimise the strategy parameters.
        cointegration_p_value_threshold: Maximum Engle-Granger p-value
            accepted for automatic pair selection.
        progress_callback: Optional callback invoked as
            (current, total, message) for each candidate pair.
        status_callback: Optional callback invoked with summary messages.
        load_two_tickers: Optional per-pair loader override. When omitted,
            all unique candidate tickers are batch-downloaded once.
        load_many_tickers: Optional batched multi-ticker loader override
            (for caching). Ignored when `load_two_tickers` is provided.
        same_company_check: Optional same-company predicate override (for
            caching).
        company_ciks: Optional ticker-to-CIK mapping used to filter
            same-company pairs without Yahoo Finance metadata calls.
        initial_capital: Starting capital for the backtest and equity curve.
        transaction_cost_bps: Transaction cost per trade in basis points.
        slippage_bps: Slippage per trade in basis points.
        cutoff_callback: Optional keyword-only callback invoked with the
            shared calendar cutoff date (first validation date, inclusive)
            once computed.
        grid_results_callback: Optional keyword-only callback invoked once
            with the winning pair's strictly in-sample parameter grid
            evaluation records when ``optimise=True``.
        optimisation_metric: Metric used to rank candidate pairs and parameter
            combinations.
        min_trades: Minimum number of trade events required per candidate.
        execution_price: Execution price mode (``close`` or ``next_open``).

    Returns:
        A tuple containing the best ticker pair, best parameters, and best
        metrics.
    """
    validate_optimisation_options(optimisation_metric, min_trades)
    validate_execution_price(execution_price)
    best_pair = None
    best_params = None
    best_context_data = None
    best_test_data = None
    best_rank: tuple[int, float] | None = None
    best_grid_results: list[dict[str, Any]] | None = None
    evaluated_pairs = 0
    qualified_pairs = 0
    min_trades_rejections = 0
    last_candidate_error: ValueError | None = None
    include_open = execution_price == "next_open"

    parameter_combinations = 0
    optimisation_parameter_ranges = None
    if optimise:
        optimisation_parameter_ranges = {
            k: [v] if isinstance(v, (int, float)) else v
            for k, v in strategy_params.items()
        }
        parameter_combinations = count_valid_parameter_combinations(
            "Pairs Trading", optimisation_parameter_ranges
        )
        if parameter_combinations == 0:
            raise ValueError("No valid parameter combinations for Pairs Trading")
    else:
        validate_strategy_params("Pairs Trading", strategy_params)

    ticker_pairs = _candidate_pairs(
        top_companies,
        same_company_check=same_company_check,
        company_ciks=company_ciks,
    )
    total_combinations = len(ticker_pairs)

    batch_data: pl.DataFrame | None = None
    pair_frames: dict[tuple[str, str], pl.DataFrame | None] | None = None
    calendar_split: _SharedCalendarSplit | None = None
    if load_two_tickers is None and ticker_pairs:
        unique_tickers = tuple(
            dict.fromkeys(ticker for pair in ticker_pairs for ticker in pair)
        )
        batch_loader = (
            load_many_tickers
            if load_many_tickers is not None
            else load_yfinance_data_many_tickers
        )
        if include_open and _supports_keyword_arg(batch_loader, "include_open"):
            batch_data = cast(Any, batch_loader)(
                unique_tickers, start_date, end_date, include_open=True
            )
        else:
            batch_data = batch_loader(unique_tickers, start_date, end_date)
        if (
            include_open
            and batch_data is not None
            and not batch_data.is_empty()
            and not any(
                _batch_open_column_name(t1.strip().upper()) in batch_data.columns
                and _batch_open_column_name(t2.strip().upper()) in batch_data.columns
                for t1, t2 in ticker_pairs
            )
        ):
            raise ValueError(
                "Next-open execution requires 'Open_1' and 'Open_2' "
                "columns in price data"
            )
        calendar_frame = _batch_pair_calendar_frame(
            batch_data, ticker_pairs, include_open=include_open
        )
        calendar_split = (
            _shared_calendar_split([calendar_frame])
            if calendar_frame is not None
            else None
        )
    elif load_two_tickers is not None and ticker_pairs:
        pair_frames = {}
        two_supports_open = include_open and _supports_keyword_arg(
            load_two_tickers, "include_open"
        )
        for i, pair in enumerate(ticker_pairs):
            if progress_callback is not None:
                progress_callback(
                    i + 1,
                    total_combinations,
                    f"Loading pair {i + 1} / {total_combinations}: "
                    f"{pair[0]} vs. {pair[1]}",
                )
            if two_supports_open:
                pair_frames[pair] = cast(Any, load_two_tickers)(
                    pair[0], pair[1], start_date, end_date, include_open=True
                )
            else:
                pair_frames[pair] = load_two_tickers(
                    pair[0], pair[1], start_date, end_date
                )
        non_empty_pairs = [
            frame
            for frame in pair_frames.values()
            if frame is not None and not frame.is_empty()
        ]
        calendar_split = _shared_calendar_split(non_empty_pairs)

    if cutoff_callback is not None and calendar_split is not None:
        cutoff_callback(calendar_split.cutoff_date)

    prev_pair_processing_time = 0.0
    rejected_pairs = 0

    for i, (ticker1, ticker2) in enumerate(ticker_pairs):
        start_time = time.time()
        if progress_callback is not None:
            progress_callback(
                i + 1,
                total_combinations,
                f"Evaluating pair {i + 1} / {total_combinations}: "
                f"{ticker1} vs. {ticker2} "
                f"(prev. pair processing time: "
                f"{prev_pair_processing_time:.4f} seconds)",
            )

        if pair_frames is not None:
            data = pair_frames.get((ticker1, ticker2))
        elif batch_data is not None:
            data = extract_pair_close_data(
                batch_data, ticker1, ticker2, include_open=include_open
            )
        else:
            data = None
        if data is None or data.is_empty():
            continue

        split = _split_data_by_cutoff(data, calendar_split)
        if split is None:
            end_time = time.time()
            prev_pair_processing_time = end_time - start_time
            continue
        train_data, test_data = split

        evaluated_pairs += 1
        cointegration_result = evaluate_cointegration(
            train_data,
            p_value_threshold=cointegration_p_value_threshold,
        )
        if not cointegration_result.is_cointegrated:
            rejected_pairs += 1
            end_time = time.time()
            prev_pair_processing_time = end_time - start_time
            continue

        current_grid_results: list[dict[str, Any]] | None = None
        if optimise:
            captured_pair_grid: list[list[dict[str, Any]]] = []
            try:
                current_params, train_metrics = _optimise_strategy_params_for_ranking(
                    train_data,
                    "Pairs Trading",
                    cast(
                        dict[str, range | list[int | float]],
                        optimisation_parameter_ranges,
                    ),
                    [ticker1, ticker2],
                    initial_capital=initial_capital,
                    transaction_cost_bps=transaction_cost_bps,
                    slippage_bps=slippage_bps,
                    grid_results_callback=(
                        captured_pair_grid.append
                        if grid_results_callback is not None
                        else None
                    ),
                    optimisation_metric=optimisation_metric,
                    min_trades=min_trades,
                    execution_price=execution_price,
                )
            except _MinTradesNotMetError:
                min_trades_rejections += 1
                end_time = time.time()
                prev_pair_processing_time = end_time - start_time
                continue
            except ValueError as exc:
                last_candidate_error = exc
                end_time = time.time()
                prev_pair_processing_time = end_time - start_time
                continue
            if captured_pair_grid:
                current_grid_results = captured_pair_grid[-1]
        else:
            try:
                train_metrics = _score_single_candidate_for_ranking(
                    train_data,
                    "Pairs Trading",
                    strategy_params,
                    [ticker1, ticker2],
                    initial_capital=initial_capital,
                    transaction_cost_bps=transaction_cost_bps,
                    slippage_bps=slippage_bps,
                    optimisation_metric=optimisation_metric,
                    include_trade_events=min_trades > 0,
                    execution_price=execution_price,
                )
            except ValueError as exc:
                last_candidate_error = exc
                end_time = time.time()
                prev_pair_processing_time = end_time - start_time
                continue
            current_params = strategy_params

        if not _meets_min_trades(train_metrics, min_trades):
            min_trades_rejections += 1
            end_time = time.time()
            prev_pair_processing_time = end_time - start_time
            continue
        qualified_pairs += 1

        rank = _optimisation_rank_key(train_metrics, optimisation_metric)
        if rank is not None and (best_rank is None or rank > best_rank):
            best_rank = rank
            best_pair = (ticker1, ticker2)
            best_params = current_params
            best_context_data = data
            best_test_data = test_data
            best_grid_results = current_grid_results

        end_time = time.time()
        prev_pair_processing_time = end_time - start_time

    cointegrated_pairs = evaluated_pairs - rejected_pairs
    if min_trades > 0 and min_trades_rejections > 0 and qualified_pairs == 0:
        raise _MinTradesNotMetError(
            "No valid parameter combinations met the minimum trade "
            f"requirement ({min_trades})"
        )
    if (
        best_pair is None
        or best_params is None
        or best_context_data is None
        or best_test_data is None
    ):
        if last_candidate_error is not None:
            raise ValueError(
                f"Pairs trading optimisation failed: {last_candidate_error}"
            ) from last_candidate_error
        raise ValueError(
            "Pairs trading optimisation failed: no cointegrated pair produced "
            f"a finite {optimisation_metric} ({rejected_pairs} pairs rejected by "
            "cointegration filter)"
        )

    if status_callback is not None:
        status_callback(
            f"Pair selection evaluated {evaluated_pairs} of {total_combinations} "
            f"candidate pairs. The cointegration filter rejected {rejected_pairs}; "
            "ranking used the training split and final metrics use the held-out "
            "test split."
        )
        if optimise:
            status_callback(
                "Pair parameter optimisation tested "
                f"{parameter_combinations} valid combinations per cointegrated "
                f"pair ({cointegrated_pairs * parameter_combinations} training "
                "backtests)."
            )

    if grid_results_callback is not None and best_grid_results is not None:
        grid_results_callback(best_grid_results)

    val_kwargs: dict[str, Any] = {
        "initial_capital": initial_capital,
        "transaction_cost_bps": transaction_cost_bps,
        "slippage_bps": slippage_bps,
    }
    if execution_price != DEFAULT_EXECUTION_PRICE:
        val_kwargs["execution_price"] = execution_price
    _, best_metrics = evaluate_validation_period(
        best_context_data,
        best_test_data,
        "Pairs Trading",
        best_params,
        list(best_pair),
        **val_kwargs,
    )

    return best_pair, best_params, best_metrics


def stitch_walk_forward_oos_results(
    fold_results: list[dict[str, Any]],
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
) -> tuple[pl.DataFrame, dict[str, float]]:
    """Stitch per-fold out-of-sample results into one continuous series.

    Concatenate per-fold out-of-sample DataFrames in chronological order, reset
    cumulative return, equity, and cost columns from initial_capital, and
    compute stitched metrics using Backtester.

    Args:
        fold_results: Per-fold result dictionaries containing oos_results
            DataFrames.
        initial_capital: Starting capital for the stitched equity curve.
        transaction_cost_bps: Transaction cost per trade in basis points.
        slippage_bps: Slippage per trade in basis points.

    Returns:
        A tuple of (stitched_results, stitched_metrics).

    Raises:
        ValueError: If fold_results is empty, any fold lacks non-empty
            oos_results, or stitched metrics cannot be computed.
    """
    if not fold_results:
        raise ValueError("Walk-forward fold results must not be empty")

    ordered_folds = sorted(fold_results, key=lambda fold: fold.get("fold", 0))
    oos_frames: list[pl.DataFrame] = []
    for fold in ordered_folds:
        oos_results = fold.get("oos_results")
        if not isinstance(oos_results, pl.DataFrame) or oos_results.is_empty():
            raise ValueError(
                "Each walk-forward fold must include non-empty oos_results"
            )
        fold_params = fold.get("params")
        if (
            isinstance(fold_params, Mapping)
            and "entry_z_score" in fold_params
            and "exit_z_score" in fold_params
        ):
            oos_results = oos_results.with_columns(
                [
                    pl.lit(float(fold_params["entry_z_score"])).alias("entry_z_score"),
                    pl.lit(float(fold_params["exit_z_score"])).alias("exit_z_score"),
                ]
            )
        oos_frames.append(oos_results)

    if any("_omitted_bankruptcy_attribution" in frame.columns for frame in oos_frames):
        oos_frames = [
            frame
            if "_omitted_bankruptcy_attribution" in frame.columns
            else frame.with_columns(
                pl.lit(False).alias("_omitted_bankruptcy_attribution")
            )
            for frame in oos_frames
        ]
    if any("_omitted_bankruptcy_signal" in frame.columns for frame in oos_frames):
        oos_frames = [
            frame
            if "_omitted_bankruptcy_signal" in frame.columns
            else frame.with_columns(
                pl.lit(None, dtype=pl.Float64).alias("_omitted_bankruptcy_signal")
            )
            for frame in oos_frames
        ]
    if len(oos_frames) > 1:
        canonical_columns = oos_frames[0].columns
        canonical_column_set = set(canonical_columns)
        oos_frames = [
            frame.select(canonical_columns)
            if frame.columns != canonical_columns
            and set(frame.columns) == canonical_column_set
            else frame
            for frame in oos_frames
        ]

    stitched_results = pl.concat(oos_frames, how="vertical_relaxed")
    if "Date" in stitched_results.columns:
        stitched_results = stitched_results.sort("Date")
    stitched_results = _reset_cumulative_result_columns(
        stitched_results,
        initial_capital,
    )

    backtester = Backtester(
        stitched_results,
        BuyAndHoldStrategy({}),
        initial_capital=initial_capital,
        transaction_cost_bps=transaction_cost_bps,
        slippage_bps=slippage_bps,
    )
    backtester.results = stitched_results
    stitched_metrics = backtester.get_performance_metrics(include_initial_period=True)
    if stitched_metrics is None:
        raise ValueError(
            "Stitched walk-forward results produced no performance metrics"
        )

    return stitched_results, stitched_metrics


def walk_forward_optimise(
    data: pl.DataFrame,
    strategy_type: str,
    parameter_ranges: dict[str, range | list[int | float]],
    tickers: str | list[str],
    n_folds: int = WALK_FORWARD_FOLDS,
    progress_callback: ProgressCallback | None = None,
    status_callback: StatusCallback | None = None,
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    *,
    grid_results_callback: GridResultsCallback | None = None,
    optimisation_metric: str = DEFAULT_OPTIMISATION_METRIC,
    min_trades: int = 0,
    execution_price: str = DEFAULT_EXECUTION_PRICE,
) -> tuple[dict[str, int | float], dict[str, float], list[dict[str, Any]]]:
    """Optimise strategy parameters using walk-forward validation.

    Split data into (n_folds + 1) base segments, assigning any trailing
    remainder rows to the final fold so tail observations are not dropped. For
    each fold, run grid search on the expanding training window and evaluate
    that fold's in-sample optimal parameters on its out-of-sample fold with
    prior rolling context. Carry each fold's actual closing position across
    the fold boundary into the next fold so boundary overnight returns,
    turnover, and transaction/slippage costs reflect real transitions when
    parameters change. Concatenate the per-fold out-of-sample return streams
    into one stitched out-of-sample series to compute portfolio-level metrics.

    Args:
        data: Historical price data.
        strategy_type: The type of strategy to optimise.
        parameter_ranges: A dictionary of parameters and their
            possible values to test.
        tickers: The ticker or tickers used in the backtest.
        n_folds: Number of out-of-sample test folds.
        progress_callback: Optional callback invoked as
            (current, total, message) for each fold combination evaluation.
        status_callback: Optional callback invoked with search context
            messages.
        initial_capital: Starting capital for the backtest and equity curve.
        transaction_cost_bps: Transaction cost per trade in basis points.
        slippage_bps: Slippage per trade in basis points.
        grid_results_callback: Optional keyword-only callback invoked once
            with the final fold's strictly in-sample parameter grid
            evaluation records.
        optimisation_metric: Metric used to rank candidate combinations.
        min_trades: Minimum number of trade events required per candidate.
        execution_price: Execution price mode (``close`` or ``next_open``).

    Returns:
        A tuple containing:
            - Best parameters from the final fold.
            - Stitched out-of-sample metrics across all folds.
            - Per-fold results with params, oos_metrics, and oos_results.
    """
    validate_optimisation_options(optimisation_metric, min_trades)
    validate_execution_price(execution_price)
    n_rows = len(data)
    segment_size = n_rows // (n_folds + 1)
    if segment_size < 2:
        raise ValueError(
            f"Not enough data for {n_folds} folds: "
            f"{n_rows} rows, need at least {2 * (n_folds + 1)}"
        )

    param_combinations = _valid_parameter_combinations(strategy_type, parameter_ranges)
    if not param_combinations:
        raise ValueError(f"No valid parameter combinations for {strategy_type}")

    total_combinations = len(param_combinations)
    total_steps = n_folds * total_combinations
    if status_callback is not None:
        status_callback(
            "Parameter optimisation tests "
            f"{total_combinations} valid combinations across "
            f"{n_folds} expanding walk-forward folds. "
            "Displayed optimisation metrics are stitched out-of-sample "
            "fold results."
        )

    fold_results: list[dict[str, Any]] = []
    final_fold_grid_results: list[dict[str, Any]] | None = None
    completed_steps = 0
    prior_position: PortfolioPosition | None = None

    # Precompute strictly causal indicators and returns once across the largest
    # training prefix; each expanding fold slices [:train_end] with zero look-ahead.
    max_train_end = segment_size * n_folds
    evaluator = _CachedGridEvaluator.build(
        data[:max_train_end],
        strategy_type,
        param_combinations,
        initial_capital=initial_capital,
        transaction_cost_bps=transaction_cost_bps,
        slippage_bps=slippage_bps,
        execution_price=execution_price,
    )
    run_kwargs: dict[str, Any] = {
        "initial_capital": initial_capital,
        "transaction_cost_bps": transaction_cost_bps,
        "slippage_bps": slippage_bps,
    }
    if execution_price != DEFAULT_EXECUTION_PRICE:
        run_kwargs["execution_price"] = execution_price

    for fold in range(n_folds):
        train_end = segment_size * (fold + 1)
        test_end = n_rows if fold == n_folds - 1 else segment_size * (fold + 2)
        train_data = data[:train_end]
        test_data = data[train_end:test_end]

        # Grid search on training data.
        best_rank: tuple[int, float] | None = None
        best_sharpe = float("nan")
        best_params: dict[str, int | float] | None = None
        qualified_candidates = 0
        long_only_solvent = (
            evaluator.is_long_only_solvent(end=train_end)
            if evaluator is not None
            else None
        )
        fold_grid_results: list[dict[str, Any]] | None = (
            [] if (grid_results_callback is not None and fold == n_folds - 1) else None
        )
        for combo_idx, current_params in enumerate(param_combinations):
            if progress_callback is not None:
                completed_steps += 1
                progress_callback(
                    completed_steps,
                    total_steps,
                    f"Fold {fold + 1} / {n_folds}: evaluating combination "
                    f"{combo_idx + 1} / {total_combinations}",
                )
            if evaluator is not None:
                metrics = evaluator.score(
                    current_params,
                    end=train_end,
                    long_only_solvent=long_only_solvent,
                    optimisation_metric=optimisation_metric,
                )
            else:
                _, metrics = run_backtest(
                    train_data,
                    strategy_type,
                    current_params,
                    tickers,
                    **run_kwargs,
                )
            if fold_grid_results is not None:
                fold_grid_results.append(
                    _build_grid_result_row(current_params, metrics, optimisation_metric)
                )
            if not _meets_min_trades(metrics, min_trades):
                continue
            qualified_candidates += 1
            rank = _optimisation_rank_key(metrics, optimisation_metric)
            if rank is not None and (best_rank is None or rank > best_rank):
                best_rank = rank
                best_sharpe = float(metrics.get("Sharpe Ratio", float("nan")))
                best_params = current_params

        if min_trades > 0 and qualified_candidates == 0:
            raise _MinTradesNotMetError(
                "No valid parameter combinations met the minimum trade "
                f"requirement ({min_trades}) on fold {fold + 1}"
            )
        if best_params is None:
            raise ValueError(f"Walk-forward optimisation failed on fold {fold + 1}")
        if fold_grid_results is not None:
            final_fold_grid_results = fold_grid_results

        # Evaluate out of sample with rolling context and carry the previous
        # fold's closing position across the boundary.
        oos_results, oos_metrics = evaluate_validation_period(
            data[:test_end],
            test_data,
            strategy_type,
            best_params,
            tickers,
            prior_position=prior_position,
            **run_kwargs,
        )
        prior_position = _extract_closing_position(oos_results)

        fold_results.append(
            {
                "fold": fold + 1,
                "train_rows": len(train_data),
                "test_rows": len(test_data),
                "params": best_params,
                "in_sample_sharpe": best_sharpe,
                "oos_metrics": oos_metrics,
                "oos_results": oos_results,
            }
        )

    # Stitch per-fold out-of-sample results into one continuous return stream.
    _, stitched_metrics = stitch_walk_forward_oos_results(
        fold_results,
        initial_capital=initial_capital,
        transaction_cost_bps=transaction_cost_bps,
        slippage_bps=slippage_bps,
    )

    # Return best params from the final fold (largest training set).
    final_params = fold_results[-1]["params"]
    if grid_results_callback is not None and final_fold_grid_results is not None:
        grid_results_callback(final_fold_grid_results)

    return final_params, stitched_metrics, fold_results


def _first_valid_parameter_combination(
    strategy_type: str,
    parameter_ranges: Mapping[str, range | list[int | float] | int | float],
) -> dict[str, int | float]:
    """Return the first valid scalar parameter combination for a strategy.

    Args:
        strategy_type: The strategy name.
        parameter_ranges: Scalar parameters or candidate parameter ranges.

    Returns:
        The first scalar parameter dictionary that passes strategy validation.

    Raises:
        ValueError: If no valid parameter combination exists.
    """
    valid_combinations = _valid_parameter_combinations(strategy_type, parameter_ranges)
    if not valid_combinations:
        raise ValueError(f"No valid parameter combinations for {strategy_type}")

    return valid_combinations[0]


def _valid_parameter_combinations(
    strategy_type: str,
    parameter_ranges: Mapping[str, range | list[int | float] | int | float],
) -> list[dict[str, int | float]]:
    """
    Return scalar parameter combinations that pass strategy validation.

    Args:
        strategy_type: The strategy being optimised.
        parameter_ranges: Candidate values for each parameter.

    Returns:
        Valid scalar parameter dictionaries for grid search.
    """
    param_names = list(parameter_ranges.keys())
    param_values = [_parameter_values(value) for value in parameter_ranges.values()]

    return [
        current_params
        for params in itertools.product(*param_values)
        if is_valid_strategy_params(
            strategy_type,
            current_params := dict(zip(param_names, params, strict=True)),
        )
    ]


def _parameter_values(
    value: range | list[int | float] | float,
) -> list[int | float]:
    """Return parameter candidate values from ranges, lists, or scalars."""
    if isinstance(value, range):
        return list(value)
    if isinstance(value, list):
        return value

    return [value]


def _candidate_pairs(
    top_companies: list[tuple[str, float]],
    same_company_check: Callable[[str, str], bool] | None = None,
    company_ciks: Mapping[str, str] | None = None,
) -> list[tuple[str, str]]:
    """Return ticker pairs after excluding likely same-company pairs."""
    ticker_pairs = list(
        itertools.combinations([company[0] for company in top_companies], 2)
    )
    if same_company_check is not None:
        return [
            pair for pair in ticker_pairs if not same_company_check(pair[0], pair[1])
        ]

    if company_ciks is not None:
        return [
            pair
            for pair in ticker_pairs
            if not is_same_company(pair[0], pair[1], company_ciks=company_ciks)
        ]

    return [pair for pair in ticker_pairs if not is_same_company(pair[0], pair[1])]


def run_backtest(
    data: pl.DataFrame,
    strategy_type: str,
    strategy_params: dict[str, Any],
    tickers: str | list[str],
    initial_capital: float = DEFAULT_INITIAL_CAPITAL,
    transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
    slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
    *,
    freeze_post_bankruptcy: bool = True,
    execution_price: str = DEFAULT_EXECUTION_PRICE,
) -> tuple[pl.DataFrame, dict]:
    """Execute a backtest using the selected strategy and trading assumptions.

    Args:
        data: Historical stock data.
        strategy_type: The type of strategy to use for the backtest.
        strategy_params: Additional parameters required for the strategy.
        tickers: The ticker or tickers used in the backtest.
        initial_capital: Starting capital for the backtest.
        transaction_cost_bps: Transaction cost per trade in basis points.
        slippage_bps: Slippage per trade in basis points.
        freeze_post_bankruptcy: Whether to freeze activity strictly after
            cumulative equity hits zero.
        execution_price: Execution price mode (``close`` or ``next_open``).

    Returns:
        A tuple containing the backtest results DataFrame and performance
        metrics.
    """
    validate_execution_price(execution_price)
    strategy = create_strategy(strategy_type, strategy_params)
    bt_kwargs: dict[str, Any] = {
        "initial_capital": initial_capital,
        "transaction_cost_bps": transaction_cost_bps,
        "slippage_bps": slippage_bps,
        "tickers": tickers,
    }
    if execution_price != DEFAULT_EXECUTION_PRICE:
        bt_kwargs["execution_price"] = execution_price
    backtester = Backtester(data, strategy, **bt_kwargs)
    results = backtester.run(freeze_post_bankruptcy=freeze_post_bankruptcy)
    metrics = backtester.get_performance_metrics()
    if metrics is None:
        raise ValueError("No results available for the selected ticker and date range")

    return results, metrics


def create_strategy(
    strategy_type: str, strategy_params: dict[str, Any]
) -> BaseStrategy:
    """
    Creates a trading strategy object based on the selected strategy type.

    Args:
        strategy_type: The type of trading strategy.
        strategy_params: A dictionary containing the strategy parameters.
    """
    if strategy_type not in TRADING_STRATEGIES:
        raise ValueError("Invalid strategy type")

    match strategy_type:
        case "Buy and Hold":
            return BuyAndHoldStrategy(strategy_params)
        case "Moving Average Crossover":
            return MovingAverageCrossoverStrategy(strategy_params)
        case "Mean Reversion":
            return MeanReversionStrategy(strategy_params)
        case "Pairs Trading":
            return PairsTradingStrategy(strategy_params)
        case _:
            raise ValueError(f"Unexpected strategy type: {strategy_type}")


_DEFAULT_BACKTESTER = Backtester
_DEFAULT_CREATE_STRATEGY = create_strategy
_DEFAULT_RUN_BACKTEST = run_backtest
_DEFAULT_OPTIMISE_STRATEGY_PARAMS = optimise_strategy_params
