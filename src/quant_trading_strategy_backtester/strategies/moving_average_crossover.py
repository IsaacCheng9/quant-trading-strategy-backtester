"""
Implements the moving average crossover strategy, which is based on the
crossover of short-term and long-term moving averages of the closing price.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from quant_trading_strategy_backtester.strategies.base import BaseStrategy
from quant_trading_strategy_backtester.strategy_params import (
    validate_strategy_params,
)


@dataclass(frozen=True)
class MovingAverageIndicatorCache:
    """Store strictly causal precomputed moving averages for grid search.

    Attributes:
        n_rows: Number of rows in the source price DataFrame.
        close_valid: Boolean array marking finite positive Close prices.
        rolling_means: Mapping from window size to float64 rolling means
            with Polars nulls represented as NaN.
    """

    n_rows: int
    close_valid: np.ndarray
    rolling_means: dict[int, np.ndarray]


class MovingAverageCrossoverStrategy(BaseStrategy):
    """
    Implements the moving average crossover strategy, which is based on the
    crossover of short-term and long-term moving averages of the closing price.
    This strategy aims to identify and follows market trends. The short-term
    moving average is more responsive to price changes, while the long-term
    moving average represents the overall trend direction.

    Attributes:
        params: A dictionary containing the strategy parameters.
    """

    def __init__(self, params: dict[str, Any]):
        validate_strategy_params("Moving Average Crossover", params)
        super().__init__(params)
        # The number of days for the short-term and long-term moving average.
        self.short_window = int(params["short_window"])
        self.long_window = int(params["long_window"])

    def generate_signals(self, data: pl.DataFrame) -> pl.DataFrame:
        """
        Generates trading signals for the given data.

        A buy signal (1) is generated when the short-term moving average
        crosses above the long-term moving average. The strategy maintains the
        position until the short-term moving average crosses below the
        long-term moving average.

        Args:
            data: A DataFrame containing the price data. Must have a 'Close'
                  column.

        Returns:
            A DataFrame containing the generated trading signals. Columns
            include 'signal', 'short_mavg', 'long_mavg', and 'position_change'.
        """
        if data.is_empty():
            return pl.DataFrame(
                schema=[
                    ("Date", pl.Date),
                    ("Close", pl.Float64),
                    ("short_mavg", pl.Float64),
                    ("long_mavg", pl.Float64),
                    ("signal", pl.Float64),
                    ("position_change", pl.Float64),
                ]
            )

        valid_signal = (
            pl.col("Close").is_not_null()
            & pl.col("Close").is_finite()
            & (pl.col("Close") > 0)
            & pl.col("short_mavg").is_not_null()
            & pl.col("short_mavg").is_finite()
            & pl.col("long_mavg").is_not_null()
            & pl.col("long_mavg").is_finite()
        )

        signals: pl.DataFrame = (
            data.select([pl.col("Date"), pl.col("Close").cast(pl.Float64)])
            .lazy()
            .with_columns(
                [
                    pl.col("Close")
                    .rolling_mean(
                        window_size=self.short_window,
                        min_samples=self.short_window,
                    )
                    .alias("short_mavg"),
                    pl.col("Close")
                    .rolling_mean(
                        window_size=self.long_window,
                        min_samples=self.long_window,
                    )
                    .alias("long_mavg"),
                ]
            )
            .with_columns(
                [
                    # If the short-term moving average is above the long-term
                    # moving average on a valid positive close, generate a buy
                    # signal; otherwise stay or exit flat.
                    pl.when(valid_signal & (pl.col("short_mavg") > pl.col("long_mavg")))
                    .then(1.0)
                    .otherwise(0.0)
                    .alias("signal")
                ]
            )
            .with_columns(
                [pl.col("signal").diff().fill_null(0.0).alias("position_change")]
            )
            .collect()
        )

        return signals

    @classmethod
    def precompute_indicators(
        cls,
        data: pl.DataFrame,
        windows: Sequence[int],
    ) -> MovingAverageIndicatorCache:
        """Precompute strictly causal rolling means for unique window sizes.

        Args:
            data: Price DataFrame containing a ``Close`` column.
            windows: Candidate moving-average window sizes to precompute.

        Returns:
            A ``MovingAverageIndicatorCache`` containing close validity flags
            and per-window rolling mean arrays.
        """
        unique_windows = tuple(dict.fromkeys(windows))
        if data.is_empty():
            return MovingAverageIndicatorCache(
                n_rows=0,
                close_valid=np.empty(0, dtype=np.bool_),
                rolling_means={
                    window: np.empty(0, dtype=np.float64) for window in unique_windows
                },
            )

        close_f64 = pl.col("Close").cast(pl.Float64)
        exprs: list[pl.Expr] = [
            (
                pl.col("Close").is_not_null()
                & close_f64.is_finite()
                & (close_f64 > 0.0)
            ).alias("_close_valid"),
            *[
                close_f64.rolling_mean(window_size=window, min_samples=window)
                .fill_null(float("nan"))
                .alias(f"_m_{window}")
                for window in unique_windows
            ],
        ]
        computed = data.select(exprs)
        close_valid = computed["_close_valid"].to_numpy().astype(np.bool_, copy=False)
        rolling_means = {
            window: computed[f"_m_{window}"].to_numpy().astype(np.float64, copy=False)
            for window in unique_windows
        }
        return MovingAverageIndicatorCache(
            n_rows=computed.height,
            close_valid=close_valid,
            rolling_means=rolling_means,
        )

    def generate_signals_from_cache(
        self,
        cache: MovingAverageIndicatorCache,
        *,
        end: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generate binary crossover signals and position changes from cache.

        Args:
            cache: Precomputed moving-average indicator cache.
            end: Optional prefix length to evaluate (for causal expanding
                walk-forward folds). Defaults to the full cached length.

        Returns:
            A tuple ``(signals, position_changes)`` of float64 NumPy arrays
            matching ``generate_signals(data[:end])``.
        """
        n_rows = cache.n_rows if end is None else min(end, cache.n_rows)
        if n_rows <= 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

        short_mavg = cache.rolling_means[self.short_window][:n_rows]
        long_mavg = cache.rolling_means[self.long_window][:n_rows]
        close_valid = cache.close_valid[:n_rows]

        valid = close_valid & np.isfinite(short_mavg) & np.isfinite(long_mavg)
        signals = np.where(valid & (short_mavg > long_mavg), 1.0, 0.0)
        position_changes = np.empty(n_rows, dtype=np.float64)
        position_changes[0] = 0.0
        position_changes[1:] = np.diff(signals)
        return signals, position_changes
