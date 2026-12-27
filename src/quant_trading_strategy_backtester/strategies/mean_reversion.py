"""
Implements the mean reversion strategy, which is based on the assumption
that asset prices tend to revert to their mean over time.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import polars as pl

from quant_trading_strategy_backtester.strategies.base import BaseStrategy
from quant_trading_strategy_backtester.strategy_params import (
    validate_strategy_params,
)


@dataclass(frozen=True)
class MeanReversionIndicatorCache:
    """Store strictly causal rolling mean and std stats for grid search.

    Attributes:
        n_rows: Number of rows in the source price DataFrame.
        closes: Float64 Close values with nulls replaced by 0.0 (guarded by
            per-window validity masks).
        window_stats: Mapping from window size to ``(means, stds, row_valid)``
            lists where ``row_valid`` guarantees finite positive Close, finite
            mean, and finite positive std.
    """

    n_rows: int
    closes: list[float]
    window_stats: dict[int, tuple[list[float], list[float], list[bool]]]


class MeanReversionStrategy(BaseStrategy):
    """
    Implements the mean reversion strategy, which is based on the assumption
    that asset prices tend to revert to their mean over time. Prices are
    assumed to follow a normal distribution over time, and extreme deviations
    from the mean are statistically less likely to persist.  This strategy uses
    a moving average and standard deviation to create upper and lower price
    bands.

    Attributes:
        params: A dictionary containing the strategy parameters.
    """

    def __init__(self, params: dict[str, Any]):
        validate_strategy_params("Mean Reversion", params)
        super().__init__(params)
        # The number of days to calculate the moving average and standard
        # deviation.
        self.window = int(params["window"])
        # The number of standard deviations to use for the price bands. This
        # sets the upper and lower bands for buy and sell signals
        # (mean +/- std_dev).
        self.std_dev = float(params["std_dev"])

    def generate_signals(
        self,
        data: pl.DataFrame,
        initial_state: float | None = None,
        state_start_index: int = 0,
    ) -> pl.DataFrame:
        """Generate trading signals for the given price data.

        Requires a finite positive close price and positive rolling standard
        deviation; invalid rows exit to flat (0). Enters long (1) when the
        price falls below the lower band and short (-1) when it rises above
        the upper band. Open long positions flip directly to short (-1) on a
        gap above the upper band and otherwise exit to flat (0) at or above
        the rolling mean; open short positions flip directly to long (1) on a
        gap below the lower band and otherwise exit to flat (0) at or below
        the rolling mean.

        Args:
            data: A DataFrame containing the price data. Must have a 'Close'
                column.
            initial_state: Optional starting directional signal (-1.0, 0.0, or
                1.0) seeded immediately before ``state_start_index`` so
                walk-forward folds inherit actual prior portfolio state rather
                than a hypothetical training-window position.
            state_start_index: Zero-based row index at which ``initial_state``
                is seeded into the stateful signal machine.

        Returns:
            A DataFrame containing the generated trading signals. Columns
            include 'signal', 'mean', 'std', 'upper_band', 'lower_band', and
            'position_change'.

        Raises:
            ValueError: If ``state_start_index`` is negative or
                ``initial_state`` is not finite.
        """
        if state_start_index < 0:
            raise ValueError("state_start_index must be non-negative")
        if initial_state is not None and not math.isfinite(initial_state):
            raise ValueError("initial_state must be finite")

        if data.is_empty():
            return pl.DataFrame(
                schema=[
                    ("Date", pl.Date),
                    ("Close", pl.Float64),
                    ("mean", pl.Float64),
                    ("std", pl.Float64),
                    ("upper_band", pl.Float64),
                    ("lower_band", pl.Float64),
                    ("signal", pl.Float64),
                    ("position_change", pl.Float64),
                ]
            )

        indicators: pl.DataFrame = (
            data.select([pl.col("Date"), pl.col("Close").cast(pl.Float64)])
            .lazy()
            .with_columns(
                [
                    pl.col("Close")
                    .rolling_mean(
                        window_size=self.window,
                        min_samples=self.window,
                    )
                    .alias("mean"),
                    pl.col("Close")
                    .rolling_std(
                        window_size=self.window,
                        min_samples=self.window,
                    )
                    .alias("std"),
                ]
            )
            .with_columns(
                [
                    (pl.col("mean") + (self.std_dev * pl.col("std"))).alias(
                        "upper_band"
                    ),
                    (pl.col("mean") - (self.std_dev * pl.col("std"))).alias(
                        "lower_band"
                    ),
                ]
            )
            .collect()
        )
        seed_signal = float(initial_state) if initial_state is not None else None
        signal_values = self._generate_stateful_signals(
            indicators,
            initial_state=seed_signal,
            state_start_index=state_start_index,
        )
        position_changes = self._calculate_position_changes(
            signal_values,
            seed_signal=seed_signal,
            state_start_index=state_start_index,
        )

        return indicators.with_columns(
            [
                pl.Series("signal", signal_values, dtype=pl.Float64),
                pl.Series(
                    "position_change",
                    position_changes,
                    dtype=pl.Float64,
                ),
            ]
        )

    @classmethod
    def precompute_indicators(
        cls,
        data: pl.DataFrame,
        windows: Sequence[int],
    ) -> MeanReversionIndicatorCache:
        """Precompute strictly causal rolling mean and std per unique window.

        Args:
            data: Price DataFrame containing a ``Close`` column.
            windows: Candidate rolling window sizes to precompute.

        Returns:
            A ``MeanReversionIndicatorCache`` storing cast Close prices and
            per-window rolling statistics and row validity masks.
        """
        unique_windows = tuple(dict.fromkeys(windows))
        if data.is_empty():
            return MeanReversionIndicatorCache(
                n_rows=0,
                closes=[],
                window_stats={window: ([], [], []) for window in unique_windows},
            )

        close_f64 = pl.col("Close").cast(pl.Float64)
        base = data.select(
            [
                close_f64.alias("_close"),
                (
                    pl.col("Close").is_not_null()
                    & close_f64.is_finite()
                    & (close_f64 > 0.0)
                ).alias("_close_valid"),
            ]
        )
        computed = (
            base.lazy()
            .with_columns(
                [
                    pl.col("_close")
                    .rolling_mean(window_size=window, min_samples=window)
                    .alias(f"_mean_{window}")
                    for window in unique_windows
                ]
                + [
                    pl.col("_close")
                    .rolling_std(window_size=window, min_samples=window)
                    .alias(f"_std_{window}")
                    for window in unique_windows
                ]
            )
            .with_columns(
                [
                    (
                        pl.col("_close_valid")
                        & pl.col(f"_mean_{window}").is_not_null()
                        & pl.col(f"_mean_{window}").is_finite()
                        & pl.col(f"_std_{window}").is_not_null()
                        & pl.col(f"_std_{window}").is_finite()
                        & (pl.col(f"_std_{window}") > 0.0)
                    ).alias(f"_valid_{window}")
                    for window in unique_windows
                ]
            )
            .collect()
        )

        closes: list[float] = computed["_close"].fill_null(0.0).to_list()
        window_stats: dict[int, tuple[list[float], list[float], list[bool]]] = {}
        for window in unique_windows:
            means: list[float] = computed[f"_mean_{window}"].fill_null(0.0).to_list()
            stds: list[float] = computed[f"_std_{window}"].fill_null(0.0).to_list()
            row_valid: list[bool] = computed[f"_valid_{window}"].to_list()
            window_stats[window] = (means, stds, row_valid)

        return MeanReversionIndicatorCache(
            n_rows=computed.height,
            closes=closes,
            window_stats=window_stats,
        )

    def generate_signals_from_cache(
        self,
        cache: MeanReversionIndicatorCache,
        *,
        end: int | None = None,
    ) -> tuple[list[float], list[float]]:
        """Generate stateful signals and position changes from cached stats.

        Args:
            cache: Precomputed mean-reversion indicator cache.
            end: Optional prefix length to evaluate (for causal expanding
                walk-forward folds). Defaults to the full cached length.

        Returns:
            A tuple ``(signals, position_changes)`` matching
            ``generate_signals(data[:end])``.
        """
        n_rows = cache.n_rows if end is None else min(end, cache.n_rows)
        if n_rows <= 0:
            return [], []

        closes = cache.closes
        means, stds, row_valid = cache.window_stats[self.window]
        std_dev = self.std_dev
        isfinite = math.isfinite

        signals: list[float] = [0.0] * n_rows
        position_changes: list[float] = [0.0] * n_rows
        signal = 0.0
        previous_signal = 0.0

        for idx in range(n_rows):
            if not row_valid[idx]:
                signal = 0.0
            else:
                close_value = closes[idx]
                mean_value = means[idx]
                band_offset = std_dev * stds[idx]
                upper_band = mean_value + band_offset
                lower_band = mean_value - band_offset
                if not (
                    isfinite(upper_band)
                    and isfinite(lower_band)
                    and upper_band > lower_band
                ):
                    signal = 0.0
                elif signal > 0.0:
                    if close_value > upper_band:
                        signal = -1.0
                    elif close_value >= mean_value:
                        signal = 0.0
                    else:
                        signal = 1.0
                elif signal < 0.0:
                    if close_value < lower_band:
                        signal = 1.0
                    elif close_value <= mean_value:
                        signal = 0.0
                    else:
                        signal = -1.0
                elif close_value < lower_band:
                    signal = 1.0
                elif close_value > upper_band:
                    signal = -1.0

            signals[idx] = signal
            if signal != previous_signal:
                position_changes[idx] = signal - previous_signal
                previous_signal = signal

        return signals, position_changes

    def _generate_stateful_signals(
        self,
        indicators: pl.DataFrame,
        initial_state: float | None = None,
        state_start_index: int = 0,
    ) -> list[float]:
        """Generate mean-reversion signals using entry and exit state."""
        n_rows = indicators.height
        if n_rows == 0:
            return []

        cast_frame = indicators.select(
            [
                pl.col("Close").cast(pl.Float64, strict=False),
                pl.col("mean").cast(pl.Float64, strict=False),
                pl.col("std").cast(pl.Float64, strict=False),
                pl.col("upper_band").cast(pl.Float64, strict=False),
                pl.col("lower_band").cast(pl.Float64, strict=False),
            ]
        )
        closes: list[float | None] = cast_frame["Close"].to_list()
        means: list[float | None] = cast_frame["mean"].to_list()
        stds: list[float | None] = cast_frame["std"].to_list()
        upper_bands: list[float | None] = cast_frame["upper_band"].to_list()
        lower_bands: list[float | None] = cast_frame["lower_band"].to_list()

        isfinite = math.isfinite
        signal = 0.0
        signals: list[float] = [0.0] * n_rows

        for idx in range(n_rows):
            if initial_state is not None and idx == state_start_index:
                signal = initial_state

            close = closes[idx]
            mean = means[idx]
            std = stds[idx]
            upper_band = upper_bands[idx]
            lower_band = lower_bands[idx]

            if (
                close is None
                or mean is None
                or std is None
                or upper_band is None
                or lower_band is None
                or not (
                    isfinite(close)
                    and close > 0.0
                    and isfinite(mean)
                    and isfinite(std)
                    and std > 0.0
                    and isfinite(upper_band)
                    and isfinite(lower_band)
                    and upper_band > lower_band
                )
            ):
                signal = 0.0
            elif signal > 0.0:
                if close > upper_band:
                    signal = -1.0
                elif close >= mean:
                    signal = 0.0
                else:
                    signal = 1.0
            elif signal < 0.0:
                if close < lower_band:
                    signal = 1.0
                elif close <= mean:
                    signal = 0.0
                else:
                    signal = -1.0
            elif close < lower_band:
                signal = 1.0
            elif close > upper_band:
                signal = -1.0

            signals[idx] = signal

        return signals

    @staticmethod
    def _calculate_position_changes(
        signals: list[float],
        seed_signal: float | None = None,
        state_start_index: int = 0,
    ) -> list[float]:
        """Calculate signal changes from a flat or seeded starting position."""
        previous_signal = 0.0
        position_changes: list[float] = []
        for idx, signal in enumerate(signals):
            if seed_signal is not None and idx == state_start_index:
                previous_signal = seed_signal
            position_changes.append(signal - previous_signal)
            previous_signal = signal

        return position_changes
