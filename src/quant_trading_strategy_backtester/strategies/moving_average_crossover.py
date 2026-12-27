"""
Implements the moving average crossover strategy, which is based on the
crossover of short-term and long-term moving averages of the closing price.
"""

from typing import Any

import polars as pl

from quant_trading_strategy_backtester.strategies.base import BaseStrategy
from quant_trading_strategy_backtester.strategy_params import (
    validate_strategy_params,
)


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
            data.select([pl.col("Date"), pl.col("Close")])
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
