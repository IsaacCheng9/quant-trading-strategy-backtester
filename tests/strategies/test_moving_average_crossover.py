"""
Tests for the Moving Average Crossover strategy class.
"""

import random
from datetime import date, timedelta

import polars as pl
import pytest

from quant_trading_strategy_backtester.strategies.moving_average_crossover import (
    MovingAverageCrossoverStrategy,
)


def test_moving_average_crossover_strategy_initialisation() -> None:
    params = {"short_window": 5, "long_window": 20}
    strategy = MovingAverageCrossoverStrategy(params)
    assert strategy.short_window == 5
    assert strategy.long_window == 20


def test_moving_average_crossover_rejects_invalid_windows() -> None:
    params = {"short_window": 20, "long_window": 20}

    with pytest.raises(ValueError, match="short_window must be less"):
        MovingAverageCrossoverStrategy(params)


def test_moving_average_crossover_strategy_generate_signals(
    mock_polars_data: pl.DataFrame,
) -> None:
    params = {"short_window": 5, "long_window": 20}
    strategy = MovingAverageCrossoverStrategy(params)
    signals = strategy.generate_signals(mock_polars_data)
    assert isinstance(signals, pl.DataFrame)
    EXPECTED_COLS = {"signal", "short_mavg", "long_mavg", "position_change"}
    for col in EXPECTED_COLS:
        assert col in signals.columns
    assert signals["signal"].is_in([0.0, 1.0]).all()


def test_moving_average_crossover_strategy_with_mock_polars_data():
    # Create mock data
    start_date = date(2023, 1, 1)
    dates = [start_date + timedelta(days=i) for i in range(100)]

    # Create a price series with a clear trend change
    prices = (
        [100 + i for i in range(50)]  # Uptrend
        + [150 - i for i in range(50)]  # Downtrend
    )

    mock_polars_data = pl.DataFrame({"Date": dates, "Close": prices})

    # Strategy parameters
    params = {"short_window": 10, "long_window": 30}

    strategy = MovingAverageCrossoverStrategy(params)

    # Generate signals
    signals = strategy.generate_signals(mock_polars_data)

    # Check if signals are generated correctly
    assert signals["signal"].sum() > 0, "No buy signals generated"
    assert (
        signals["signal"].value_counts().filter(pl.col("signal") == 1.0)["count"][0] > 0
    ), "No buy signals (1) generated"
    assert (
        signals["signal"].value_counts().filter(pl.col("signal") == 0.0)["count"][0] > 0
    ), "No sell signals (0) generated"

    # Check if the strategy generates a buy signal when short MA crosses above long MA
    crossover_indices = signals.filter(
        pl.col("short_mavg") > pl.col("long_mavg")
    ).select("Date")
    assert len(crossover_indices) > 0, "No crossover detected"
    crossover_index = crossover_indices.row(0)[0]
    assert signals.filter(pl.col("Date") == crossover_index)["signal"].item() == 1.0, (
        "Buy signal not generated at crossover"
    )

    # Check if the strategy generates a sell signal when short MA crosses below long MA
    crossunder_indices = signals.filter(
        pl.col("short_mavg") < pl.col("long_mavg")
    ).select("Date")
    assert len(crossunder_indices) > 0, "No crossunder detected"
    crossunder_index = crossunder_indices.row(-1)[0]
    assert signals.filter(pl.col("Date") == crossunder_index)["signal"].item() == 0.0, (
        "Sell signal not generated at crossunder"
    )

    # Check if position changes are calculated correctly
    non_zero_changes = signals.filter(pl.col("position_change") != 0)
    assert len(non_zero_changes) > 0, "No position changes"
    assert signals["position_change"].abs().sum() > 0, "No position changes"


@pytest.mark.parametrize(
    "bad_price",
    [0.0, -5.0, float("nan"), float("inf"), float("-inf"), None],
)
def test_moving_average_crossover_flattens_on_non_positive_or_non_finite_close(
    bad_price: float | None,
) -> None:
    """Verify non-positive, null, or non-finite Close forces signal to 0.0."""
    start_date = date(2023, 1, 1)
    # Uptrend establishes signal == 1.0 at index 3, then index 4 hits bad_price.
    prices: list[float | None] = [100.0, 110.0, 120.0, 130.0, bad_price]
    dates = [start_date + timedelta(days=i) for i in range(len(prices))]
    data = pl.DataFrame(
        {
            "Date": dates,
            "Close": pl.Series(prices, dtype=pl.Float64),
        }
    )

    strategy = MovingAverageCrossoverStrategy({"short_window": 2, "long_window": 3})
    signals = strategy.generate_signals(data)

    assert signals["signal"][2] == 1.0
    assert signals["signal"][3] == 1.0
    assert signals["signal"][4] == 0.0
    assert signals["position_change"][4] == -1.0


def test_moving_average_crossover_indicator_cache_parity_and_causal_slicing() -> None:
    """Verify cached rolling means match generate_signals and have no look-ahead."""
    start_date = date(2023, 1, 1)
    prices: list[float | None] = (
        [100.0 + float(i) for i in range(30)]
        + [None, 0.0, -5.0, float("nan"), float("inf")]
        + [130.0 - 0.8 * float(i) for i in range(45)]
    )
    dates = [start_date + timedelta(days=i) for i in range(len(prices))]
    data = pl.DataFrame({"Date": dates, "Close": pl.Series(prices, dtype=pl.Float64)})

    cache = MovingAverageCrossoverStrategy.precompute_indicators(data, [3, 5, 10, 20])
    for short_w, long_w in [(3, 10), (5, 20), (10, 20)]:
        strategy = MovingAverageCrossoverStrategy(
            {"short_window": short_w, "long_window": long_w}
        )
        full_uncached = strategy.generate_signals(data)
        full_sig, full_chg = strategy.generate_signals_from_cache(cache)
        assert full_sig.tolist() == full_uncached["signal"].to_list()
        assert full_chg.tolist() == full_uncached["position_change"].to_list()

        # Prefix slicing full-series cache must match computing directly on data[:k].
        for prefix_len in (0, 15, 36, 60, cache.n_rows + 5):
            prefix_uncached = strategy.generate_signals(data[:prefix_len])
            prefix_sig, prefix_chg = strategy.generate_signals_from_cache(
                cache, end=prefix_len
            )
            assert prefix_sig.tolist() == prefix_uncached["signal"].to_list()
            assert prefix_chg.tolist() == prefix_uncached["position_change"].to_list()


def test_moving_average_crossover_float32_cache_parity() -> None:
    """Verify Float32 inputs match exactly between cached and uncached paths."""
    rng = random.Random(42)
    start_date = date(2023, 1, 1)
    n_rows = 120
    dates = [start_date + timedelta(days=i) for i in range(n_rows)]
    prices = [1_000_000.0 + rng.gauss(0.0, 0.5) for _ in range(n_rows)]
    data = pl.DataFrame({"Date": dates, "Close": pl.Series(prices, dtype=pl.Float32)})

    cache = MovingAverageCrossoverStrategy.precompute_indicators(data, [3, 5, 10, 20])
    for short_w, long_w in [(3, 10), (5, 20)]:
        strategy = MovingAverageCrossoverStrategy(
            {"short_window": short_w, "long_window": long_w}
        )
        uncached = strategy.generate_signals(data)
        assert uncached["Close"].dtype == pl.Float64
        assert float(uncached["signal"].sum()) > 0.0
        cached_sig, cached_chg = strategy.generate_signals_from_cache(cache)
        assert cached_sig.tolist() == uncached["signal"].to_list()
        assert cached_chg.tolist() == uncached["position_change"].to_list()

        for prefix_len in (50, 90):
            prefix_uncached = strategy.generate_signals(data[:prefix_len])
            prefix_sig, prefix_chg = strategy.generate_signals_from_cache(
                cache, end=prefix_len
            )
            assert prefix_sig.tolist() == prefix_uncached["signal"].to_list()
            assert prefix_chg.tolist() == prefix_uncached["position_change"].to_list()
