"""
Tests for the Mean Reversion strategy class.
"""

import random
from datetime import date, timedelta

import polars as pl
import pytest

from quant_trading_strategy_backtester.strategies.mean_reversion import (
    MeanReversionStrategy,
)


def test_mean_reversion_strategy_initialisation() -> None:
    params = {"window": 20, "std_dev": 2.0}
    strategy = MeanReversionStrategy(params)
    assert strategy.window == 20
    assert strategy.std_dev == 2.0


@pytest.mark.parametrize(
    ("params", "error"),
    [
        ({"window": 0, "std_dev": 2.0}, "window must be positive"),
        ({"window": 20, "std_dev": 0.0}, "std_dev must be positive"),
    ],
)
def test_mean_reversion_rejects_invalid_parameters(
    params: dict[str, float], error: str
) -> None:
    with pytest.raises(ValueError, match=error):
        MeanReversionStrategy(params)


def test_mean_reversion_strategy_generate_signals(
    mock_polars_data: pl.DataFrame,
) -> None:
    params = {"window": 5, "std_dev": 2.0}
    strategy = MeanReversionStrategy(params)
    signals = strategy.generate_signals(mock_polars_data)
    assert isinstance(signals, pl.DataFrame)
    EXPECTED_COLS = {
        "signal",
        "mean",
        "std",
        "upper_band",
        "lower_band",
        "position_change",
    }
    for col in EXPECTED_COLS:
        assert col in signals.columns
    assert signals["signal"].is_in([0.0, 1.0, -1.0]).all()


def test_mean_reversion_holds_long_position_until_mean_cross() -> None:
    start_date = date(2023, 1, 1)
    dates = [start_date + timedelta(days=i) for i in range(9)]
    prices = [100.0, 100.0, 100.0, 100.0, 100.0, 80.0, 85.0, 90.0, 95.0]
    data = pl.DataFrame({"Date": dates, "Close": prices})

    strategy = MeanReversionStrategy({"window": 5, "std_dev": 1.0})
    signals = strategy.generate_signals(data)

    assert signals["signal"].to_list() == [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        1.0,
        1.0,
        0.0,
    ]
    assert signals["position_change"].to_list() == [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        -1.0,
    ]


def test_mean_reversion_holds_short_position_until_mean_cross() -> None:
    start_date = date(2023, 1, 1)
    dates = [start_date + timedelta(days=i) for i in range(9)]
    prices = [100.0, 100.0, 100.0, 100.0, 100.0, 120.0, 115.0, 110.0, 105.0]
    data = pl.DataFrame({"Date": dates, "Close": prices})

    strategy = MeanReversionStrategy({"window": 5, "std_dev": 1.0})
    signals = strategy.generate_signals(data)

    assert signals["signal"].to_list() == [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -1.0,
        -1.0,
        -1.0,
        0.0,
    ]
    assert signals["position_change"].to_list() == [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -1.0,
        0.0,
        0.0,
        1.0,
    ]


def test_mean_reversion_stays_flat_when_volatility_is_zero() -> None:
    start_date = date(2023, 1, 1)
    dates = [start_date + timedelta(days=i) for i in range(10)]
    data = pl.DataFrame({"Date": dates, "Close": [100.0] * len(dates)})

    strategy = MeanReversionStrategy({"window": 5, "std_dev": 2.0})
    signals = strategy.generate_signals(data)

    assert (signals["std"].drop_nulls() == 0.0).all()
    assert (signals["signal"] == 0.0).all()
    assert (signals["position_change"] == 0.0).all()


def test_mean_reversion_empty_data_uses_mean_reversion_schema() -> None:
    empty_data = pl.DataFrame(schema=[("Date", pl.Date), ("Close", pl.Float64)])

    strategy = MeanReversionStrategy({"window": 5, "std_dev": 2.0})
    signals = strategy.generate_signals(empty_data)

    assert signals.is_empty()
    assert signals.schema == {
        "Date": pl.Date,
        "Close": pl.Float64,
        "mean": pl.Float64,
        "std": pl.Float64,
        "upper_band": pl.Float64,
        "lower_band": pl.Float64,
        "signal": pl.Float64,
        "position_change": pl.Float64,
    }


@pytest.mark.parametrize("bad_price", [0.0, -5.0])
def test_mean_reversion_flattens_and_blocks_non_positive_prices(
    bad_price: float,
) -> None:
    """Verify zero or negative prices flatten open trades and block entry."""
    start_date = date(2023, 1, 1)
    # Row 5 enters long (80 < lower_band), row 6 hits bad_price and must exit
    # to flat, and row 7 hits bad_price again while flat and must stay flat.
    prices = [100.0, 100.0, 100.0, 100.0, 100.0, 80.0, bad_price, bad_price]
    dates = [start_date + timedelta(days=i) for i in range(len(prices))]
    data = pl.DataFrame({"Date": dates, "Close": prices})

    strategy = MeanReversionStrategy({"window": 5, "std_dev": 1.0})
    signals = strategy.generate_signals(data)

    assert signals["signal"].to_list() == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    assert signals["position_change"].to_list() == [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        -1.0,
        0.0,
    ]


def test_mean_reversion_flips_directly_long_to_short_on_band_gap() -> None:
    """Verify a gap above the upper band flips an open long to short."""
    start_date = date(2023, 1, 1)
    prices = [100.0, 100.0, 100.0, 100.0, 100.0, 80.0, 140.0]
    dates = [start_date + timedelta(days=i) for i in range(len(prices))]
    data = pl.DataFrame({"Date": dates, "Close": prices})

    strategy = MeanReversionStrategy({"window": 5, "std_dev": 1.0})
    signals = strategy.generate_signals(data)

    assert signals["Close"][6] > signals["upper_band"][6]
    assert signals["signal"].to_list() == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0]
    assert signals["position_change"].to_list() == [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        -2.0,
    ]


def test_mean_reversion_flips_directly_short_to_long_on_band_gap() -> None:
    """Verify a gap below the lower band flips an open short to long."""
    start_date = date(2023, 1, 1)
    prices = [100.0, 100.0, 100.0, 100.0, 100.0, 120.0, 60.0]
    dates = [start_date + timedelta(days=i) for i in range(len(prices))]
    data = pl.DataFrame({"Date": dates, "Close": prices})

    strategy = MeanReversionStrategy({"window": 5, "std_dev": 1.0})
    signals = strategy.generate_signals(data)

    assert signals["Close"][6] < signals["lower_band"][6]
    assert signals["signal"].to_list() == [0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1.0]
    assert signals["position_change"].to_list() == [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        -1.0,
        2.0,
    ]


def test_mean_reversion_seeds_initial_state_at_boundary_index() -> None:
    """Verify seeding overrides hypothetical prior state inside hold bands."""
    start_date = date(2023, 1, 1)
    # Row 5 enters LONG (80 < lower_band); rows 6-7 stay inside the LONG hold
    # band (lower_band < price < mean); row 8 crosses mean and exits.
    prices = [100.0, 100.0, 100.0, 100.0, 100.0, 80.0, 85.0, 90.0, 95.0]
    dates = [start_date + timedelta(days=i) for i in range(len(prices))]
    data = pl.DataFrame({"Date": dates, "Close": prices})

    strategy = MeanReversionStrategy({"window": 5, "std_dev": 1.0})

    # Seed FLAT (0.0) at index 6 so the hold band drops row 5's LONG.
    seeded_flat = strategy.generate_signals(
        data, initial_state=0.0, state_start_index=6
    )
    assert seeded_flat["signal"][6:].to_list() == [0.0, 0.0, 0.0]
    assert seeded_flat["position_change"][6:].to_list() == [0.0, 0.0, 0.0]

    # Seed SHORT (-1.0) at index 6: close=85 is below mean so SHORT exits to 0.
    seeded_short = strategy.generate_signals(
        data, initial_state=-1.0, state_start_index=6
    )
    assert seeded_short["signal"][6:].to_list() == [0.0, 0.0, 0.0]
    assert seeded_short["position_change"][6:].to_list() == [1.0, 0.0, 0.0]

    # Seed LONG (1.0) at index 6: matches unseeded carry through mean cross.
    seeded_long = strategy.generate_signals(
        data, initial_state=1.0, state_start_index=6
    )
    assert seeded_long["signal"][6:].to_list() == [1.0, 1.0, 0.0]
    assert seeded_long["position_change"][6:].to_list() == [0.0, 0.0, -1.0]

    with pytest.raises(ValueError, match="non-negative"):
        strategy.generate_signals(data, initial_state=0.0, state_start_index=-1)
    with pytest.raises(ValueError, match="finite"):
        strategy.generate_signals(data, initial_state=float("nan"))


def test_mean_reversion_indicator_cache_parity_and_causal_slicing() -> None:
    """Verify cached rolling mean/std match generate_signals with zero look-ahead."""
    start_date = date(2023, 1, 1)
    prices: list[float | None] = [
        100.0,
        102.0,
        98.0,
        101.0,
        99.0,
        82.0,
        88.0,
        95.0,
        118.0,
        112.0,
        104.0,
        None,
        0.0,
        -3.0,
        float("nan"),
        100.0,
        100.0,
        100.0,
        100.0,
        100.0,
        125.0,
        70.0,
        95.0,
        105.0,
        102.0,
        98.0,
        115.0,
        90.0,
        100.0,
        101.0,
    ]
    dates = [start_date + timedelta(days=i) for i in range(len(prices))]
    data = pl.DataFrame({"Date": dates, "Close": pl.Series(prices, dtype=pl.Float64)})

    cache = MeanReversionStrategy.precompute_indicators(data, [4, 7])
    for window in (4, 7):
        for std_dev in (0.75, 1.5):
            strategy = MeanReversionStrategy({"window": window, "std_dev": std_dev})
            uncached = strategy.generate_signals(data)
            cached_sig, cached_chg = strategy.generate_signals_from_cache(cache)
            assert cached_sig == uncached["signal"].to_list()
            assert cached_chg == uncached["position_change"].to_list()

            for prefix_len in (0, 10, 18, 25, cache.n_rows + 5):
                prefix_uncached = strategy.generate_signals(data[:prefix_len])
                prefix_sig, prefix_chg = strategy.generate_signals_from_cache(
                    cache, end=prefix_len
                )
                assert prefix_sig == prefix_uncached["signal"].to_list()
                assert prefix_chg == prefix_uncached["position_change"].to_list()


def test_mean_reversion_float32_cache_parity() -> None:
    """Verify Float32 inputs match exactly between cached and uncached paths."""
    rng = random.Random(42)
    start_date = date(2023, 1, 1)
    n_rows = 120
    dates = [start_date + timedelta(days=i) for i in range(n_rows)]
    prices = [1_000_000.0 + rng.gauss(0.0, 0.5) for _ in range(n_rows)]
    data = pl.DataFrame({"Date": dates, "Close": pl.Series(prices, dtype=pl.Float32)})

    cache = MeanReversionStrategy.precompute_indicators(data, [5, 10])
    for window in (5, 10):
        for std_dev in (0.75, 1.25):
            strategy = MeanReversionStrategy({"window": window, "std_dev": std_dev})
            uncached = strategy.generate_signals(data)
            assert uncached["Close"].dtype == pl.Float64
            assert any(sig != 0.0 for sig in uncached["signal"].to_list())
            cached_sig, cached_chg = strategy.generate_signals_from_cache(cache)
            assert cached_sig == uncached["signal"].to_list()
            assert cached_chg == uncached["position_change"].to_list()

            for prefix_len in (50, 90):
                prefix_uncached = strategy.generate_signals(data[:prefix_len])
                prefix_sig, prefix_chg = strategy.generate_signals_from_cache(
                    cache, end=prefix_len
                )
                assert prefix_sig == prefix_uncached["signal"].to_list()
                assert prefix_chg == prefix_uncached["position_change"].to_list()
