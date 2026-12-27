"""
Tests for the Mean Reversion strategy class.
"""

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
