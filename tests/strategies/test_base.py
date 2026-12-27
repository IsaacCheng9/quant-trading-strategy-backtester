"""
Tests for the base strategy class.
"""

from typing import Any

import polars as pl
import pytest

from quant_trading_strategy_backtester.strategies.base import BaseStrategy
from quant_trading_strategy_backtester.strategies.mean_reversion import (
    MeanReversionStrategy,
)
from quant_trading_strategy_backtester.strategies.moving_average_crossover import (
    MovingAverageCrossoverStrategy,
)
from quant_trading_strategy_backtester.strategies.pairs_trading import (
    PairsTradingStrategy,
)
from quant_trading_strategy_backtester.strategy_params import (
    is_valid_strategy_params,
    validate_strategy_params,
)


@pytest.mark.parametrize(
    "strategy_class,params",
    [
        (MovingAverageCrossoverStrategy, {"short_window": 5, "long_window": 20}),
        (MeanReversionStrategy, {"window": 5, "std_dev": 2.0}),
        (
            PairsTradingStrategy,
            {"window": 20, "entry_z_score": 2.0, "exit_z_score": 0.5},
        ),
    ],
)
def test_strategy_with_empty_data(
    strategy_class: type[BaseStrategy], params: dict[str, Any]
) -> None:
    empty_data = pl.DataFrame(
        schema=[("Close", pl.Float64)]
        if strategy_class != PairsTradingStrategy
        else [("Close_1", pl.Float64), ("Close_2", pl.Float64)]
    )
    strategy = strategy_class(params)
    signals = strategy.generate_signals(empty_data)

    assert isinstance(signals, pl.DataFrame)
    assert "Date" in signals.columns
    assert "signal" in signals.columns
    assert "position_change" in signals.columns
    assert signals.is_empty()


@pytest.mark.parametrize(
    ("strategy_type", "params", "error_match"),
    [
        ("Mean Reversion", {"window": 1, "std_dev": 2.0}, "at least 2"),
        (
            "Pairs Trading",
            {"window": 1, "entry_z_score": 2.0, "exit_z_score": 0.5},
            "at least 3",
        ),
        (
            "Pairs Trading",
            {"window": 2, "entry_z_score": 2.0, "exit_z_score": 0.5},
            "at least 3",
        ),
        ("Mean Reversion", {"window": 5, "std_dev": float("nan")}, "finite"),
        (
            "Pairs Trading",
            {"window": 5, "entry_z_score": float("inf"), "exit_z_score": 0.5},
            "finite",
        ),
    ],
)
def test_validate_strategy_params_rejects_degenerate_windows_and_non_finite(
    strategy_type: str, params: dict[str, Any], error_match: str
) -> None:
    """Verify minimum window bounds and finite numeric checks are enforced."""
    with pytest.raises(ValueError, match=error_match):
        validate_strategy_params(strategy_type, params)
    assert is_valid_strategy_params(strategy_type, params) is False


def test_validate_strategy_params_accepts_minimum_valid_windows() -> None:
    """Verify window=2 for Mean Reversion and window=3 for Pairs Trading pass."""
    validate_strategy_params("Mean Reversion", {"window": 2, "std_dev": 1.5})
    validate_strategy_params(
        "Pairs Trading",
        {"window": 3, "entry_z_score": 2.0, "exit_z_score": 0.5},
    )
    assert is_valid_strategy_params("Mean Reversion", {"window": 2, "std_dev": 1.5})
    assert is_valid_strategy_params(
        "Pairs Trading",
        {"window": 3, "entry_z_score": 2.0, "exit_z_score": 0.5},
    )


@pytest.mark.parametrize("max_net_exposure", [None, 0, 0.0, 0.25, 1, 1.0])
def test_validate_strategy_params_accepts_valid_max_net_exposure(
    max_net_exposure: float | int | None,
) -> None:
    """Verify Pairs Trading accepts None or finite max_net_exposure in [0, 1]."""
    params = {
        "window": 10,
        "entry_z_score": 2.0,
        "exit_z_score": 0.5,
        "max_net_exposure": max_net_exposure,
    }
    validate_strategy_params("Pairs Trading", params)
    assert is_valid_strategy_params("Pairs Trading", params) is True


@pytest.mark.parametrize(
    ("max_net_exposure", "error_match"),
    [
        (-0.01, "between 0.0 and 1.0"),
        (1.01, "between 0.0 and 1.0"),
        (float("nan"), "finite"),
        (float("inf"), "finite"),
        (float("-inf"), "finite"),
        (True, "numeric"),
        (False, "numeric"),
        ("0.2", "numeric"),
    ],
)
def test_validate_strategy_params_rejects_invalid_max_net_exposure(
    max_net_exposure: Any, error_match: str
) -> None:
    """Verify Pairs Trading rejects out-of-range, non-finite, or non-numeric caps."""
    params = {
        "window": 10,
        "entry_z_score": 2.0,
        "exit_z_score": 0.5,
        "max_net_exposure": max_net_exposure,
    }
    with pytest.raises(ValueError, match=error_match):
        validate_strategy_params("Pairs Trading", params)
    assert is_valid_strategy_params("Pairs Trading", params) is False
