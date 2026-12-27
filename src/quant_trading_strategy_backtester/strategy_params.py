"""
Validate trading strategy parameter dictionaries.
"""

import math
from collections.abc import Mapping
from typing import Any


def validate_strategy_params(strategy_type: str, params: Mapping[str, Any]) -> None:
    """
    Validate strategy parameters for a concrete strategy instance.

    Args:
        strategy_type: The strategy name.
        params: Scalar parameter values for the strategy.

    Raises:
        ValueError: If any required parameter is missing or invalid.
    """
    match strategy_type:
        case "Buy and Hold":
            return
        case "Moving Average Crossover":
            short_window = _require_positive_int(params, "short_window")
            long_window = _require_positive_int(params, "long_window")
            if short_window >= long_window:
                raise ValueError("short_window must be less than long_window")
        case "Mean Reversion":
            window = _require_positive_int(params, "window")
            if window < 2:
                raise ValueError("window must be at least 2")
            _require_positive_float(params, "std_dev")
        case "Pairs Trading":
            window = _require_positive_int(params, "window")
            if window < 3:
                raise ValueError("window must be at least 3")
            entry_z_score = _require_positive_float(params, "entry_z_score")
            exit_z_score = _require_positive_float(params, "exit_z_score")
            if exit_z_score >= entry_z_score:
                raise ValueError("exit_z_score must be less than entry_z_score")
            if "max_net_exposure" in params and params["max_net_exposure"] is not None:
                max_net_exposure = float(_require_number(params, "max_net_exposure"))
                if not 0.0 <= max_net_exposure <= 1.0:
                    raise ValueError(
                        "max_net_exposure must be between 0.0 and 1.0 inclusive"
                    )
        case _:
            raise ValueError(f"Unexpected strategy type: {strategy_type}")


def is_valid_strategy_params(strategy_type: str, params: Mapping[str, Any]) -> bool:
    """
    Return whether a strategy parameter dictionary is valid.

    Args:
        strategy_type: The strategy name.
        params: Scalar parameter values for the strategy.

    Returns:
        True when the parameter dictionary passes validation.
    """
    try:
        validate_strategy_params(strategy_type, params)
    except ValueError:
        return False

    return True


def _require_positive_int(params: Mapping[str, Any], name: str) -> int:
    """Return a required positive integer parameter."""
    value = _require_number(params, name)
    int_value = int(value)
    if int_value != value:
        raise ValueError(f"{name} must be an integer")
    if int_value <= 0:
        raise ValueError(f"{name} must be positive")

    return int_value


def _require_positive_float(params: Mapping[str, Any], name: str) -> float:
    """Return a required positive numeric parameter."""
    value = float(_require_number(params, name))
    if value <= 0:
        raise ValueError(f"{name} must be positive")

    return value


def _require_number(params: Mapping[str, Any], name: str) -> int | float:
    """Return a required non-boolean numeric parameter."""
    if name not in params:
        raise ValueError(f"Missing required parameter: {name}")

    value = params[name]
    if isinstance(value, bool) or not isinstance(value, int | float):
        # Keep all strategy parameter validation under one public exception type.
        raise ValueError(f"{name} must be numeric")  # noqa: TRY004
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")

    return value
