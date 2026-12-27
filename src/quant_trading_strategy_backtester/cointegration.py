"""
Evaluate pair cointegration for pairs-trading selection and diagnostics.
"""

import math
from dataclasses import dataclass

import numpy as np
import polars as pl
from statsmodels.tsa.stattools import coint

COINTEGRATION_P_VALUE_THRESHOLD = 0.05
MIN_COINTEGRATION_OBSERVATIONS = 30


@dataclass(frozen=True)
class CointegrationResult:
    """Store the outcome of an Engle-Granger cointegration test."""

    is_cointegrated: bool
    p_value: float
    test_statistic: float
    critical_value_1pct: float
    critical_value_5pct: float
    critical_value_10pct: float
    reason: str | None = None


def evaluate_cointegration(
    data: pl.DataFrame,
    p_value_threshold: float = COINTEGRATION_P_VALUE_THRESHOLD,
) -> CointegrationResult:
    """Run a bidirectional Engle-Granger cointegration test on a pair.

    Require a positive OLS cointegrating slope in both regression directions
    (``Close_1 ~ Close_2`` and ``Close_2 ~ Close_1``) because pairs trading
    only trades positive hedge ratios, and require both directions to achieve
    a p-value strictly below ``p_value_threshold``. Report the conservative
    ``max(p1, p2)`` and its corresponding test statistic and critical values.

    Args:
        data: Pair price data containing Close_1 and Close_2.
        p_value_threshold: Exclusive upper bound for the conservative p-value.

    Returns:
        A cointegration test result with conservative p-value, critical
        values, and an explanatory reason when rejected.

    Raises:
        ValueError: If required price columns are missing.
    """
    if "Close_1" not in data.columns or "Close_2" not in data.columns:
        raise ValueError("Cointegration test requires Close_1 and Close_2 columns")

    cleaned_data = data.select(["Close_1", "Close_2"]).drop_nulls()
    if cleaned_data.height < MIN_COINTEGRATION_OBSERVATIONS:
        return _failed_result("Not enough observations for cointegration test")

    close_1 = cleaned_data["Close_1"].cast(pl.Float64).to_numpy()
    close_2 = cleaned_data["Close_2"].cast(pl.Float64).to_numpy()
    if not bool(np.isfinite(close_1).all() and np.isfinite(close_2).all()):
        return _failed_result("Price series contains non-finite values")
    if np.isclose(float(np.std(close_1)), 0.0) or np.isclose(
        float(np.std(close_2)), 0.0
    ):
        return _failed_result("Price series is constant")

    beta_12 = _ols_slope(close_1, close_2)
    beta_21 = _ols_slope(close_2, close_1)
    has_positive_slope = (
        math.isfinite(beta_12)
        and beta_12 > 0.0
        and math.isfinite(beta_21)
        and beta_21 > 0.0
    )

    try:
        stat_12, p_12, crit_12 = coint(
            close_1,
            close_2,
            trend="c",
            autolag="aic",
        )
        stat_21, p_21, crit_21 = coint(
            close_2,
            close_1,
            trend="c",
            autolag="aic",
        )
    except ValueError as exc:
        # np.linalg.LinAlgError subclasses ValueError.
        if not has_positive_slope:
            return _failed_result(
                "OLS cointegrating slope must be positive for pairs trading"
            )
        return _failed_result(f"Cointegration test failed: {exc}")

    p_value_12 = float(p_12)
    p_value_21 = float(p_21)
    if not (math.isfinite(p_value_12) and math.isfinite(p_value_21)):
        return _failed_result("Cointegration test returned a non-finite p-value")

    if p_value_21 > p_value_12:
        p_value = p_value_21
        test_statistic = float(stat_21)
        critical_values = crit_21
    else:
        p_value = p_value_12
        test_statistic = float(stat_12)
        critical_values = crit_12

    if not has_positive_slope:
        return CointegrationResult(
            is_cointegrated=False,
            p_value=p_value,
            test_statistic=test_statistic,
            critical_value_1pct=float(critical_values[0]),
            critical_value_5pct=float(critical_values[1]),
            critical_value_10pct=float(critical_values[2]),
            reason="OLS cointegrating slope must be positive for pairs trading",
        )

    is_cointegrated = p_value < p_value_threshold
    reason = (
        None
        if is_cointegrated
        else (
            f"Bidirectional Engle-Granger p-value ({p_value:.4f}) is not below "
            f"threshold ({p_value_threshold:.4f})"
        )
    )

    return CointegrationResult(
        is_cointegrated=is_cointegrated,
        p_value=p_value,
        test_statistic=test_statistic,
        critical_value_1pct=float(critical_values[0]),
        critical_value_5pct=float(critical_values[1]),
        critical_value_10pct=float(critical_values[2]),
        reason=reason,
    )


def _ols_slope(dependent: np.ndarray, regressor: np.ndarray) -> float:
    """Compute the OLS slope of dependent on regressor with an intercept."""
    dep_centred = dependent - float(np.mean(dependent))
    reg_centred = regressor - float(np.mean(regressor))
    denominator = float(np.dot(reg_centred, reg_centred))
    if not math.isfinite(denominator) or denominator <= 0.0:
        return float("nan")

    numerator = float(np.dot(dep_centred, reg_centred))
    return numerator / denominator


def _failed_result(reason: str) -> CointegrationResult:
    """Return a failed cointegration result with undefined statistics."""
    return CointegrationResult(
        is_cointegrated=False,
        p_value=float("nan"),
        test_statistic=float("nan"),
        critical_value_1pct=float("nan"),
        critical_value_5pct=float("nan"),
        critical_value_10pct=float("nan"),
        reason=reason,
    )
