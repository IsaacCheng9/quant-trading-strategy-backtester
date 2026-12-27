"""
Tests for pair cointegration diagnostics.
"""

import numpy as np
import polars as pl
import pytest

from quant_trading_strategy_backtester.cointegration import evaluate_cointegration


def test_cointegration_accepts_stationary_linear_relationship() -> None:
    """Verify Engle-Granger accepts a stationary pair relationship."""
    rng = np.random.default_rng(42)
    close_2 = np.cumsum(rng.normal(0, 1, 300)) + 100
    close_1 = 5 + 2 * close_2 + rng.normal(0, 0.5, 300)
    data = pl.DataFrame({"Close_1": close_1, "Close_2": close_2})

    result = evaluate_cointegration(data)

    assert result.is_cointegrated
    assert result.p_value < 0.05
    assert result.reason is None


def test_cointegration_rejects_independent_random_walks() -> None:
    """Verify Engle-Granger rejects unrelated random walks."""
    rng = np.random.default_rng(12)
    close_1 = np.cumsum(rng.normal(0, 1, 300)) + 100
    close_2 = np.cumsum(rng.normal(0, 1, 300)) + 50
    data = pl.DataFrame({"Close_1": close_1, "Close_2": close_2})

    result = evaluate_cointegration(data)

    assert not result.is_cointegrated
    assert result.p_value > 0.05


def test_cointegration_rejects_short_series() -> None:
    """Verify short samples are rejected rather than force-ranked."""
    data = pl.DataFrame({"Close_1": [1.0, 2.0], "Close_2": [2.0, 3.0]})

    result = evaluate_cointegration(data)

    assert not result.is_cointegrated
    assert result.reason == "Not enough observations for cointegration test"


def test_cointegration_requires_pair_close_columns() -> None:
    """Verify missing pair columns fail clearly."""
    data = pl.DataFrame({"Close": [1.0, 2.0, 3.0]})

    with pytest.raises(ValueError, match="Close_1 and Close_2"):
        evaluate_cointegration(data)


def test_cointegration_rejects_negative_ols_slope() -> None:
    """Verify negatively sloped cointegrated series are rejected."""
    rng = np.random.default_rng(7)
    close_2 = np.cumsum(rng.normal(0, 1, 300)) + 200.0
    close_1 = 500.0 - 1.5 * close_2 + rng.normal(0, 0.3, 300)
    data = pl.DataFrame({"Close_1": close_1, "Close_2": close_2})

    result = evaluate_cointegration(data)

    assert not result.is_cointegrated
    assert result.reason is not None
    assert "positive" in result.reason.lower()


def test_cointegration_uses_conservative_bidirectional_p_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify both directions must pass and max(p1, p2) is reported."""
    rng = np.random.default_rng(42)
    close_2 = np.cumsum(rng.normal(0, 1, 100)) + 100.0
    close_1 = 5.0 + 2.0 * close_2 + rng.normal(0, 0.5, 100)
    data = pl.DataFrame({"Close_1": close_1, "Close_2": close_2})

    # Direction 1 passes (p=0.01) while direction 2 fails (p=0.08).
    responses = iter(
        [
            (-4.2, 0.01, np.array([-3.9, -3.3, -3.0])),
            (-2.1, 0.08, np.array([-3.95, -3.35, -3.05])),
        ]
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.cointegration.coint",
        lambda *_args, **_kwargs: next(responses),
    )

    result = evaluate_cointegration(data, p_value_threshold=0.05)

    assert not result.is_cointegrated
    assert result.p_value == pytest.approx(0.08)
    assert result.test_statistic == pytest.approx(-2.1)
    assert result.critical_value_5pct == pytest.approx(-3.35)
    assert result.reason is not None
    assert "0.0800" in result.reason

    # Boundary case: p_value equal to threshold must not pass (strict <).
    boundary_responses = iter(
        [
            (-3.3, 0.05, np.array([-3.9, -3.3, -3.0])),
            (-3.4, 0.04, np.array([-3.9, -3.3, -3.0])),
        ]
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.cointegration.coint",
        lambda *_args, **_kwargs: next(boundary_responses),
    )

    boundary_result = evaluate_cointegration(data, p_value_threshold=0.05)

    assert not boundary_result.is_cointegrated
    assert boundary_result.p_value == pytest.approx(0.05)
    assert boundary_result.reason is not None
