"""
Contains tests for the Backtester class and its methods.
"""

import datetime
import math
from itertools import pairwise
from typing import Any

import numpy as np
import polars as pl
import pytest
from conftest import MockHoldingStrategy

from quant_trading_strategy_backtester.backtester import (
    DEFAULT_EXECUTION_PRICE,
    DEFAULT_OPTIMISATION_METRIC,
    EXECUTION_PRICE_MODES,
    OPTIMISATION_METRICS,
    TRADING_DAYS_PER_YEAR,
    Backtester,
    _calculate_calmar_ratio,
    _can_use_vectorised_long_only,
    build_trade_ledger,
    calculate_round_trip_trade_analytics,
    freeze_post_bankruptcy_results,
    precompute_pairs_asset_returns,
    precompute_single_asset_returns,
    score_binary_long_only_signals,
    score_optimisation_returns,
    score_pairs_signals,
    score_single_asset_signals,
    simulate_pairs_next_open_positions,
    simulate_pairs_positions,
    simulate_single_asset_next_open_positions,
    simulate_single_asset_positions,
    validate_execution_price,
    validate_optimisation_options,
)
from quant_trading_strategy_backtester.models import StrategyModel
from quant_trading_strategy_backtester.storage import InMemoryStrategyStore
from quant_trading_strategy_backtester.strategies.base import BaseStrategy
from quant_trading_strategy_backtester.strategies.buy_and_hold import BuyAndHoldStrategy
from quant_trading_strategy_backtester.strategies.mean_reversion import (
    MeanReversionStrategy,
)
from quant_trading_strategy_backtester.strategies.moving_average_crossover import (
    MovingAverageCrossoverStrategy,
)
from quant_trading_strategy_backtester.strategies.pairs_trading import (
    PairsTradingStrategy,
)


class MockPairsWeightedStrategy(BaseStrategy):
    """A mock pairs strategy with predetermined leg weights."""

    def __init__(self, params: dict[str, Any]):
        super().__init__(params)
        self.signals = params["signals"]
        self.leg_1_weights = params["leg_1_weights"]
        self.leg_2_weights = params["leg_2_weights"]

    def generate_signals(self, data: pl.DataFrame) -> pl.DataFrame:
        """Return predetermined pair signals and leg weights."""
        leg_1_weight_changes = _calculate_changes(self.leg_1_weights)
        leg_2_weight_changes = _calculate_changes(self.leg_2_weights)

        return data.select(
            [pl.col("Date"), pl.col("Close_1"), pl.col("Close_2")]
        ).with_columns(
            [
                pl.Series("signal", self.signals),
                pl.Series("leg_1_weight", self.leg_1_weights),
                pl.Series("leg_2_weight", self.leg_2_weights),
                pl.Series("leg_1_weight_change", leg_1_weight_changes),
                pl.Series("leg_2_weight_change", leg_2_weight_changes),
                pl.Series("signal", self.signals)
                .diff()
                .fill_null(0)
                .alias("position_change"),
            ]
        )


def _calculate_changes(values: list[float]) -> list[float]:
    """Return first differences while treating the first value as an entry."""
    return [values[0]] + [current - previous for previous, current in pairwise(values)]


@pytest.mark.parametrize(
    "strategy_class,params,data_fixture",
    [
        (
            MovingAverageCrossoverStrategy,
            {"short_window": 5, "long_window": 20},
            "mock_polars_data",
        ),
        (MeanReversionStrategy, {"window": 5, "std_dev": 2.0}, "mock_polars_data"),
        (
            PairsTradingStrategy,
            {"window": 20, "entry_z_score": 2.0, "exit_z_score": 0.5},
            "mock_polars_pairs_data",
        ),
    ],
)
def test_backtester_initialisation(
    request: pytest.FixtureRequest,
    strategy_class: type[BaseStrategy],
    params: dict[str, Any],
    data_fixture: str,
) -> None:
    data = request.getfixturevalue(data_fixture)
    strategy = strategy_class(params)
    backtester = Backtester(data, strategy)

    # Compare DataFrames
    assert backtester.data.shape == data.shape
    for col in data.columns:
        assert (backtester.data[col] == data[col]).all()

    assert isinstance(backtester.strategy, strategy_class)
    assert backtester.initial_capital == 100000.0


@pytest.mark.parametrize(
    "strategy_class,params,data_fixture",
    [
        (
            MovingAverageCrossoverStrategy,
            {"short_window": 5, "long_window": 20},
            "mock_polars_data",
        ),
        (MeanReversionStrategy, {"window": 5, "std_dev": 2.0}, "mock_polars_data"),
        (
            PairsTradingStrategy,
            {"window": 20, "entry_z_score": 2.0, "exit_z_score": 0.5},
            "mock_polars_pairs_data",
        ),
    ],
)
def test_backtester_run(
    request: pytest.FixtureRequest,
    strategy_class: type[BaseStrategy],
    params: dict[str, Any],
    data_fixture: str,
) -> None:
    data = request.getfixturevalue(data_fixture)
    strategy = strategy_class(params)
    backtester = Backtester(data, strategy)
    results = backtester.run()
    assert isinstance(results, pl.DataFrame)
    EXPECTED_COLS = {
        "position_change",
        "gross_strategy_returns",
        "transaction_costs",
        "strategy_returns",
        "trade_turnover",
        "cumulative_transaction_costs",
        "gross_cumulative_returns",
        "cumulative_returns",
        "equity_curve",
    }
    for col in EXPECTED_COLS:
        assert col in results.columns


@pytest.mark.parametrize(
    "strategy_class,params,data_fixture",
    [
        (
            MovingAverageCrossoverStrategy,
            {"short_window": 5, "long_window": 20},
            "mock_polars_data",
        ),
        (MeanReversionStrategy, {"window": 5, "std_dev": 2.0}, "mock_polars_data"),
        (
            PairsTradingStrategy,
            {"window": 20, "entry_z_score": 2.0, "exit_z_score": 0.5},
            "mock_polars_pairs_data",
        ),
    ],
)
def test_backtester_get_performance_metrics(
    request: pytest.FixtureRequest,
    strategy_class: type[BaseStrategy],
    params: dict[str, Any],
    data_fixture: str,
) -> None:
    data = request.getfixturevalue(data_fixture)
    strategy = strategy_class(params)
    backtester = Backtester(data, strategy)
    backtester.run()
    metrics = backtester.get_performance_metrics()
    assert isinstance(metrics, dict)
    EXPECTED_METRICS = {
        "Total Return",
        "Gross Total Return",
        "Sharpe Ratio",
        "Sortino Ratio",
        "Calmar Ratio",
        "Max Drawdown",
        "Max Drawdown Duration",
        "Total Costs",
        "Cost Drag",
        "Trade Events",
        "Total Turnover",
    }
    for metric in EXPECTED_METRICS:
        assert metric in metrics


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
def test_backtester_with_invalid_data(
    strategy_class: type[BaseStrategy], params: dict[str, Any]
) -> None:
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(10)]
    if strategy_class == PairsTradingStrategy:
        invalid_data = pl.DataFrame(
            {
                "Date": dates,
                "Close_1": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                # Missing Close_2 column
            }
        )
    else:
        invalid_data = pl.DataFrame(
            {
                "Date": dates,
                # Missing Close column
                "Open": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            }
        )

    strategy = strategy_class(params)
    backtester = Backtester(invalid_data, strategy)

    with pytest.raises((KeyError, ValueError, pl.exceptions.ColumnNotFoundError)):
        backtester.run()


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
def test_backtester_with_insufficient_data_all_strategies(
    strategy_class: type[BaseStrategy], params: dict[str, Any]
) -> None:
    dates = [datetime.date(2020, 1, 1), datetime.date(2020, 1, 2)]
    if strategy_class == PairsTradingStrategy:
        insufficient_data = pl.DataFrame(
            {
                "Date": dates,
                "Close_1": [100, 101],
                "Close_2": [100, 102],
            }
        )
    else:
        insufficient_data = pl.DataFrame(
            {
                "Date": dates,
                "Close": [100, 101],
            }
        )

    strategy = strategy_class(params)
    backtester = Backtester(insufficient_data, strategy)
    results = backtester.run()

    # Check that no meaningful trading occurred
    # Allow for small floating-point errors
    assert abs(results["position_change"].sum()) < 1e-6
    # Check that the equity curve doesn't change significantly
    assert abs(results["equity_curve"].tail(1)[0] - backtester.initial_capital) < 1e-6
    # Check that cumulative returns are close to 1 (no significant change)
    assert abs(results["cumulative_returns"].tail(1)[0] - 1) < 1e-6
    # Verify that the DataFrame has the expected number of rows
    assert len(results) == len(insufficient_data)


def test_backtester_save_results(sqlite_store, session_factory, mock_polars_data):
    """Verify Backtester.save_results persists structured strategy results."""
    strategy = MovingAverageCrossoverStrategy({"short_window": 5, "long_window": 20})
    backtester = Backtester(mock_polars_data, strategy, tickers="AAPL")
    backtester.run()

    saved = backtester.save_results(store=sqlite_store)

    assert saved is True
    with session_factory() as session:
        saved_strategy = (
            session.query(StrategyModel)
            .filter_by(name="MovingAverageCrossoverStrategy")
            .first()
        )

    assert saved_strategy is not None
    assert saved_strategy.parameters == {"long_window": 20, "short_window": 5}
    assert saved_strategy.tickers == "AAPL"
    assert saved_strategy.total_return is not None
    assert saved_strategy.sharpe_ratio is None
    assert saved_strategy.max_drawdown is not None


def test_build_strategy_record_handles_unrun_empty_and_date_dtypes() -> None:
    """Verify build_strategy_record guards empty states and date dtypes."""
    empty_data = pl.DataFrame(schema={"Date": pl.Date, "Close": pl.Float64})
    unrun_bt = Backtester(
        pl.DataFrame(
            {
                "Date": [datetime.date(2020, 1, 1), datetime.date(2020, 1, 2)],
                "Close": [100.0, 101.0],
            }
        ),
        BuyAndHoldStrategy({}),
        tickers="AAPL",
    )
    with pytest.raises(ValueError, match="hasn't been run"):
        unrun_bt.build_strategy_record()

    empty_bt = Backtester(empty_data, BuyAndHoldStrategy({}), tickers="AAPL")
    empty_bt.run()
    assert empty_bt.get_performance_metrics() is None
    with pytest.raises(ValueError, match="no results"):
        empty_bt.build_strategy_record()

    # Non-empty results with empty input data must raise clearly.
    unrun_bt.run()
    unrun_bt.data = empty_data
    with pytest.raises(ValueError, match="data is empty"):
        unrun_bt.build_strategy_record()

    # Verify both pl.Date and pl.Datetime columns extract start/end dates.
    date_bt = Backtester(
        pl.DataFrame(
            {
                "Date": [datetime.date(2020, 1, 2), datetime.date(2020, 1, 5)],
                "Close": [100.0, 105.0],
            }
        ),
        BuyAndHoldStrategy({}),
        tickers="AAPL",
    )
    date_bt.run()
    date_record = date_bt.build_strategy_record()
    assert date_record.start_date == datetime.date(2020, 1, 2)
    assert date_record.end_date == datetime.date(2020, 1, 5)

    dt_bt = Backtester(
        pl.DataFrame(
            {
                "Date": [
                    datetime.datetime(2020, 2, 3, 15, 0, tzinfo=datetime.UTC),
                    datetime.datetime(2020, 2, 6, 15, 0, tzinfo=datetime.UTC),
                ],
                "Close": [100.0, 102.0],
            }
        ),
        BuyAndHoldStrategy({}),
        tickers="MSFT",
    )
    dt_bt.run()
    dt_record = dt_bt.build_strategy_record()
    assert dt_record.start_date == datetime.date(2020, 2, 3)
    assert dt_record.end_date == datetime.date(2020, 2, 6)


def test_returns_captured_while_holding_position():
    """
    Verifies that returns are captured for all days while holding a position,
    not just on the day after entry.
    """
    # Create data with known daily returns:
    # Day 1 -> 2: +10%, Day 2 -> 3: +10%, Day 3 -> 4: +10%, Day 4 -> 5: -10%
    data = pl.DataFrame(
        {
            "Date": [
                datetime.date(2020, 1, 1),
                datetime.date(2020, 1, 2),
                datetime.date(2020, 1, 3),
                datetime.date(2020, 1, 4),
                datetime.date(2020, 1, 5),
            ],
            "Close": [100.0, 110.0, 121.0, 133.1, 119.79],
        }
    )

    # Signal: flat, then long for 3 days, then flat
    # signal = [0, 1, 1, 1, 0]
    # position_change = [0, 1, 0, 0, -1]  (signal.diff())
    signals = [0.0, 1.0, 1.0, 1.0, 0.0]
    strategy = MockHoldingStrategy({"signals": signals})
    backtester = Backtester(data, strategy)
    results = backtester.run()

    # Expected strategy returns (using signal.shift(1)):
    # Day 1: signal.shift(1) = null -> 0, return = 0
    # Day 2: signal.shift(1) = 0, return = 0 (not in position yesterday)
    # Day 3: signal.shift(1) = 1, return = +10% (in position yesterday)
    # Day 4: signal.shift(1) = 1, return = +10% (in position yesterday)
    # Day 5: signal.shift(1) = 1, return = -10% (in position yesterday)
    strategy_returns = results["strategy_returns"].to_list()

    # Days 3-5 should capture ~10% return
    assert abs(strategy_returns[2] - 0.10) < 0.001, (
        f"Day 3 should capture ~10% return, got {strategy_returns[2]}"
    )
    assert abs(strategy_returns[3] - 0.10) < 0.001, (
        f"Day 4 should capture ~10% return, got {strategy_returns[3]}"
    )
    assert abs(strategy_returns[4] - (-0.10)) < 0.01, (
        f"Day 5 should capture ~-10% return, got {strategy_returns[4]}"
    )

    # Cumulative return should be ~(1.1 * 1.1 * 0.9) - 1 = 8.9%
    total_return = float(results["cumulative_returns"].tail(1).item()) - 1
    expected_return = (1.10 * 1.10 * 0.90) - 1  # ~8.9%
    assert abs(total_return - expected_return) < 0.01, (
        f"Total return should be ~{expected_return:.1%}, got {total_return:.1%}"
    )


def test_transaction_costs_reduce_returns():
    """
    Verify that transaction costs reduce returns proportionally to the
    number and size of position changes.
    """
    data = pl.DataFrame(
        {
            "Date": [
                datetime.date(2020, 1, 1),
                datetime.date(2020, 1, 2),
                datetime.date(2020, 1, 3),
                datetime.date(2020, 1, 4),
                datetime.date(2020, 1, 5),
            ],
            "Close": [100.0, 110.0, 121.0, 133.1, 119.79],
        }
    )

    signals = [0.0, 1.0, 1.0, 1.0, 0.0]
    strategy = MockHoldingStrategy({"signals": signals})

    # Run without costs.
    bt_no_costs = Backtester(data, strategy, transaction_cost_bps=0.0, slippage_bps=0.0)
    results_no_costs = bt_no_costs.run()
    return_no_costs = float(results_no_costs["cumulative_returns"].tail(1).item())

    # Run with costs (10bps transaction + 5bps slippage).
    bt_with_costs = Backtester(
        data, strategy, transaction_cost_bps=10.0, slippage_bps=5.0
    )
    results_with_costs = bt_with_costs.run()
    return_with_costs = float(results_with_costs["cumulative_returns"].tail(1).item())

    assert return_with_costs < return_no_costs, (
        "Returns with transaction costs should be lower"
    )

    # There are 2 position changes (entry on day 2, exit on day 5),
    # each costing 15bps = 0.0015 of traded post-move notional, converted
    # to start-of-bar equity units via (1 + gross_return).
    cost_per_trade = 15.0 / 10_000
    gross_returns = results_with_costs["gross_strategy_returns"].to_list()
    returns_no = results_no_costs["strategy_returns"].to_list()
    returns_with = results_with_costs["strategy_returns"].to_list()

    for i in range(len(returns_no)):
        turnover = abs(results_with_costs["trade_turnover"][i])
        expected_diff = max(1.0 + gross_returns[i], 0.0) * turnover * cost_per_trade
        actual_diff = returns_no[i] - returns_with[i]
        assert abs(actual_diff - expected_diff) < 1e-10, (
            f"Day {i + 1}: expected cost deduction {expected_diff}, got {actual_diff}"
        )


def test_backtester_reports_cost_attribution_metrics():
    """
    Verify that performance metrics include gross returns and cost drag.
    """
    data = pl.DataFrame(
        {
            "Date": [
                datetime.date(2020, 1, 1),
                datetime.date(2020, 1, 2),
                datetime.date(2020, 1, 3),
                datetime.date(2020, 1, 4),
            ],
            "Close": [100.0, 110.0, 121.0, 133.1],
        }
    )
    signals = [0.0, 1.0, 1.0, 0.0]
    strategy = MockHoldingStrategy({"signals": signals})
    backtester = Backtester(data, strategy, transaction_cost_bps=10.0, slippage_bps=5.0)

    results = backtester.run()
    metrics = backtester.get_performance_metrics()
    assert metrics is not None

    assert results["gross_strategy_returns"].to_list() == pytest.approx(
        [0.0, 0.0, 0.1, 0.1]
    )
    # Day 4 exits after a +10% move, so start-of-bar exit cost is 1.1 * 0.0015.
    assert results["transaction_costs"].to_list() == pytest.approx(
        [0.0, 0.0015, 0.0, 0.00165]
    )
    assert metrics["Gross Total Return"] > metrics["Total Return"]
    assert metrics["Total Costs"] == pytest.approx(0.00315)
    assert metrics["Cost Drag"] > 0
    assert metrics["Trade Events"] == 2
    assert metrics["Total Turnover"] == 2


def test_backtester_reports_downside_and_drawdown_risk_metrics() -> None:
    """
    Verify downside risk, drawdown depth, and drawdown duration metrics.
    """
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(6)]
    strategy_returns = [0.0, -0.1, -1 / 9, 0.375, -1 / 11, 0.2]
    equity_curve = [100_000.0, 90_000.0, 80_000.0, 110_000.0, 100_000.0, 120_000.0]
    cumulative_returns = [equity / 100_000.0 for equity in equity_curve]
    results = pl.DataFrame(
        {
            "Date": dates,
            "signal": [1.0] * 6,
            "position_change": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "gross_strategy_returns": strategy_returns,
            "strategy_returns": strategy_returns,
            "transaction_costs": [0.0] * 6,
            "trade_turnover": [0.0] * 6,
            "gross_cumulative_returns": cumulative_returns,
            "cumulative_returns": cumulative_returns,
            "cumulative_transaction_costs": [0.0] * 6,
            "equity_curve": equity_curve,
        }
    )
    backtester = Backtester(
        pl.DataFrame({"Date": dates, "Close": [100.0] * 6}),
        BuyAndHoldStrategy({}),
    )
    backtester.results = results

    metrics = backtester.get_performance_metrics()
    assert metrics is not None

    risk_returns = strategy_returns[1:]
    downside_deviation = math.sqrt(
        sum(min(return_value, 0.0) ** 2 for return_value in risk_returns)
        / len(risk_returns)
    )
    expected_sortino = (
        (TRADING_DAYS_PER_YEAR**0.5)
        * (sum(risk_returns) / len(risk_returns))
        / downside_deviation
    )
    expected_calmar = (
        1.2 ** (TRADING_DAYS_PER_YEAR / (len(strategy_returns) - 1)) - 1
    ) / 0.2

    assert metrics["Sortino Ratio"] == pytest.approx(expected_sortino)
    assert metrics["Calmar Ratio"] == pytest.approx(expected_calmar)
    assert metrics["Max Drawdown"] == pytest.approx(-0.2)
    assert metrics["Max Drawdown Duration"] == 2


def test_get_performance_metrics_include_initial_period_calmar() -> None:
    """Verify include_initial_period uses all result rows for Calmar."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(4)]
    strategy_returns = [0.05, -0.1, 0.2, 0.1]
    cumulative_returns = []
    running = 1.0
    for ret in strategy_returns:
        running *= 1 + ret
        cumulative_returns.append(running)
    equity_curve = [100_000.0 * value for value in cumulative_returns]

    results = pl.DataFrame(
        {
            "Date": dates,
            "signal": [1.0] * 4,
            "position_change": [0.0] * 4,
            "gross_strategy_returns": strategy_returns,
            "strategy_returns": strategy_returns,
            "transaction_costs": [0.0] * 4,
            "trade_turnover": [0.0] * 4,
            "gross_cumulative_returns": cumulative_returns,
            "cumulative_returns": cumulative_returns,
            "cumulative_transaction_costs": [0.0] * 4,
            "equity_curve": equity_curve,
        }
    )
    backtester = Backtester(
        pl.DataFrame({"Date": dates, "Close": [100.0] * 4}),
        BuyAndHoldStrategy({}),
    )
    backtester.results = results

    cold_start_metrics = backtester.get_performance_metrics(
        include_initial_period=False
    )
    validation_metrics = backtester.get_performance_metrics(include_initial_period=True)
    assert cold_start_metrics is not None
    assert validation_metrics is not None

    total_return = cumulative_returns[-1] - 1
    max_drawdown = abs(cold_start_metrics["Max Drawdown"])
    expected_cold_calmar = (
        (1 + total_return) ** (TRADING_DAYS_PER_YEAR / 3) - 1
    ) / max_drawdown
    expected_validation_calmar = (
        (1 + total_return) ** (TRADING_DAYS_PER_YEAR / 4) - 1
    ) / max_drawdown

    assert cold_start_metrics["Calmar Ratio"] == pytest.approx(expected_cold_calmar)
    assert validation_metrics["Calmar Ratio"] == pytest.approx(
        expected_validation_calmar
    )
    assert validation_metrics["Calmar Ratio"] != pytest.approx(
        cold_start_metrics["Calmar Ratio"]
    )


def test_drawdown_includes_initial_capital_baseline() -> None:
    """Verify that entry costs create drawdown from initial capital."""
    dates = [datetime.date(2020, 1, day) for day in range(1, 4)]
    data = pl.DataFrame({"Date": dates, "Close": [100.0] * 3})
    backtester = Backtester(
        data,
        BuyAndHoldStrategy({}),
        initial_capital=100_000.0,
        transaction_cost_bps=500.0,
        slippage_bps=0.0,
    )

    backtester.run()
    metrics = backtester.get_performance_metrics()
    assert metrics is not None

    assert metrics["Total Return"] == pytest.approx(-0.05)
    assert metrics["Max Drawdown"] == pytest.approx(-0.05)
    assert metrics["Max Drawdown Duration"] == 3


def test_default_transaction_costs_reduce_returns():
    """
    Verify that the default transaction costs (5bps each) produce
    lower returns than explicitly zero costs.
    """
    data = pl.DataFrame(
        {
            "Date": [
                datetime.date(2020, 1, 1),
                datetime.date(2020, 1, 2),
                datetime.date(2020, 1, 3),
            ],
            "Close": [100.0, 110.0, 121.0],
        }
    )

    signals = [0.0, 1.0, 1.0]
    strategy = MockHoldingStrategy({"signals": signals})

    bt_default = Backtester(data, strategy)
    bt_zero = Backtester(data, strategy, transaction_cost_bps=0.0, slippage_bps=0.0)

    results_default = bt_default.run()
    results_zero = bt_zero.run()

    default_cum = float(results_default["cumulative_returns"].tail(1).item())
    zero_cum = float(results_zero["cumulative_returns"].tail(1).item())
    assert default_cum < zero_cum, (
        "Default costs should produce lower returns than zero costs"
    )


def test_buy_and_hold_charges_initial_entry_cost_only():
    """
    Verify that buy and hold pays costs on entry rather than on every row.
    """
    data = pl.DataFrame(
        {
            "Date": [
                datetime.date(2020, 1, 1),
                datetime.date(2020, 1, 2),
                datetime.date(2020, 1, 3),
            ],
            "Close": [100.0, 110.0, 121.0],
        }
    )
    strategy = BuyAndHoldStrategy({})

    bt_no_costs = Backtester(
        data,
        strategy,
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    results_no_costs = bt_no_costs.run()

    bt_with_costs = Backtester(
        data,
        strategy,
        transaction_cost_bps=5.0,
        slippage_bps=3.0,
    )
    results_with_costs = bt_with_costs.run()

    cost_per_trade = 8.0 / 10_000
    return_diffs = [
        no_cost - with_cost
        for no_cost, with_cost in zip(
            results_no_costs["strategy_returns"],
            results_with_costs["strategy_returns"],
            strict=True,
        )
    ]

    assert return_diffs == [cost_per_trade, 0.0, 0.0]
    assert results_with_costs["position_change"].to_list() == [1.0, 0.0, 0.0]


def test_pairs_returns_use_normalised_leg_weights():
    """
    Verify that pairs returns use the previous day's normalised leg weights.
    """
    data = pl.DataFrame(
        {
            "Date": [
                datetime.date(2020, 1, 1),
                datetime.date(2020, 1, 2),
                datetime.date(2020, 1, 3),
            ],
            "Close_1": [100.0, 110.0, 121.0],
            "Close_2": [100.0, 100.0, 100.0],
        }
    )
    strategy = MockPairsWeightedStrategy(
        {
            "signals": [0.0, 1.0, 1.0],
            "leg_1_weights": [0.0, 1 / 3, 1 / 3],
            "leg_2_weights": [0.0, -2 / 3, -2 / 3],
        }
    )

    backtester = Backtester(data, strategy, transaction_cost_bps=0.0, slippage_bps=0.0)
    results = backtester.run()

    assert results["strategy_returns"].to_list() == pytest.approx([0.0, 0.0, 0.1 / 3])


def test_pairs_costs_use_leg_weight_changes():
    """
    Verify that pairs costs are charged on leg turnover, not signal changes.
    """
    data = pl.DataFrame(
        {
            "Date": [
                datetime.date(2020, 1, 1),
                datetime.date(2020, 1, 2),
                datetime.date(2020, 1, 3),
                datetime.date(2020, 1, 4),
            ],
            "Close_1": [100.0, 100.0, 100.0, 100.0],
            "Close_2": [100.0, 100.0, 100.0, 100.0],
        }
    )
    strategy = MockPairsWeightedStrategy(
        {
            "signals": [0.0, 1.0, 1.0, 1.0],
            "leg_1_weights": [0.0, 0.5, 1 / 3, 1 / 3],
            "leg_2_weights": [0.0, -0.5, -2 / 3, -2 / 3],
        }
    )

    backtester = Backtester(data, strategy, transaction_cost_bps=10.0, slippage_bps=5.0)
    results = backtester.run()

    cost_rate = 15.0 / 10_000
    assert results["pair_turnover"].to_list() == pytest.approx([0.0, 1.0, 1 / 3, 0.0])
    assert results["trade_turnover"].to_list() == pytest.approx([0.0, 1.0, 1 / 3, 0.0])
    assert results["transaction_costs"].to_list() == pytest.approx(
        [0.0, cost_rate, cost_rate / 3, 0.0]
    )
    assert results["strategy_returns"].to_list() == pytest.approx(
        [0.0, -cost_rate, -(cost_rate / 3), 0.0]
    )
    assert results["position_change"].to_list() == [0.0, 1.0, 0.0, 0.0]


def test_pairs_returns_are_invariant_to_second_leg_price_scale() -> None:
    """Verify that quotation scale does not change pair returns or costs."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(80)]
    close_2 = [100.0 + i for i in range(80)]
    residuals = [0.0] * 80
    for index in range(40, 50):
        residuals[index] = 20.0
    for index in range(60, 70):
        residuals[index] = -20.0
    close_1 = [10.0 + 2.0 * close_2[index] + residuals[index] for index in range(80)]
    data = pl.DataFrame({"Date": dates, "Close_1": close_1, "Close_2": close_2})
    scaled_data = data.with_columns((pl.col("Close_2") * 10.0).alias("Close_2"))
    params = {"window": 10, "entry_z_score": 1.5, "exit_z_score": 0.5}

    base_results = Backtester(data, PairsTradingStrategy(params)).run()
    scaled_results = Backtester(
        scaled_data,
        PairsTradingStrategy(params),
    ).run()

    assert base_results["signal"].to_list() == scaled_results["signal"].to_list()
    for column in [
        "leg_1_weight",
        "leg_2_weight",
        "trade_turnover",
        "gross_strategy_returns",
        "transaction_costs",
        "strategy_returns",
        "cumulative_returns",
    ]:
        assert base_results[column].to_list() == pytest.approx(
            scaled_results[column].to_list()
        )


def test_trade_ledger_records_single_asset_entries_and_exits():
    """
    Verify that the trade ledger captures entry, exit, costs, and holding time.
    """
    data = pl.DataFrame(
        {
            "Date": [
                datetime.date(2020, 1, 1),
                datetime.date(2020, 1, 2),
                datetime.date(2020, 1, 3),
                datetime.date(2020, 1, 4),
            ],
            "Close": [100.0, 110.0, 121.0, 133.1],
        }
    )
    strategy = MockHoldingStrategy({"signals": [0.0, 1.0, 1.0, 0.0]})
    backtester = Backtester(data, strategy, transaction_cost_bps=10.0, slippage_bps=5.0)
    results = backtester.run()

    ledger = build_trade_ledger(results)

    assert ledger["Action"].to_list() == ["Enter Long", "Exit Long"]
    assert ledger["Reason"].to_list() == [
        "Strategy signal changed",
        "Strategy signal changed",
    ]
    # Day 4 exits after a +10% move, so start-of-bar exit cost is 1.1 * 0.0015.
    assert ledger["Transaction Costs"].to_list() == pytest.approx([0.0015, 0.00165])
    assert ledger["Holding Period Days"].to_list() == [None, 2]


def test_trade_ledger_normalises_datetime_dates():
    """
    Verify that live datetime dates can be rendered in the trade ledger.
    """
    data = pl.DataFrame(
        {
            "Date": [
                datetime.datetime(2020, 1, 1, tzinfo=datetime.UTC),
                datetime.datetime(2020, 1, 2, tzinfo=datetime.UTC),
                datetime.datetime(2020, 1, 3, tzinfo=datetime.UTC),
            ],
            "Close": [100.0, 110.0, 121.0],
        }
    )
    strategy = MockHoldingStrategy({"signals": [0.0, 1.0, 0.0]})
    backtester = Backtester(data, strategy)
    results = backtester.run()

    ledger = build_trade_ledger(results)

    assert ledger["Date"].dtype == pl.Date
    assert ledger["Date"].to_list() == [
        datetime.date(2020, 1, 2),
        datetime.date(2020, 1, 3),
    ]


def test_trade_ledger_records_pair_rebalances():
    """
    Verify that pair leg-weight changes are visible even without signal changes.
    """
    data = pl.DataFrame(
        {
            "Date": [
                datetime.date(2020, 1, 1),
                datetime.date(2020, 1, 2),
                datetime.date(2020, 1, 3),
            ],
            "Close_1": [100.0, 100.0, 100.0],
            "Close_2": [100.0, 100.0, 100.0],
        }
    )
    strategy = MockPairsWeightedStrategy(
        {
            "signals": [0.0, 1.0, 1.0],
            "leg_1_weights": [0.0, 0.5, 1 / 3],
            "leg_2_weights": [0.0, -0.5, -2 / 3],
        }
    )
    backtester = Backtester(data, strategy, transaction_cost_bps=10.0, slippage_bps=5.0)
    results = backtester.run()

    ledger = build_trade_ledger(results)

    assert ledger["Action"].to_list() == ["Enter Long", "Rebalance"]
    assert ledger["Reason"].to_list() == [
        "Strategy signal changed",
        "Leg weights changed",
    ]
    assert ledger["Turnover"].to_list() == pytest.approx([1.0, 1 / 3])
    assert ledger["Leg 1 Weight"].to_list() == pytest.approx([0.5, 1 / 3])
    assert ledger["Leg 2 Weight"].to_list() == pytest.approx([-0.5, -2 / 3])


def test_save_results_persists_distinct_trading_assumptions(
    mock_polars_data: pl.DataFrame,
    sqlite_store,
) -> None:
    """Verify runs differing only in trading assumptions are both saved."""
    strategy = MovingAverageCrossoverStrategy({"short_window": 3, "long_window": 8})
    memory_store = InMemoryStrategyStore()

    default_bt = Backtester(mock_polars_data, strategy, tickers="AAPL")
    default_bt.run()
    custom_bt = Backtester(
        mock_polars_data,
        strategy,
        initial_capital=250_000.0,
        transaction_cost_bps=15.0,
        slippage_bps=7.5,
        tickers="AAPL",
    )
    custom_bt.run()

    for store in (sqlite_store, memory_store):
        assert default_bt.save_results(store=store) is True
        assert custom_bt.save_results(store=store) is True
        # Duplicate custom run should still deduplicate cleanly.
        assert custom_bt.save_results(store=store) is False

        records = store.list_recent()
        assert len(records) == 2
        saved_params = [record.parameters for record in records]
        assert {"short_window": 3, "long_window": 8} in saved_params
        assert {
            "short_window": 3,
            "long_window": 8,
            "initial_capital": 250_000.0,
            "transaction_cost_bps": 15.0,
            "slippage_bps": 7.5,
        } in saved_params


def test_get_performance_metrics_excludes_cold_start_row_from_risk_ratios() -> None:
    """Verify cold-start row 0 is excluded from Sharpe and Sortino only."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(5)]
    data = pl.DataFrame(
        {
            "Date": dates,
            "Close": [100.0, 110.0, 99.0, 108.9, 103.455],
        }
    )
    backtester = Backtester(
        data,
        BuyAndHoldStrategy({}),
        initial_capital=100_000.0,
        transaction_cost_bps=50.0,
        slippage_bps=0.0,
    )
    results = backtester.run()

    cold_metrics = backtester.get_performance_metrics(include_initial_period=False)
    validation_metrics = backtester.get_performance_metrics(include_initial_period=True)
    assert cold_metrics is not None
    assert validation_metrics is not None

    all_returns = [float(val) for val in results["strategy_returns"].to_list()]
    active_returns = all_returns[1:]

    def _expected_sharpe(values: list[float]) -> float:
        mean_val = sum(values) / len(values)
        var_val = sum((v - mean_val) ** 2 for v in values) / (len(values) - 1)
        return (TRADING_DAYS_PER_YEAR**0.5) * mean_val / math.sqrt(var_val)

    def _expected_sortino(values: list[float]) -> float:
        mean_val = sum(values) / len(values)
        downside = math.sqrt(sum(min(v, 0.0) ** 2 for v in values) / len(values))
        return (TRADING_DAYS_PER_YEAR**0.5) * mean_val / downside

    assert cold_metrics["Sharpe Ratio"] == pytest.approx(
        _expected_sharpe(active_returns)
    )
    assert cold_metrics["Sortino Ratio"] == pytest.approx(
        _expected_sortino(active_returns)
    )
    assert validation_metrics["Sharpe Ratio"] == pytest.approx(
        _expected_sharpe(all_returns)
    )
    assert validation_metrics["Sortino Ratio"] == pytest.approx(
        _expected_sortino(all_returns)
    )
    assert cold_metrics["Sharpe Ratio"] != pytest.approx(
        validation_metrics["Sharpe Ratio"]
    )
    assert cold_metrics["Sortino Ratio"] != pytest.approx(
        validation_metrics["Sortino Ratio"]
    )

    # Row-0 entry cost and turnover still count in return, cost, and drawdown.
    for key in (
        "Total Return",
        "Gross Total Return",
        "Total Costs",
        "Trade Events",
        "Total Turnover",
        "Max Drawdown",
    ):
        assert cold_metrics[key] == pytest.approx(validation_metrics[key])
    assert cold_metrics["Total Costs"] == pytest.approx(0.005)
    assert cold_metrics["Trade Events"] == 1.0
    assert cold_metrics["Total Turnover"] == 1.0

    # A single cold-start row produces NaN risk ratios when row 0 is dropped.
    single_row_bt = Backtester(
        data.head(1),
        BuyAndHoldStrategy({}),
        transaction_cost_bps=50.0,
        slippage_bps=0.0,
    )
    single_row_bt.run()
    single_metrics = single_row_bt.get_performance_metrics(include_initial_period=False)
    assert single_metrics is not None
    assert math.isnan(single_metrics["Sharpe Ratio"])
    assert math.isnan(single_metrics["Sortino Ratio"])


def test_backtester_clamps_bankrupt_equity_at_zero() -> None:
    """Verify >100% single-day loss absorbs cumulative equity at zero."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(5)]
    # Short entry on day 1; day 2 jumps +150% (-150% short loss), followed by
    # -20% and +50% moves that must not revive bankrupt equity.
    data = pl.DataFrame(
        {
            "Date": dates,
            "Close": [100.0, 100.0, 250.0, 200.0, 300.0],
        }
    )
    strategy = MockHoldingStrategy({"signals": [0.0, -1.0, -1.0, -1.0, -1.0]})
    backtester = Backtester(
        data,
        strategy,
        initial_capital=100_000.0,
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )

    results = backtester.run()
    metrics = backtester.get_performance_metrics()
    assert metrics is not None

    assert results["gross_cumulative_returns"].to_list() == pytest.approx(
        [1.0, 1.0, 0.0, 0.0, 0.0]
    )
    assert results["cumulative_returns"].to_list() == pytest.approx(
        [1.0, 1.0, 0.0, 0.0, 0.0]
    )
    assert results["equity_curve"].to_list() == pytest.approx(
        [100_000.0, 100_000.0, 0.0, 0.0, 0.0]
    )
    assert (results["equity_curve"] >= 0.0).all()
    assert metrics["Total Return"] == pytest.approx(-1.0)
    assert metrics["Gross Total Return"] == pytest.approx(-1.0)
    assert metrics["Max Drawdown"] == pytest.approx(-1.0)
    assert math.isnan(metrics["Calmar Ratio"])


def test_bankrupt_strategy_cannot_score_positive_sharpe_or_sortino() -> None:
    """Verify post-bankruptcy bars do not yield positive Sharpe or Sortino."""
    n_post_days = 20
    # Day 0: flat at 100; day 1: short at 100; day 2: jumps to 250 (-150%
    # wipeout); days 3..22: price drops 10% per day (+10% raw short returns).
    closes = [100.0, 100.0, 250.0]
    for _ in range(n_post_days):
        closes.append(closes[-1] * 0.9)
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i)
        for i in range(len(closes))
    ]
    data = pl.DataFrame({"Date": dates, "Close": closes})
    signals = [0.0] + [-1.0] * (len(closes) - 1)
    backtester = Backtester(
        data,
        MockHoldingStrategy({"signals": signals}),
        initial_capital=100_000.0,
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )

    backtester.run()
    metrics = backtester.get_performance_metrics()
    assert metrics is not None

    assert metrics["Total Return"] == pytest.approx(-1.0)
    assert metrics["Sharpe Ratio"] < 0.0
    assert metrics["Sortino Ratio"] < 0.0


def test_single_asset_zero_close_does_not_poison_returns_with_nan() -> None:
    """Verify 0.0 * inf after a zero Close bar never poisons equity with NaN."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(5)]
    # Day 1 has Close == 0.0 while flat, so day 2's asset return is inf and
    # 0.0 * inf produces NaN before sanitisation.
    data = pl.DataFrame(
        {
            "Date": dates,
            "Close": [100.0, 0.0, 100.0, 110.0, 121.0],
        }
    )
    strategy = MockHoldingStrategy({"signals": [0.0, 0.0, 1.0, 1.0, 1.0]})
    backtester = Backtester(data, strategy, transaction_cost_bps=0.0, slippage_bps=0.0)

    results = backtester.run()
    metrics = backtester.get_performance_metrics()
    assert metrics is not None

    assert all(
        math.isfinite(float(val)) for val in results["gross_strategy_returns"].to_list()
    )
    assert all(
        math.isfinite(float(val)) for val in results["cumulative_returns"].to_list()
    )
    assert all(math.isfinite(float(val)) for val in results["equity_curve"].to_list())
    assert results["gross_strategy_returns"].to_list() == pytest.approx(
        [0.0, 0.0, 0.0, 0.1, 0.1]
    )
    assert metrics["Total Return"] == pytest.approx(0.21)


def test_pairs_zero_close_does_not_poison_returns_with_nan() -> None:
    """Verify 0.0 * inf after a zero pair leg Close never poisons equity."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(5)]
    data = pl.DataFrame(
        {
            "Date": dates,
            "Close_1": [100.0, 0.0, 100.0, 110.0, 121.0],
            "Close_2": [50.0, 50.0, 50.0, 50.0, 50.0],
        }
    )
    strategy = MockPairsWeightedStrategy(
        {
            "signals": [0.0, 0.0, 1.0, 1.0, 1.0],
            "leg_1_weights": [0.0, 0.0, 0.5, 0.5, 0.5],
            "leg_2_weights": [0.0, 0.0, -0.5, -0.5, -0.5],
        }
    )
    backtester = Backtester(data, strategy, transaction_cost_bps=0.0, slippage_bps=0.0)

    results = backtester.run()
    metrics = backtester.get_performance_metrics()
    assert metrics is not None

    assert all(
        math.isfinite(float(val)) for val in results["gross_strategy_returns"].to_list()
    )
    assert all(math.isfinite(float(val)) for val in results["equity_curve"].to_list())
    # Fixed-share entry (+0.5, -0.5) at Close_1=100 drifts on day 3 (+10% on
    # leg 1 -> E=1.05, w1=0.55/1.05), so day 4 (+10% on leg 1) earns 0.055/1.05
    # and cumulative return equals exact 0.5 * (121/100 - 1) = 0.105.
    assert results["gross_strategy_returns"].to_list() == pytest.approx(
        [0.0, 0.0, 0.0, 0.05, 0.055 / 1.05]
    )
    assert metrics["Total Return"] == pytest.approx(0.105)


def test_post_bankruptcy_zeroes_zombie_trades_turnover_and_costs_single_asset() -> None:
    """Verify post-bankruptcy bars record zero activity, costs, and ledger rows."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(6)]
    # Day 1 enters short; day 2 jumps +150% (wipeout); days 3-5 flip signals
    # repeatedly, which must all be frozen at zero.
    data = pl.DataFrame(
        {
            "Date": dates,
            "Close": [100.0, 100.0, 250.0, 200.0, 240.0, 180.0],
        }
    )
    strategy = MockHoldingStrategy({"signals": [0.0, -1.0, -1.0, 1.0, 0.0, 1.0]})
    backtester = Backtester(
        data,
        strategy,
        initial_capital=100_000.0,
        transaction_cost_bps=10.0,
        slippage_bps=5.0,
    )

    results = backtester.run()
    metrics = backtester.get_performance_metrics()
    assert metrics is not None

    cost_rate = 15.0 / 10_000
    assert results["signal"].to_list() == [0.0, -1.0, -1.0, 0.0, 0.0, 0.0]
    assert results["position_change"].to_list() == [0.0, -1.0, 0.0, 0.0, 0.0, 0.0]
    assert results["trade_turnover"].to_list() == pytest.approx(
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    )
    assert results["transaction_costs"].to_list() == pytest.approx(
        [0.0, cost_rate, 0.0, 0.0, 0.0, 0.0]
    )
    assert results["cumulative_transaction_costs"].to_list() == pytest.approx(
        [0.0, cost_rate, cost_rate, cost_rate, cost_rate, cost_rate]
    )
    assert results["gross_strategy_returns"].to_list() == pytest.approx(
        [0.0, 0.0, -1.5, 0.0, 0.0, 0.0]
    )
    assert results["strategy_returns"].to_list() == pytest.approx(
        [0.0, -cost_rate, -1.5, 0.0, 0.0, 0.0]
    )
    assert results["equity_curve"].to_list() == pytest.approx(
        [100_000.0, 100_000.0 * (1.0 - cost_rate), 0.0, 0.0, 0.0, 0.0]
    )
    assert metrics["Trade Events"] == 1.0
    assert metrics["Total Turnover"] == pytest.approx(1.0)
    assert metrics["Total Costs"] == pytest.approx(cost_rate)

    ledger = build_trade_ledger(results)
    assert ledger.height == 1
    assert ledger["Date"].to_list() == [datetime.date(2020, 1, 2)]
    assert ledger["Action"].to_list() == ["Enter Short"]


def test_post_bankruptcy_zeroes_zombie_trades_turnover_and_costs_pairs() -> None:
    """Verify post-bankruptcy pairs bars freeze leg weights, turnover, and costs."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(5)]
    # Day 1 enters short leg 1 (-0.5) / long leg 2 (0.5). Day 2 Close_1 jumps
    # +300% (-150% gross return -> bankrupt). Days 3-4 try to flip and exit.
    data = pl.DataFrame(
        {
            "Date": dates,
            "Close_1": [100.0, 100.0, 400.0, 300.0, 350.0],
            "Close_2": [100.0, 100.0, 100.0, 100.0, 100.0],
        }
    )
    strategy = MockPairsWeightedStrategy(
        {
            "signals": [0.0, -1.0, -1.0, 1.0, 0.0],
            "leg_1_weights": [0.0, -0.5, -0.5, 0.5, 0.0],
            "leg_2_weights": [0.0, 0.5, 0.5, -0.5, 0.0],
        }
    )
    backtester = Backtester(
        data,
        strategy,
        initial_capital=100_000.0,
        transaction_cost_bps=10.0,
        slippage_bps=5.0,
    )

    results = backtester.run()
    metrics = backtester.get_performance_metrics()
    assert metrics is not None

    cost_rate = 15.0 / 10_000
    assert results["signal"].to_list() == [0.0, -1.0, -1.0, 0.0, 0.0]
    assert results["position_change"].to_list() == [0.0, -1.0, 0.0, 0.0, 0.0]
    assert results["leg_1_weight"].to_list() == pytest.approx(
        [0.0, -0.5, -0.5, 0.0, 0.0]
    )
    assert results["leg_2_weight"].to_list() == pytest.approx([0.0, 0.5, 0.5, 0.0, 0.0])
    assert results["trade_turnover"].to_list() == pytest.approx(
        [0.0, 1.0, 0.0, 0.0, 0.0]
    )
    assert results["pair_turnover"].to_list() == pytest.approx(
        [0.0, 1.0, 0.0, 0.0, 0.0]
    )
    assert results["transaction_costs"].to_list() == pytest.approx(
        [0.0, cost_rate, 0.0, 0.0, 0.0]
    )
    assert results["cumulative_transaction_costs"].to_list() == pytest.approx(
        [0.0, cost_rate, cost_rate, cost_rate, cost_rate]
    )
    assert metrics["Trade Events"] == 1.0
    assert metrics["Total Turnover"] == pytest.approx(1.0)
    assert metrics["Total Costs"] == pytest.approx(cost_rate)

    ledger = build_trade_ledger(results)
    assert ledger.height == 1
    assert ledger["Date"].to_list() == [datetime.date(2020, 1, 2)]


def test_sharpe_ratio_returns_nan_for_constant_nonzero_daily_returns() -> None:
    """Verify near-zero return std does not explode Sharpe to ~9e+16."""
    n_days = 30
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(n_days)
    ]
    # Exact geometric +1% daily compounding produces floating-point std ~1e-18.
    closes = [100.0 * (1.01**i) for i in range(n_days)]
    data = pl.DataFrame({"Date": dates, "Close": closes})
    backtester = Backtester(
        data,
        BuyAndHoldStrategy({}),
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )

    backtester.run()
    metrics = backtester.get_performance_metrics()
    assert metrics is not None
    assert math.isnan(metrics["Sharpe Ratio"])


def test_build_strategy_record_and_save_results_support_initial_period_and_extras(
    sqlite_store,
) -> None:
    """Verify include_initial_period and extra_parameters on record persistence."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(5)]
    data = pl.DataFrame(
        {
            "Date": dates,
            "Close": [100.0, 110.0, 99.0, 108.9, 103.455],
        }
    )
    strategy = BuyAndHoldStrategy({})
    backtester = Backtester(
        data,
        strategy,
        initial_capital=100_000.0,
        transaction_cost_bps=50.0,
        slippage_bps=0.0,
        tickers="AAPL",
    )
    backtester.run()

    cold_metrics = backtester.get_performance_metrics(include_initial_period=False)
    validation_metrics = backtester.get_performance_metrics(include_initial_period=True)
    assert cold_metrics is not None
    assert validation_metrics is not None

    extra_params: dict[str, Any] = {
        "evaluation_mode": "walk_forward",
        "folds": [1, 2, 3],
    }
    default_record = backtester.build_strategy_record()
    validation_record = backtester.build_strategy_record(
        include_initial_period=True,
        extra_parameters=extra_params,
    )

    assert default_record.sharpe_ratio == pytest.approx(cold_metrics["Sharpe Ratio"])
    assert validation_record.sharpe_ratio == pytest.approx(
        validation_metrics["Sharpe Ratio"]
    )
    assert validation_record.sharpe_ratio != pytest.approx(default_record.sharpe_ratio)
    assert "evaluation_mode" not in default_record.parameters
    assert validation_record.parameters["evaluation_mode"] == "walk_forward"
    assert validation_record.parameters["folds"] == [1, 2, 3]
    assert strategy.get_parameters() == {}

    # Mutating caller dict after record creation must not mutate the record.
    extra_params["evaluation_mode"] = "mutated"
    extra_params["folds"].append(4)
    assert validation_record.parameters["evaluation_mode"] == "walk_forward"
    assert validation_record.parameters["folds"] == [1, 2, 3]

    # save_results forwards both keyword-only options cleanly.
    memory_store = InMemoryStrategyStore()
    for store in (sqlite_store, memory_store):
        assert backtester.save_results(store=store) is True
        assert (
            backtester.save_results(
                store=store,
                include_initial_period=True,
                extra_parameters={"evaluation_mode": "walk_forward"},
            )
            is True
        )
        assert (
            backtester.save_results(
                store=store,
                include_initial_period=True,
                extra_parameters={"evaluation_mode": "walk_forward"},
            )
            is False
        )
        records = store.list_recent()
        assert len(records) == 2
        wf_records = [
            rec
            for rec in records
            if rec.parameters.get("evaluation_mode") == "walk_forward"
        ]
        assert len(wf_records) == 1
        assert wf_records[0].sharpe_ratio == pytest.approx(
            validation_metrics["Sharpe Ratio"]
        )


@pytest.mark.parametrize(
    ("initial_capital", "transaction_cost_bps", "slippage_bps", "error_match"),
    [
        (0.0, 5.0, 3.0, "initial_capital"),
        (-1000.0, 5.0, 3.0, "initial_capital"),
        (float("nan"), 5.0, 3.0, "initial_capital"),
        (float("inf"), 5.0, 3.0, "initial_capital"),
        (100_000.0, -0.1, 3.0, "transaction_cost_bps"),
        (100_000.0, float("nan"), 3.0, "transaction_cost_bps"),
        (100_000.0, float("inf"), 3.0, "transaction_cost_bps"),
        (100_000.0, 5.0, -1.0, "slippage_bps"),
        (100_000.0, 5.0, float("nan"), "slippage_bps"),
        (100_000.0, 5.0, float("-inf"), "slippage_bps"),
    ],
)
def test_backtester_init_rejects_invalid_capital_and_cost_assumptions(
    initial_capital: float,
    transaction_cost_bps: float,
    slippage_bps: float,
    error_match: str,
) -> None:
    """Verify Backtester.__init__ rejects non-positive capital or bad costs."""
    data = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, 1), datetime.date(2020, 1, 2)],
            "Close": [100.0, 101.0],
        }
    )
    with pytest.raises(ValueError, match=error_match):
        Backtester(
            data,
            BuyAndHoldStrategy({}),
            initial_capital=initial_capital,
            transaction_cost_bps=transaction_cost_bps,
            slippage_bps=slippage_bps,
        )


def test_backtester_run_rejects_unsorted_and_reverse_chronological_dates() -> None:
    """Verify Backtester.run() requires monotonically non-decreasing dates."""
    reverse_data = pl.DataFrame(
        {
            "Date": [
                datetime.date(2020, 1, 3),
                datetime.date(2020, 1, 2),
                datetime.date(2020, 1, 1),
            ],
            "Close": [103.0, 102.0, 101.0],
        }
    )
    with pytest.raises(ValueError, match="ascending chronological order"):
        Backtester(reverse_data, BuyAndHoldStrategy({})).run()

    unsorted_data = pl.DataFrame(
        {
            "Date": [
                datetime.date(2020, 1, 1),
                datetime.date(2020, 1, 3),
                datetime.date(2020, 1, 2),
            ],
            "Close": [100.0, 103.0, 102.0],
        }
    )
    with pytest.raises(ValueError, match="ascending chronological order"):
        Backtester(unsorted_data, BuyAndHoldStrategy({})).run()

    # Monotonically non-decreasing dates (including equal timestamps) succeed.
    non_decreasing_data = pl.DataFrame(
        {
            "Date": [
                datetime.date(2020, 1, 1),
                datetime.date(2020, 1, 1),
                datetime.date(2020, 1, 2),
            ],
            "Close": [100.0, 100.0, 102.0],
        }
    )
    results = Backtester(non_decreasing_data, BuyAndHoldStrategy({})).run()
    assert results.height == 3


def test_build_trade_ledger_records_bankruptcy_bar_trade_and_stops() -> None:
    """Verify a trade on the exact wipeout bar is recorded and later bars stop."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(5)]
    # Day 1 enters short; day 2 jumps +150% (wipeout) while exiting to flat;
    # days 3-4 try to re-enter and exit.
    data = pl.DataFrame(
        {
            "Date": dates,
            "Close": [100.0, 100.0, 250.0, 200.0, 180.0],
        }
    )
    strategy = MockHoldingStrategy({"signals": [0.0, -1.0, 0.0, 1.0, 0.0]})
    backtester = Backtester(
        data,
        strategy,
        initial_capital=100_000.0,
        transaction_cost_bps=10.0,
        slippage_bps=5.0,
    )
    results = backtester.run()

    ledger = build_trade_ledger(results)
    assert ledger["Date"].to_list() == [
        datetime.date(2020, 1, 2),
        datetime.date(2020, 1, 3),
    ]
    assert ledger["Action"].to_list() == ["Enter Short", "Exit Short"]
    assert ledger["Equity"].to_list()[1] == pytest.approx(0.0)

    # Even with un-frozen post-bankruptcy rows after the wipeout-bar trade,
    # build_trade_ledger must stop immediately after the bankruptcy bar.
    unfrozen_results = backtester.run(freeze_post_bankruptcy=False)
    assert unfrozen_results["trade_turnover"][3] == pytest.approx(1.0)
    unfrozen_ledger = build_trade_ledger(unfrozen_results)
    assert unfrozen_ledger["Date"].to_list() == [
        datetime.date(2020, 1, 2),
        datetime.date(2020, 1, 3),
    ]
    assert unfrozen_ledger["Action"].to_list() == ["Enter Short", "Exit Short"]
    assert unfrozen_ledger["Equity"].to_list()[1] == pytest.approx(0.0)


def test_unfrozen_post_bankruptcy_results_ignored_by_ledger_and_metrics() -> None:
    """Verify ledger and metrics ignore un-frozen zombie rows after bankruptcy."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(5)]
    cost_rate = 0.001
    unfrozen_results = pl.DataFrame(
        {
            "Date": dates,
            "signal": [-1.0, -1.0, 1.0, 0.0, 1.0],
            "position_change": [-1.0, 0.0, 2.0, -1.0, 1.0],
            "trade_turnover": [1.0, 0.0, 2.0, 1.0, 1.0],
            "gross_strategy_returns": [0.0, -1.5, 0.25, 0.20, 0.30],
            "transaction_costs": [
                cost_rate,
                0.0,
                2.0 * cost_rate,
                cost_rate,
                cost_rate,
            ],
            "strategy_returns": [
                -cost_rate,
                -1.5,
                0.25 - 2.0 * cost_rate,
                0.20 - cost_rate,
                0.30 - cost_rate,
            ],
            "gross_cumulative_returns": [1.0, 0.0, 0.0, 0.0, 0.0],
            "cumulative_returns": [1.0 - cost_rate, 0.0, 0.0, 0.0, 0.0],
            "cumulative_transaction_costs": [
                cost_rate,
                cost_rate,
                3.0 * cost_rate,
                4.0 * cost_rate,
                5.0 * cost_rate,
            ],
            "equity_curve": [100_000.0 * (1.0 - cost_rate), 0.0, 0.0, 0.0, 0.0],
        }
    )

    ledger = build_trade_ledger(unfrozen_results)
    assert ledger.height == 1
    assert ledger["Date"].to_list() == [datetime.date(2020, 1, 1)]
    assert ledger["Action"].to_list() == ["Enter Short"]

    backtester = Backtester(
        pl.DataFrame({"Date": dates, "Close": [100.0] * 5}),
        BuyAndHoldStrategy({}),
        initial_capital=100_000.0,
        transaction_cost_bps=10.0,
        slippage_bps=0.0,
    )
    backtester.results = unfrozen_results
    metrics = backtester.get_performance_metrics(include_initial_period=True)
    assert metrics is not None

    assert metrics["Total Return"] == pytest.approx(-1.0)
    assert metrics["Total Costs"] == pytest.approx(cost_rate)
    assert metrics["Total Turnover"] == pytest.approx(1.0)
    assert metrics["Trade Events"] == 1.0
    assert metrics["Sharpe Ratio"] < 0.0
    assert metrics["Sortino Ratio"] < 0.0


def test_null_row_zero_position_change_is_not_treated_as_bankruptcy() -> None:
    """Verify unfilled signal.diff() null on row 0 does not freeze row 1."""

    class UnfilledDiffStrategy(BaseStrategy):
        """Custom strategy leaving row-0 position_change as null."""

        def __init__(self, params: dict[str, Any]) -> None:
            super().__init__(params)

        def generate_signals(self, data: pl.DataFrame) -> pl.DataFrame:
            signals = pl.Series("signal", self.params["signals"], dtype=pl.Float64)
            return data.select([pl.col("Date"), pl.col("Close")]).with_columns(
                [
                    signals,
                    signals.diff().alias("position_change"),
                ]
            )

    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(6)]
    # Row 0 leaves position_change=None -> cumulative_returns[0]=None.
    # Row 1 enters long; row 2 gains +10%; row 3 flips short; row 4 jumps
    # +150% (wipeout); row 5 attempts a zombie signal that must freeze.
    data = pl.DataFrame(
        {
            "Date": dates,
            "Close": [100.0, 100.0, 110.0, 110.0, 275.0, 200.0],
        }
    )
    strategy = UnfilledDiffStrategy({"signals": [0.0, 1.0, 1.0, -1.0, -1.0, 1.0]})
    backtester = Backtester(
        data,
        strategy,
        initial_capital=100_000.0,
        transaction_cost_bps=10.0,
        slippage_bps=0.0,
    )

    results = backtester.run()
    metrics = backtester.get_performance_metrics()
    assert metrics is not None

    cost_rate = 10.0 / 10_000
    assert results["position_change"][0] is None
    assert results["cumulative_returns"][0] is None
    # Row 1 must remain active (not frozen due to null prior cumulative return).
    assert results["signal"].to_list() == [0.0, 1.0, 1.0, -1.0, -1.0, 0.0]
    assert results["position_change"].to_list()[1:] == pytest.approx(
        [1.0, 0.0, -2.0, 0.0, 0.0]
    )
    assert results["trade_turnover"].to_list()[1:] == pytest.approx(
        [1.0, 0.0, 2.0, 0.0, 0.0]
    )
    assert results["transaction_costs"].to_list()[1:] == pytest.approx(
        [cost_rate, 0.0, 2.0 * cost_rate, 0.0, 0.0]
    )
    assert results["gross_strategy_returns"].to_list() == pytest.approx(
        [0.0, 0.0, 0.1, 0.0, -1.5, 0.0]
    )
    assert results["equity_curve"].to_list()[1] == pytest.approx(
        100_000.0 * (1.0 - cost_rate)
    )
    assert results["equity_curve"].to_list()[4:] == pytest.approx([0.0, 0.0])
    assert metrics["Trade Events"] == 2.0
    assert metrics["Total Turnover"] == pytest.approx(3.0)
    assert metrics["Total Costs"] == pytest.approx(3.0 * cost_rate)
    assert metrics["Total Return"] == pytest.approx(-1.0)


def test_pairs_post_bankruptcy_zeroes_weighted_asset_returns_keeps_leg_returns() -> (
    None
):
    """Verify frozen pairs rows zero weighted asset_returns but keep raw leg returns."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(8)]
    close_1 = [100.0, 101.0, 105.0, 500.0, 460.0, 480.0, 490.0, 485.0]
    close_2 = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0]
    data = pl.DataFrame({"Date": dates, "Close_1": close_1, "Close_2": close_2})
    strategy = PairsTradingStrategy(
        {"window": 3, "entry_z_score": 0.3, "exit_z_score": 0.1}
    )

    backtester = Backtester(data, strategy, transaction_cost_bps=0.0, slippage_bps=0.0)
    results = backtester.run()

    bankruptcy_indices = [
        idx for idx, eq in enumerate(results["equity_curve"].to_list()) if eq <= 0.0
    ]
    assert bankruptcy_indices, "Expected pairs strategy to reach bankruptcy"
    wipeout_idx = bankruptcy_indices[0]
    post_wipeout = results.slice(wipeout_idx + 1)
    assert not post_wipeout.is_empty()

    assert post_wipeout["leg_1_weight"].to_list() == pytest.approx(
        [0.0] * post_wipeout.height
    )
    assert post_wipeout["leg_2_weight"].to_list() == pytest.approx(
        [0.0] * post_wipeout.height
    )
    assert post_wipeout["asset_returns"].to_list() == pytest.approx(
        [0.0] * post_wipeout.height
    )

    expected_a1 = [
        (close_1[i] - close_1[i - 1]) / close_1[i - 1]
        for i in range(wipeout_idx + 1, len(close_1))
    ]
    expected_a2 = [
        (close_2[i] - close_2[i - 1]) / close_2[i - 1]
        for i in range(wipeout_idx + 1, len(close_2))
    ]
    assert post_wipeout["asset_1_returns"].to_list() == pytest.approx(expected_a1)
    assert post_wipeout["asset_2_returns"].to_list() == pytest.approx(expected_a2)
    assert post_wipeout["effective_leg_1_weight"].to_list() == pytest.approx(
        [0.0] * post_wipeout.height
    )
    assert post_wipeout["effective_leg_2_weight"].to_list() == pytest.approx(
        [0.0] * post_wipeout.height
    )
    assert post_wipeout["net_exposure"].to_list() == pytest.approx(
        [0.0] * post_wipeout.height
    )
    assert post_wipeout["gross_exposure"].to_list() == pytest.approx(
        [0.0] * post_wipeout.height
    )
    assert all(abs(ret) > 0.0 for ret in expected_a1)
    assert all(abs(ret) > 0.0 for ret in expected_a2)


def test_single_asset_long_only_fixed_share_matches_constant_weight_exactly() -> None:
    """Verify unlevered long-only positions stay at effective_weight == 1.0."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(6)]
    closes = [100.0, 100.0, 125.0, 80.0, 140.0, 140.0]
    data = pl.DataFrame({"Date": dates, "Close": closes})
    strategy = MockHoldingStrategy({"signals": [0.0, 1.0, 1.0, 1.0, 1.0, 0.0]})

    backtester = Backtester(data, strategy, transaction_cost_bps=10.0, slippage_bps=5.0)
    results = backtester.run()

    expected_gross = [0.0, 0.0, 0.25, -0.36, 0.75, 0.0]
    assert results["gross_strategy_returns"].to_list() == pytest.approx(expected_gross)
    assert results["effective_weight"].to_list() == pytest.approx(
        [0.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    )
    assert results["net_exposure"].to_list() == pytest.approx(
        [0.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    )
    assert results["gross_exposure"].to_list() == pytest.approx(
        [0.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    )
    assert results["trade_turnover"].to_list() == pytest.approx(
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    )


def test_single_asset_short_path_independent_breakeven_and_drifted_turnover() -> None:
    """Verify short drift gives exact round-trip breakeven and drifted exit costs."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(5)]
    # Enter short at 100 -> 120 -> 150 -> 100 breaks even at 0% pre-cost.
    data = pl.DataFrame({"Date": dates, "Close": [100.0, 100.0, 120.0, 150.0, 100.0]})
    strategy = MockHoldingStrategy({"signals": [0.0, -1.0, -1.0, -1.0, 0.0]})

    bt_zero = Backtester(data, strategy, transaction_cost_bps=0.0, slippage_bps=0.0)
    res_zero = bt_zero.run()
    metrics_zero = bt_zero.get_performance_metrics()
    assert metrics_zero is not None

    assert res_zero["gross_strategy_returns"].to_list() == pytest.approx(
        [0.0, 0.0, -0.20, -0.375, 1.0]
    )
    assert res_zero["effective_weight"].to_list() == pytest.approx(
        [0.0, -1.0, -1.5, -3.0, 0.0]
    )
    assert res_zero["cumulative_returns"].to_list() == pytest.approx(
        [1.0, 1.0, 0.8, 0.5, 1.0]
    )
    assert metrics_zero["Total Return"] == pytest.approx(0.0)

    # Exiting at 150 (after drifting to w_pre = -3.0 on a -37.5% bar) charges
    # turnover 3.0 and start-of-bar cost (1 - 0.375) * 3.0 * cost_rate.
    exit_data = data.head(4)
    exit_strategy = MockHoldingStrategy({"signals": [0.0, -1.0, -1.0, 0.0]})
    bt_exit = Backtester(
        exit_data, exit_strategy, transaction_cost_bps=10.0, slippage_bps=5.0
    )
    res_exit = bt_exit.run()
    cost_rate = 15.0 / 10_000
    assert res_exit["trade_turnover"].to_list() == pytest.approx([0.0, 1.0, 0.0, 3.0])
    assert res_exit["transaction_costs"].to_list() == pytest.approx(
        [0.0, cost_rate, 0.0, (1.0 - 0.375) * 3.0 * cost_rate]
    )
    assert res_exit["strategy_returns"].to_list() == pytest.approx(
        (res_exit["gross_strategy_returns"] - res_exit["transaction_costs"]).to_list()
    )

    # Flipping short -> long at 150 charges drifted flip turnover |1 - (-3)| = 4.
    flip_strategy = MockHoldingStrategy({"signals": [0.0, -1.0, -1.0, 1.0]})
    res_flip = Backtester(
        exit_data, flip_strategy, transaction_cost_bps=10.0, slippage_bps=5.0
    ).run()
    assert res_flip["trade_turnover"].to_list() == pytest.approx([0.0, 1.0, 0.0, 4.0])
    assert res_flip["effective_weight"].to_list() == pytest.approx(
        [0.0, -1.0, -1.5, 1.0]
    )


@pytest.mark.parametrize(
    "closes",
    [
        [100.0, 100.0, 200.0, 150.0],
        [100.0, 100.0, 125.0, 160.0, 200.0, 150.0],
        [100.0, 100.0, 130.0, 170.0, 200.0, 150.0],
    ],
)
def test_single_asset_short_exact_2x_move_hits_bankruptcy(
    closes: list[float],
) -> None:
    """Verify single- and multi-step 2x short moves hit exact -100% wipeout."""
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i)
        for i in range(len(closes))
    ]
    data = pl.DataFrame({"Date": dates, "Close": closes})
    signals = [0.0] + [-1.0] * (len(closes) - 2) + [1.0]
    backtester = Backtester(
        data,
        MockHoldingStrategy({"signals": signals}),
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )

    results = backtester.run()
    metrics = backtester.get_performance_metrics()
    assert metrics is not None

    wipeout_idx = len(closes) - 2
    assert results["cumulative_returns"][wipeout_idx] == pytest.approx(0.0)
    assert results["equity_curve"][wipeout_idx] == pytest.approx(0.0)
    assert results["effective_weight"][wipeout_idx] == pytest.approx(0.0)
    # Post-bankruptcy bar is completely frozen at zero.
    assert results["signal"][-1] == 0.0
    assert results["trade_turnover"][-1] == 0.0
    assert results["effective_weight"][-1] == 0.0
    assert results["net_exposure"][-1] == 0.0
    assert results["gross_exposure"][-1] == 0.0
    assert metrics["Total Return"] == pytest.approx(-1.0)


def test_pairs_fixed_share_path_independent_pnl_and_drifted_exit_turnover() -> None:
    """Verify held pairs match path-independent PnL and drifted exit turnover."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(5)]
    # Enter (+0.6, -0.4) at day 1 (P1=100, P2=50), hold through volatile path,
    # exit at day 4 (P1=130, P2=40).
    data = pl.DataFrame(
        {
            "Date": dates,
            "Close_1": [100.0, 100.0, 120.0, 90.0, 130.0],
            "Close_2": [50.0, 50.0, 60.0, 45.0, 40.0],
        }
    )
    strategy = MockPairsWeightedStrategy(
        {
            "signals": [0.0, 1.0, 1.0, 1.0, 0.0],
            "leg_1_weights": [0.0, 0.6, 0.6, 0.6, 0.0],
            "leg_2_weights": [0.0, -0.4, -0.4, -0.4, 0.0],
        }
    )

    bt_zero = Backtester(data, strategy, transaction_cost_bps=0.0, slippage_bps=0.0)
    res_zero = bt_zero.run()
    metrics_zero = bt_zero.get_performance_metrics()
    assert metrics_zero is not None

    expected_pnl = 0.6 * (130.0 / 100.0 - 1.0) - 0.4 * (40.0 / 50.0 - 1.0)
    assert metrics_zero["Total Return"] == pytest.approx(expected_pnl)
    assert res_zero["effective_leg_1_weight"].to_list() == pytest.approx(
        [0.0, 0.6, 0.72 / 1.04, 0.54 / 0.98, 0.0]
    )
    assert res_zero["effective_leg_2_weight"].to_list() == pytest.approx(
        [0.0, -0.4, -0.48 / 1.04, -0.36 / 0.98, 0.0]
    )
    assert res_zero["net_exposure"].to_list() == pytest.approx(
        [0.0, 0.2, 0.24 / 1.04, 0.18 / 0.98, 0.0]
    )
    assert res_zero["gross_exposure"].to_list() == pytest.approx(
        [0.0, 1.0, 1.20 / 1.04, 0.90 / 0.98, 0.0]
    )

    # Pre-exit drifted weights on day 4: w1=0.78/1.26, w2=-0.32/1.26.
    # Start-of-bar equity on day 4 is 0.98 and post-move equity is 1.26, so
    # start-of-bar exit cost is (1.26 / 0.98) * expected_exit_turnover * cost.
    expected_exit_turnover = (0.78 + 0.32) / 1.26
    expected_exit_gross = 1.26 / 0.98 - 1.0
    cost_rate = 15.0 / 10_000
    bt_cost = Backtester(data, strategy, transaction_cost_bps=10.0, slippage_bps=5.0)
    res_cost = bt_cost.run()
    assert res_cost["trade_turnover"].to_list() == pytest.approx(
        [0.0, 1.0, 0.0, 0.0, expected_exit_turnover]
    )
    assert res_cost["pair_turnover"].to_list() == pytest.approx(
        [0.0, 1.0, 0.0, 0.0, expected_exit_turnover]
    )
    assert res_cost["transaction_costs"].to_list() == pytest.approx(
        [
            0.0,
            cost_rate,
            0.0,
            0.0,
            (1.0 + expected_exit_gross) * expected_exit_turnover * cost_rate,
        ]
    )
    assert res_cost["strategy_returns"].to_list() == pytest.approx(
        (res_cost["gross_strategy_returns"] - res_cost["transaction_costs"]).to_list()
    )


def test_pairs_backtester_reports_net_exposure_metrics_and_dollar_neutral_cap() -> None:
    """Verify exposure metrics reflect net exposure and shrink under cap."""
    num_days = 90
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(num_days)
    ]
    # Asymmetric leg notionals: Close_1 ~= 500 + 0.5 * Close_2 (beta=0.5,
    # Close_2 ~= 100 -> leg_1_notional ~= 550 vs leg_2_notional ~= 50).
    close_2 = [100.0 + 0.4 * i + 2.0 * math.sin(i * 0.5) for i in range(num_days)]
    residuals = [0.0] * num_days
    for idx in range(40, 50):
        residuals[idx] = 18.0
    for idx in range(65, 75):
        residuals[idx] = -18.0
    close_1 = [500.0 + 0.5 * close_2[i] + residuals[i] for i in range(num_days)]
    data = pl.DataFrame({"Date": dates, "Close_1": close_1, "Close_2": close_2})

    base_params = {"window": 15, "entry_z_score": 1.5, "exit_z_score": 0.5}
    uncapped_bt = Backtester(data, PairsTradingStrategy(base_params))
    uncapped_res = uncapped_bt.run()
    uncapped_metrics = uncapped_bt.get_performance_metrics()
    assert uncapped_metrics is not None

    neutral_bt = Backtester(
        data, PairsTradingStrategy({**base_params, "max_net_exposure": 0.0})
    )
    neutral_res = neutral_bt.run()
    neutral_metrics = neutral_bt.get_performance_metrics()
    assert neutral_metrics is not None

    assert "Mean Abs Net Exposure" in uncapped_metrics
    assert "Max Abs Net Exposure" in uncapped_metrics
    assert uncapped_metrics["Max Abs Net Exposure"] > 0.35
    assert neutral_metrics["Max Abs Net Exposure"] < 0.05
    assert (
        neutral_metrics["Mean Abs Net Exposure"]
        < uncapped_metrics["Mean Abs Net Exposure"]
    )

    # Entry/flip bars under max_net_exposure=0.0 have exact zero net exposure.
    entry_bars = neutral_res.filter(
        (pl.col("position_change") != 0.0) & (pl.col("signal") != 0.0)
    )
    assert entry_bars.height > 0
    assert entry_bars["net_exposure"].to_list() == pytest.approx(
        [0.0] * entry_bars.height
    )
    assert entry_bars["gross_exposure"].to_list() == pytest.approx(
        [1.0] * entry_bars.height
    )
    assert uncapped_res["net_exposure"].to_list() == pytest.approx(
        (
            uncapped_res["effective_leg_1_weight"]
            + uncapped_res["effective_leg_2_weight"]
        ).to_list()
    )


def test_fixed_share_non_finite_returns_while_holding_preserve_finite_state() -> None:
    """Verify non-finite bar returns during open trades do not poison weights."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(6)]
    # Single-asset short with a NaN price on day 2 while holding.
    single_data = pl.DataFrame(
        {
            "Date": dates,
            "Close": pl.Series(
                [100.0, 100.0, float("nan"), 100.0, 120.0, 120.0], dtype=pl.Float64
            ),
        }
    )
    single_res = Backtester(
        single_data,
        MockHoldingStrategy({"signals": [0.0, -1.0, -1.0, -1.0, -1.0, 0.0]}),
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    ).run()
    assert all(
        math.isfinite(float(val)) for val in single_res["effective_weight"].to_list()
    )
    assert all(
        math.isfinite(float(val)) for val in single_res["equity_curve"].to_list()
    )
    # Day 4 (100 -> 120) still earns -20% from preserved -1.0 short weight.
    assert single_res["gross_strategy_returns"][4] == pytest.approx(-0.20)
    assert single_res["effective_weight"][4] == pytest.approx(-1.5)

    # Pairs position with NaN on Close_1 during a holding bar.
    pairs_data = pl.DataFrame(
        {
            "Date": dates,
            "Close_1": pl.Series(
                [100.0, 100.0, float("nan"), 100.0, 110.0, 110.0], dtype=pl.Float64
            ),
            "Close_2": [50.0, 50.0, 50.0, 50.0, 50.0, 50.0],
        }
    )
    pairs_res = Backtester(
        pairs_data,
        MockPairsWeightedStrategy(
            {
                "signals": [0.0, 1.0, 1.0, 1.0, 1.0, 0.0],
                "leg_1_weights": [0.0, 0.5, 0.5, 0.5, 0.5, 0.0],
                "leg_2_weights": [0.0, -0.5, -0.5, -0.5, -0.5, 0.0],
            }
        ),
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    ).run()
    assert all(
        math.isfinite(float(val))
        for val in pairs_res["effective_leg_1_weight"].to_list()
    )
    assert all(math.isfinite(float(val)) for val in pairs_res["equity_curve"].to_list())
    assert pairs_res["gross_strategy_returns"][4] == pytest.approx(0.05)


def test_multistep_and_float32_exact_wipeouts_hit_bankruptcy_without_resurrection() -> (
    None
):
    """Verify multi-step Float64/Float32 exact wipeouts never resurrect."""
    # Float64 Mean Reversion multi-step short reaching exact 2x at bar 5.
    closes_f64 = [90.0, 90.0, 100.0, 100.01, 199.99, 200.0, 150.0]
    dates_f64 = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i)
        for i in range(len(closes_f64))
    ]
    data_f64 = pl.DataFrame({"Date": dates_f64, "Close": closes_f64})
    res_f64 = Backtester(
        data_f64,
        MeanReversionStrategy({"window": 3, "std_dev": 0.5}),
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    ).run()
    assert res_f64["equity_curve"][5] == pytest.approx(0.0)
    assert res_f64["equity_curve"][6] == pytest.approx(0.0)
    assert res_f64["effective_weight"][5] == pytest.approx(0.0)
    assert res_f64["effective_weight"][6] == pytest.approx(0.0)

    # Float32 Mean Reversion multi-step short reaching exact 2x at bar 4.
    closes_f32 = pl.Series([90.0, 90.0, 100.0, 170.0, 200.0, 150.0], dtype=pl.Float32)
    dates_f32 = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i)
        for i in range(len(closes_f32))
    ]
    data_f32 = pl.DataFrame({"Date": dates_f32, "Close": closes_f32})
    res_f32 = Backtester(
        data_f32,
        MeanReversionStrategy({"window": 3, "std_dev": 0.5}),
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    ).run()
    assert res_f32["equity_curve"][4] == pytest.approx(0.0)
    assert res_f32["equity_curve"][5] == pytest.approx(0.0)
    assert res_f32["effective_weight"][4] == pytest.approx(0.0)
    assert res_f32["effective_weight"][5] == pytest.approx(0.0)

    # Single-asset linear 100 -> 200 across 1..500 steps (including 318).
    for n_steps in (1, 17, 100, 318, 500):
        prices = [100.0 + 100.0 * k / n_steps for k in range(n_steps + 1)] + [150.0]
        rets = [None] + [
            (prices[i] - prices[i - 1]) / prices[i - 1] for i in range(1, len(prices))
        ]
        res_lin = simulate_single_asset_positions(
            [-1.0] * len(prices),
            [0.0] * len(prices),
            rets,
            0.0,
            initial_effective_weight=-1.0,
        )
        assert res_lin.gross_strategy_returns[-2] <= -1.0
        assert res_lin.effective_weight[-2] == 0.0
        assert res_lin.gross_strategy_returns[-1] == 0.0
        assert res_lin.effective_weight[-1] == 0.0

    # Pairs exact wipeout: w1=0.5, w2=-0.5 with Close_2 [100, 299.999, 300, 200].
    pair_dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(5)
    ]
    pair_data = pl.DataFrame(
        {
            "Date": pair_dates,
            "Close_1": [100.0, 100.0, 100.0, 100.0, 100.0],
            "Close_2": [100.0, 100.0, 299.999, 300.0, 200.0],
        }
    )
    pair_res = Backtester(
        pair_data,
        MockPairsWeightedStrategy(
            {
                "signals": [0.0, 1.0, 1.0, 1.0, 1.0],
                "leg_1_weights": [0.0, 0.5, 0.5, 0.5, 0.5],
                "leg_2_weights": [0.0, -0.5, -0.5, -0.5, -0.5],
            }
        ),
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    ).run()
    assert pair_res["equity_curve"][3] == pytest.approx(0.0)
    assert pair_res["equity_curve"][4] == pytest.approx(0.0)
    assert pair_res["effective_leg_1_weight"][3] == pytest.approx(0.0)
    assert pair_res["effective_leg_2_weight"][3] == pytest.approx(0.0)

    # Pairs linear 100 -> 300 across multiple step counts (including 355).
    for n_steps in (1, 25, 100, 355, 500):
        p2 = [100.0 + 200.0 * k / n_steps for k in range(n_steps + 1)] + [200.0]
        r1 = [None] + [0.0] * (len(p2) - 1)
        r2 = [None] + [(p2[i] - p2[i - 1]) / p2[i - 1] for i in range(1, len(p2))]
        res_pair_lin = simulate_pairs_positions(
            [0.5] * len(p2),
            [-0.5] * len(p2),
            [0.0] * len(p2),
            [0.0] * len(p2),
            r1,
            r2,
            0.0,
            initial_effective_weights=(0.5, -0.5),
        )
        assert res_pair_lin.gross_strategy_returns[-2] <= -1.0
        assert res_pair_lin.effective_leg_1_weight[-2] == 0.0
        assert res_pair_lin.effective_leg_2_weight[-2] == 0.0
        assert res_pair_lin.gross_strategy_returns[-1] == 0.0

    # Near-miss 199.999999 must stay solvent and recover on a subsequent drop.
    near_miss_dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(5)
    ]
    near_miss_data = pl.DataFrame(
        {
            "Date": near_miss_dates,
            "Close": [100.0, 100.0, 199.99, 199.999999, 150.0],
        }
    )
    near_miss_res = Backtester(
        near_miss_data,
        MockHoldingStrategy({"signals": [0.0, -1.0, -1.0, -1.0, -1.0]}),
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    ).run()
    assert near_miss_res["equity_curve"][3] > 0.0
    assert near_miss_res["effective_weight"][3] < 0.0
    assert near_miss_res["equity_curve"][4] == pytest.approx(50_000.0)


def test_exit_costs_are_path_independent_and_avoid_false_bankruptcy() -> None:
    """Verify trade costs scale by post-move equity consistently across paths."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(6)]
    params = {"window": 3, "std_dev": 0.5}
    path_a = pl.DataFrame(
        {"Date": dates, "Close": [90.0, 90.0, 100.0, 150.0, 175.0, 155.0]}
    )
    path_b = pl.DataFrame(
        {"Date": dates, "Close": [90.0, 90.0, 100.0, 155.0, 155.0, 155.0]}
    )

    res_a = Backtester(
        path_a,
        MeanReversionStrategy(params),
        initial_capital=100_000.0,
        transaction_cost_bps=10.0,
        slippage_bps=0.0,
    ).run()
    res_b = Backtester(
        path_b,
        MeanReversionStrategy(params),
        initial_capital=100_000.0,
        transaction_cost_bps=10.0,
        slippage_bps=0.0,
    ).run()

    assert res_a["equity_curve"][-1] == pytest.approx(44_800.155)
    assert res_b["equity_curve"][-1] == pytest.approx(44_800.155)
    exit_fee_a = float(res_a["equity_curve"][4]) * float(res_a["transaction_costs"][5])
    exit_fee_b = float(res_b["equity_curve"][4]) * float(res_b["transaction_costs"][5])
    assert exit_fee_a == pytest.approx(154.845)
    assert exit_fee_b == pytest.approx(154.845)

    # Surviving short exit near wipeout: 100 -> 199 -> 199.5 at 15 bps retains
    # positive equity (0.0020075 unit equity, net_ret = -0.79925).
    surv_res = simulate_single_asset_positions(
        [-1.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [None, 0.99, 0.5 / 199.0],
        15.0 / 10_000,
        initial_effective_weight=-1.0,
    )
    assert surv_res.strategy_returns[2] == pytest.approx(-0.79925)
    unit_equity = (1.0 + float(surv_res.strategy_returns[1] or 0.0)) * (
        1.0 + float(surv_res.strategy_returns[2] or 0.0)
    )
    assert unit_equity == pytest.approx(0.0020075)

    # Pairs trade-bar cost consistency across different intermediate paths with
    # identical entry (100, 100) and exit (130, 80) prices.
    pair_dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(5)
    ]
    pair_strategy = MockPairsWeightedStrategy(
        {
            "signals": [0.0, 1.0, 1.0, 1.0, 0.0],
            "leg_1_weights": [0.0, 0.6, 0.6, 0.6, 0.0],
            "leg_2_weights": [0.0, -0.4, -0.4, -0.4, 0.0],
        }
    )
    pair_path_a = pl.DataFrame(
        {
            "Date": pair_dates,
            "Close_1": [100.0, 100.0, 140.0, 85.0, 130.0],
            "Close_2": [100.0, 100.0, 70.0, 120.0, 80.0],
        }
    )
    pair_path_b = pl.DataFrame(
        {
            "Date": pair_dates,
            "Close_1": [100.0, 100.0, 130.0, 130.0, 130.0],
            "Close_2": [100.0, 100.0, 80.0, 80.0, 80.0],
        }
    )
    pair_res_a = Backtester(
        pair_path_a,
        pair_strategy,
        initial_capital=100_000.0,
        transaction_cost_bps=10.0,
        slippage_bps=5.0,
    ).run()
    pair_res_b = Backtester(
        pair_path_b,
        pair_strategy,
        initial_capital=100_000.0,
        transaction_cost_bps=10.0,
        slippage_bps=5.0,
    ).run()
    assert pair_res_a["equity_curve"][-1] == pytest.approx(
        pair_res_b["equity_curve"][-1]
    )
    pair_fee_a = float(pair_res_a["equity_curve"][3]) * float(
        pair_res_a["transaction_costs"][4]
    )
    pair_fee_b = float(pair_res_b["equity_curve"][3]) * float(
        pair_res_b["transaction_costs"][4]
    )
    assert pair_fee_a == pytest.approx(pair_fee_b)

    # Exact post-cost wipeout dust snaps cleanly to -100% bankruptcy for both
    # single-asset and pairs trades without leaving positive dust equity.
    dust_cost_rate = 1.0 - 1e-14
    single_cost_wipe = simulate_single_asset_positions(
        [1.0, 0.0, 1.0],
        [0.0, -1.0, 1.0],
        [None, 0.0, 0.1],
        dust_cost_rate,
        initial_effective_weight=1.0,
    )
    assert single_cost_wipe.strategy_returns[1] == -1.0
    assert single_cost_wipe.effective_weight[1] == 0.0
    assert single_cost_wipe.strategy_returns[2] == 0.0

    pairs_cost_wipe = simulate_pairs_positions(
        [0.5, 0.0, 0.5],
        [-0.5, 0.0, -0.5],
        [0.0, -0.5, 0.5],
        [0.0, 0.5, -0.5],
        [None, 0.0, 0.1],
        [None, 0.0, 0.0],
        dust_cost_rate,
        initial_effective_weights=(0.5, -0.5),
    )
    assert pairs_cost_wipe.strategy_returns[1] == -1.0
    assert pairs_cost_wipe.effective_leg_1_weight[1] == 0.0
    assert pairs_cost_wipe.strategy_returns[2] == 0.0


@pytest.mark.parametrize("freeze_post_bankruptcy", [True, False])
@pytest.mark.parametrize(
    ("bar2_signal", "bar2_w1", "bar2_w2", "expected_bar2_turnover"),
    [
        (0.0, 0.0, 0.0, 1.0),
        (-1.0, -0.5, 0.5, 2.0),
    ],
)
def test_pairs_bankruptcy_on_trade_bar_freeze_and_unfrozen_behaviour(
    freeze_post_bankruptcy: bool,
    bar2_signal: float,
    bar2_w1: float,
    bar2_w2: float,
    expected_bar2_turnover: float,
) -> None:
    """Verify pairs exit/flip on a wipeout bar under frozen and unfrozen modes."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(4)]
    # Bar 1 enters (+0.5, -0.5). Bar 2 triples Close_2 (100 -> 300, -100% gross
    # wipeout) while simultaneously exiting or flipping. Bar 3 moves Close_1.
    data = pl.DataFrame(
        {
            "Date": dates,
            "Close_1": [100.0, 100.0, 100.0, 110.0],
            "Close_2": [100.0, 100.0, 300.0, 300.0],
        }
    )
    strategy = MockPairsWeightedStrategy(
        {
            "signals": [0.0, 1.0, bar2_signal, bar2_signal],
            "leg_1_weights": [0.0, 0.5, bar2_w1, bar2_w1],
            "leg_2_weights": [0.0, -0.5, bar2_w2, bar2_w2],
        }
    )
    cost_rate = 15.0 / 10_000
    results = Backtester(
        data,
        strategy,
        transaction_cost_bps=10.0,
        slippage_bps=5.0,
    ).run(freeze_post_bankruptcy=freeze_post_bankruptcy)

    # Bar 2 (wipeout + trade): exact -100% gross/net return, zero post-wipeout
    # cost, zero effective weights, and recorded pre-bankrupt turnover.
    assert results["gross_strategy_returns"][2] == pytest.approx(-1.0)
    assert results["strategy_returns"][2] == pytest.approx(-1.0)
    assert results["effective_leg_1_weight"][2] == pytest.approx(0.0)
    assert results["effective_leg_2_weight"][2] == pytest.approx(0.0)
    assert results["pair_turnover"][2] == pytest.approx(expected_bar2_turnover)
    assert results["transaction_costs"][2] == pytest.approx(0.0)

    # Bar 3: frozen at zero when freeze_post_bankruptcy=True, or reseeded at
    # target weights when freeze_post_bankruptcy=False.
    if freeze_post_bankruptcy:
        assert results["gross_strategy_returns"][3] == pytest.approx(0.0)
        assert results["strategy_returns"][3] == pytest.approx(0.0)
        assert results["effective_leg_1_weight"][3] == pytest.approx(0.0)
        assert results["effective_leg_2_weight"][3] == pytest.approx(0.0)
        assert results["pair_turnover"][3] == pytest.approx(0.0)
        assert results["transaction_costs"][3] == pytest.approx(0.0)
    else:
        expected_bar3_gross = bar2_w1 * 0.10
        assert results["gross_strategy_returns"][3] == pytest.approx(
            expected_bar3_gross
        )
        assert results["strategy_returns"][3] == pytest.approx(expected_bar3_gross)
        assert results["pair_turnover"][3] == pytest.approx(0.0)
        assert results["transaction_costs"][3] == pytest.approx(0.0)
        if bar2_w1 == 0.0:
            assert results["effective_leg_1_weight"][3] == pytest.approx(0.0)
            assert results["effective_leg_2_weight"][3] == pytest.approx(0.0)
        else:
            assert results["effective_leg_1_weight"][3] == pytest.approx(
                bar2_w1 * 1.10 / (1.0 + expected_bar3_gross)
            )
            assert results["effective_leg_2_weight"][3] == pytest.approx(
                bar2_w2 / (1.0 + expected_bar3_gross)
            )
    assert results["transaction_costs"][1] == pytest.approx(cost_rate)


def test_calculate_calmar_ratio_returns_nan_on_overflow_and_non_finite() -> None:
    """Verify extreme annualised returns return NaN instead of overflowing."""
    # (1 + 999.0) ** (252 / 2) = 1000 ** 126 overflows IEEE-754 float64.
    assert math.isnan(_calculate_calmar_ratio(999.0, -0.10, 2))
    # Huge finite annualised return divided by tiny drawdown overflows to inf.
    assert math.isnan(_calculate_calmar_ratio(1e308, -1e-10, TRADING_DAYS_PER_YEAR))


def test_bankrupt_pre_wipeout_windfall_cannot_score_positive_sharpe_or_sortino() -> (
    None
):
    """Verify a pre-wipeout windfall never yields positive risk ratios."""
    closes = [90.0, 90.0, 90.0, 100.0, 199.0, 180.0, 200.0, 190.0, 180.0, 160.0]
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i)
        for i in range(len(closes))
    ]
    data = pl.DataFrame({"Date": dates, "Close": closes})
    backtester = Backtester(
        data,
        MeanReversionStrategy({"window": 4, "std_dev": 0.5}),
    )

    backtester.run()
    metrics = backtester.get_performance_metrics()
    assert metrics is not None

    assert metrics["Total Return"] == pytest.approx(-1.0)
    assert math.isnan(metrics["Sharpe Ratio"])
    assert math.isnan(metrics["Sortino Ratio"])


def test_simulator_equity_renormalisation_preserves_accounting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify equity renormalisation preserves single-asset and pairs state."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(6)]
    single_data = pl.DataFrame(
        {
            "Date": dates,
            "Close": [100.0, 100.0, 90.0, 99.0, 95.0, 105.0],
        }
    )
    single_strategy = MockHoldingStrategy(
        {"signals": [0.0, -1.0, -1.0, -1.0, -1.0, 0.0]}
    )
    single_baseline = Backtester(
        single_data,
        single_strategy,
        transaction_cost_bps=10.0,
        slippage_bps=5.0,
    ).run()

    pairs_data = pl.DataFrame(
        {
            "Date": dates,
            "Close_1": [100.0, 100.0, 120.0, 100.0, 110.0, 105.0],
            "Close_2": [100.0, 100.0, 100.0, 100.0, 95.0, 105.0],
        }
    )
    pairs_strategy = MockPairsWeightedStrategy(
        {
            "signals": [0.0, 1.0, 1.0, 1.0, 1.0, 0.0],
            "leg_1_weights": [0.0, 0.5, 0.5, 0.5, 0.5, 0.0],
            "leg_2_weights": [0.0, -0.5, -0.5, -0.5, -0.5, 0.0],
        }
    )
    pairs_baseline = Backtester(
        pairs_data,
        pairs_strategy,
        transaction_cost_bps=10.0,
        slippage_bps=5.0,
    ).run()

    # Tighten thresholds so held bars cross both > max (bar 2, ~1.10) and
    # < min (bar 3, ~0.91) before exiting with transaction costs on bar 5.
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.backtester._RENORMALISE_MAX_EQUITY", 1.05
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.backtester._RENORMALISE_MIN_EQUITY", 0.95
    )

    single_renorm = Backtester(
        single_data,
        single_strategy,
        transaction_cost_bps=10.0,
        slippage_bps=5.0,
    ).run()
    pairs_renorm = Backtester(
        pairs_data,
        pairs_strategy,
        transaction_cost_bps=10.0,
        slippage_bps=5.0,
    ).run()

    for col in (
        "gross_strategy_returns",
        "strategy_returns",
        "trade_turnover",
        "transaction_costs",
        "effective_weight",
        "net_exposure",
        "gross_exposure",
        "equity_curve",
    ):
        assert single_renorm[col].to_list() == pytest.approx(
            single_baseline[col].to_list()
        )

    for col in (
        "gross_strategy_returns",
        "strategy_returns",
        "trade_turnover",
        "pair_turnover",
        "transaction_costs",
        "effective_leg_1_weight",
        "effective_leg_2_weight",
        "net_exposure",
        "gross_exposure",
        "equity_curve",
    ):
        assert pairs_renorm[col].to_list() == pytest.approx(
            pairs_baseline[col].to_list()
        )


def test_simulate_pairs_positions_handles_null_weight_changes() -> None:
    """Verify simulate_pairs_positions handles None weight changes cleanly."""
    cost_rate = 0.001
    result = simulate_pairs_positions(
        leg_1_weights=[0.0, 0.5, 0.5, 0.5, 0.0],
        leg_2_weights=[0.0, -0.5, -0.5, -0.5, 0.0],
        leg_1_weight_changes=[None, 0.5, None, 0.0, -0.5],
        leg_2_weight_changes=[None, -0.5, 0.0, None, 0.5],
        asset_1_returns=[None, 0.0, 0.20, -0.10, 0.0],
        asset_2_returns=[None, 0.0, 0.0, 0.0, 0.0],
        cost_rate=cost_rate,
    )

    # Bar 0 (both None), bar 2 (leg 1 change None), bar 3 (leg 2 change None)
    # emit None for trade-derived outputs while continuing fixed-share drift.
    for null_bar in (0, 2, 3):
        assert result.trade_turnover[null_bar] is None
        assert result.transaction_costs[null_bar] is None
        assert result.strategy_returns[null_bar] is None

    # Bar 1 enters (+0.5, -0.5); bar 2 (+20% on leg 1) drifts equity to 1.10
    # and leg 1 value to 0.60; bar 3 (-10% on leg 1) drifts leg 1 to 0.54 and
    # equity to 1.04; bar 4 exits against drifted weights (0.54/1.04,
    # -0.50/1.04).
    assert result.gross_strategy_returns[2] == pytest.approx(0.10)
    assert result.effective_leg_1_weight[2] == pytest.approx(0.60 / 1.10)
    assert result.effective_leg_2_weight[2] == pytest.approx(-0.50 / 1.10)
    assert result.gross_strategy_returns[3] == pytest.approx(-0.06 / 1.10)
    assert result.effective_leg_1_weight[3] == pytest.approx(0.54 / 1.04)
    assert result.effective_leg_2_weight[3] == pytest.approx(-0.50 / 1.04)
    assert result.net_exposure[3] == pytest.approx(0.04 / 1.04)
    assert result.gross_exposure[3] == pytest.approx(1.04 / 1.04)

    expected_exit_turnover = abs(0.54 / 1.04) + abs(-0.50 / 1.04)
    assert result.trade_turnover[4] == pytest.approx(expected_exit_turnover)
    assert result.transaction_costs[4] == pytest.approx(
        expected_exit_turnover * cost_rate
    )
    assert result.strategy_returns[4] == pytest.approx(
        -expected_exit_turnover * cost_rate
    )
    assert result.effective_leg_1_weight[4] == pytest.approx(0.0)
    assert result.effective_leg_2_weight[4] == pytest.approx(0.0)


def test_simulators_fall_back_cleanly_on_finite_return_overflow() -> None:
    """Verify finite returns that overflow float64 keep prior drifted state."""
    cost_rate = 0.001
    single = simulate_single_asset_positions(
        signals=[1.0, 0.0],
        position_changes=[0.0, -1.0],
        asset_returns=[1e308, 0.0],
        cost_rate=cost_rate,
        initial_effective_weight=10.0,
    )
    assert single.gross_strategy_returns == pytest.approx([0.0, 0.0])
    assert single.trade_turnover == pytest.approx([0.0, 10.0])
    assert single.transaction_costs == pytest.approx([0.0, 10.0 * cost_rate])
    assert single.strategy_returns == pytest.approx([0.0, -10.0 * cost_rate])
    assert single.effective_weight == pytest.approx([10.0, 0.0])
    assert single.net_exposure == pytest.approx([10.0, 0.0])
    assert single.gross_exposure == pytest.approx([10.0, 0.0])

    pairs = simulate_pairs_positions(
        leg_1_weights=[0.5, 0.0],
        leg_2_weights=[-0.5, 0.0],
        leg_1_weight_changes=[0.0, -0.5],
        leg_2_weight_changes=[0.0, 0.5],
        asset_1_returns=[1e308, 0.0],
        asset_2_returns=[0.0, 0.0],
        cost_rate=cost_rate,
        initial_effective_weights=(10.0, -10.0),
    )
    assert pairs.gross_strategy_returns == pytest.approx([0.0, 0.0])
    assert pairs.trade_turnover == pytest.approx([0.0, 20.0])
    assert pairs.transaction_costs == pytest.approx([0.0, 20.0 * cost_rate])
    assert pairs.strategy_returns == pytest.approx([0.0, -20.0 * cost_rate])
    assert pairs.effective_leg_1_weight == pytest.approx([10.0, 0.0])
    assert pairs.effective_leg_2_weight == pytest.approx([-10.0, 0.0])
    assert pairs.net_exposure == pytest.approx([0.0, 0.0])
    assert pairs.gross_exposure == pytest.approx([20.0, 0.0])


def test_vectorised_long_only_fast_path_matches_simulator_exactly() -> None:
    """Verify binary long-only fast path matches the single-asset simulator."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(12)]
    closes = [
        100.0,
        105.0,
        110.0,
        102.0,
        98.0,
        95.0,
        108.0,
        115.0,
        112.0,
        104.0,
        109.0,
        118.0,
    ]
    data = pl.DataFrame({"Date": dates, "Close": closes})

    strategies: list[BaseStrategy] = [
        BuyAndHoldStrategy({}),
        MovingAverageCrossoverStrategy({"short_window": 2, "long_window": 4}),
    ]
    for strategy in strategies:
        backtester = Backtester(
            data,
            strategy,
            initial_capital=100_000.0,
            transaction_cost_bps=12.5,
            slippage_bps=7.5,
        )
        results = backtester.run()
        signals = strategy.generate_signals(data)
        close = data["Close"].cast(pl.Float64)
        asset_returns = (close - close.shift(1)) / close.shift(1)
        cost_rate = (12.5 + 7.5) / 10_000
        expected = simulate_single_asset_positions(
            signals["signal"].to_list(),
            signals["position_change"].to_list(),
            asset_returns.to_list(),
            cost_rate,
        )

        assert results["gross_strategy_returns"].to_list() == pytest.approx(
            expected.gross_strategy_returns
        )
        assert results["trade_turnover"].to_list() == pytest.approx(
            expected.trade_turnover
        )
        assert results["transaction_costs"].to_list() == pytest.approx(
            expected.transaction_costs
        )
        assert results["strategy_returns"].to_list() == pytest.approx(
            expected.strategy_returns
        )
        assert results["effective_weight"].to_list() == pytest.approx(
            expected.effective_weight
        )
        assert results["net_exposure"].to_list() == pytest.approx(expected.net_exposure)
        assert results["gross_exposure"].to_list() == pytest.approx(
            expected.gross_exposure
        )

    # Non-finite asset returns on a binary long-only strategy stay finite
    # (0.0), while a total-loss bar (-100%) falls back to the simulator.
    nan_data = pl.DataFrame(
        {
            "Date": dates[:5],
            "Close": [100.0, float("nan"), 110.0, 121.0, 115.0],
        }
    )
    nan_results = Backtester(
        nan_data,
        BuyAndHoldStrategy({}),
        transaction_cost_bps=10.0,
        slippage_bps=0.0,
    ).run()
    assert nan_results["gross_strategy_returns"].to_list() == pytest.approx(
        [0.0, 0.0, 0.0, 0.1, -6.0 / 121.0]
    )
    assert all(math.isfinite(v) for v in nan_results["strategy_returns"].to_list())

    wipeout_data = pl.DataFrame(
        {
            "Date": dates[:5],
            "Close": [100.0, 110.0, 0.0, 50.0, 60.0],
        }
    )
    wipeout_results = Backtester(
        wipeout_data,
        BuyAndHoldStrategy({}),
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    ).run()
    assert wipeout_results["cumulative_returns"].to_list() == pytest.approx(
        [1.0, 1.1, 0.0, 0.0, 0.0]
    )
    assert wipeout_results["effective_weight"].to_list() == pytest.approx(
        [1.0, 1.0, 0.0, 0.0, 0.0]
    )

    # Near-100% fees combined with a near-100% crash fall back to the
    # simulator so post-cost bankruptcy snapping matches identically.
    near_wipeout_data = pl.DataFrame(
        {
            "Date": dates[:6],
            "Close": [100.0, 100.0, 110.0, 120.0, 120.0 * 1e-8, 50.0],
        }
    )
    near_wipeout_strategy = MovingAverageCrossoverStrategy(
        {"short_window": 2, "long_window": 3}
    )
    near_wipeout_signals = near_wipeout_strategy.generate_signals(near_wipeout_data)
    near_close = near_wipeout_data["Close"].cast(pl.Float64)
    near_returns = (near_close - near_close.shift(1)) / near_close.shift(1)
    near_cost_rate = 9999.9 / 10_000
    assert (
        _can_use_vectorised_long_only(
            near_wipeout_signals, near_returns, near_cost_rate
        )
        is False
    )
    near_results = Backtester(
        near_wipeout_data,
        near_wipeout_strategy,
        transaction_cost_bps=9999.9,
        slippage_bps=0.0,
    ).run()
    near_expected = simulate_single_asset_positions(
        near_wipeout_signals["signal"].to_list(),
        near_wipeout_signals["position_change"].to_list(),
        near_returns.to_list(),
        near_cost_rate,
    )
    assert near_results["strategy_returns"].to_list() == pytest.approx(
        near_expected.strategy_returns
    )
    assert near_results["transaction_costs"].to_list() == pytest.approx(
        near_expected.transaction_costs
    )
    assert near_results["equity_curve"][-1] == pytest.approx(0.0)

    # Non-finite net_exposure values report 0.0 mean/max exposure cleanly.
    nan_exposure_bt = Backtester(data.head(2), BuyAndHoldStrategy({}))
    nan_exposure_bt.results = nan_results.head(2).with_columns(
        pl.lit(float("nan")).alias("net_exposure")
    )
    nan_exposure_metrics = nan_exposure_bt.get_performance_metrics()
    assert nan_exposure_metrics is not None
    assert nan_exposure_metrics["Mean Abs Net Exposure"] == 0.0
    assert nan_exposure_metrics["Max Abs Net Exposure"] == 0.0


def test_null_warmup_signals_open_positions_for_single_asset_and_pairs() -> None:
    """Verify null warm-up signals initialise positions on first valid row."""

    class WarmupSingleAssetStrategy(BaseStrategy):
        """Emit null warm-up signal on bar 0 via rolling_mean(2) and diff()."""

        def __init__(self, params: dict[str, Any]) -> None:
            super().__init__(params)

        def generate_signals(self, data: pl.DataFrame) -> pl.DataFrame:
            signal = (
                (pl.col("Close") > pl.col("Close").rolling_mean(2))
                .cast(pl.Float64)
                .alias("signal")
            )
            frame = data.select([pl.col("Date"), pl.col("Close")]).with_columns(signal)
            pos_change = (
                pl.col("signal").diff().fill_null(0.0)
                if self.params.get("fill_diff", False)
                else pl.col("signal").diff()
            )
            return frame.with_columns(pos_change.alias("position_change"))

    class WarmupPairsStrategy(BaseStrategy):
        """Emit null warm-up pairs weights on bar 0 via rolling_mean(2)."""

        def __init__(self, params: dict[str, Any]) -> None:
            super().__init__(params)

        def generate_signals(self, data: pl.DataFrame) -> pl.DataFrame:
            signal = (
                (pl.col("Close_1") > pl.col("Close_1").rolling_mean(2))
                .cast(pl.Float64)
                .alias("signal")
            )
            frame = data.select(
                [pl.col("Date"), pl.col("Close_1"), pl.col("Close_2")]
            ).with_columns(signal)
            return frame.with_columns(
                [
                    (pl.col("signal") * 0.5).alias("leg_1_weight"),
                    (pl.col("signal") * -0.5).alias("leg_2_weight"),
                ]
            ).with_columns(
                [
                    pl.col("signal").diff().alias("position_change"),
                    pl.col("leg_1_weight").diff().alias("leg_1_weight_change"),
                    pl.col("leg_2_weight").diff().alias("leg_2_weight_change"),
                ]
            )

    dates = [datetime.date(2020, 1, day) for day in range(1, 5)]
    single_data = pl.DataFrame({"Date": dates, "Close": [90.0, 100.0, 110.0, 121.0]})

    # Null warm-up signal must bypass the vectorised fast path and open on bar 1.
    single_strategy = WarmupSingleAssetStrategy({})
    single_signals = single_strategy.generate_signals(single_data)
    close = single_data["Close"].cast(pl.Float64)
    asset_returns = (close - close.shift(1)) / close.shift(1)
    assert _can_use_vectorised_long_only(single_signals, asset_returns, 0.0) is False

    single_bt = Backtester(
        single_data,
        single_strategy,
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    single_results = single_bt.run()
    single_metrics = single_bt.get_performance_metrics()
    assert single_metrics is not None
    assert single_results["signal"].to_list() == [None, 1.0, 1.0, 1.0]
    assert single_results["position_change"].to_list() == [None, None, 0.0, 0.0]
    assert single_results["trade_turnover"].to_list()[:2] == [None, None]
    assert single_results["transaction_costs"].to_list()[:2] == [None, None]
    assert single_results["strategy_returns"].to_list()[:2] == [None, None]
    assert single_results["strategy_returns"].to_list()[2:] == pytest.approx(
        [0.10, 0.10]
    )
    assert single_results["effective_weight"].to_list() == pytest.approx(
        [0.0, 1.0, 1.0, 1.0]
    )
    assert single_metrics["Total Return"] == pytest.approx(0.21)

    # Filled-zero position_change with null warm-up signal also opens on bar 1.
    filled_bt = Backtester(
        single_data,
        WarmupSingleAssetStrategy({"fill_diff": True}),
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    filled_results = filled_bt.run()
    filled_metrics = filled_bt.get_performance_metrics()
    assert filled_metrics is not None
    assert filled_results["effective_weight"].to_list() == pytest.approx(
        [0.0, 1.0, 1.0, 1.0]
    )
    assert filled_metrics["Total Return"] == pytest.approx(0.21)

    # Equivalent pairs warm-up strategy opens (0.5, -0.5) on bar 1 -> +10.5%.
    pairs_data = pl.DataFrame(
        {
            "Date": dates,
            "Close_1": [90.0, 100.0, 110.0, 121.0],
            "Close_2": [100.0, 100.0, 100.0, 100.0],
        }
    )
    pairs_bt = Backtester(
        pairs_data,
        WarmupPairsStrategy({}),
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    pairs_results = pairs_bt.run()
    pairs_metrics = pairs_bt.get_performance_metrics()
    assert pairs_metrics is not None
    assert pairs_results["trade_turnover"].to_list()[:2] == [None, None]
    assert pairs_results["transaction_costs"].to_list()[:2] == [None, None]
    assert pairs_results["strategy_returns"].to_list()[:2] == [None, None]
    assert pairs_results["effective_leg_1_weight"].to_list()[:2] == pytest.approx(
        [0.0, 0.5]
    )
    assert pairs_results["effective_leg_2_weight"].to_list()[:2] == pytest.approx(
        [0.0, -0.5]
    )
    assert pairs_metrics["Total Return"] == pytest.approx(0.105)

    # Single null leg weight during warm-up stays uninitialised until both legs
    # are non-null, then opens cleanly on the first valid bar.
    partial_null_pairs = simulate_pairs_positions(
        leg_1_weights=[0.5, 0.5, 0.5],
        leg_2_weights=[None, -0.5, -0.5],
        leg_1_weight_changes=[None, None, 0.0],
        leg_2_weight_changes=[None, None, 0.0],
        asset_1_returns=[None, 0.10, 0.10],
        asset_2_returns=[None, 0.0, 0.0],
        cost_rate=0.0,
    )
    assert partial_null_pairs.effective_leg_1_weight[:2] == pytest.approx([0.0, 0.5])
    assert partial_null_pairs.effective_leg_2_weight[:2] == pytest.approx([0.0, -0.5])
    assert partial_null_pairs.strategy_returns[2] == pytest.approx(0.05)


def test_get_optimisation_metrics_matches_performance_metrics_across_regimes() -> None:
    """Verify get_optimisation_metrics matches get_performance_metrics exactly."""
    # Unrun backtester returns None.
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(12)]
    solvent_data = pl.DataFrame(
        {
            "Date": dates,
            "Close": [
                100.0,
                102.0,
                101.0,
                105.0,
                108.0,
                104.0,
                109.0,
                112.0,
                110.0,
                115.0,
                114.0,
                120.0,
            ],
        }
    )
    unrun = Backtester(solvent_data, BuyAndHoldStrategy({}))
    assert unrun.get_optimisation_metrics() is None

    # Solvent run across default, include_initial_period=True, and non-zero rf.
    unrun.run()
    for include_init in (False, True):
        for rf_rate in (0.0, 0.04):
            full = unrun.get_performance_metrics(
                risk_free_return_rate_annual=rf_rate,
                include_initial_period=include_init,
            )
            opt = unrun.get_optimisation_metrics(
                risk_free_return_rate_annual=rf_rate,
                include_initial_period=include_init,
            )
            assert full is not None and opt is not None
            assert set(opt.keys()) == {"Total Return", "Sharpe Ratio"}
            assert opt["Total Return"] == pytest.approx(full["Total Return"])
            assert opt["Sharpe Ratio"] == pytest.approx(full["Sharpe Ratio"])

    # Zero-trade run produces Total Return == 0.0 and NaN Sharpe Ratio.
    flat_data = pl.DataFrame({"Date": dates, "Close": [100.0] * len(dates)})
    flat_bt = Backtester(
        flat_data, MeanReversionStrategy({"window": 4, "std_dev": 1.0})
    )
    flat_bt.run()
    flat_full = flat_bt.get_performance_metrics()
    flat_opt = flat_bt.get_optimisation_metrics()
    assert flat_full is not None and flat_opt is not None
    assert flat_opt["Total Return"] == pytest.approx(flat_full["Total Return"])
    assert math.isnan(flat_full["Sharpe Ratio"])
    assert math.isnan(flat_opt["Sharpe Ratio"])

    # Bankrupt pre-wipeout windfall invalidates non-negative Sharpe to NaN.
    windfall_closes = [
        90.0,
        90.0,
        90.0,
        100.0,
        199.0,
        180.0,
        200.0,
        190.0,
        180.0,
        160.0,
    ]
    windfall_dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i)
        for i in range(len(windfall_closes))
    ]
    windfall_bt = Backtester(
        pl.DataFrame({"Date": windfall_dates, "Close": windfall_closes}),
        MeanReversionStrategy({"window": 4, "std_dev": 0.5}),
    )
    windfall_bt.run()
    windfall_full = windfall_bt.get_performance_metrics()
    windfall_opt = windfall_bt.get_optimisation_metrics()
    assert windfall_full is not None and windfall_opt is not None
    assert windfall_opt["Total Return"] == pytest.approx(-1.0)
    assert math.isnan(windfall_full["Sharpe Ratio"])
    assert math.isnan(windfall_opt["Sharpe Ratio"])

    # Bankrupt run with negative Sharpe preserves the negative finite Sharpe.
    crash_dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(6)
    ]
    crash_bt = Backtester(
        pl.DataFrame(
            {"Date": crash_dates, "Close": [100.0, 100.0, 110.0, 250.0, 240.0, 230.0]}
        ),
        MockHoldingStrategy({"signals": [0.0, -1.0, -1.0, -1.0, -1.0, -1.0]}),
    )
    crash_bt.run()
    crash_full = crash_bt.get_performance_metrics()
    crash_opt = crash_bt.get_optimisation_metrics()
    assert crash_full is not None and crash_opt is not None
    assert crash_opt["Total Return"] == pytest.approx(-1.0)
    assert crash_opt["Sharpe Ratio"] < 0.0
    assert crash_opt["Sharpe Ratio"] == pytest.approx(crash_full["Sharpe Ratio"])


def test_fast_signal_scorers_match_backtester_performance_metrics() -> None:
    """Verify fast grid-search signal scorers match full Backtester runs."""
    dates = [datetime.date(2021, 1, 1) + datetime.timedelta(days=i) for i in range(60)]
    closes = [100.0 + 10.0 * math.sin(i / 4.0) + 0.3 * i for i in range(len(dates))]
    single_data = pl.DataFrame({"Date": dates, "Close": closes})
    cost_bps = 12.0
    slip_bps = 4.0
    cost_rate = (cost_bps + slip_bps) / 10_000
    pre_single = precompute_single_asset_returns(single_data)

    # Moving average crossover binary long-only fast scorer.
    ma_strategy = MovingAverageCrossoverStrategy({"short_window": 4, "long_window": 12})
    ma_bt = Backtester(
        single_data,
        ma_strategy,
        transaction_cost_bps=cost_bps,
        slippage_bps=slip_bps,
    )
    ma_bt.run()
    ma_full = ma_bt.get_performance_metrics()
    ma_cache = MovingAverageCrossoverStrategy.precompute_indicators(
        single_data, [4, 12]
    )
    ma_sig, ma_chg = ma_strategy.generate_signals_from_cache(ma_cache)
    ma_fast = score_binary_long_only_signals(ma_sig, ma_chg, pre_single, cost_rate)
    assert ma_full is not None
    assert ma_fast["Total Return"] == pytest.approx(ma_full["Total Return"])
    assert ma_fast["Sharpe Ratio"] == pytest.approx(ma_full["Sharpe Ratio"])

    # Mean reversion single-asset fast scorer.
    mr_strategy = MeanReversionStrategy({"window": 8, "std_dev": 1.0})
    mr_bt = Backtester(
        single_data,
        mr_strategy,
        transaction_cost_bps=cost_bps,
        slippage_bps=slip_bps,
    )
    mr_bt.run()
    mr_full = mr_bt.get_performance_metrics()
    mr_cache = MeanReversionStrategy.precompute_indicators(single_data, [8])
    mr_sig, mr_chg = mr_strategy.generate_signals_from_cache(mr_cache)
    mr_fast = score_single_asset_signals(mr_sig, mr_chg, pre_single, cost_rate)
    assert mr_full is not None
    assert mr_fast["Total Return"] == pytest.approx(mr_full["Total Return"])
    assert mr_fast["Sharpe Ratio"] == pytest.approx(mr_full["Sharpe Ratio"])
    mr_clamped = score_single_asset_signals(
        mr_sig, mr_chg, pre_single, cost_rate, end=len(mr_sig) + 5
    )
    assert mr_clamped["Total Return"] == pytest.approx(mr_full["Total Return"])
    assert mr_clamped["Sharpe Ratio"] == pytest.approx(mr_full["Sharpe Ratio"])
    mr_empty = score_single_asset_signals(mr_sig, mr_chg, pre_single, cost_rate, end=0)
    assert math.isnan(mr_empty["Total Return"])
    assert math.isnan(mr_empty["Sharpe Ratio"])

    # Pairs trading fast scorer.
    close_2 = [80.0 + 0.5 * i for i in range(len(dates))]
    close_1 = [
        15.0 + 1.5 * close_2[i] + 8.0 * math.sin(i / 3.0) for i in range(len(dates))
    ]
    pair_data = pl.DataFrame({"Date": dates, "Close_1": close_1, "Close_2": close_2})
    pre_pairs = precompute_pairs_asset_returns(pair_data)
    pair_strategy = PairsTradingStrategy(
        {
            "window": 10,
            "entry_z_score": 1.2,
            "exit_z_score": 0.3,
            "max_net_exposure": 0.2,
        }
    )
    pair_bt = Backtester(
        pair_data,
        pair_strategy,
        transaction_cost_bps=cost_bps,
        slippage_bps=slip_bps,
    )
    pair_bt.run()
    pair_full = pair_bt.get_performance_metrics()
    pair_cache = PairsTradingStrategy.precompute_indicators(pair_data, [10])
    _, w1, w2, dw1, dw2 = pair_strategy.generate_signals_from_cache(pair_cache)
    pair_fast = score_pairs_signals(w1, w2, dw1, dw2, pre_pairs, cost_rate)
    assert pair_full is not None
    assert pair_fast["Total Return"] == pytest.approx(pair_full["Total Return"])
    assert pair_fast["Sharpe Ratio"] == pytest.approx(pair_full["Sharpe Ratio"])
    pair_clamped = score_pairs_signals(
        w1, w2, dw1, dw2, pre_pairs, cost_rate, end=len(w1) + 5
    )
    assert pair_clamped["Total Return"] == pytest.approx(pair_full["Total Return"])
    assert pair_clamped["Sharpe Ratio"] == pytest.approx(pair_full["Sharpe Ratio"])
    pair_empty = score_pairs_signals(w1, w2, dw1, dw2, pre_pairs, cost_rate, end=0)
    assert math.isnan(pair_empty["Total Return"])
    assert math.isnan(pair_empty["Sharpe Ratio"])


def test_score_binary_long_only_signals_prefix_slicing() -> None:
    """Verify score_binary_long_only_signals slices signals and changes by end."""
    dates = [datetime.date(2021, 1, 1) + datetime.timedelta(days=i) for i in range(40)]
    closes = [100.0 + 10.0 * math.sin(i / 3.5) + 0.25 * i for i in range(len(dates))]
    # Inject a post-prefix crash to 0.0 at index 24 so full series is insolvent
    # while prefix [:20] remains solvent and prefix [:30] is insolvent.
    crash_closes = list(closes)
    crash_closes[24] = 0.0
    crash_closes[25:] = [50.0 + i for i in range(len(dates) - 25)]

    normal_df = pl.DataFrame({"Date": dates, "Close": closes})
    crash_df = pl.DataFrame({"Date": dates, "Close": crash_closes})
    ma_strategy = MovingAverageCrossoverStrategy({"short_window": 3, "long_window": 7})
    cost_bps = 10.0
    slip_bps = 5.0
    cost_rate = (cost_bps + slip_bps) / 10_000

    # Full-length signals sliced via end on a solvent series.
    pre_normal = precompute_single_asset_returns(normal_df)
    normal_cache = MovingAverageCrossoverStrategy.precompute_indicators(
        normal_df, [3, 7]
    )
    full_sig, full_chg = ma_strategy.generate_signals_from_cache(normal_cache)
    for end in (18, 28):
        bt = Backtester(
            normal_df[:end],
            ma_strategy,
            transaction_cost_bps=cost_bps,
            slippage_bps=slip_bps,
        )
        bt.run()
        expected = bt.get_performance_metrics()
        actual = score_binary_long_only_signals(
            full_sig, full_chg, pre_normal, cost_rate, end=end
        )
        assert expected is not None
        assert actual["Total Return"] == pytest.approx(expected["Total Return"])
        assert actual["Sharpe Ratio"] == pytest.approx(expected["Sharpe Ratio"])

    # Prefix before a post-end crash to 0.0 stays solvent and matches df[:end].
    pre_crash = precompute_single_asset_returns(crash_df)
    assert pre_crash.is_long_only_solvent(cost_rate) is False
    assert pre_crash.is_long_only_solvent(cost_rate, end=20) is True
    crash_cache = MovingAverageCrossoverStrategy.precompute_indicators(crash_df, [3, 7])
    crash_sig, crash_chg = ma_strategy.generate_signals_from_cache(crash_cache)

    for end in (20, 30):
        bt = Backtester(
            crash_df[:end],
            ma_strategy,
            transaction_cost_bps=cost_bps,
            slippage_bps=slip_bps,
        )
        bt.run()
        expected = bt.get_performance_metrics()
        actual = score_binary_long_only_signals(
            crash_sig, crash_chg, pre_crash, cost_rate, end=end
        )
        assert expected is not None
        assert actual["Total Return"] == pytest.approx(expected["Total Return"])
        if math.isnan(expected["Sharpe Ratio"]):
            assert math.isnan(actual["Sharpe Ratio"])
        else:
            assert actual["Sharpe Ratio"] == pytest.approx(expected["Sharpe Ratio"])

    # end > len clamps cleanly to full length; end=0 returns NaN metrics.
    clamped_metrics = score_binary_long_only_signals(
        full_sig, full_chg, pre_normal, cost_rate, end=full_sig.size + 5
    )
    full_metrics = score_binary_long_only_signals(
        full_sig, full_chg, pre_normal, cost_rate
    )
    assert clamped_metrics["Total Return"] == pytest.approx(
        full_metrics["Total Return"]
    )
    assert clamped_metrics["Sharpe Ratio"] == pytest.approx(
        full_metrics["Sharpe Ratio"]
    )
    empty_metrics = score_binary_long_only_signals(
        full_sig, full_chg, pre_normal, cost_rate, end=0
    )
    assert math.isnan(empty_metrics["Total Return"])
    assert math.isnan(empty_metrics["Sharpe Ratio"])


def test_fast_signal_scorers_insolvent_bankrupt_and_non_finite_parity() -> None:
    """Verify fast scorers match Backtester on bankrupt, high-fee, and NaN/inf runs."""

    def _assert_metrics_match(
        actual: dict[str, float], expected: dict[str, float] | None
    ) -> None:
        assert expected is not None
        assert actual["Total Return"] == pytest.approx(
            expected["Total Return"], nan_ok=True
        )
        if math.isnan(expected["Sharpe Ratio"]):
            assert math.isnan(actual["Sharpe Ratio"])
        else:
            assert actual["Sharpe Ratio"] == pytest.approx(expected["Sharpe Ratio"])

    # 1. Binary long-only: pre-wipeout windfall then crash to 0.0 (Sharpe -> NaN).
    windfall_dates = [
        datetime.date(2021, 1, 1) + datetime.timedelta(days=i) for i in range(9)
    ]
    ma_windfall_df = pl.DataFrame(
        {
            "Date": windfall_dates,
            "Close": [100.0, 100.0, 105.0, 110.0, 500.0, 0.0, 50.0, 60.0, 70.0],
        }
    )
    ma_strat = MovingAverageCrossoverStrategy({"short_window": 2, "long_window": 3})
    ma_bt = Backtester(
        ma_windfall_df, ma_strat, transaction_cost_bps=0.0, slippage_bps=0.0
    )
    ma_bt.run()
    ma_full = ma_bt.get_performance_metrics()
    ma_pre = precompute_single_asset_returns(ma_windfall_df)
    ma_cache = MovingAverageCrossoverStrategy.precompute_indicators(
        ma_windfall_df, [2, 3]
    )
    ma_sig, ma_chg = ma_strat.generate_signals_from_cache(ma_cache)
    assert ma_pre.is_long_only_solvent(0.0) is False
    ma_fast = score_binary_long_only_signals(ma_sig, ma_chg, ma_pre, 0.0)
    assert ma_fast["Total Return"] == pytest.approx(-1.0)
    assert math.isnan(ma_fast["Sharpe Ratio"])
    _assert_metrics_match(ma_fast, ma_full)

    # 2. Near-wipeout fees ((1 + ret) * (1 - cost_rate) <= 1e-9) snapping
    # post-trade equity to 0.0 on both binary and general single-asset scorers.
    near_dates = [
        datetime.date(2021, 1, 1) + datetime.timedelta(days=i) for i in range(6)
    ]
    near_df = pl.DataFrame(
        {
            "Date": near_dates,
            "Close": [100.0, 100.0, 110.0, 120.0, 120.0 * 1e-8, 50.0],
        }
    )
    near_cost_bps = 9999.9
    near_cost_rate = near_cost_bps / 10_000
    near_pre = precompute_single_asset_returns(near_df)
    assert near_pre.is_long_only_solvent(near_cost_rate) is False
    near_bt = Backtester(
        near_df, ma_strat, transaction_cost_bps=near_cost_bps, slippage_bps=0.0
    )
    near_bt.run()
    near_expected = near_bt.get_performance_metrics()
    near_cache = MovingAverageCrossoverStrategy.precompute_indicators(near_df, [2, 3])
    near_sig, near_chg = ma_strat.generate_signals_from_cache(near_cache)
    near_binary = score_binary_long_only_signals(
        near_sig, near_chg, near_pre, near_cost_rate
    )
    near_single = score_single_asset_signals(
        near_sig.tolist(), near_chg.tolist(), near_pre, near_cost_rate
    )
    assert near_binary["Total Return"] == pytest.approx(-1.0)
    _assert_metrics_match(near_binary, near_expected)
    _assert_metrics_match(near_single, near_expected)

    # 3. >= 100% fees (cost_rate >= 1.0) triggers is_long_only_solvent early exit.
    fee_df = pl.DataFrame(
        {
            "Date": near_dates,
            "Close": [100.0, 100.0, 110.0, 120.0, 115.0, 105.0],
        }
    )
    fee_pre = precompute_single_asset_returns(fee_df)
    fee_cache = MovingAverageCrossoverStrategy.precompute_indicators(fee_df, [2, 3])
    fee_sig, fee_chg = ma_strat.generate_signals_from_cache(fee_cache)
    for fee_bps in (10_000.0, 10_500.0):
        fee_rate = fee_bps / 10_000
        assert fee_pre.is_long_only_solvent(fee_rate) is False
        fee_bt = Backtester(
            fee_df, ma_strat, transaction_cost_bps=fee_bps, slippage_bps=0.0
        )
        fee_bt.run()
        fee_expected = fee_bt.get_performance_metrics()
        fee_actual = score_binary_long_only_signals(fee_sig, fee_chg, fee_pre, fee_rate)
        assert fee_actual["Total Return"] == pytest.approx(-1.0)
        _assert_metrics_match(fee_actual, fee_expected)

    # 4. Single-asset bankrupt pre-wipeout windfall (Mean Reversion short wipeout).
    mr_windfall_closes = [
        90.0,
        90.0,
        90.0,
        100.0,
        199.0,
        180.0,
        200.0,
        190.0,
        180.0,
        160.0,
    ]
    mr_windfall_dates = [
        datetime.date(2021, 2, 1) + datetime.timedelta(days=i)
        for i in range(len(mr_windfall_closes))
    ]
    mr_windfall_df = pl.DataFrame(
        {"Date": mr_windfall_dates, "Close": mr_windfall_closes}
    )
    mr_strat = MeanReversionStrategy({"window": 4, "std_dev": 0.5})
    mr_bt = Backtester(
        mr_windfall_df, mr_strat, transaction_cost_bps=0.0, slippage_bps=0.0
    )
    mr_bt.run()
    mr_expected = mr_bt.get_performance_metrics()
    mr_pre = precompute_single_asset_returns(mr_windfall_df)
    mr_cache = MeanReversionStrategy.precompute_indicators(mr_windfall_df, [4])
    mr_sig, mr_chg = mr_strat.generate_signals_from_cache(mr_cache)
    mr_actual = score_single_asset_signals(mr_sig, mr_chg, mr_pre, 0.0)
    assert mr_actual["Total Return"] == pytest.approx(-1.0)
    assert math.isnan(mr_actual["Sharpe Ratio"])
    _assert_metrics_match(mr_actual, mr_expected)

    # 5. NaN and inf asset returns across binary, single-asset, and pairs scorers.
    nf_dates = [
        datetime.date(2021, 3, 1) + datetime.timedelta(days=i) for i in range(10)
    ]
    nf_single_df = pl.DataFrame(
        {
            "Date": nf_dates,
            "Close": [
                100.0,
                105.0,
                110.0,
                float("nan"),
                112.0,
                float("inf"),
                115.0,
                120.0,
                118.0,
                125.0,
            ],
        }
    )
    nf_pre = precompute_single_asset_returns(nf_single_df)
    nf_strat = MockHoldingStrategy(
        {"signals": [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]}
    )
    nf_bt = Backtester(
        nf_single_df, nf_strat, transaction_cost_bps=10.0, slippage_bps=0.0
    )
    nf_bt.run()
    nf_expected = nf_bt.get_performance_metrics()
    nf_signals_df = nf_strat.generate_signals(nf_single_df)
    nf_sig_list = nf_signals_df["signal"].to_list()
    nf_chg_list = nf_signals_df["position_change"].to_list()
    nf_binary = score_binary_long_only_signals(
        nf_signals_df["signal"].to_numpy(),
        nf_signals_df["position_change"].to_numpy(),
        nf_pre,
        0.001,
    )
    nf_single = score_single_asset_signals(nf_sig_list, nf_chg_list, nf_pre, 0.001)
    _assert_metrics_match(nf_binary, nf_expected)
    _assert_metrics_match(nf_single, nf_expected)

    nf_pairs_df = pl.DataFrame(
        {
            "Date": nf_dates,
            "Close_1": [
                100.0,
                102.0,
                float("nan"),
                106.0,
                108.0,
                float("inf"),
                110.0,
                114.0,
                112.0,
                118.0,
            ],
            "Close_2": [
                100.0,
                101.0,
                103.0,
                104.0,
                float("nan"),
                105.0,
                106.0,
                107.0,
                108.0,
                109.0,
            ],
        }
    )
    nf_pairs_strat = MockPairsWeightedStrategy(
        {
            "signals": [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
            "leg_1_weights": [0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0],
            "leg_2_weights": [0.0, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, 0.0, 0.0],
        }
    )
    nf_pairs_bt = Backtester(
        nf_pairs_df, nf_pairs_strat, transaction_cost_bps=10.0, slippage_bps=0.0
    )
    nf_pairs_bt.run()
    nf_pairs_expected = nf_pairs_bt.get_performance_metrics()
    nf_pairs_sig = nf_pairs_strat.generate_signals(nf_pairs_df)
    nf_pairs_actual = score_pairs_signals(
        nf_pairs_sig["leg_1_weight"].to_list(),
        nf_pairs_sig["leg_2_weight"].to_list(),
        nf_pairs_sig["leg_1_weight_change"].to_list(),
        nf_pairs_sig["leg_2_weight_change"].to_list(),
        precompute_pairs_asset_returns(nf_pairs_df),
        0.001,
    )
    _assert_metrics_match(nf_pairs_actual, nf_pairs_expected)

    # 6. Pairs bankruptcy on hold bars (both pre_equity <= 0 and tolerance snap).
    pair_dates = [
        datetime.date(2021, 4, 1) + datetime.timedelta(days=i) for i in range(6)
    ]
    hold_pairs_strat = MockPairsWeightedStrategy(
        {
            "signals": [0.0, 1.0, 1.0, 1.0, 1.0, 0.0],
            "leg_1_weights": [0.0, 0.5, 0.5, 0.5, 0.5, 0.0],
            "leg_2_weights": [0.0, -0.5, -0.5, -0.5, -0.5, 0.0],
        }
    )
    # 6a. Hold-bar pre-equity tolerance snap (0 < pre_equity <= bankruptcy_tol).
    snap_pairs_df = pl.DataFrame(
        {
            "Date": pair_dates,
            "Close_1": [100.0, 100.0, 100.0, 110.0, 120.0, 130.0],
            "Close_2": [100.0, 100.0, 300.0 - 1e-11, 250.0, 200.0, 150.0],
        }
    )
    snap_pairs_bt = Backtester(
        snap_pairs_df, hold_pairs_strat, transaction_cost_bps=0.0, slippage_bps=0.0
    )
    snap_pairs_bt.run(freeze_post_bankruptcy=True)
    snap_pairs_sig = hold_pairs_strat.generate_signals(snap_pairs_df)
    snap_pairs_actual = score_pairs_signals(
        snap_pairs_sig["leg_1_weight"].to_list(),
        snap_pairs_sig["leg_2_weight"].to_list(),
        snap_pairs_sig["leg_1_weight_change"].to_list(),
        snap_pairs_sig["leg_2_weight_change"].to_list(),
        precompute_pairs_asset_returns(snap_pairs_df),
        0.0,
    )
    assert snap_pairs_actual["Total Return"] == pytest.approx(-1.0)
    _assert_metrics_match(snap_pairs_actual, snap_pairs_bt.get_performance_metrics())

    # 6b. Hold-bar hard wipeout (pre_equity <= 0) after pre-wipeout windfall.
    windfall_pairs_df = pl.DataFrame(
        {
            "Date": pair_dates,
            "Close_1": [100.0, 100.0, 500.0, 500.0, 600.0, 700.0],
            "Close_2": [100.0, 100.0, 100.0, 1000.0, 500.0, 400.0],
        }
    )
    windfall_pairs_bt = Backtester(
        windfall_pairs_df, hold_pairs_strat, transaction_cost_bps=0.0, slippage_bps=0.0
    )
    windfall_pairs_bt.run(freeze_post_bankruptcy=True)
    windfall_pairs_sig = hold_pairs_strat.generate_signals(windfall_pairs_df)
    windfall_pairs_actual = score_pairs_signals(
        windfall_pairs_sig["leg_1_weight"].to_list(),
        windfall_pairs_sig["leg_2_weight"].to_list(),
        windfall_pairs_sig["leg_1_weight_change"].to_list(),
        windfall_pairs_sig["leg_2_weight_change"].to_list(),
        precompute_pairs_asset_returns(windfall_pairs_df),
        0.0,
    )
    assert windfall_pairs_actual["Total Return"] == pytest.approx(-1.0)
    assert math.isnan(windfall_pairs_actual["Sharpe Ratio"])
    _assert_metrics_match(
        windfall_pairs_actual, windfall_pairs_bt.get_performance_metrics()
    )

    # 7. Pairs bankruptcy on trade bars (both post-trade tolerance snap and >=100% fee).
    trade_pairs_df = pl.DataFrame(
        {
            "Date": pair_dates,
            "Close_1": [100.0, 100.0, 105.0, 110.0, 115.0, 120.0],
            "Close_2": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        }
    )
    for trade_fee_bps in (10_000.0 - 1e-9, 10_500.0):
        trade_fee_rate = trade_fee_bps / 10_000
        trade_pairs_bt = Backtester(
            trade_pairs_df,
            hold_pairs_strat,
            transaction_cost_bps=trade_fee_bps,
            slippage_bps=0.0,
        )
        trade_pairs_bt.run(freeze_post_bankruptcy=True)
        trade_pairs_sig = hold_pairs_strat.generate_signals(trade_pairs_df)
        trade_pairs_actual = score_pairs_signals(
            trade_pairs_sig["leg_1_weight"].to_list(),
            trade_pairs_sig["leg_2_weight"].to_list(),
            trade_pairs_sig["leg_1_weight_change"].to_list(),
            trade_pairs_sig["leg_2_weight_change"].to_list(),
            precompute_pairs_asset_returns(trade_pairs_df),
            trade_fee_rate,
        )
        assert trade_pairs_actual["Total Return"] == pytest.approx(-1.0)
        _assert_metrics_match(
            trade_pairs_actual, trade_pairs_bt.get_performance_metrics()
        )


def test_fast_signal_scorers_handle_none_warmup_entries_with_backtester_parity() -> (
    None
):
    """Verify None warm-up entries match Backtester on single-asset and pairs."""

    class NullWarmupSingleStrategy(BaseStrategy):
        """Emit predetermined single-asset signals and changes with None warm-up."""

        def __init__(self, params: dict[str, Any]) -> None:
            super().__init__(params)
            self.signals: list[float | None] = params["signals"]
            self.changes: list[float | None] = params["changes"]

        def generate_signals(self, data: pl.DataFrame) -> pl.DataFrame:
            return data.select([pl.col("Date"), pl.col("Close")]).with_columns(
                [
                    pl.Series("signal", self.signals, dtype=pl.Float64),
                    pl.Series("position_change", self.changes, dtype=pl.Float64),
                ]
            )

    class NullWarmupPairsStrategy(BaseStrategy):
        """Emit predetermined pairs weights and changes with None warm-up."""

        def __init__(self, params: dict[str, Any]) -> None:
            super().__init__(params)
            self.signals: list[float | None] = params["signals"]
            self.w1: list[float | None] = params["w1"]
            self.w2: list[float | None] = params["w2"]
            self.dw1: list[float | None] = params["dw1"]
            self.dw2: list[float | None] = params["dw2"]

        def generate_signals(self, data: pl.DataFrame) -> pl.DataFrame:
            return data.select(
                [pl.col("Date"), pl.col("Close_1"), pl.col("Close_2")]
            ).with_columns(
                [
                    pl.Series("signal", self.signals, dtype=pl.Float64),
                    pl.Series("leg_1_weight", self.w1, dtype=pl.Float64),
                    pl.Series("leg_2_weight", self.w2, dtype=pl.Float64),
                    pl.Series("leg_1_weight_change", self.dw1, dtype=pl.Float64),
                    pl.Series("leg_2_weight_change", self.dw2, dtype=pl.Float64),
                    pl.Series("position_change", self.dw1, dtype=pl.Float64),
                ]
            )

    def _assert_metrics_match(
        actual: dict[str, float], expected: dict[str, float] | None
    ) -> None:
        assert expected is not None
        assert actual["Total Return"] == pytest.approx(
            expected["Total Return"], nan_ok=True
        )
        if math.isnan(expected["Sharpe Ratio"]):
            assert math.isnan(actual["Sharpe Ratio"])
        else:
            assert actual["Sharpe Ratio"] == pytest.approx(expected["Sharpe Ratio"])

    dates = [datetime.date(2021, 5, 1) + datetime.timedelta(days=i) for i in range(6)]
    cost_bps = 10.0
    slip_bps = 5.0
    cost_rate = (cost_bps + slip_bps) / 10_000

    # 4-bar WarmupSingleAssetStrategy shape: [None, 1.0, 1.0, 1.0] with
    # two-bar None warm-up on position_change ([None, None, 0.0, 0.0]).
    warmup_4_df = pl.DataFrame(
        {"Date": dates[:4], "Close": [90.0, 100.0, 110.0, 121.0]}
    )
    warmup_4_sigs: list[float | None] = [None, 1.0, 1.0, 1.0]
    warmup_4_chgs: list[float | None] = [None, None, 0.0, 0.0]
    warmup_4_bt = Backtester(
        warmup_4_df,
        NullWarmupSingleStrategy({"signals": warmup_4_sigs, "changes": warmup_4_chgs}),
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    warmup_4_bt.run()
    warmup_4_expected = warmup_4_bt.get_performance_metrics()
    warmup_4_actual = score_single_asset_signals(
        warmup_4_sigs,
        warmup_4_chgs,
        precompute_single_asset_returns(warmup_4_df),
        0.0,
    )
    assert warmup_4_actual["Total Return"] == pytest.approx(0.21)
    _assert_metrics_match(warmup_4_actual, warmup_4_expected)

    single_df = pl.DataFrame(
        {"Date": dates, "Close": [90.0, 100.0, 110.0, 105.0, 115.0, 120.0]}
    )
    pre_single = precompute_single_asset_returns(single_df)

    # Single-bar None, multi-bar None warm-up on signal/changes, and mid-series
    # None change bar while holding a position all match Backtester exactly.
    single_cases: tuple[tuple[list[float | None], list[float | None]], ...] = (
        ([None, 1.0, 1.0, 1.0, 0.0, 0.0], [None, 0.0, 0.0, 0.0, -1.0, 0.0]),
        ([None, 1.0, 1.0, 1.0, 0.0, 0.0], [None, None, 0.0, 0.0, -1.0, 0.0]),
        ([None, None, -1.0, -1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
        ([None, None, -1.0, -1.0, 0.0, 0.0], [None, None, 0.0, 0.0, 1.0, 0.0]),
        ([0.0, 1.0, 1.0, 1.0, 1.0, 0.0], [0.0, 1.0, 0.0, None, 0.0, -1.0]),
    )
    for sigs, chgs in single_cases:
        strat = NullWarmupSingleStrategy({"signals": sigs, "changes": chgs})
        bt = Backtester(
            single_df,
            strat,
            transaction_cost_bps=cost_bps,
            slippage_bps=slip_bps,
        )
        bt.run()
        expected = bt.get_performance_metrics()
        actual = score_single_asset_signals(sigs, chgs, pre_single, cost_rate)
        _assert_metrics_match(actual, expected)

    pair_df = pl.DataFrame(
        {
            "Date": dates,
            "Close_1": [90.0, 100.0, 112.0, 108.0, 118.0, 122.0],
            "Close_2": [100.0, 100.0, 102.0, 105.0, 103.0, 104.0],
        }
    )
    pre_pairs = precompute_pairs_asset_returns(pair_df)

    # Full-leg None warm-up, partial-leg None warm-up, 2-row None change
    # warm-up, and mid-series None change while holding a pair position.
    pair_cases: tuple[
        tuple[
            list[float | None],
            list[float | None],
            list[float | None],
            list[float | None],
        ],
        ...,
    ] = (
        (
            [None, 0.5, 0.5, 0.5, 0.0, 0.0],
            [None, -0.5, -0.5, -0.5, 0.0, 0.0],
            [None, 0.0, 0.0, 0.0, -0.5, 0.0],
            [None, 0.0, 0.0, 0.0, 0.5, 0.0],
        ),
        (
            [None, 0.5, 0.5, 0.5, 0.0, 0.0],
            [None, -0.5, -0.5, -0.5, 0.0, 0.0],
            [None, None, 0.0, 0.0, -0.5, 0.0],
            [None, None, 0.0, 0.0, 0.5, 0.0],
        ),
        (
            [0.5, 0.5, 0.5, 0.5, 0.0, 0.0],
            [None, -0.5, -0.5, -0.5, 0.0, 0.0],
            [None, 0.0, 0.0, 0.0, -0.5, 0.0],
            [None, 0.0, 0.0, 0.0, 0.5, 0.0],
        ),
        (
            [0.0, 0.5, 0.5, 0.5, 0.5, 0.0],
            [0.0, -0.5, -0.5, -0.5, -0.5, 0.0],
            [0.0, 0.5, 0.0, None, 0.0, -0.5],
            [0.0, -0.5, 0.0, 0.0, 0.0, 0.5],
        ),
    )
    for w1, w2, dw1, dw2 in pair_cases:
        p_strat = NullWarmupPairsStrategy(
            {
                "signals": [None, 1.0, 1.0, 1.0, 0.0, 0.0],
                "w1": w1,
                "w2": w2,
                "dw1": dw1,
                "dw2": dw2,
            }
        )
        p_bt = Backtester(
            pair_df,
            p_strat,
            transaction_cost_bps=cost_bps,
            slippage_bps=slip_bps,
        )
        p_bt.run()
        p_expected = p_bt.get_performance_metrics()
        p_actual = score_pairs_signals(w1, w2, dw1, dw2, pre_pairs, cost_rate)
        _assert_metrics_match(p_actual, p_expected)

    # Post-bankruptcy trailing None change bar stays frozen at Total Return = -1.0
    # (not NaN) on single-asset, pairs, and direct score_optimisation_returns.
    bankrupt_single_df = pl.DataFrame(
        {"Date": dates, "Close": [100.0, 100.0, 110.0, 250.0, 240.0, 230.0]}
    )
    bankrupt_sigs: list[float | None] = [None, -1.0, -1.0, -1.0, -1.0, -1.0]
    bankrupt_chgs: list[float | None] = [None, None, 0.0, 0.0, 0.0, None]
    bankrupt_bt = Backtester(
        bankrupt_single_df,
        NullWarmupSingleStrategy({"signals": bankrupt_sigs, "changes": bankrupt_chgs}),
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    bankrupt_bt.run()
    bankrupt_expected = bankrupt_bt.get_performance_metrics()
    bankrupt_actual = score_single_asset_signals(
        bankrupt_sigs,
        bankrupt_chgs,
        precompute_single_asset_returns(bankrupt_single_df),
        0.0,
    )
    assert bankrupt_actual["Total Return"] == pytest.approx(-1.0)
    _assert_metrics_match(bankrupt_actual, bankrupt_expected)

    bankrupt_pair_df = pl.DataFrame(
        {
            "Date": dates,
            "Close_1": [100.0, 100.0, 105.0, 105.0, 110.0, 115.0],
            "Close_2": [100.0, 100.0, 100.0, 400.0, 350.0, 300.0],
        }
    )
    bp_w1: list[float | None] = [None, 0.5, 0.5, 0.5, 0.5, 0.5]
    bp_w2: list[float | None] = [None, -0.5, -0.5, -0.5, -0.5, -0.5]
    bp_dw1: list[float | None] = [None, None, 0.0, 0.0, 0.0, None]
    bp_dw2: list[float | None] = [None, None, 0.0, 0.0, 0.0, None]
    bp_bt = Backtester(
        bankrupt_pair_df,
        NullWarmupPairsStrategy(
            {
                "signals": [None, 1.0, 1.0, 1.0, 1.0, 1.0],
                "w1": bp_w1,
                "w2": bp_w2,
                "dw1": bp_dw1,
                "dw2": bp_dw2,
            }
        ),
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    bp_bt.run()
    bp_expected = bp_bt.get_performance_metrics()
    bp_actual = score_pairs_signals(
        bp_w1,
        bp_w2,
        bp_dw1,
        bp_dw2,
        precompute_pairs_asset_returns(bankrupt_pair_df),
        0.0,
    )
    assert bp_actual["Total Return"] == pytest.approx(-1.0)
    _assert_metrics_match(bp_actual, bp_expected)

    # Direct score_optimisation_returns parity when strategy_returns contains
    # NaN-encoded nulls before and after a bankruptcy bar or at the tail.
    raw_bankrupt_returns = [None, 0.05, -1.0, None]
    frozen_frame = freeze_post_bankruptcy_results(
        pl.DataFrame(
            {
                "Date": dates[:4],
                "gross_strategy_returns": [0.0, 0.05, -1.0, 0.0],
                "strategy_returns": pl.Series(raw_bankrupt_returns, dtype=pl.Float64),
                "trade_turnover": [0.0, 0.0, 0.0, 0.0],
                "transaction_costs": [0.0, 0.0, 0.0, 0.0],
            }
        ),
        10_000.0,
    )
    direct_bt = Backtester(warmup_4_df, BuyAndHoldStrategy({}))
    direct_bt.results = frozen_frame
    direct_expected = direct_bt.get_performance_metrics()
    direct_actual = score_optimisation_returns(
        np.array([float("nan"), 0.05, -1.0, float("nan")], dtype=np.float64)
    )
    assert direct_actual["Total Return"] == pytest.approx(-1.0)
    _assert_metrics_match(direct_actual, direct_expected)

    trailing_null_alive = score_optimisation_returns(
        np.array([0.0, 0.10, float("nan")], dtype=np.float64)
    )
    assert math.isnan(trailing_null_alive["Total Return"])
    assert math.isnan(trailing_null_alive["Sharpe Ratio"])

    terminal_wipeout_after_null = score_optimisation_returns(
        np.array([float("nan"), 0.10, -1.0], dtype=np.float64)
    )
    assert terminal_wipeout_after_null["Total Return"] == pytest.approx(-1.0)


def test_round_trip_trade_analytics_empty_flat_and_validation() -> None:
    """Verify empty, flat, pre-run, and invalid-schema trade analytics cases."""
    empty = pl.DataFrame(
        schema={
            "signal": pl.Float64,
            "equity_curve": pl.Float64,
            "cumulative_returns": pl.Float64,
        }
    )
    empty_stats = calculate_round_trip_trade_analytics(empty)
    assert empty_stats["Closed Trades"] == 0.0
    for key in (
        "Win Rate",
        "Profit Factor",
        "Average Win",
        "Average Loss",
        "Median Holding Period (Bars)",
    ):
        assert math.isnan(empty_stats[key])

    with pytest.raises(ValueError, match="Round-trip trade analytics require"):
        calculate_round_trip_trade_analytics(pl.DataFrame({"signal": [1.0, 0.0]}))

    dates = [datetime.date(2024, 1, d) for d in range(1, 6)]
    data = pl.DataFrame({"Date": dates, "Close": [100.0, 102.0, 101.0, 103.0, 105.0]})
    bt = Backtester(
        data,
        MockHoldingStrategy({"signals": [0.0, 0.0, 0.0, 0.0, 0.0]}),
        transaction_cost_bps=10.0,
        slippage_bps=0.0,
    )
    assert bt.get_trade_analytics() is None
    bt.run()
    flat_stats = bt.get_trade_analytics()
    assert flat_stats is not None
    assert flat_stats["Closed Trades"] == 0.0
    assert math.isnan(flat_stats["Win Rate"])
    assert math.isnan(flat_stats["Profit Factor"])


def test_round_trip_trade_analytics_single_trade_and_cost_inclusion() -> None:
    """Verify entry and exit transaction costs are both captured in trade PnL."""
    dates = [datetime.date(2024, 1, d) for d in range(1, 5)]
    # Zero price move with 10 bps cost on both entry and exit -> ~ -20 bps.
    flat_price_df = pl.DataFrame({"Date": dates, "Close": [100.0, 100.0, 100.0, 100.0]})
    bt_delayed = Backtester(
        flat_price_df,
        MockHoldingStrategy({"signals": [0.0, 1.0, 1.0, 0.0]}),
        initial_capital=10_000.0,
        transaction_cost_bps=10.0,
        slippage_bps=0.0,
    )
    bt_delayed.run()
    delayed_stats = bt_delayed.get_trade_analytics()
    assert delayed_stats is not None
    expected_zero_move_return = (1.0 - 0.001) * (1.0 - 0.001) - 1.0
    assert delayed_stats["Closed Trades"] == 1.0
    assert delayed_stats["Win Rate"] == 0.0
    assert delayed_stats["Profit Factor"] == 0.0
    assert math.isnan(delayed_stats["Average Win"])
    assert delayed_stats["Average Loss"] == pytest.approx(expected_zero_move_return)
    assert delayed_stats["Median Holding Period (Bars)"] == 2.0

    # Bar-0 entry with explicit bar-0 position_change captures both entry and
    # exit costs, whether initial_capital is passed or inferred from results.
    class BarZeroEntryStrategy(BaseStrategy):
        def __init__(self, params: dict[str, Any]) -> None:
            super().__init__(params)

        def generate_signals(self, data: pl.DataFrame) -> pl.DataFrame:
            return data.select(
                [
                    pl.col("Date"),
                    pl.Series("signal", [1.0, 1.0, 0.0, 0.0], dtype=pl.Float64),
                    pl.Series(
                        "position_change", [1.0, 0.0, -1.0, 0.0], dtype=pl.Float64
                    ),
                ]
            )

    bt_bar0 = Backtester(
        flat_price_df,
        BarZeroEntryStrategy({}),
        initial_capital=10_000.0,
        transaction_cost_bps=10.0,
        slippage_bps=0.0,
    )
    res_bar0 = bt_bar0.run()
    bar0_from_bt = bt_bar0.get_trade_analytics()
    bar0_inferred = calculate_round_trip_trade_analytics(res_bar0)
    bar0_from_cum = calculate_round_trip_trade_analytics(
        res_bar0.select(["signal", "equity_curve", "cumulative_returns"])
    )
    for stats in (bar0_from_bt, bar0_inferred, bar0_from_cum):
        assert stats is not None
        assert stats["Closed Trades"] == 1.0
        assert stats["Average Loss"] == pytest.approx(expected_zero_move_return)
        assert stats["Median Holding Period (Bars)"] == 2.0


def test_round_trip_trade_analytics_null_warmup_and_mid_series_gap() -> None:
    """Verify entry costs survive null warm-up bars and mid-series equity gaps."""
    dates = [datetime.date(2024, 1, d) for d in range(1, 6)]
    flat_price_df = pl.DataFrame({"Date": dates, "Close": [100.0] * 5})

    class NullWarmupStrategy(BaseStrategy):
        def __init__(self, params: dict[str, Any]) -> None:
            super().__init__(params)

        def generate_signals(self, data: pl.DataFrame) -> pl.DataFrame:
            return data.select(
                [
                    pl.col("Date"),
                    pl.Series("signal", [None, None, 1.0, 1.0, 0.0], dtype=pl.Float64),
                    pl.Series(
                        "position_change",
                        [None, None, 1.0, 0.0, -1.0],
                        dtype=pl.Float64,
                    ),
                ]
            )

    bt = Backtester(
        flat_price_df,
        NullWarmupStrategy({}),
        initial_capital=10_000.0,
        transaction_cost_bps=10.0,
        slippage_bps=0.0,
    )
    res = bt.run()
    expected_return = (1.0 - 0.001) * (1.0 - 0.001) - 1.0

    stats_bt = bt.get_trade_analytics()
    stats_inferred = calculate_round_trip_trade_analytics(res)
    stats_from_cum = calculate_round_trip_trade_analytics(
        res.select(["signal", "equity_curve", "cumulative_returns"])
    )
    for stats in (stats_bt, stats_inferred, stats_from_cum):
        assert stats is not None
        assert stats["Closed Trades"] == 1.0
        assert stats["Win Rate"] == 0.0
        assert stats["Profit Factor"] == 0.0
        assert stats["Average Loss"] == pytest.approx(expected_return)
        assert stats["Median Holding Period (Bars)"] == 2.0

    # A mid-series null equity bar before opening trade 2 falls back to
    # last_valid_equity (not initial_capital or post-cost bar equity).
    mid_gap_results = pl.DataFrame(
        {
            "signal": [0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
            "equity_curve": [10_000.0, 10_000.0, 12_000.0, None, 11_988.0, 11_976.012],
            "cumulative_returns": [1.0, 1.0, 1.2, None, 1.1988, 1.1976012],
        }
    )
    gap_stats = calculate_round_trip_trade_analytics(
        mid_gap_results, initial_capital=10_000.0
    )
    assert gap_stats["Closed Trades"] == 2.0
    assert gap_stats["Average Win"] == pytest.approx(0.20)
    assert gap_stats["Average Loss"] == pytest.approx(expected_return)


def test_round_trip_trade_analytics_direction_flip_and_open_trailing_trade() -> None:
    """Verify direction flips close/reopen trades and open trailing trades skip."""
    dates = [datetime.date(2024, 1, d) for d in range(1, 9)]
    # Bar 0: flat (100)
    # Bar 1: enter long (+1) at 100
    # Bar 2: hold long at 110 (+10%)
    # Bar 3: flip to short (-1) at 120 (+20% on long trade, 2 bars held)
    # Bar 4: hold short at 108 (+10% on short trade)
    # Bar 5: exit to flat (0) at 96 (+20% on short trade, 2 bars held)
    # Bar 6: enter long (+1) at 100 (remains open on final bar 7 -> ignored)
    # Bar 7: hold long at 150
    df = pl.DataFrame(
        {
            "Date": dates,
            "Close": [100.0, 100.0, 110.0, 120.0, 108.0, 96.0, 100.0, 150.0],
        }
    )
    bt = Backtester(
        df,
        MockHoldingStrategy({"signals": [0.0, 1.0, 1.0, -1.0, -1.0, 0.0, 1.0, 1.0]}),
        initial_capital=10_000.0,
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    bt.run()
    stats = bt.get_trade_analytics()
    assert stats is not None
    # Both closed trades gained +20% (100->120 long, 120->96 short), 2 bars each.
    assert stats["Closed Trades"] == 2.0
    assert stats["Win Rate"] == pytest.approx(1.0)
    assert math.isinf(stats["Profit Factor"])
    assert stats["Average Win"] == pytest.approx(0.20)
    assert math.isnan(stats["Average Loss"])
    assert stats["Median Holding Period (Bars)"] == 2.0

    # Buy-and-hold stays open through the final bar -> 0 closed trades.
    bh_bt = Backtester(df, BuyAndHoldStrategy({}), transaction_cost_bps=0.0)
    bh_bt.run()
    bh_stats = bh_bt.get_trade_analytics()
    assert bh_stats is not None
    assert bh_stats["Closed Trades"] == 0.0
    assert math.isnan(bh_stats["Profit Factor"])


def test_round_trip_trade_analytics_mixed_winners_losers_and_breakeven() -> None:
    """Verify profit factor, win rate, averages, and median bars on mixed runs."""
    # Trade 1: bars 1..2 (1 bar), +10%
    # Trade 2: bars 3..6 (3 bars), -5%
    # Trade 3: bars 7..9 (2 bars), +20%
    results = pl.DataFrame(
        {
            "signal": [0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, -1.0, -1.0, 0.0],
            "equity_curve": [
                100.0,
                100.0,
                110.0,
                110.0,
                108.0,
                106.0,
                104.5,
                104.5,
                115.0,
                125.4,
            ],
            "cumulative_returns": [
                1.0,
                1.0,
                1.1,
                1.1,
                1.08,
                1.06,
                1.045,
                1.045,
                1.15,
                1.254,
            ],
        }
    )
    stats = calculate_round_trip_trade_analytics(results)
    assert stats["Closed Trades"] == 3.0
    assert stats["Win Rate"] == pytest.approx(2.0 / 3.0)
    assert stats["Profit Factor"] == pytest.approx((0.10 + 0.20) / 0.05)
    assert stats["Average Win"] == pytest.approx(0.15)
    assert stats["Average Loss"] == pytest.approx(-0.05)
    assert stats["Median Holding Period (Bars)"] == pytest.approx(2.0)

    # All-breakeven trades have winning_sum == 0 and losing_sum == 0 -> NaN PF.
    breakeven = pl.DataFrame(
        {
            "signal": [0.0, 1.0, 0.0],
            "equity_curve": [100.0, 100.0, 100.0],
            "cumulative_returns": [1.0, 1.0, 1.0],
        }
    )
    be_stats = calculate_round_trip_trade_analytics(breakeven)
    assert be_stats["Closed Trades"] == 1.0
    assert be_stats["Win Rate"] == 0.0
    assert math.isnan(be_stats["Profit Factor"])
    assert math.isnan(be_stats["Average Win"])
    assert math.isnan(be_stats["Average Loss"])
    assert be_stats["Median Holding Period (Bars)"] == 1.0


def test_round_trip_trade_analytics_bankruptcy_closes_open_and_ignores_zombies() -> (
    None
):
    """Verify bankruptcy closes open trade at -1.0 and skips zombie rows."""
    dates = [datetime.date(2024, 1, d) for d in range(1, 8)]
    # Bar 0: flat (100)
    # Bar 1: enter short (-1) at 100
    # Bar 2: price rises to 250 -> short wipes out (equity = 0, cum_ret = 0)
    # Bars 3..6: frozen post-bankruptcy bars.
    df = pl.DataFrame(
        {
            "Date": dates,
            "Close": [100.0, 100.0, 250.0, 100.0, 90.0, 80.0, 70.0],
        }
    )
    bt = Backtester(
        df,
        MockHoldingStrategy({"signals": [0.0, -1.0, -1.0, 1.0, 0.0, 1.0, 0.0]}),
        initial_capital=10_000.0,
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    bt.run()
    stats = bt.get_trade_analytics()
    assert stats is not None
    assert stats["Closed Trades"] == 1.0
    assert stats["Win Rate"] == 0.0
    assert stats["Profit Factor"] == 0.0
    assert stats["Average Loss"] == pytest.approx(-1.0)
    assert stats["Median Holding Period (Bars)"] == 1.0

    # Even on synthetic unfrozen results with post-bankruptcy zombie trades,
    # analytics must stop at the wipeout bar and never process later rows.
    zombie_results = pl.DataFrame(
        {
            "signal": [0.0, 1.0, 0.0, -1.0, -1.0, 1.0, 0.0],
            "equity_curve": [100.0, 100.0, 110.0, 110.0, 0.0, 50.0, 200.0],
            "cumulative_returns": [1.0, 1.0, 1.1, 1.1, 0.0, 0.5, 2.0],
        }
    )
    zombie_stats = calculate_round_trip_trade_analytics(zombie_results)
    assert zombie_stats["Closed Trades"] == 2.0
    assert zombie_stats["Win Rate"] == pytest.approx(0.5)
    assert zombie_stats["Profit Factor"] == pytest.approx(0.10 / 1.0)
    assert zombie_stats["Average Win"] == pytest.approx(0.10)
    assert zombie_stats["Average Loss"] == pytest.approx(-1.0)
    assert zombie_stats["Median Holding Period (Bars)"] == pytest.approx(1.0)


def test_round_trip_trade_analytics_pairs_trading_strategy() -> None:
    """Verify Backtester.get_trade_analytics works on pairs trading results."""
    dates = [datetime.date(2024, 1, d) for d in range(1, 7)]
    df = pl.DataFrame(
        {
            "Date": dates,
            "Close_1": [100.0, 100.0, 110.0, 110.0, 100.0, 100.0],
            "Close_2": [100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
        }
    )
    strat = MockPairsWeightedStrategy(
        {
            "signals": [0.0, 1.0, 0.0, -1.0, 0.0, 0.0],
            "leg_1_weights": [0.0, 0.5, 0.0, -0.5, 0.0, 0.0],
            "leg_2_weights": [0.0, -0.5, 0.0, 0.5, 0.0, 0.0],
        }
    )
    bt = Backtester(
        df,
        strat,
        initial_capital=10_000.0,
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    bt.run()
    stats = bt.get_trade_analytics()
    assert stats is not None
    assert stats["Closed Trades"] == 2.0
    assert stats["Win Rate"] == pytest.approx(1.0)
    assert math.isinf(stats["Profit Factor"])
    assert stats["Median Holding Period (Bars)"] == pytest.approx(1.0)


def test_round_trip_trade_analytics_partial_position_reduction() -> None:
    """Verify partial position reduction stays in one open round-trip trade."""
    dates = [datetime.date(2024, 1, d) for d in range(1, 5)]
    # Bar 0: flat at 100
    # Bar 1: enter long 1.0 at 100
    # Bar 2: reduce to 0.5 at 110 (+10% on 1.0 weight -> equity 11_000)
    # Bar 3: exit to flat 0.0 at 121 (+10% on 0.5 weight -> equity 11_550)
    df = pl.DataFrame({"Date": dates, "Close": [100.0, 100.0, 110.0, 121.0]})
    bt = Backtester(
        df,
        MockHoldingStrategy({"signals": [0.0, 1.0, 0.5, 0.0]}),
        initial_capital=10_000.0,
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    bt.run()
    stats = bt.get_trade_analytics()
    assert stats is not None
    assert stats["Closed Trades"] == 1.0
    assert stats["Win Rate"] == pytest.approx(1.0)
    assert math.isinf(stats["Profit Factor"])
    assert stats["Average Win"] == pytest.approx(0.155)
    assert math.isnan(stats["Average Loss"])
    # Entry on bar 1, partial reduction on bar 2, exit on bar 3 -> 2 holding
    # intervals across the 3 active/closing bars (close_idx - open_idx == 2).
    assert stats["Median Holding Period (Bars)"] == pytest.approx(2.0)


def test_validate_optimisation_options_rejects_invalid_inputs() -> None:
    """Verify validate_optimisation_options checks metric names and min_trades."""
    assert DEFAULT_OPTIMISATION_METRIC == "Sharpe Ratio"
    for metric in OPTIMISATION_METRICS:
        validate_optimisation_options(metric, 0)
        validate_optimisation_options(metric, 5)

    with pytest.raises(ValueError, match="Unsupported optimisation_metric"):
        validate_optimisation_options("Invalid Metric", 0)
    with pytest.raises(ValueError, match="min_trades must be a non-negative integer"):
        validate_optimisation_options("Sharpe Ratio", -1)
    with pytest.raises(ValueError, match="min_trades must be a non-negative integer"):
        validate_optimisation_options("Sharpe Ratio", True)
    with pytest.raises(ValueError, match="min_trades must be a non-negative integer"):
        validate_optimisation_options("Sharpe Ratio", 1.5)  # type: ignore[arg-type]


def test_fast_scorers_and_optimisation_metrics_match_all_objectives_and_trades() -> (
    None
):
    """Verify fast scorers match get_performance_metrics on all 4 objectives."""
    dates = [datetime.date(2021, 1, 1) + datetime.timedelta(days=i) for i in range(60)]
    closes = [100.0 + 10.0 * math.sin(i / 4.0) + 0.3 * i for i in range(len(dates))]
    single_data = pl.DataFrame({"Date": dates, "Close": closes})
    cost_bps = 12.0
    slip_bps = 4.0
    cost_rate = (cost_bps + slip_bps) / 10_000
    pre_single = precompute_single_asset_returns(single_data)

    ma_strategy = MovingAverageCrossoverStrategy({"short_window": 4, "long_window": 12})
    ma_bt = Backtester(
        single_data,
        ma_strategy,
        transaction_cost_bps=cost_bps,
        slippage_bps=slip_bps,
    )
    ma_bt.run()
    ma_full = ma_bt.get_performance_metrics()
    ma_cache = MovingAverageCrossoverStrategy.precompute_indicators(
        single_data, [4, 12]
    )
    ma_sig, ma_chg = ma_strategy.generate_signals_from_cache(ma_cache)

    mr_strategy = MeanReversionStrategy({"window": 8, "std_dev": 1.0})
    mr_bt = Backtester(
        single_data,
        mr_strategy,
        transaction_cost_bps=cost_bps,
        slippage_bps=slip_bps,
    )
    mr_bt.run()
    mr_full = mr_bt.get_performance_metrics()
    mr_cache = MeanReversionStrategy.precompute_indicators(single_data, [8])
    mr_sig, mr_chg = mr_strategy.generate_signals_from_cache(mr_cache)

    close_2 = [80.0 + 0.5 * i for i in range(len(dates))]
    close_1 = [
        15.0 + 1.5 * close_2[i] + 8.0 * math.sin(i / 3.0) for i in range(len(dates))
    ]
    pair_data = pl.DataFrame({"Date": dates, "Close_1": close_1, "Close_2": close_2})
    pre_pairs = precompute_pairs_asset_returns(pair_data)
    pair_strategy = PairsTradingStrategy(
        {"window": 10, "entry_z_score": 1.2, "exit_z_score": 0.3}
    )
    pair_bt = Backtester(
        pair_data,
        pair_strategy,
        transaction_cost_bps=cost_bps,
        slippage_bps=slip_bps,
    )
    pair_bt.run()
    pair_full = pair_bt.get_performance_metrics()
    pair_cache = PairsTradingStrategy.precompute_indicators(pair_data, [10])
    _, w1, w2, dw1, dw2 = pair_strategy.generate_signals_from_cache(pair_cache)

    assert ma_full is not None and mr_full is not None and pair_full is not None

    for metric in OPTIMISATION_METRICS:
        ma_fast = score_binary_long_only_signals(
            ma_sig, ma_chg, pre_single, cost_rate, optimisation_metric=metric
        )
        ma_opt = ma_bt.get_optimisation_metrics(
            optimisation_metric=metric, include_trade_events=True
        )
        assert ma_opt is not None
        for actual in (ma_fast, ma_opt):
            assert actual["Total Return"] == pytest.approx(
                ma_full["Total Return"], nan_ok=True
            )
            assert actual["Sharpe Ratio"] == pytest.approx(
                ma_full["Sharpe Ratio"], nan_ok=True
            )
            assert actual[metric] == pytest.approx(ma_full[metric], nan_ok=True)
            assert actual["Trade Events"] == pytest.approx(ma_full["Trade Events"])

        mr_fast = score_single_asset_signals(
            mr_sig, mr_chg, pre_single, cost_rate, optimisation_metric=metric
        )
        mr_opt = mr_bt.get_optimisation_metrics(
            optimisation_metric=metric, include_trade_events=True
        )
        assert mr_opt is not None
        for actual in (mr_fast, mr_opt):
            assert actual[metric] == pytest.approx(mr_full[metric], nan_ok=True)
            assert actual["Trade Events"] == pytest.approx(mr_full["Trade Events"])

        pair_fast = score_pairs_signals(
            w1, w2, dw1, dw2, pre_pairs, cost_rate, optimisation_metric=metric
        )
        pair_opt = pair_bt.get_optimisation_metrics(
            optimisation_metric=metric, include_trade_events=True
        )
        assert pair_opt is not None
        for actual in (pair_fast, pair_opt):
            assert actual[metric] == pytest.approx(pair_full[metric], nan_ok=True)
            assert actual["Trade Events"] == pytest.approx(pair_full["Trade Events"])

        # Empty prefix returns NaN objective and 0.0 Trade Events.
        empty_ma = score_binary_long_only_signals(
            ma_sig, ma_chg, pre_single, cost_rate, end=0, optimisation_metric=metric
        )
        assert math.isnan(empty_ma[metric])
        assert empty_ma["Trade Events"] == 0.0

    # Bankrupt runs invalidate non-negative Sharpe and Sortino and set Calmar NaN.
    windfall_closes = [
        90.0,
        90.0,
        90.0,
        100.0,
        199.0,
        180.0,
        200.0,
        190.0,
        180.0,
        160.0,
    ]
    windfall_dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i)
        for i in range(len(windfall_closes))
    ]
    windfall_df = pl.DataFrame({"Date": windfall_dates, "Close": windfall_closes})
    wf_strat = MeanReversionStrategy({"window": 4, "std_dev": 0.5})
    wf_bt = Backtester(windfall_df, wf_strat)
    wf_bt.run()
    wf_full = wf_bt.get_performance_metrics()
    assert wf_full is not None
    wf_cache = MeanReversionStrategy.precompute_indicators(windfall_df, [4])
    wf_sig, wf_chg = wf_strat.generate_signals_from_cache(wf_cache)
    wf_pre = precompute_single_asset_returns(windfall_df)
    for metric in OPTIMISATION_METRICS:
        wf_fast = score_single_asset_signals(
            wf_sig, wf_chg, wf_pre, 0.0, optimisation_metric=metric
        )
        assert wf_fast["Total Return"] == pytest.approx(-1.0)
        assert wf_fast["Trade Events"] == pytest.approx(wf_full["Trade Events"])
        if metric in ("Sharpe Ratio", "Sortino Ratio", "Calmar Ratio"):
            assert math.isnan(wf_full[metric])
            assert math.isnan(wf_fast[metric])

    # Bankrupt run with negative Sortino preserves the negative finite Sortino.
    crash_dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(6)
    ]
    crash_df = pl.DataFrame(
        {"Date": crash_dates, "Close": [100.0, 100.0, 110.0, 250.0, 240.0, 230.0]}
    )
    crash_bt = Backtester(
        crash_df,
        MockHoldingStrategy({"signals": [0.0, -1.0, -1.0, -1.0, -1.0, -1.0]}),
    )
    crash_bt.run()
    crash_full = crash_bt.get_performance_metrics()
    assert crash_full is not None
    for metric in ("Sharpe Ratio", "Sortino Ratio", "Calmar Ratio"):
        crash_opt = crash_bt.get_optimisation_metrics(
            optimisation_metric=metric, include_trade_events=True
        )
        assert crash_opt is not None
        assert crash_opt["Trade Events"] == pytest.approx(crash_full["Trade Events"])
        if metric == "Calmar Ratio":
            assert math.isnan(crash_opt[metric])
            assert math.isnan(crash_full[metric])
        else:
            assert crash_opt[metric] < 0.0
            assert crash_opt[metric] == pytest.approx(crash_full[metric])


def test_next_open_validation_rejects_invalid_mode_and_corrupt_open() -> None:
    """Verify next_open rejects invalid modes and missing or bad Open prices."""
    assert DEFAULT_EXECUTION_PRICE == "close"
    assert EXECUTION_PRICE_MODES == ("close", "next_open")
    validate_execution_price("close")
    validate_execution_price("next_open")

    dates = [datetime.date(2024, 1, d) for d in range(1, 5)]
    single_df = pl.DataFrame({"Date": dates, "Close": [100.0, 101.0, 102.0, 103.0]})
    with pytest.raises(ValueError, match="Unsupported execution_price"):
        Backtester(single_df, BuyAndHoldStrategy({}), execution_price="vwap")

    # Missing Open column raises on run().
    bt_missing = Backtester(
        single_df, BuyAndHoldStrategy({}), execution_price="next_open"
    )
    with pytest.raises(ValueError, match="requires 'Open' column"):
        bt_missing.run()

    # Non-positive, NaN, inf, or null Open raises.
    for bad_open in (
        [100.0, 0.0, 102.0, 103.0],
        [100.0, -5.0, 102.0, 103.0],
        [100.0, float("nan"), 102.0, 103.0],
        [100.0, float("inf"), 102.0, 103.0],
        [100.0, None, 102.0, 103.0],
    ):
        bad_df = pl.DataFrame(
            {
                "Date": dates,
                "Open": pl.Series(bad_open, dtype=pl.Float64),
                "Close": [100.0, 101.0, 102.0, 103.0],
            }
        )
        with pytest.raises(ValueError, match="strictly positive finite 'Open'"):
            Backtester(
                bad_df, BuyAndHoldStrategy({}), execution_price="next_open"
            ).run()

    # Pairs missing Open_2 or invalid Open_1 raises.
    pair_missing = pl.DataFrame(
        {
            "Date": dates,
            "Open_1": [100.0, 101.0, 102.0, 103.0],
            "Close_1": [100.0, 101.0, 102.0, 103.0],
            "Close_2": [200.0, 201.0, 202.0, 203.0],
        }
    )
    with pytest.raises(ValueError, match="requires 'Open_2' column"):
        Backtester(
            pair_missing,
            MockPairsWeightedStrategy(
                {
                    "signals": [0.0, 1.0, 1.0, 0.0],
                    "leg_1_weights": [0.0, 0.5, 0.5, 0.0],
                    "leg_2_weights": [0.0, -0.5, -0.5, 0.0],
                }
            ),
            execution_price="next_open",
        ).run()


def test_next_open_two_phase_accounting_exact_manual_and_ledger() -> None:
    """Verify exact two-phase accounting, ledger Open prices, and analytics."""
    dates = [datetime.date(2024, 1, d) for d in range(1, 7)]
    # Bar 0: Open=100, Close=100, signal=1 (enters at Open_1=110!)
    # Bar 1: Open=110, Close=121 (+10% intraday), signal=1 (hold)
    # Bar 2: Open=133.1 (+10% overnight), Close=133.1 (0% intraday),
    # signal=0 (exits at Open_3!).
    # Bar 3: Open=119.79 (-10% overnight), Close=150 (flat intraday), signal=0
    # Bar 4: Open=150, Close=150, signal=0
    # Bar 5: Open=150, Close=150, signal=1 (final bar change -> MUST NOT fill!)
    df = pl.DataFrame(
        {
            "Date": dates,
            "Open": [100.0, 110.0, 133.1, 119.79, 150.0, 150.0],
            "Close": [100.0, 121.0, 133.1, 150.0, 150.0, 150.0],
        }
    )

    class CustomSignalStrategy(BaseStrategy):
        def __init__(self, params: dict[str, Any]) -> None:
            super().__init__(params)

        def generate_signals(self, data: pl.DataFrame) -> pl.DataFrame:
            return data.select([pl.col("Date"), pl.col("Close")]).with_columns(
                [
                    pl.Series("signal", [1.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
                    pl.Series("position_change", [1.0, 0.0, -1.0, 0.0, 0.0, 1.0]),
                ]
            )

    cost_rate = 0.01  # 100 bps total (80 tx + 20 slippage)
    bt = Backtester(
        df,
        CustomSignalStrategy({}),
        initial_capital=10_000.0,
        transaction_cost_bps=80.0,
        slippage_bps=20.0,
        tickers="SYN",
        execution_price="next_open",
    )
    res = bt.run()

    # Bar 0: flat (signal at Close_0 cannot execute at Open_0).
    assert res["strategy_returns"][0] == pytest.approx(0.0)
    assert res["trade_turnover"][0] == pytest.approx(0.0)
    assert res["effective_weight"][0] == pytest.approx(0.0)

    # Bar 1: enter long at Open_1=110 with cost 1%, then +10% intraday to Close_1=121.
    expected_gross_1 = 0.10
    expected_net_1 = (1.0 - cost_rate) * 1.10 - 1.0
    assert res["gross_strategy_returns"][1] == pytest.approx(expected_gross_1)
    assert res["strategy_returns"][1] == pytest.approx(expected_net_1)
    assert res["transaction_costs"][1] == pytest.approx(
        expected_gross_1 - expected_net_1
    )
    assert res["trade_turnover"][1] == pytest.approx(1.0)
    assert res["effective_weight"][1] == pytest.approx(1.0)

    # Bar 2: hold long overnight +10% (121->133.1) and 0% intraday (133.1->133.1).
    assert res["gross_strategy_returns"][2] == pytest.approx(0.10)
    assert res["strategy_returns"][2] == pytest.approx(0.10)
    assert res["transaction_costs"][2] == pytest.approx(0.0)
    assert res["trade_turnover"][2] == pytest.approx(0.0)

    # Bar 3: overnight -10% (133.1->119.79), then exit at Open_3 paying 1% cost,
    # then flat intraday (ignores rally to Close_3=150!).
    expected_gross_3 = -0.10
    expected_net_3 = 0.90 * (1.0 - cost_rate) - 1.0
    assert res["gross_strategy_returns"][3] == pytest.approx(expected_gross_3)
    assert res["strategy_returns"][3] == pytest.approx(expected_net_3)
    assert res["transaction_costs"][3] == pytest.approx(
        expected_gross_3 - expected_net_3
    )
    assert res["trade_turnover"][3] == pytest.approx(1.0)
    assert res["effective_weight"][3] == pytest.approx(0.0)

    # Bar 5: final-bar signal change MUST NOT fill on bar 5.
    assert res["trade_turnover"][5] == pytest.approx(0.0)
    assert res["transaction_costs"][5] == pytest.approx(0.0)
    assert res["position_change"][5] == pytest.approx(0.0)
    assert res["effective_weight"][5] == pytest.approx(0.0)

    # Exact accounting identity on every bar.
    for idx in range(len(df)):
        assert res["transaction_costs"][idx] >= 0.0
        assert res["strategy_returns"][idx] == pytest.approx(
            res["gross_strategy_returns"][idx] - res["transaction_costs"][idx]
        )

    # Trade ledger records fills at Open prices on execution dates (bars 1 and 3).
    ledger = build_trade_ledger(res)
    assert ledger["Date"].to_list() == [dates[1], dates[3]]
    assert ledger["Action"].to_list() == ["Enter Long", "Exit Long"]
    assert ledger["Execution Price"].to_list() == pytest.approx([110.0, 119.79])

    # Round-trip trade return matches exact Open_1 -> Open_3 return after both costs.
    analytics = bt.get_trade_analytics()
    assert analytics is not None
    expected_rt_return = ((1.0 - cost_rate) ** 2) * (119.79 / 110.0) - 1.0
    assert analytics["Closed Trades"] == 1.0
    assert analytics["Average Win"] == pytest.approx(expected_rt_return)
    assert analytics["Median Holding Period (Bars)"] == pytest.approx(2.0)

    # build_strategy_record stores non-default execution_price.
    record = bt.build_strategy_record()
    assert record.parameters["execution_price"] == "next_open"


def test_next_open_golden_invariance_when_open_equals_prev_close() -> None:
    """Verify next_open equals close to machine precision when Open_t == Close_{t-1}."""
    n_rows = 45
    dates = [
        datetime.date(2023, 1, 1) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    closes = [100.0 + 12.0 * math.sin(i / 4.0) + 0.25 * i for i in range(n_rows)]
    # Keep final bars identical so no signal change occurs on bar T-1.
    closes[-1] = closes[-2]
    opens = [closes[0], *closes[:-1]]
    single_df = pl.DataFrame({"Date": dates, "Open": opens, "Close": closes})

    for strategy in (
        BuyAndHoldStrategy({}),
        MovingAverageCrossoverStrategy({"short_window": 3, "long_window": 8}),
        MeanReversionStrategy({"window": 6, "std_dev": 1.0}),
    ):
        # Ensure final bar has no signal change so both modes complete identical trades.
        sigs = strategy.generate_signals(single_df)
        if sigs["position_change"][-1] != 0:
            continue
        bt_close = Backtester(
            single_df,
            strategy,
            transaction_cost_bps=10.0,
            slippage_bps=5.0,
            execution_price="close",
        )
        bt_open = Backtester(
            single_df,
            strategy,
            transaction_cost_bps=10.0,
            slippage_bps=5.0,
            execution_price="next_open",
        )
        res_close = bt_close.run()
        res_open = bt_open.run()
        m_close = bt_close.get_performance_metrics()
        m_open = bt_open.get_performance_metrics()
        assert m_close is not None and m_open is not None
        assert m_open["Total Return"] == pytest.approx(
            m_close["Total Return"], rel=1e-11, abs=1e-11
        )
        assert res_open["equity_curve"][-1] == pytest.approx(
            res_close["equity_curve"][-1], rel=1e-11, abs=1e-11
        )

    # Golden invariance for Pairs Trading with drifting 2-leg weights.
    close_2 = [80.0 + 0.4 * i + 2.0 * math.cos(i / 5.0) for i in range(n_rows)]
    close_1 = [15.0 + 1.4 * close_2[i] + 7.0 * math.sin(i / 3.0) for i in range(n_rows)]
    open_1 = [close_1[0], *close_1[:-1]]
    open_2 = [close_2[0], *close_2[:-1]]
    pair_df = pl.DataFrame(
        {
            "Date": dates,
            "Open_1": open_1,
            "Open_2": open_2,
            "Close_1": close_1,
            "Close_2": close_2,
        }
    )
    pair_signals = [0.0] * n_rows
    pair_w1 = [0.0] * n_rows
    pair_w2 = [0.0] * n_rows
    for i in range(5, 18):
        pair_signals[i] = 1.0
        pair_w1[i] = 0.6
        pair_w2[i] = -0.4
    for i in range(20, 35):
        pair_signals[i] = -1.0
        pair_w1[i] = -0.55
        pair_w2[i] = 0.45
    pair_strat = MockPairsWeightedStrategy(
        {"signals": pair_signals, "leg_1_weights": pair_w1, "leg_2_weights": pair_w2}
    )
    p_close = Backtester(
        pair_df,
        pair_strat,
        transaction_cost_bps=12.0,
        slippage_bps=3.0,
        execution_price="close",
    )
    p_open = Backtester(
        pair_df,
        pair_strat,
        transaction_cost_bps=12.0,
        slippage_bps=3.0,
        execution_price="next_open",
    )
    p_close.run()
    p_open.run()
    pm_close = p_close.get_performance_metrics()
    pm_open = p_open.get_performance_metrics()
    assert pm_close is not None and pm_open is not None
    assert pm_open["Total Return"] == pytest.approx(
        pm_close["Total Return"], rel=1e-11, abs=1e-11
    )


def test_next_open_zero_lookahead_and_pairs_ledger() -> None:
    """Verify future bar perturbations never alter earlier bars in next_open."""
    n_rows = 30
    dates = [
        datetime.date(2023, 2, 1) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    closes = [100.0 + 8.0 * math.sin(i / 3.0) + 0.2 * i for i in range(n_rows)]
    opens = [closes[0]] + [
        closes[i - 1] * (1.0 + 0.01 * math.cos(i)) for i in range(1, n_rows)
    ]
    base_df = pl.DataFrame({"Date": dates, "Open": opens, "Close": closes})

    k = 18
    perturbed_opens = list(opens)
    perturbed_closes = list(closes)
    perturbed_opens[k + 1] *= 3.5
    perturbed_closes[k + 1] *= 4.0
    perturbed_df = pl.DataFrame(
        {"Date": dates, "Open": perturbed_opens, "Close": perturbed_closes}
    )

    strat = MeanReversionStrategy({"window": 5, "std_dev": 1.0})
    res_base = Backtester(
        base_df,
        strat,
        transaction_cost_bps=10.0,
        slippage_bps=2.0,
        execution_price="next_open",
    ).run()
    res_pert = Backtester(
        perturbed_df,
        strat,
        transaction_cost_bps=10.0,
        slippage_bps=2.0,
        execution_price="next_open",
    ).run()

    check_cols = (
        "signal",
        "position_change",
        "gross_strategy_returns",
        "transaction_costs",
        "strategy_returns",
        "trade_turnover",
        "effective_weight",
        "cumulative_returns",
    )
    for col in check_cols:
        assert res_base[col][: k + 1].to_list() == res_pert[col][: k + 1].to_list()

    # Pairs zero look-ahead + ledger Execution Price 1/2 check.
    c2 = [90.0 + 0.3 * i + 3.0 * math.cos(i / 4.0) for i in range(n_rows)]
    c1 = [10.0 + 1.5 * c2[i] + 6.0 * math.sin(i / 3.0) for i in range(n_rows)]
    o1 = [c1[0]] + [c1[i - 1] * 1.005 for i in range(1, n_rows)]
    o2 = [c2[0]] + [c2[i - 1] * 0.995 for i in range(1, n_rows)]
    pair_base = pl.DataFrame(
        {"Date": dates, "Open_1": o1, "Open_2": o2, "Close_1": c1, "Close_2": c2}
    )
    pert_o1 = list(o1)
    pert_c1 = list(c1)
    pert_o1[k + 1] *= 2.5
    pert_c1[k + 1] *= 2.8
    pair_pert = pl.DataFrame(
        {
            "Date": dates,
            "Open_1": pert_o1,
            "Open_2": o2,
            "Close_1": pert_c1,
            "Close_2": c2,
        }
    )
    pair_strat = PairsTradingStrategy(
        {"window": 8, "entry_z_score": 1.0, "exit_z_score": 0.2}
    )
    p_base_res = Backtester(
        pair_base,
        pair_strat,
        transaction_cost_bps=8.0,
        slippage_bps=2.0,
        execution_price="next_open",
    ).run()
    p_pert_res = Backtester(
        pair_pert,
        pair_strat,
        transaction_cost_bps=8.0,
        slippage_bps=2.0,
        execution_price="next_open",
    ).run()
    for col in (
        "signal",
        "position_change",
        "gross_strategy_returns",
        "transaction_costs",
        "strategy_returns",
        "trade_turnover",
        "effective_leg_1_weight",
        "effective_leg_2_weight",
    ):
        assert p_base_res[col][: k + 1].to_list() == p_pert_res[col][: k + 1].to_list()

    pair_ledger = build_trade_ledger(p_base_res)
    assert not pair_ledger.is_empty()
    date_to_open_1 = dict(zip(dates, o1, strict=True))
    date_to_open_2 = dict(zip(dates, o2, strict=True))
    for row in pair_ledger.iter_rows(named=True):
        assert row["Execution Price 1"] == pytest.approx(date_to_open_1[row["Date"]])
        assert row["Execution Price 2"] == pytest.approx(date_to_open_2[row["Date"]])


def test_next_open_bankruptcy_overnight_cost_and_intraday() -> None:
    """Verify next_open handles overnight, cost, and intraday bankruptcy."""
    dates = [datetime.date(2024, 3, d) for d in range(1, 7)]

    # 1. Overnight wipeout on short position (Close_2=100 -> Open_3=250).
    # Even though Close_3 drops back to 50 intraday, equity died at Open_3.
    df_on = pl.DataFrame(
        {
            "Date": dates,
            "Open": [100.0, 100.0, 100.0, 250.0, 50.0, 50.0],
            "Close": [100.0, 100.0, 100.0, 50.0, 50.0, 50.0],
        }
    )
    res_on = Backtester(
        df_on,
        MockHoldingStrategy({"signals": [0.0, -1.0, -1.0, -1.0, 1.0, 1.0]}),
        execution_price="next_open",
    ).run()
    assert res_on["cumulative_returns"][3] == pytest.approx(0.0)
    assert res_on["effective_weight"][3] == pytest.approx(0.0)
    assert res_on["strategy_returns"][4] == pytest.approx(0.0)
    assert res_on["trade_turnover"][4] == pytest.approx(0.0)

    # 2. Cost wipeout at Open (10,000 bps = 100% fee on entry).
    df_cost = pl.DataFrame(
        {
            "Date": dates[:4],
            "Open": [100.0, 100.0, 105.0, 110.0],
            "Close": [100.0, 105.0, 110.0, 115.0],
        }
    )
    res_cost = Backtester(
        df_cost,
        BuyAndHoldStrategy({}),
        transaction_cost_bps=10_000.0,
        slippage_bps=0.0,
        execution_price="next_open",
    ).run()
    assert res_cost["cumulative_returns"][1] == pytest.approx(0.0)
    assert res_cost["transaction_costs"][1] >= 0.0
    assert res_cost["strategy_returns"][1] == pytest.approx(
        res_cost["gross_strategy_returns"][1] - res_cost["transaction_costs"][1]
    )
    assert res_cost["strategy_returns"][2] == pytest.approx(0.0)

    # 3. Intraday wipeout on short position (Open_2=100 -> Close_2=250).
    df_id = pl.DataFrame(
        {
            "Date": dates[:5],
            "Open": [100.0, 100.0, 100.0, 250.0, 200.0],
            "Close": [100.0, 100.0, 250.0, 200.0, 180.0],
        }
    )
    res_id = Backtester(
        df_id,
        MockHoldingStrategy({"signals": [0.0, -1.0, -1.0, 0.0, 0.0]}),
        transaction_cost_bps=10.0,
        slippage_bps=0.0,
        execution_price="next_open",
    ).run()
    assert res_id["cumulative_returns"][2] == pytest.approx(0.0)
    assert res_id["transaction_costs"][2] >= 0.0
    assert res_id["strategy_returns"][2] == pytest.approx(
        res_id["gross_strategy_returns"][2] - res_id["transaction_costs"][2]
    )
    assert res_id["trade_turnover"][3] == pytest.approx(0.0)
    assert res_id["strategy_returns"][3] == pytest.approx(0.0)

    # 4. Direct helper sanity for pairs overnight bankruptcy.
    pairs_on = simulate_pairs_next_open_positions(
        [0.0, -1.0, -1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
        [None, 0.0, 0.0, 1.5],
        [None, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, -0.5],
        [0.0, 0.0, 0.0, 0.0],
        0.001,
    )
    assert pairs_on.strategy_returns[3] is not None
    assert pairs_on.strategy_returns[3] <= -1.0
    assert pairs_on.effective_leg_1_weight[3] == 0.0

    # 5. Direct helper sanity for single-asset shifted mode.
    single_shifted = simulate_single_asset_next_open_positions(
        [1.0, 1.0],
        [0.0, 0.0],
        [0.05, 0.02],
        [0.01, -0.01],
        0.001,
        initial_effective_weight=1.0,
        signals_already_shifted=True,
    )
    assert single_shifted.strategy_returns[0] == pytest.approx(1.05 * 1.01 - 1.0)
    assert single_shifted.strategy_returns[1] == pytest.approx(1.02 * 0.99 - 1.0)


def test_next_open_null_warmup_preserves_first_intraday_return_single_and_pairs() -> (
    None
):
    """Verify null warm-up changes never discard the opening intraday return."""
    dates = [datetime.date(2024, 4, d) for d in range(1, 5)]
    closes = [90.0, 100.0, 110.0, 121.0]
    opens = [90.0, 100.0, 100.0, 110.0]
    single_df = pl.DataFrame({"Date": dates, "Open": opens, "Close": closes})

    class WarmupSingleStrategy(BaseStrategy):
        def __init__(self, params: dict[str, Any]) -> None:
            super().__init__(params)

        def generate_signals(self, data: pl.DataFrame) -> pl.DataFrame:
            n = data.height
            sigs = [None, *[1.0] * (n - 1)]
            chgs = [None, None, *[0.0] * max(n - 2, 0)][:n]
            return data.select([pl.col("Date"), pl.col("Close")]).with_columns(
                [
                    pl.Series("signal", sigs, dtype=pl.Float64),
                    pl.Series("position_change", chgs, dtype=pl.Float64),
                ]
            )

    bt_4 = Backtester(
        single_df,
        WarmupSingleStrategy({}),
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        execution_price="next_open",
    )
    bt_4.run()
    m_4 = bt_4.get_performance_metrics()
    assert m_4 is not None
    assert m_4["Total Return"] == pytest.approx(0.21)

    bt_4_close = Backtester(
        single_df,
        WarmupSingleStrategy({}),
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        execution_price="close",
    )
    bt_4_close.run()
    m_4_close = bt_4_close.get_performance_metrics()
    assert m_4_close is not None
    assert m_4["Total Return"] == pytest.approx(m_4_close["Total Return"])

    # Truncated 3-row warm-up frame must return valid finite metrics (no TypeError).
    bt_3 = Backtester(
        single_df[:3],
        WarmupSingleStrategy({}),
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        execution_price="next_open",
    )
    bt_3.run()
    m_3 = bt_3.get_performance_metrics()
    assert m_3 is not None
    assert math.isfinite(m_3["Total Return"])
    assert m_3["Total Return"] == pytest.approx(0.10)

    # Pairs equivalent with null warm-up leg weight changes.
    c1 = [90.0, 100.0, 110.0, 121.0]
    o1 = [90.0, 100.0, 100.0, 110.0]
    c2 = [100.0, 100.0, 100.0, 100.0]
    o2 = [100.0, 100.0, 100.0, 100.0]
    pair_df = pl.DataFrame(
        {"Date": dates, "Open_1": o1, "Open_2": o2, "Close_1": c1, "Close_2": c2}
    )

    class WarmupPairsStrategy(BaseStrategy):
        def __init__(self, params: dict[str, Any]) -> None:
            super().__init__(params)

        def generate_signals(self, data: pl.DataFrame) -> pl.DataFrame:
            n = data.height
            sigs = [None, *[1.0] * (n - 1)]
            w1 = [None, *[0.5] * (n - 1)]
            w2 = [None, *[-0.5] * (n - 1)]
            chgs = [None, None, *[0.0] * max(n - 2, 0)][:n]
            return data.select(
                [pl.col("Date"), pl.col("Close_1"), pl.col("Close_2")]
            ).with_columns(
                [
                    pl.Series("signal", sigs, dtype=pl.Float64),
                    pl.Series("position_change", chgs, dtype=pl.Float64),
                    pl.Series("leg_1_weight", w1, dtype=pl.Float64),
                    pl.Series("leg_2_weight", w2, dtype=pl.Float64),
                    pl.Series("leg_1_weight_change", chgs, dtype=pl.Float64),
                    pl.Series("leg_2_weight_change", chgs, dtype=pl.Float64),
                ]
            )

    p_open_4 = Backtester(
        pair_df,
        WarmupPairsStrategy({}),
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        execution_price="next_open",
    )
    p_open_4.run()
    pm_open_4 = p_open_4.get_performance_metrics()
    p_close_4 = Backtester(
        pair_df,
        WarmupPairsStrategy({}),
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        execution_price="close",
    )
    p_close_4.run()
    pm_close_4 = p_close_4.get_performance_metrics()
    assert pm_open_4 is not None and pm_close_4 is not None
    assert pm_open_4["Total Return"] == pytest.approx(pm_close_4["Total Return"])

    p_open_3 = Backtester(
        pair_df[:3],
        WarmupPairsStrategy({}),
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        execution_price="next_open",
    )
    p_open_3.run()
    pm_open_3 = p_open_3.get_performance_metrics()
    assert pm_open_3 is not None
    assert math.isfinite(pm_open_3["Total Return"])
    assert pm_open_3["Total Return"] == pytest.approx(0.05)


def test_next_open_round_trip_analytics_flip_and_same_day_intraday_bankruptcy() -> None:
    """Verify next_open round-trip analytics isolate flip PnL and intraday wipeout."""
    dates = [datetime.date(2024, 5, d) for d in range(1, 5)]
    # Bar 1 Close=90 triggers long (+1); Bar 2 Open=100->Close=110 (+10%) triggers
    # short (-1); Bar 3 Open=110 closes long at +10% and opens short which earns
    # +20% intraday to Close=88 (still open at final bar -> excluded).
    flip_df = pl.DataFrame(
        {
            "Date": dates,
            "Open": [100.0, 90.0, 100.0, 110.0],
            "Close": [100.0, 90.0, 110.0, 88.0],
        }
    )
    bt_flip = Backtester(
        flip_df,
        MeanReversionStrategy({"window": 2, "std_dev": 0.5}),
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        execution_price="next_open",
    )
    bt_flip.run()
    flip_stats = bt_flip.get_trade_analytics()
    assert flip_stats is not None
    assert flip_stats["Closed Trades"] == 1.0
    assert flip_stats["Win Rate"] == pytest.approx(1.0)
    assert flip_stats["Average Win"] == pytest.approx(0.10)
    assert flip_stats["Median Holding Period (Bars)"] == pytest.approx(1.0)

    # With transaction costs on flip, old trade pays its own entry+exit costs
    # and does not include the new short's intraday gain.
    bt_flip_cost = Backtester(
        flip_df,
        MeanReversionStrategy({"window": 2, "std_dev": 0.5}),
        transaction_cost_bps=100.0,
        slippage_bps=0.0,
        execution_price="next_open",
    )
    bt_flip_cost.run()
    cost_stats = bt_flip_cost.get_trade_analytics()
    assert cost_stats is not None
    assert cost_stats["Closed Trades"] == 1.0
    # Long enters at Open_2=100 (1% cost), gains +10% to Close_2=110, exits at
    # Open_3=110 (1% exit cost on weight 1.0): (1 - 0.01) * 1.10 * (1 - 0.01) - 1.
    expected_cost_win = 0.99 * 1.10 * 0.99 - 1.0
    assert cost_stats["Average Win"] == pytest.approx(expected_cost_win)

    # Same-day intraday short wipeout: entered at Open_2=100, wiped out at Close_2=240.
    wipeout_df = pl.DataFrame(
        {
            "Date": dates,
            "Open": [100.0, 100.0, 100.0, 240.0],
            "Close": [100.0, 100.0, 240.0, 100.0],
        }
    )
    bt_wipe = Backtester(
        wipeout_df,
        MockHoldingStrategy({"signals": [0.0, -1.0, -1.0, 0.0]}),
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        execution_price="next_open",
    )
    bt_wipe.run()
    wipe_stats = bt_wipe.get_trade_analytics()
    assert wipe_stats is not None
    assert wipe_stats["Closed Trades"] == 1.0
    assert wipe_stats["Win Rate"] == pytest.approx(0.0)
    assert wipe_stats["Average Loss"] == pytest.approx(-1.0)
    assert wipe_stats["Median Holding Period (Bars)"] == pytest.approx(1.0)


def test_next_open_pairs_ledger_uses_prior_bar_decision_z_score() -> None:
    """Verify next_open pairs ledger records decision z_score without look-ahead."""
    n_rows = 30
    dates = [
        datetime.date(2023, 6, 1) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    c2 = [90.0 + 0.3 * i + 3.0 * math.cos(i / 4.0) for i in range(n_rows)]
    c1 = [10.0 + 1.5 * c2[i] + 6.0 * math.sin(i / 3.0) for i in range(n_rows)]
    o1 = [c1[0]] + [c1[i - 1] * 1.005 for i in range(1, n_rows)]
    o2 = [c2[0]] + [c2[i - 1] * 0.995 for i in range(1, n_rows)]
    pair_df = pl.DataFrame(
        {"Date": dates, "Open_1": o1, "Open_2": o2, "Close_1": c1, "Close_2": c2}
    )

    strat = PairsTradingStrategy(
        {"window": 8, "entry_z_score": 1.0, "exit_z_score": 0.2}
    )
    raw_signals = strat.generate_signals(pair_df)
    res = Backtester(
        pair_df,
        strat,
        transaction_cost_bps=8.0,
        slippage_bps=2.0,
        execution_price="next_open",
    ).run()

    # Contemporaneous z_score column remains untouched for spread plotting.
    assert res["z_score"].to_list() == raw_signals["z_score"].to_list()
    assert "decision_z_score" in res.columns

    # Every ledger fill records Close_{t-1}'s z_score (strictly causal).
    ledger = build_trade_ledger(res)
    assert not ledger.is_empty()
    date_to_idx = {d: idx for idx, d in enumerate(dates)}
    raw_z = raw_signals["z_score"].to_list()
    differs_from_contemporaneous = False
    for row in ledger.iter_rows(named=True):
        idx = date_to_idx[row["Date"]]
        assert idx >= 1
        assert row["Reason"] == "Pairs z-score signal"
        assert row["Z-Score"] == pytest.approx(raw_z[idx - 1])
        if raw_z[idx] is not None and not math.isclose(
            float(row["Z-Score"]), float(raw_z[idx])
        ):
            differs_from_contemporaneous = True
    assert differs_from_contemporaneous


def test_next_open_bankruptcy_tolerance_snaps_and_pairs_phases() -> None:
    """Cover single-asset tolerance snaps and pairs open/cost/intraday wipeouts."""
    # 1. Single-asset overnight tolerance snap (0 < open_equity <= open_tol).
    single_on_tol = simulate_single_asset_next_open_positions(
        [0.0, -1.0, -1.0, 1.0, 1.0],
        [0.0, -1.0, 0.0, 2.0, 0.0],
        [None, 0.0, 0.0, 1.0 - 1e-13, -0.5],
        [0.0, 0.0, 0.0, -0.5, 0.5],
        0.0,
    )
    assert single_on_tol.gross_strategy_returns[3] == pytest.approx(-1.0)
    assert single_on_tol.strategy_returns[3] == pytest.approx(-1.0)
    assert single_on_tol.effective_weight[3] == 0.0
    assert single_on_tol.strategy_returns[4] == pytest.approx(0.0)
    assert single_on_tol.trade_turnover[4] == pytest.approx(0.0)

    # 2. Single-asset post-cost open tolerance snap (0 < raw_post_open_eq <= open_tol).
    single_cost_tol = simulate_single_asset_next_open_positions(
        [1.0, 1.0, 1.0],
        [1.0, 0.0, 0.0],
        [None, 0.0, 0.5],
        [0.0, 0.5, 0.5],
        1.0 - 1e-13,
    )
    assert single_cost_tol.strategy_returns[1] == pytest.approx(-1.0)
    assert single_cost_tol.effective_weight[1] == 0.0
    assert single_cost_tol.strategy_returns[2] == pytest.approx(0.0)
    assert single_cost_tol.trade_turnover[2] == pytest.approx(0.0)

    # 3. Pairs overnight tolerance snap and exact wipeout with freeze vs unfreeze.
    pairs_on_tol = simulate_pairs_next_open_positions(
        [0.0, -1.0, -1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 2.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [None, 0.0, 0.0, 1.0 - 1e-13, -0.5],
        [None, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, -0.5, 0.5],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        0.0,
    )
    assert pairs_on_tol.gross_strategy_returns[3] == pytest.approx(-1.0)
    assert pairs_on_tol.strategy_returns[3] == pytest.approx(-1.0)
    assert pairs_on_tol.effective_leg_1_weight[3] == 0.0
    assert pairs_on_tol.strategy_returns[4] == pytest.approx(0.0)
    assert pairs_on_tol.trade_turnover[4] == pytest.approx(0.0)

    # 4. Pairs post-cost open bankruptcy: exact negative and tolerance snap.
    pairs_cost_exact = simulate_pairs_next_open_positions(
        [0.6, 0.6, 0.6],
        [-0.4, -0.4, -0.4],
        [0.6, 0.0, 0.0],
        [-0.4, 0.0, 0.0],
        [None, 0.0, 0.5],
        [None, 0.0, -0.5],
        [0.0, 0.5, 0.5],
        [0.0, -0.5, -0.5],
        1.1,
    )
    assert pairs_cost_exact.strategy_returns[1] is not None
    assert pairs_cost_exact.strategy_returns[1] <= -1.0
    assert pairs_cost_exact.effective_leg_1_weight[1] == 0.0
    assert pairs_cost_exact.effective_leg_2_weight[1] == 0.0
    assert pairs_cost_exact.strategy_returns[2] == pytest.approx(0.0)
    assert pairs_cost_exact.trade_turnover[2] == pytest.approx(0.0)

    pairs_cost_tol = simulate_pairs_next_open_positions(
        [0.6, 0.6, 0.6],
        [-0.4, -0.4, -0.4],
        [0.6, 0.0, 0.0],
        [-0.4, 0.0, 0.0],
        [None, 0.0, 0.5],
        [None, 0.0, -0.5],
        [0.0, 0.5, 0.5],
        [0.0, -0.5, -0.5],
        1.0 - 1e-13,
    )
    assert pairs_cost_tol.strategy_returns[1] == pytest.approx(-1.0)
    assert pairs_cost_tol.effective_leg_1_weight[1] == 0.0
    assert pairs_cost_tol.strategy_returns[2] == pytest.approx(0.0)

    pairs_cost_unfrozen = simulate_pairs_next_open_positions(
        [0.6, 0.6, 0.6],
        [-0.4, -0.4, -0.4],
        [0.6, 0.0, 0.0],
        [-0.4, 0.0, 0.0],
        [None, 0.0, 0.1],
        [None, 0.0, -0.1],
        [0.0, 0.1, 0.1],
        [0.0, -0.1, -0.1],
        1.0,
        freeze_post_bankruptcy=False,
    )
    assert pairs_cost_unfrozen.strategy_returns[1] == pytest.approx(-1.0)
    assert pairs_cost_unfrozen.strategy_returns[2] is not None
    assert pairs_cost_unfrozen.strategy_returns[2] > 0.0

    # 5. Pairs intraday bankruptcy: exact wipeout (trade & hold) and tolerance snap.
    pairs_id_trade = simulate_pairs_next_open_positions(
        [0.0, -1.0, -1.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 2.0],
        [0.0, 0.0, 0.0, 0.0],
        [None, 0.0, 0.0, -0.5],
        [None, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.5, -0.5],
        [0.0, 0.0, 0.0, 0.0],
        0.001,
    )
    assert pairs_id_trade.strategy_returns[2] is not None
    assert pairs_id_trade.strategy_returns[2] <= -1.0
    assert pairs_id_trade.effective_leg_1_weight[2] == 0.0
    assert pairs_id_trade.strategy_returns[3] == pytest.approx(0.0)
    assert pairs_id_trade.trade_turnover[3] == pytest.approx(0.0)

    pairs_id_tol = simulate_pairs_next_open_positions(
        [0.0, -1.0, -1.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 2.0],
        [0.0, 0.0, 0.0, 0.0],
        [None, 0.0, 0.0, 0.0],
        [None, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0 - 1e-13, -0.5],
        [0.0, 0.0, 0.0, 0.0],
        0.0,
    )
    assert pairs_id_tol.gross_strategy_returns[2] == pytest.approx(-1.0)
    assert pairs_id_tol.strategy_returns[2] == pytest.approx(-1.0)
    assert pairs_id_tol.effective_leg_1_weight[2] == 0.0
    assert pairs_id_tol.strategy_returns[3] == pytest.approx(0.0)

    pairs_id_unfrozen = simulate_pairs_next_open_positions(
        [0.0, -1.0, -1.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 2.0],
        [0.0, 0.0, 0.0, 0.0],
        [None, 0.0, 0.0, 0.0],
        [None, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.2, 0.2],
        [0.0, 0.0, 0.0, 0.0],
        0.0,
        freeze_post_bankruptcy=False,
    )
    assert pairs_id_unfrozen.strategy_returns[2] is not None
    assert pairs_id_unfrozen.strategy_returns[2] <= -1.0
    assert pairs_id_unfrozen.strategy_returns[3] == pytest.approx(-0.2)


def test_next_open_two_row_truncated_warmup_single_and_pairs_no_crash() -> None:
    """Verify 2-row next_open warm-up never crashes performance metrics."""
    dates = [datetime.date(2024, 4, 1), datetime.date(2024, 4, 2)]
    single_df = pl.DataFrame(
        {"Date": dates, "Open": [90.0, 100.0], "Close": [90.0, 100.0]}
    )

    class TwoRowWarmupSingleStrategy(BaseStrategy):
        def __init__(self, params: dict[str, Any]) -> None:
            super().__init__(params)

        def generate_signals(self, data: pl.DataFrame) -> pl.DataFrame:
            return data.select([pl.col("Date"), pl.col("Close")]).with_columns(
                [
                    pl.Series("signal", [None, 1.0], dtype=pl.Float64),
                    pl.Series("position_change", [None, None], dtype=pl.Float64),
                ]
            )

    bt_single = Backtester(
        single_df,
        TwoRowWarmupSingleStrategy({}),
        initial_capital=10_000.0,
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        execution_price="next_open",
    )
    res_single = bt_single.run()
    metrics_single = bt_single.get_performance_metrics()
    assert metrics_single is not None
    assert metrics_single["Total Return"] == pytest.approx(0.0)
    assert res_single["equity_curve"].to_list() == pytest.approx([10_000.0, 10_000.0])
    assert res_single["cumulative_returns"].to_list() == pytest.approx([1.0, 1.0])

    pair_df = pl.DataFrame(
        {
            "Date": dates,
            "Open_1": [90.0, 100.0],
            "Close_1": [90.0, 100.0],
            "Open_2": [100.0, 100.0],
            "Close_2": [100.0, 100.0],
        }
    )

    class TwoRowWarmupPairsStrategy(BaseStrategy):
        def __init__(self, params: dict[str, Any]) -> None:
            super().__init__(params)

        def generate_signals(self, data: pl.DataFrame) -> pl.DataFrame:
            return data.select(
                [pl.col("Date"), pl.col("Close_1"), pl.col("Close_2")]
            ).with_columns(
                [
                    pl.Series("signal", [None, 1.0], dtype=pl.Float64),
                    pl.Series("position_change", [None, None], dtype=pl.Float64),
                    pl.Series("leg_1_weight", [None, 0.5], dtype=pl.Float64),
                    pl.Series("leg_2_weight", [None, -0.5], dtype=pl.Float64),
                    pl.Series("leg_1_weight_change", [None, None], dtype=pl.Float64),
                    pl.Series("leg_2_weight_change", [None, None], dtype=pl.Float64),
                ]
            )

    bt_pairs = Backtester(
        pair_df,
        TwoRowWarmupPairsStrategy({}),
        initial_capital=10_000.0,
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        execution_price="next_open",
    )
    res_pairs = bt_pairs.run()
    metrics_pairs = bt_pairs.get_performance_metrics()
    assert metrics_pairs is not None
    assert metrics_pairs["Total Return"] == pytest.approx(0.0)
    assert res_pairs["equity_curve"].to_list() == pytest.approx([10_000.0, 10_000.0])
    assert res_pairs["cumulative_returns"].to_list() == pytest.approx([1.0, 1.0])

    # Defensive guard: null terminal cumulative returns never raise TypeError.
    bt_null_guard = Backtester(single_df, BuyAndHoldStrategy({}))
    bt_null_guard.results = pl.DataFrame(
        {
            "Date": dates,
            "cumulative_returns": [None, None],
            "gross_cumulative_returns": [None, None],
            "strategy_returns": [None, None],
            "transaction_costs": [None, None],
            "trade_turnover": [None, None],
            "equity_curve": [None, None],
        },
        schema={
            "Date": pl.Date,
            "cumulative_returns": pl.Float64,
            "gross_cumulative_returns": pl.Float64,
            "strategy_returns": pl.Float64,
            "transaction_costs": pl.Float64,
            "trade_turnover": pl.Float64,
            "equity_curve": pl.Float64,
        },
    )
    guarded_metrics = bt_null_guard.get_performance_metrics()
    assert guarded_metrics is not None
    assert math.isnan(guarded_metrics["Total Return"])
    assert math.isnan(guarded_metrics["Gross Total Return"])
    assert guarded_metrics["Max Drawdown"] == pytest.approx(0.0)
    guarded_opt = bt_null_guard.get_optimisation_metrics()
    assert guarded_opt is not None
    assert math.isnan(guarded_opt["Total Return"])
    assert math.isnan(guarded_opt["Sharpe Ratio"])


def test_next_open_overnight_and_open_cost_bankruptcy_branches() -> None:
    """Cover pending-trade overnight wipeouts and open-phase cost bankruptcies."""
    dates = [datetime.date(2024, 5, d) for d in range(1, 6)]

    # 1. Single-asset overnight bankruptcy with pending exit order.
    # Day 1 decides short (-1), Day 2 executes short at Open=100 / Close=100
    # and decides exit (0), Day 3 gaps to Open=220 (+120% -> overnight wipeout)
    # while the exit trade is pending.
    single_on_df = pl.DataFrame(
        {
            "Date": dates,
            "Open": [100.0, 100.0, 100.0, 220.0, 210.0],
            "Close": [100.0, 100.0, 100.0, 210.0, 200.0],
        }
    )
    bt_single_on = Backtester(
        single_on_df,
        MockHoldingStrategy({"signals": [0.0, -1.0, 0.0, 1.0, 0.0]}),
        transaction_cost_bps=10.0,
        slippage_bps=0.0,
        execution_price="next_open",
    )
    res_single_on = bt_single_on.run()
    assert res_single_on["open_pre_trade_equity"][3] == pytest.approx(0.0)
    assert res_single_on["trade_turnover"][3] == pytest.approx(1.0)
    assert res_single_on["transaction_costs"][3] == pytest.approx(0.0)
    assert res_single_on["equity_curve"][3] == pytest.approx(0.0)
    ledger_single_on = build_trade_ledger(res_single_on)
    assert ledger_single_on["Date"].to_list() == [dates[2], dates[3]]
    assert ledger_single_on["Action"].to_list() == ["Enter Short", "Exit Short"]
    stats_single_on = bt_single_on.get_trade_analytics()
    assert stats_single_on is not None
    assert stats_single_on["Closed Trades"] == 1.0
    assert stats_single_on["Win Rate"] == pytest.approx(0.0)
    assert stats_single_on["Average Loss"] == pytest.approx(-1.0)
    assert stats_single_on["Median Holding Period (Bars)"] == pytest.approx(1.0)

    # 2. Pairs overnight bankruptcy with pending exit order.
    pairs_on_df = pl.DataFrame(
        {
            "Date": dates,
            "Open_1": [100.0, 100.0, 100.0, 350.0, 340.0],
            "Close_1": [100.0, 100.0, 100.0, 340.0, 330.0],
            "Open_2": [100.0, 100.0, 100.0, 100.0, 100.0],
            "Close_2": [100.0, 100.0, 100.0, 100.0, 100.0],
        }
    )
    bt_pairs_on = Backtester(
        pairs_on_df,
        MockPairsWeightedStrategy(
            {
                "signals": [0.0, -1.0, 0.0, 1.0, 0.0],
                "leg_1_weights": [0.0, -0.5, 0.0, 0.5, 0.0],
                "leg_2_weights": [0.0, 0.5, 0.0, -0.5, 0.0],
            }
        ),
        transaction_cost_bps=10.0,
        slippage_bps=0.0,
        execution_price="next_open",
    )
    res_pairs_on = bt_pairs_on.run()
    assert res_pairs_on["open_pre_trade_equity"][3] == pytest.approx(0.0)
    assert res_pairs_on["trade_turnover"][3] == pytest.approx(1.0)
    assert res_pairs_on["transaction_costs"][3] == pytest.approx(0.0)
    assert res_pairs_on["equity_curve"][3] == pytest.approx(0.0)
    ledger_pairs_on = build_trade_ledger(res_pairs_on)
    assert ledger_pairs_on["Date"].to_list() == [dates[2], dates[3]]
    assert ledger_pairs_on["Action"].to_list() == ["Enter Short", "Exit Short"]
    stats_pairs_on = bt_pairs_on.get_trade_analytics()
    assert stats_pairs_on is not None
    assert stats_pairs_on["Closed Trades"] == 1.0
    assert stats_pairs_on["Average Loss"] == pytest.approx(-1.0)
    assert stats_pairs_on["Median Holding Period (Bars)"] == pytest.approx(1.0)

    # 3. Single-asset open exit-cost bankruptcy (survives overnight, wiped by
    # exit cost when closing to flat at Open_3).
    exit_cost_df = pl.DataFrame(
        {
            "Date": dates,
            "Open": [100.0, 100.0, 100.0, 199.5, 190.0],
            "Close": [100.0, 100.0, 100.0, 190.0, 185.0],
        }
    )
    bt_exit_cost = Backtester(
        exit_cost_df,
        MockHoldingStrategy({"signals": [0.0, -1.0, 0.0, 0.0, 0.0]}),
        transaction_cost_bps=100.0,
        slippage_bps=0.0,
        execution_price="next_open",
    )
    res_exit_cost = bt_exit_cost.run()
    assert res_exit_cost["open_pre_trade_equity"][3] > 0.0
    assert res_exit_cost["open_post_trade_equity"][3] == pytest.approx(0.0)
    stats_exit_cost = bt_exit_cost.get_trade_analytics()
    assert stats_exit_cost is not None
    assert stats_exit_cost["Closed Trades"] == 1.0
    assert stats_exit_cost["Win Rate"] == pytest.approx(0.0)
    assert stats_exit_cost["Average Loss"] == pytest.approx(-1.0)
    assert stats_exit_cost["Median Holding Period (Bars)"] == pytest.approx(1.0)

    # 4. Single-asset open flip-exit-cost bankruptcy (survives overnight, wiped
    # by the exit leg of a direction flip at Open_3).
    bt_flip_cost = Backtester(
        exit_cost_df,
        MockHoldingStrategy({"signals": [0.0, -1.0, 1.0, 0.0, 0.0]}),
        transaction_cost_bps=100.0,
        slippage_bps=0.0,
        execution_price="next_open",
    )
    res_flip_cost = bt_flip_cost.run()
    assert res_flip_cost["open_pre_trade_equity"][3] > 0.0
    assert res_flip_cost["open_exit_equity"][3] == pytest.approx(0.0)
    stats_flip_cost = bt_flip_cost.get_trade_analytics()
    assert stats_flip_cost is not None
    assert stats_flip_cost["Closed Trades"] == 1.0
    assert stats_flip_cost["Win Rate"] == pytest.approx(0.0)
    assert stats_flip_cost["Average Loss"] == pytest.approx(-1.0)
    assert stats_flip_cost["Median Holding Period (Bars)"] == pytest.approx(1.0)


def test_next_open_unchanged_close_zero_fp_noise_and_metric_eps_parity() -> None:
    """Verify unchanged closes yield 0.0 return and NaN Sortino/Calmar."""
    dates = [datetime.date(2024, 6, d) for d in range(1, 5)]
    df_split = pl.DataFrame(
        {
            "Date": dates,
            "Open": [100.0, 100.0, 90.34, 100.0],
            "Close": [100.0, 100.0, 100.0, 101.0],
        }
    )
    df_flat = pl.DataFrame(
        {
            "Date": dates,
            "Open": [100.0, 100.0, 100.0, 100.0],
            "Close": [100.0, 100.0, 100.0, 101.0],
        }
    )

    for df in (df_split, df_flat):
        bt = Backtester(
            df,
            BuyAndHoldStrategy({}),
            transaction_cost_bps=0.0,
            slippage_bps=0.0,
            execution_price="next_open",
        )
        res = bt.run()
        assert res["gross_strategy_returns"][2] == 0.0
        assert res["strategy_returns"][2] == 0.0
        full = bt.get_performance_metrics()
        assert full is not None
        assert math.isnan(full["Sortino Ratio"])
        assert math.isnan(full["Calmar Ratio"])
        for metric in ("Sortino Ratio", "Calmar Ratio"):
            opt = bt.get_optimisation_metrics(optimisation_metric=metric)
            assert opt is not None
            assert math.isnan(opt[metric])

    # Pairs equivalent with non-trivial Open gap on an unchanged Close bar.
    pair_df = pl.DataFrame(
        {
            "Date": dates,
            "Open_1": [100.0, 100.0, 90.34, 100.0],
            "Close_1": [100.0, 100.0, 100.0, 102.0],
            "Open_2": [100.0, 100.0, 107.13, 100.0],
            "Close_2": [100.0, 100.0, 100.0, 100.0],
        }
    )

    class ConstantPairsEntryStrategy(BaseStrategy):
        def __init__(self, params: dict[str, Any]) -> None:
            super().__init__(params)

        def generate_signals(self, data: pl.DataFrame) -> pl.DataFrame:
            n = data.height
            return data.select(
                [pl.col("Date"), pl.col("Close_1"), pl.col("Close_2")]
            ).with_columns(
                [
                    pl.Series("signal", [1.0] * n, dtype=pl.Float64),
                    pl.Series(
                        "position_change", [1.0, *([0.0] * (n - 1))], dtype=pl.Float64
                    ),
                    pl.Series("leg_1_weight", [0.5] * n, dtype=pl.Float64),
                    pl.Series("leg_2_weight", [-0.5] * n, dtype=pl.Float64),
                    pl.Series(
                        "leg_1_weight_change",
                        [0.5, *([0.0] * (n - 1))],
                        dtype=pl.Float64,
                    ),
                    pl.Series(
                        "leg_2_weight_change",
                        [-0.5, *([0.0] * (n - 1))],
                        dtype=pl.Float64,
                    ),
                ]
            )

    p_bt = Backtester(
        pair_df,
        ConstantPairsEntryStrategy({}),
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        execution_price="next_open",
    )
    p_res = p_bt.run()
    assert p_res["gross_strategy_returns"][2] == 0.0
    assert p_res["strategy_returns"][2] == 0.0
    p_full = p_bt.get_performance_metrics()
    assert p_full is not None
    assert math.isnan(p_full["Sortino Ratio"])
    assert math.isnan(p_full["Calmar Ratio"])
    for metric in ("Sortino Ratio", "Calmar Ratio"):
        p_opt = p_bt.get_optimisation_metrics(optimisation_metric=metric)
        assert p_opt is not None
        assert math.isnan(p_opt[metric])

    # Microscopic negative dust below 1e-12 is treated as zero denominator.
    dust_returns = np.array([0.0, 0.0, -1.11e-16, 0.01], dtype=np.float64)
    dust_sortino = score_optimisation_returns(
        dust_returns, optimisation_metric="Sortino Ratio"
    )
    dust_calmar = score_optimisation_returns(
        dust_returns, optimisation_metric="Calmar Ratio"
    )
    assert math.isnan(dust_sortino["Sortino Ratio"])
    assert math.isnan(dust_calmar["Calmar Ratio"])


def test_next_open_first_warmup_position_charges_costs_turnover_and_ledger() -> None:
    """Verify first warm-up entry incurs costs, turnover, and ledger fill."""
    dates = [datetime.date(2024, 7, d) for d in range(1, 4)]
    single_df = pl.DataFrame(
        {
            "Date": dates,
            "Open": [90.0, 100.0, 100.0],
            "Close": [90.0, 100.0, 110.0],
        }
    )

    class RollingMeanDiffStrategy(BaseStrategy):
        def __init__(self, params: dict[str, Any]) -> None:
            super().__init__(params)

        def generate_signals(self, data: pl.DataFrame) -> pl.DataFrame:
            signal = (
                (pl.col("Close") > pl.col("Close").rolling_mean(2))
                .cast(pl.Float64)
                .alias("signal")
            )
            return (
                data.select([pl.col("Date"), pl.col("Close")])
                .with_columns(signal)
                .with_columns(pl.col("signal").diff().alias("position_change"))
            )

    bt = Backtester(
        single_df,
        RollingMeanDiffStrategy({}),
        initial_capital=10_000.0,
        transaction_cost_bps=100.0,
        slippage_bps=0.0,
        execution_price="next_open",
    )
    res = bt.run()
    metrics = bt.get_performance_metrics()
    assert metrics is not None
    expected_return = (1.0 - 0.01) * (110.0 / 100.0) - 1.0
    assert metrics["Total Return"] == pytest.approx(expected_return)
    assert res["trade_turnover"][2] == pytest.approx(1.0)
    assert res["position_change"][2] == pytest.approx(1.0)
    assert res["transaction_costs"][2] == pytest.approx(0.10 - expected_return)
    ledger = build_trade_ledger(res)
    assert ledger.height == 1
    assert ledger["Date"][0] == dates[2]
    assert ledger["Action"][0] == "Enter Long"
    assert ledger["Previous Signal"][0] == pytest.approx(0.0)
    assert ledger["Signal"][0] == pytest.approx(1.0)
    assert ledger["Position Change"][0] == pytest.approx(1.0)
    assert ledger["Turnover"][0] == pytest.approx(1.0)

    # Pairs warm-up diff() strategy also charges entry cost and records ledger.
    pair_df = pl.DataFrame(
        {
            "Date": dates,
            "Open_1": [90.0, 100.0, 100.0],
            "Close_1": [90.0, 100.0, 110.0],
            "Open_2": [100.0, 100.0, 100.0],
            "Close_2": [100.0, 100.0, 100.0],
        }
    )

    class RollingMeanDiffPairsStrategy(BaseStrategy):
        def __init__(self, params: dict[str, Any]) -> None:
            super().__init__(params)

        def generate_signals(self, data: pl.DataFrame) -> pl.DataFrame:
            signal = (
                (pl.col("Close_1") > pl.col("Close_1").rolling_mean(2))
                .cast(pl.Float64)
                .alias("signal")
            )
            return (
                data.select([pl.col("Date"), pl.col("Close_1"), pl.col("Close_2")])
                .with_columns(signal)
                .with_columns(
                    [
                        (pl.col("signal") * 0.5).alias("leg_1_weight"),
                        (pl.col("signal") * -0.5).alias("leg_2_weight"),
                    ]
                )
                .with_columns(
                    [
                        pl.col("signal").diff().alias("position_change"),
                        pl.col("leg_1_weight").diff().alias("leg_1_weight_change"),
                        pl.col("leg_2_weight").diff().alias("leg_2_weight_change"),
                    ]
                )
            )

    p_bt = Backtester(
        pair_df,
        RollingMeanDiffPairsStrategy({}),
        initial_capital=10_000.0,
        transaction_cost_bps=100.0,
        slippage_bps=0.0,
        execution_price="next_open",
    )
    p_res = p_bt.run()
    p_metrics = p_bt.get_performance_metrics()
    assert p_metrics is not None
    expected_pair_ret = (1.0 - 0.01) * 1.05 - 1.0
    assert p_metrics["Total Return"] == pytest.approx(expected_pair_ret)
    assert p_res["trade_turnover"][2] == pytest.approx(1.0)
    assert p_res["position_change"][2] == pytest.approx(1.0)
    assert p_res["leg_1_weight_change"][2] == pytest.approx(0.5)
    assert p_res["leg_2_weight_change"][2] == pytest.approx(-0.5)
    p_ledger = build_trade_ledger(p_res)
    assert p_ledger.height == 1
    assert p_ledger["Date"][0] == dates[2]
    assert p_ledger["Action"][0] == "Enter Long"
    assert p_ledger["Turnover"][0] == pytest.approx(1.0)


def test_close_mode_two_row_terminal_null_metrics_parity() -> None:
    """Verify full and optimisation metrics agree on 2-row terminal nulls."""
    dates = [datetime.date(2024, 8, 1), datetime.date(2024, 8, 2)]
    df = pl.DataFrame({"Date": dates, "Close": [90.0, 100.0]})

    class TwoRowCloseNullStrategy(BaseStrategy):
        def __init__(self, params: dict[str, Any]) -> None:
            super().__init__(params)

        def generate_signals(self, data: pl.DataFrame) -> pl.DataFrame:
            return data.select([pl.col("Date"), pl.col("Close")]).with_columns(
                [
                    pl.Series("signal", [None, 1.0], dtype=pl.Float64),
                    pl.Series("position_change", [None, None], dtype=pl.Float64),
                ]
            )

    bt = Backtester(df, TwoRowCloseNullStrategy({}), execution_price="close")
    bt.run()
    full = bt.get_performance_metrics()
    assert full is not None
    assert math.isnan(full["Total Return"])
    assert math.isnan(full["Sharpe Ratio"])
    assert math.isnan(full["Sortino Ratio"])
    assert math.isnan(full["Calmar Ratio"])

    for metric in OPTIMISATION_METRICS:
        opt = bt.get_optimisation_metrics(optimisation_metric=metric)
        assert opt is not None
        assert math.isnan(opt["Total Return"])
        assert math.isnan(opt["Sharpe Ratio"])
        assert math.isnan(opt[metric])


def test_next_open_unfrozen_recovery_and_pairs_flip_exit_cost_bankruptcy() -> None:
    """Cover unfrozen recovery and pairs flip-exit cost bankruptcy."""
    # 1. Unfrozen single-asset open-cost bankruptcy recovery (100% entry fee).
    single_cost_unfrozen = simulate_single_asset_next_open_positions(
        signals=[1.0, 1.0, 1.0],
        position_changes=[1.0, 0.0, 0.0],
        overnight_returns=[None, 0.0, 0.10],
        intraday_returns=[0.0, 0.10, 0.10],
        cost_rate=1.0,
        freeze_post_bankruptcy=False,
    )
    assert single_cost_unfrozen.strategy_returns[1] == pytest.approx(-1.0)
    assert single_cost_unfrozen.effective_weight[1] == 0.0
    assert single_cost_unfrozen.open_post_trade_returns is not None
    assert single_cost_unfrozen.open_post_trade_returns[1] == pytest.approx(-1.0)
    assert single_cost_unfrozen.strategy_returns[2] == pytest.approx(0.21)
    assert single_cost_unfrozen.effective_weight[2] == pytest.approx(1.0)

    # 2. Unfrozen pairs overnight bankruptcy recovery (200% adverse overnight).
    pairs_on_unfrozen = simulate_pairs_next_open_positions(
        leg_1_weights=[0.5, 0.5, 0.5, 0.5],
        leg_2_weights=[-0.5, -0.5, -0.5, -0.5],
        leg_1_weight_changes=[0.5, 0.0, 0.0, 0.0],
        leg_2_weight_changes=[-0.5, 0.0, 0.0, 0.0],
        overnight_1_returns=[None, 0.0, 0.0, 0.20],
        overnight_2_returns=[None, 0.0, 2.0, 0.0],
        intraday_1_returns=[0.0, 0.0, 0.0, 0.0],
        intraday_2_returns=[0.0, 0.0, 0.0, 0.0],
        cost_rate=0.0,
        freeze_post_bankruptcy=False,
    )
    assert pairs_on_unfrozen.strategy_returns[2] == pytest.approx(-1.0)
    assert pairs_on_unfrozen.effective_leg_1_weight[2] == 0.0
    assert pairs_on_unfrozen.effective_leg_2_weight[2] == 0.0
    assert pairs_on_unfrozen.open_exit_returns is not None
    assert pairs_on_unfrozen.open_exit_returns[2] == pytest.approx(-1.0)
    assert pairs_on_unfrozen.strategy_returns[3] == pytest.approx(0.10)
    assert pairs_on_unfrozen.effective_leg_1_weight[3] == pytest.approx(0.6 / 1.1)
    assert pairs_on_unfrozen.effective_leg_2_weight[3] == pytest.approx(-0.5 / 1.1)

    # 3. Pairs flip-exit cost bankruptcy (198% adverse overnight + flip fee).
    pairs_flip_exit_wipeout = simulate_pairs_next_open_positions(
        leg_1_weights=[0.5, -0.5, -0.5],
        leg_2_weights=[-0.5, 0.5, 0.5],
        leg_1_weight_changes=[0.5, -1.0, 0.0],
        leg_2_weight_changes=[-0.5, 1.0, 0.0],
        overnight_1_returns=[None, 0.0, 0.0],
        overnight_2_returns=[None, 0.0, 1.98],
        intraday_1_returns=[0.0, 0.0, 0.0],
        intraday_2_returns=[0.0, 0.0, 0.0],
        cost_rate=0.01,
    )
    assert pairs_flip_exit_wipeout.open_pre_trade_returns is not None
    assert pairs_flip_exit_wipeout.open_exit_returns is not None
    assert pairs_flip_exit_wipeout.open_post_trade_returns is not None
    assert pairs_flip_exit_wipeout.open_pre_trade_returns[2] == pytest.approx(-0.99)
    assert pairs_flip_exit_wipeout.open_exit_returns[2] == pytest.approx(-1.0)
    assert pairs_flip_exit_wipeout.open_post_trade_returns[2] == pytest.approx(-1.0)
    assert pairs_flip_exit_wipeout.effective_leg_1_weight[2] == 0.0
    assert pairs_flip_exit_wipeout.effective_leg_2_weight[2] == 0.0
