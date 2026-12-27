"""
A backtesting framework for quantitative trading strategies.

It provides a Backtester class that can run a given trading strategy on
historical data and calculate various performance metrics. This framework is
designed to work with the strategy templates defined in a different module in
this repository.
"""

import copy
import math
from datetime import date, datetime
from typing import Any, cast

import polars as pl

from quant_trading_strategy_backtester.storage import (
    SQLiteStrategyStore,
    StrategyRecord,
    StrategyStore,
)
from quant_trading_strategy_backtester.strategies.base import BaseStrategy
from quant_trading_strategy_backtester.utils import (
    DEFAULT_INITIAL_CAPITAL,
    DEFAULT_SLIPPAGE_BPS,
    DEFAULT_TRANSACTION_COST_BPS,
)

TRADING_DAYS_PER_YEAR = 252

TRADE_LEDGER_SCHEMA = {
    "Date": pl.Date,
    "Action": pl.Utf8,
    "Reason": pl.Utf8,
    "Signal": pl.Float64,
    "Previous Signal": pl.Float64,
    "Position Change": pl.Float64,
    "Turnover": pl.Float64,
    "Gross Return": pl.Float64,
    "Transaction Costs": pl.Float64,
    "Net Return": pl.Float64,
    "Cumulative Costs": pl.Float64,
    "Equity": pl.Float64,
    "Holding Period Days": pl.Int64,
    "Leg 1 Weight": pl.Float64,
    "Leg 2 Weight": pl.Float64,
    "Z-Score": pl.Float64,
}


def build_trade_ledger(results: pl.DataFrame) -> pl.DataFrame:
    """
    Build a row-level trade ledger from backtest results.

    Args:
        results: The backtest results DataFrame.

    Returns:
        A DataFrame containing rows where position or leg exposure changed.
    """
    if results.is_empty():
        return pl.DataFrame(schema=TRADE_LEDGER_SCHEMA)

    required_columns = {
        "Date",
        "signal",
        "position_change",
        "trade_turnover",
        "gross_strategy_returns",
        "transaction_costs",
        "strategy_returns",
        "cumulative_transaction_costs",
        "equity_curve",
    }
    missing_columns = required_columns - set(results.columns)
    if missing_columns:
        raise ValueError(
            f"Trade ledger requires backtest result columns: {sorted(missing_columns)}"
        )

    records: list[dict[str, Any]] = []
    position_start_date: date | None = None
    previous_signal = 0.0
    bankrupt = False

    for row in results.iter_rows(named=True):
        if bankrupt:
            break

        signal = float(row["signal"] or 0.0)
        position_change = float(row["position_change"] or 0.0)
        turnover = float(row["trade_turnover"] or 0.0)
        equity_value = row["equity_curve"]
        row_is_bankrupt = equity_value is not None and float(equity_value) <= 0.0

        if turnover <= 0 and abs(position_change) <= 0:
            previous_signal = signal
            if row_is_bankrupt:
                bankrupt = True
            continue

        current_date = _normalise_trade_date(row["Date"])
        action = _classify_trade_action(previous_signal, signal, turnover)
        holding_period_days = _calculate_holding_period_days(
            current_date, position_start_date
        )

        records.append(
            {
                "Date": current_date,
                "Action": action,
                "Reason": _classify_trade_reason(row, action),
                "Signal": signal,
                "Previous Signal": previous_signal,
                "Position Change": position_change,
                "Turnover": turnover,
                "Gross Return": float(row["gross_strategy_returns"] or 0.0),
                "Transaction Costs": float(row["transaction_costs"] or 0.0),
                "Net Return": float(row["strategy_returns"] or 0.0),
                "Cumulative Costs": float(row["cumulative_transaction_costs"] or 0.0),
                "Equity": float(row["equity_curve"] or 0.0),
                "Holding Period Days": holding_period_days,
                "Leg 1 Weight": _optional_float(row, "leg_1_weight"),
                "Leg 2 Weight": _optional_float(row, "leg_2_weight"),
                "Z-Score": _optional_float(row, "z_score"),
            }
        )

        if previous_signal == 0 and signal != 0:
            position_start_date = current_date
        elif previous_signal != 0 and signal == 0:
            position_start_date = None
        elif previous_signal * signal < 0:
            position_start_date = current_date

        previous_signal = signal
        if row_is_bankrupt:
            bankrupt = True

    return pl.DataFrame(records, schema=TRADE_LEDGER_SCHEMA)


def _classify_trade_action(
    previous_signal: float, signal: float, turnover: float
) -> str:
    """Classify a trade event from previous and current exposure."""
    if previous_signal == 0 and signal > 0:
        return "Enter Long"
    if previous_signal == 0 and signal < 0:
        return "Enter Short"
    if previous_signal > 0 and signal == 0:
        return "Exit Long"
    if previous_signal < 0 and signal == 0:
        return "Exit Short"
    if previous_signal > 0 and signal < 0:
        return "Flip Long To Short"
    if previous_signal < 0 and signal > 0:
        return "Flip Short To Long"
    if turnover > 0 and signal != 0:
        return "Rebalance"

    return "Trade"


def _classify_trade_reason(row: dict[str, Any], action: str) -> str:
    """Return the signal reason for a trade ledger row."""
    if action == "Rebalance":
        return "Leg weights changed"
    if row.get("z_score") is not None:
        return "Pairs z-score signal"

    return "Strategy signal changed"


def _calculate_holding_period_days(
    current_date: date,
    position_start_date: date | None,
) -> int | None:
    """Return position age in calendar days for open or closing trades."""
    if position_start_date is None:
        return None

    return (current_date - position_start_date).days


def _normalise_trade_date(value: date | datetime) -> date:
    """Return a plain date for ledger display and schema construction."""
    if isinstance(value, datetime):
        return value.date()

    return value


def _optional_float(row: dict[str, Any], name: str) -> float | None:
    """Return an optional row value as a float."""
    value = row.get(name)
    if value is None:
        return None

    return float(value)


def _finite_values(series: pl.Series) -> list[float]:
    """Return finite float values from a Polars series."""
    values = []
    for value in series:
        if value is None:
            continue
        float_value = float(value)
        if math.isfinite(float_value):
            values.append(float_value)

    return values


def _calculate_sharpe_ratio(excess_returns: list[float]) -> float:
    """Calculate annualised Sharpe ratio from daily excess returns."""
    if len(excess_returns) < 2:
        return float("nan")

    returns_mean = sum(excess_returns) / len(excess_returns)
    returns_variance = sum(
        (return_value - returns_mean) ** 2 for return_value in excess_returns
    ) / (len(excess_returns) - 1)
    returns_std = math.sqrt(returns_variance)
    if not math.isfinite(returns_std) or math.isclose(returns_std, 0.0, abs_tol=1e-12):
        return float("nan")

    return float((TRADING_DAYS_PER_YEAR**0.5) * returns_mean / returns_std)


def _calculate_sortino_ratio(excess_returns: list[float]) -> float:
    """Calculate annualised Sortino ratio from daily excess returns."""
    if not excess_returns:
        return float("nan")

    downside_deviation = math.sqrt(
        sum(min(return_value, 0.0) ** 2 for return_value in excess_returns)
        / len(excess_returns)
    )
    if not downside_deviation or not math.isfinite(downside_deviation):
        return float("nan")

    returns_mean = sum(excess_returns) / len(excess_returns)
    return float((TRADING_DAYS_PER_YEAR**0.5) * returns_mean / downside_deviation)


def _calculate_max_drawdown_duration(drawdowns: pl.Series) -> float:
    """Calculate the longest drawdown duration in trading rows."""
    max_duration = 0
    current_duration = 0

    for value in drawdowns:
        if value is None:
            current_duration = 0
            continue

        drawdown = float(value)
        if math.isfinite(drawdown) and drawdown < 0:
            current_duration += 1
            max_duration = max(max_duration, current_duration)
        else:
            current_duration = 0

    return float(max_duration)


def _calculate_calmar_ratio(
    total_return: float, max_drawdown: float, periods: int
) -> float:
    """Calculate annualised return divided by absolute maximum drawdown."""
    if (
        periods <= 0
        or total_return <= -1
        or not math.isfinite(total_return)
        or not math.isfinite(max_drawdown)
        or math.isclose(max_drawdown, 0.0)
    ):
        return float("nan")

    annualised_return = (1 + total_return) ** (TRADING_DAYS_PER_YEAR / periods) - 1
    return float(annualised_return / abs(max_drawdown))


def _with_cumulative_columns(
    results: pl.DataFrame, initial_capital: float
) -> pl.DataFrame:
    """Compute cumulative return, equity curve, and cumulative cost columns."""
    gross_growth = (1 + pl.col("gross_strategy_returns")).clip(lower_bound=0.0)
    net_growth = (1 + pl.col("strategy_returns")).clip(lower_bound=0.0)
    return results.with_columns(
        [
            gross_growth.cum_prod().alias("gross_cumulative_returns"),
            net_growth.cum_prod().alias("cumulative_returns"),
            (initial_capital * net_growth.cum_prod()).alias("equity_curve"),
            pl.col("transaction_costs").cum_sum().alias("cumulative_transaction_costs"),
        ]
    )


def _prior_alive_expr() -> pl.Expr:
    """Return a boolean expression that is False strictly after bankruptcy."""
    dead = (
        (pl.col("cumulative_returns").cast(pl.Float64) <= 0.0)
        .fill_null(False)
        .cum_max()
        .shift(1, fill_value=False)
    )
    return ~dead


def freeze_post_bankruptcy_results(
    results: pl.DataFrame, initial_capital: float
) -> pl.DataFrame:
    """Compute cumulative columns and freeze activity strictly after bankruptcy.

    Args:
        results: Backtest results containing gross_strategy_returns,
            strategy_returns, and transaction_costs.
        initial_capital: Starting capital for the equity curve.

    Returns:
        A DataFrame with cumulative returns, equity curve, cumulative costs,
        and post-bankruptcy activity frozen at zero.
    """
    result = _with_cumulative_columns(results, initial_capital)
    if result.is_empty():
        return result

    prior_alive = result.select(_prior_alive_expr().alias("_prior_alive"))[
        "_prior_alive"
    ]
    if prior_alive.all():
        return result

    # Freeze post-bankruptcy bars so zero-equity portfolios do not accrue
    # phantom returns, signals, turnover, or transaction costs.
    columns_to_zero = [
        col
        for col in (
            "gross_strategy_returns",
            "strategy_returns",
            "trade_turnover",
            "pair_turnover",
            "transaction_costs",
            "signal",
            "position_change",
            "leg_1_weight",
            "leg_2_weight",
            "leg_1_weight_change",
            "leg_2_weight_change",
        )
        if col in result.columns
    ]
    if "leg_1_weight" in result.columns and "asset_returns" in result.columns:
        columns_to_zero.append("asset_returns")
    result = result.with_columns(
        [
            pl.when(prior_alive)
            .then(pl.col(col))
            .otherwise(pl.lit(0).cast(result.schema[col]))
            .alias(col)
            for col in columns_to_zero
        ]
    )
    return _with_cumulative_columns(result, initial_capital)


class Backtester:
    """
    Backtests trading strategies.

    Takes historical data and a trading strategy, runs the strategy on the
    data, and calculates performance metrics.

    Attributes:
        data: Historical price data.
        strategy: The trading strategy to backtest.
        initial_capital: The initial capital for the backtest.
        transaction_cost_bps: Transaction cost per trade in basis points.
        slippage_bps: Slippage per trade in basis points.
        results: The results of the backtest (initialised after running).
        tickers: The ticker or tickers used in the backtest.
    """

    def __init__(
        self,
        data: pl.DataFrame,
        strategy: BaseStrategy,
        initial_capital: float = DEFAULT_INITIAL_CAPITAL,
        transaction_cost_bps: float = DEFAULT_TRANSACTION_COST_BPS,
        slippage_bps: float = DEFAULT_SLIPPAGE_BPS,
        tickers: str | list[str] | None = None,
    ) -> None:
        if not math.isfinite(initial_capital) or initial_capital <= 0:
            raise ValueError("initial_capital must be finite and greater than 0")
        if not math.isfinite(transaction_cost_bps) or transaction_cost_bps < 0:
            raise ValueError("transaction_cost_bps must be finite and non-negative")
        if not math.isfinite(slippage_bps) or slippage_bps < 0:
            raise ValueError("slippage_bps must be finite and non-negative")

        self.data = data
        self.strategy = strategy
        self.initial_capital = initial_capital
        self.transaction_cost_bps = transaction_cost_bps
        self.slippage_bps = slippage_bps
        self.results: None | pl.DataFrame = None
        self.tickers = tickers

    def run(self, *, freeze_post_bankruptcy: bool = True) -> pl.DataFrame:
        """
        Run the backtest.

        Generates trading signals using the strategy, calculates returns,
        and stores the results. Call save_results() separately to persist
        to the database.

        Args:
            freeze_post_bankruptcy: Whether to freeze signals, returns,
                turnover, and costs strictly after cumulative equity hits zero.

        Returns:
            A DataFrame containing the backtest results.

        Raises:
            ValueError: If the Date column is not sorted chronologically.
        """
        if "Date" in self.data.columns and not self.data["Date"].is_sorted():
            raise ValueError(
                "'Date' column must be sorted in ascending chronological order"
            )

        signals = self.strategy.generate_signals(self.data)
        self.results = self._calculate_returns(
            signals, freeze_post_bankruptcy=freeze_post_bankruptcy
        )
        return self.results

    def _calculate_returns(
        self, signals: pl.DataFrame, *, freeze_post_bankruptcy: bool = True
    ) -> pl.DataFrame:
        """
        Calculate returns based on the generated signals.

        Computes asset returns, strategy returns, cumulative returns, and the
        equity curve.

        Args:
            signals: The trading signals generated by the strategy.
            freeze_post_bankruptcy: Whether to freeze activity strictly after
                cumulative equity hits zero.

        Returns:
            A DataFrame containing calculated returns and related metrics.
        """
        # Ensure 'Date' column is present in signals DataFrame
        if "Date" not in signals.columns:
            raise ValueError("'Date' column is missing from the signals DataFrame")

        if "Close_1" in self.data.columns and "Close_2" in self.data.columns:
            return self._calculate_pairs_returns(
                signals, freeze_post_bankruptcy=freeze_post_bankruptcy
            )

        if "Close" in self.data.columns:
            return self._calculate_single_asset_returns(
                signals, freeze_post_bankruptcy=freeze_post_bankruptcy
            )

        raise ValueError("Data does not contain required 'Close' columns")

    def _calculate_single_asset_returns(
        self, signals: pl.DataFrame, *, freeze_post_bankruptcy: bool = True
    ) -> pl.DataFrame:
        """
        Calculate returns for single-asset strategies.

        Args:
            signals: The trading signals generated by the strategy.
            freeze_post_bankruptcy: Whether to freeze activity strictly after
                cumulative equity hits zero.

        Returns:
            A DataFrame containing calculated returns and related metrics.
        """
        asset_returns = (self.data["Close"] - self.data["Close"].shift(1)) / self.data[
            "Close"
        ].shift(1)
        cost_rate = (self.transaction_cost_bps + self.slippage_bps) / 10_000

        portfolio = (
            signals.lazy()
            .with_columns(
                [
                    pl.col("position_change"),
                    asset_returns.alias("asset_returns"),
                    (pl.col("signal").shift(1) * asset_returns).alias(
                        "gross_strategy_returns"
                    ),
                ]
            )
            # Handle potential NaN, null, or inf values.
            .with_columns(
                [
                    pl.when(pl.col("gross_strategy_returns").is_finite())
                    .then(pl.col("gross_strategy_returns"))
                    .otherwise(0.0)
                    .alias("gross_strategy_returns"),
                    pl.col("position_change").abs().alias("trade_turnover"),
                ]
            )
            # Deduct transaction costs and slippage on position changes.
            .with_columns(
                [
                    (pl.col("trade_turnover") * cost_rate).alias("transaction_costs"),
                    (
                        pl.col("gross_strategy_returns")
                        - pl.col("trade_turnover") * cost_rate
                    ).alias("strategy_returns"),
                ]
            )
        )

        return self._add_cumulative_returns(
            portfolio, freeze_post_bankruptcy=freeze_post_bankruptcy
        )

    def _calculate_pairs_returns(
        self, signals: pl.DataFrame, *, freeze_post_bankruptcy: bool = True
    ) -> pl.DataFrame:
        """
        Calculate returns for hedge-ratio-weighted pairs strategies.

        Args:
            signals: The trading signals generated by the strategy.
            freeze_post_bankruptcy: Whether to freeze activity strictly after
                cumulative equity hits zero.

        Returns:
            A DataFrame containing calculated returns and related metrics.

        Raises:
            ValueError: If the signals do not contain pair leg weights.
        """
        required_columns = {
            "leg_1_weight",
            "leg_2_weight",
            "leg_1_weight_change",
            "leg_2_weight_change",
        }
        missing_columns = required_columns - set(signals.columns)
        if missing_columns:
            raise ValueError(
                "Pairs trading signals must contain leg weight columns: "
                f"{sorted(missing_columns)}"
            )

        asset_1_returns = (
            self.data["Close_1"] - self.data["Close_1"].shift(1)
        ) / self.data["Close_1"].shift(1)
        asset_2_returns = (
            self.data["Close_2"] - self.data["Close_2"].shift(1)
        ) / self.data["Close_2"].shift(1)
        cost_rate = (self.transaction_cost_bps + self.slippage_bps) / 10_000

        portfolio = (
            signals.lazy()
            .with_columns(
                [
                    asset_1_returns.alias("asset_1_returns"),
                    asset_2_returns.alias("asset_2_returns"),
                ]
            )
            .with_columns(
                [
                    (
                        pl.col("leg_1_weight") * pl.col("asset_1_returns")
                        + pl.col("leg_2_weight") * pl.col("asset_2_returns")
                    ).alias("asset_returns"),
                    (
                        pl.col("leg_1_weight").shift(1).fill_null(0)
                        * pl.col("asset_1_returns")
                        + pl.col("leg_2_weight").shift(1).fill_null(0)
                        * pl.col("asset_2_returns")
                    ).alias("gross_strategy_returns"),
                    (
                        pl.col("leg_1_weight_change").abs()
                        + pl.col("leg_2_weight_change").abs()
                    ).alias("trade_turnover"),
                ]
            )
            # Handle potential NaN, null, or inf values.
            .with_columns(
                [
                    pl.when(pl.col("gross_strategy_returns").is_finite())
                    .then(pl.col("gross_strategy_returns"))
                    .otherwise(0.0)
                    .alias("gross_strategy_returns"),
                    pl.col("trade_turnover").alias("pair_turnover"),
                ]
            )
            # Deduct transaction costs and slippage on leg turnover.
            .with_columns(
                [
                    (pl.col("trade_turnover") * cost_rate).alias("transaction_costs"),
                    (
                        pl.col("gross_strategy_returns")
                        - pl.col("trade_turnover") * cost_rate
                    ).alias("strategy_returns"),
                ]
            )
        )

        return self._add_cumulative_returns(
            portfolio, freeze_post_bankruptcy=freeze_post_bankruptcy
        )

    def _add_cumulative_returns(
        self, portfolio: pl.LazyFrame, *, freeze_post_bankruptcy: bool = True
    ) -> pl.DataFrame:
        """Add cumulative returns, equity curve, and optional bankruptcy freeze."""
        result = portfolio.collect()
        if not isinstance(result, pl.DataFrame):
            raise TypeError(
                "Expected cumulative return calculation to collect a DataFrame"
            )

        if freeze_post_bankruptcy:
            return freeze_post_bankruptcy_results(result, self.initial_capital)

        return _with_cumulative_columns(result, self.initial_capital)

    def get_performance_metrics(
        self,
        risk_free_return_rate_annual: float = 0.0,
        include_initial_period: bool = False,
    ) -> dict[str, float] | None:
        """Calculate performance metrics from the trading strategy backtest.

        Computes the total return, Sharpe ratio, and maximum drawdown based on
        the backtest results.

        Args:
            risk_free_return_rate_annual: Annualised risk-free return rate.
                Defaults to 0.0% per annum for simplicity.
            include_initial_period: Whether row 0 represents a full return
                period (e.g. a validation slice with prior context) rather than
                a cold-start row.

        Returns:
            A dictionary containing performance metrics, or None if the
            backtest has not been run yet.
        """
        if self.results is None or self.results.is_empty():
            return None

        total_return = (
            float(self.results["cumulative_returns"].cast(pl.Float64).tail(1).item())
            - 1
        )
        gross_total_return = (
            float(
                self.results["gross_cumulative_returns"].cast(pl.Float64).tail(1).item()
            )
            - 1
        )
        prior_alive = self.results.select(_prior_alive_expr().alias("_prior_alive"))[
            "_prior_alive"
        ]
        alive_results = self.results.filter(prior_alive)
        total_costs = float(alive_results["transaction_costs"].cast(pl.Float64).sum())
        total_turnover = float(alive_results["trade_turnover"].cast(pl.Float64).sum())
        trade_events = float(alive_results.filter(pl.col("trade_turnover") > 0).height)

        # Measure the risk-adjusted return. Zero out post-bankruptcy bars and
        # floor the wipeout bar at -100% so wiped-out runs cannot score
        # positive Sharpe or Sortino ratios.
        rf_daily = (1 + risk_free_return_rate_annual) ** (1 / TRADING_DAYS_PER_YEAR) - 1
        effective_returns = self.results.select(
            pl.when(prior_alive)
            .then(pl.col("strategy_returns").cast(pl.Float64).clip(lower_bound=-1.0))
            .otherwise(0.0)
            .alias("effective_returns")
        )["effective_returns"]
        strategy_returns_for_risk = (
            effective_returns if include_initial_period else effective_returns.slice(1)
        )
        excess_returns = _finite_values(strategy_returns_for_risk - rf_daily)
        sharpe_ratio = _calculate_sharpe_ratio(excess_returns)
        sortino_ratio = _calculate_sortino_ratio(excess_returns)

        # Measure the maximum loss from a peak to a trough of the equity curve.
        equity_curve = self.results["equity_curve"].cast(pl.Float64)
        running_peak = equity_curve.cum_max().clip(lower_bound=self.initial_capital)
        drawdowns = equity_curve / running_peak - 1
        max_drawdown = cast(float, drawdowns.cast(pl.Float64).min())
        max_drawdown_duration = _calculate_max_drawdown_duration(
            drawdowns.cast(pl.Float64)
        )
        calmar_periods = (
            len(self.results)
            if include_initial_period
            else max(len(self.results) - 1, 1)
        )
        calmar_ratio = _calculate_calmar_ratio(
            total_return, max_drawdown, calmar_periods
        )

        # TODO: Split the calculations out into separate functions.
        return {
            "Total Return": total_return,
            "Gross Total Return": gross_total_return,
            "Sharpe Ratio": sharpe_ratio,
            "Sortino Ratio": sortino_ratio,
            "Calmar Ratio": calmar_ratio,
            "Max Drawdown": max_drawdown,
            "Max Drawdown Duration": max_drawdown_duration,
            "Total Costs": total_costs,
            "Cost Drag": gross_total_return - total_return,
            "Trade Events": trade_events,
            "Total Turnover": total_turnover,
        }

    def build_strategy_record(
        self,
        *,
        include_initial_period: bool = False,
        extra_parameters: dict[str, Any] | None = None,
    ) -> StrategyRecord:
        """Build a persistence record from the completed backtest results.

        Args:
            include_initial_period: Whether row 0 represents a full return
                period (e.g. a validation slice with prior context) rather
                than a cold-start row.
            extra_parameters: Optional additional metadata merged into the
                persisted strategy parameters dictionary.

        Returns:
            A StrategyRecord populated with strategy metadata and metrics.

        Raises:
            ValueError: If run() has not been called yet.
        """
        if self.results is None:
            raise ValueError("Backtest hasn't been run yet. Call run() first.")
        if self.results.is_empty():
            raise ValueError("Backtest produced no results.")
        if self.data.is_empty():
            raise ValueError("Backtest data is empty.")

        metrics = self.get_performance_metrics(
            include_initial_period=include_initial_period
        )
        if metrics is None:
            raise ValueError("Backtest produced no performance metrics.")

        strategy_params = copy.deepcopy(dict(self.strategy.get_parameters()))
        # Include non-default trading assumptions so persistence deduplication
        # distinguishes runs with different capital, fees, or slippage while
        # remaining backward-compatible with existing default records.
        if self.initial_capital != DEFAULT_INITIAL_CAPITAL:
            strategy_params["initial_capital"] = self.initial_capital
        if self.transaction_cost_bps != DEFAULT_TRANSACTION_COST_BPS:
            strategy_params["transaction_cost_bps"] = self.transaction_cost_bps
        if self.slippage_bps != DEFAULT_SLIPPAGE_BPS:
            strategy_params["slippage_bps"] = self.slippage_bps
        if extra_parameters is not None:
            strategy_params.update(copy.deepcopy(extra_parameters))
        strategy_name = self.strategy.__class__.__name__

        start_date_row = self.data.select(
            pl.col("Date").dt.year().alias("year"),
            pl.col("Date").dt.month().alias("month"),
            pl.col("Date").dt.day().alias("day"),
        ).row(0)
        end_date_row = self.data.select(
            pl.col("Date").dt.year().alias("year"),
            pl.col("Date").dt.month().alias("month"),
            pl.col("Date").dt.day().alias("day"),
        ).row(-1)

        start_date = date(start_date_row[0], start_date_row[1], start_date_row[2])
        end_date = date(end_date_row[0], end_date_row[1], end_date_row[2])
        sharpe_ratio = metrics["Sharpe Ratio"]
        normalised_sharpe = sharpe_ratio if math.isfinite(sharpe_ratio) else None

        return StrategyRecord(
            name=strategy_name,
            parameters=strategy_params,
            total_return=metrics["Total Return"],
            sharpe_ratio=normalised_sharpe,
            max_drawdown=metrics["Max Drawdown"],
            tickers=self.tickers,
            start_date=start_date,
            end_date=end_date,
        )

    def save_results(
        self,
        store: StrategyStore | None = None,
        *,
        include_initial_period: bool = False,
        extra_parameters: dict[str, Any] | None = None,
    ) -> bool:
        """Persist the strategy and its backtest results to a store.

        Args:
            store: Target strategy store. Defaults to a lazy
                SQLiteStrategyStore.
            include_initial_period: Whether row 0 represents a full return
                period (e.g. a validation slice with prior context) rather
                than a cold-start row.
            extra_parameters: Optional additional metadata merged into the
                persisted strategy parameters dictionary.

        Returns:
            True if the record was saved, False if skipped as a duplicate.
        """
        record = self.build_strategy_record(
            include_initial_period=include_initial_period,
            extra_parameters=extra_parameters,
        )
        target_store = store if store is not None else SQLiteStrategyStore()
        return target_store.save(record)
