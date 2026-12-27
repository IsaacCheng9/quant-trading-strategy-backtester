"""
A backtesting framework for quantitative trading strategies.

It provides a Backtester class that can run a given trading strategy on
historical data and calculate various performance metrics. This framework is
designed to work with the strategy templates defined in a different module in
this repository.
"""

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass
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
_BANKRUPTCY_EPS = 1e-12
_RENORMALISE_MIN_EQUITY = 1e-100
_RENORMALISE_MAX_EQUITY = 1e100


@dataclass(frozen=True)
class SingleAssetAccountingResult:
    """Store fixed-share accounting series for a single-asset backtest."""

    gross_strategy_returns: list[float]
    trade_turnover: list[float | None]
    transaction_costs: list[float | None]
    strategy_returns: list[float | None]
    effective_weight: list[float]
    net_exposure: list[float]
    gross_exposure: list[float]


@dataclass(frozen=True)
class PairsAccountingResult:
    """Store fixed-share accounting series for a pairs-trading backtest."""

    gross_strategy_returns: list[float]
    trade_turnover: list[float | None]
    transaction_costs: list[float | None]
    strategy_returns: list[float | None]
    effective_leg_1_weight: list[float]
    effective_leg_2_weight: list[float]
    net_exposure: list[float]
    gross_exposure: list[float]


def _optional_finite_float(value: Any) -> float | None:
    """Return value as a finite float, or None when missing or non-finite."""
    if value is None:
        return None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def _safe_finite_float(value: Any) -> float:
    """Return value as a finite float, falling back to 0.0."""
    numeric = _optional_finite_float(value)
    return 0.0 if numeric is None else numeric


def simulate_single_asset_positions(
    signals: Sequence[Any],
    position_changes: Sequence[Any],
    asset_returns: Sequence[Any],
    cost_rate: float,
    *,
    initial_effective_weight: float | None = None,
    freeze_post_bankruptcy: bool = True,
) -> SingleAssetAccountingResult:
    """Simulate fixed-share (drifting-weight) single-asset position accounting.

    Maintain unit-equity leg value ``leg_value`` and ``equity`` between trade
    bars so held positions drift with price moves instead of silently
    rebalancing daily. Unlevered long positions (+1.0) remain invariant at
    +1.0 effective weight; short positions drift with equity and hit exact
    -100% bankruptcy on a 2x adverse price move.

    Args:
        signals: Target directional position signals for each bar.
        position_changes: Target signal changes indicating trade bars.
        asset_returns: Simple per-bar asset returns.
        cost_rate: Combined transaction cost and slippage rate in decimal form.
        initial_effective_weight: Optional effective weight carried across a
            fold boundary into bar 0.
        freeze_post_bankruptcy: Whether to freeze activity on bars strictly
            after equity reaches zero.

    Returns:
        A ``SingleAssetAccountingResult`` containing return, turnover, cost,
        effective weight, and exposure series.
    """
    n_rows = len(signals)
    gross_returns: list[float] = []
    turnovers: list[float | None] = []
    tx_costs: list[float | None] = []
    net_returns: list[float | None] = []
    effective_weights: list[float] = []
    net_exposures: list[float] = []
    gross_exposures: list[float] = []

    is_seeded = initial_effective_weight is not None
    has_initialised_position = is_seeded
    equity = 1.0
    leg_value = _safe_finite_float(initial_effective_weight) if is_seeded else 0.0
    bankrupt = False

    for idx in range(n_rows):
        if freeze_post_bankruptcy and bankrupt:
            gross_returns.append(0.0)
            turnovers.append(0.0)
            tx_costs.append(0.0)
            net_returns.append(0.0)
            effective_weights.append(0.0)
            net_exposures.append(0.0)
            gross_exposures.append(0.0)
            continue

        raw_signal = _optional_finite_float(signals[idx])
        is_initial_position = not has_initialised_position and raw_signal is not None
        if is_initial_position:
            has_initialised_position = True
        target_weight = 0.0 if raw_signal is None else raw_signal
        raw_pos_change = position_changes[idx]
        prev_weight = leg_value / equity

        if prev_weight == 0.0:
            gross_ret = 0.0
            pre_leg_value = 0.0
            pre_equity = equity
            bankruptcy_tol = _BANKRUPTCY_EPS * equity
        else:
            ret = _optional_finite_float(asset_returns[idx])
            if ret is None:
                gross_ret = 0.0
                pre_leg_value = leg_value
                pre_equity = equity
                bankruptcy_tol = _BANKRUPTCY_EPS * max(abs(leg_value), equity)
            else:
                candidate_gross = prev_weight * ret
                candidate_leg_value = leg_value * (1.0 + ret)
                candidate_equity = equity + leg_value * ret
                if (
                    math.isfinite(candidate_gross)
                    and math.isfinite(candidate_leg_value)
                    and math.isfinite(candidate_equity)
                ):
                    pre_leg_value = candidate_leg_value
                    pre_equity = candidate_equity
                    bankruptcy_tol = _BANKRUPTCY_EPS * max(
                        abs(pre_leg_value), abs(leg_value), equity
                    )
                    if 0.0 < pre_equity <= bankruptcy_tol:
                        pre_equity = 0.0
                        gross_ret = -1.0
                    elif pre_equity <= 0.0:
                        gross_ret = min(candidate_gross, -1.0)
                    else:
                        gross_ret = candidate_gross
                else:
                    gross_ret = 0.0
                    pre_leg_value = leg_value
                    pre_equity = equity
                    bankruptcy_tol = _BANKRUPTCY_EPS * max(abs(leg_value), equity)

        pre_bankrupt = pre_equity <= 0.0 or not math.isfinite(pre_equity)
        if not pre_bankrupt:
            candidate_pre_weight = pre_leg_value / pre_equity
            pre_weight = (
                candidate_pre_weight
                if math.isfinite(candidate_pre_weight)
                else prev_weight
            )
        else:
            pre_weight = prev_weight

        if raw_pos_change is None:
            is_trade = False
            turnover_val: float | None = None
            tx_cost_val: float | None = None
            net_ret_val: float | None = None
            is_bankrupt_now = pre_bankrupt
        else:
            pos_change_val = _safe_finite_float(raw_pos_change)
            if pos_change_val != 0.0:
                is_trade = True
                turnover = abs(target_weight - pre_weight)
                tx_cost = max(1.0 + gross_ret, 0.0) * turnover * cost_rate
                net_ret = gross_ret - tx_cost
                post_equity = equity * (1.0 + net_ret)
                if not pre_bankrupt and 0.0 < post_equity <= bankruptcy_tol:
                    post_equity = 0.0
                    net_ret = -1.0
                    tx_cost = gross_ret - net_ret
                is_bankrupt_now = (
                    pre_bankrupt or post_equity <= 0.0 or not math.isfinite(post_equity)
                )
                turnover_val = turnover
                tx_cost_val = tx_cost
                net_ret_val = net_ret
            else:
                is_trade = False
                turnover_val = 0.0
                tx_cost_val = 0.0
                net_ret_val = gross_ret
                is_bankrupt_now = pre_bankrupt

        if is_bankrupt_now:
            eff_w = 0.0
            if freeze_post_bankruptcy:
                bankrupt = True
                equity = 0.0
                leg_value = 0.0
            else:
                equity = 1.0
                leg_value = target_weight
        elif is_trade or is_initial_position:
            equity = 1.0
            leg_value = target_weight
            eff_w = target_weight
        else:
            equity = pre_equity
            leg_value = pre_leg_value
            if equity > _RENORMALISE_MAX_EQUITY or equity < _RENORMALISE_MIN_EQUITY:
                leg_value = pre_weight
                equity = 1.0
            eff_w = pre_weight

        gross_returns.append(gross_ret)
        turnovers.append(turnover_val)
        tx_costs.append(tx_cost_val)
        net_returns.append(net_ret_val)
        effective_weights.append(eff_w)
        net_exposures.append(eff_w)
        gross_exposures.append(abs(eff_w))

    return SingleAssetAccountingResult(
        gross_strategy_returns=gross_returns,
        trade_turnover=turnovers,
        transaction_costs=tx_costs,
        strategy_returns=net_returns,
        effective_weight=effective_weights,
        net_exposure=net_exposures,
        gross_exposure=gross_exposures,
    )


def simulate_pairs_positions(
    leg_1_weights: Sequence[Any],
    leg_2_weights: Sequence[Any],
    leg_1_weight_changes: Sequence[Any],
    leg_2_weight_changes: Sequence[Any],
    asset_1_returns: Sequence[Any],
    asset_2_returns: Sequence[Any],
    cost_rate: float,
    *,
    initial_effective_weights: tuple[float, float] | None = None,
    freeze_post_bankruptcy: bool = True,
) -> PairsAccountingResult:
    """Simulate fixed-share (drifting-weight) pairs position accounting.

    Hold fixed leg shares in unit-equity coordinates between trade bars so
    cumulative pre-cost returns across a held trade equal the path-independent
    fixed-share PnL ``w1 * (P1_exit / P1_entry - 1) + w2 * (P2_exit / P2_entry
    - 1)``, and compute exit, flip, or resize turnover against drifted
    pre-trade leg weights.

    Args:
        leg_1_weights: Target leg 1 weights for each bar.
        leg_2_weights: Target leg 2 weights for each bar.
        leg_1_weight_changes: Target leg 1 weight changes indicating trades.
        leg_2_weight_changes: Target leg 2 weight changes indicating trades.
        asset_1_returns: Simple per-bar returns for asset 1.
        asset_2_returns: Simple per-bar returns for asset 2.
        cost_rate: Combined transaction cost and slippage rate in decimal form.
        initial_effective_weights: Optional drifted ``(w1, w2)`` pair carried
            across a fold boundary into bar 0.
        freeze_post_bankruptcy: Whether to freeze activity on bars strictly
            after equity reaches zero.

    Returns:
        A ``PairsAccountingResult`` containing return, turnover, cost,
        effective leg weight, and exposure series.
    """
    n_rows = len(leg_1_weights)
    gross_returns: list[float] = []
    turnovers: list[float | None] = []
    tx_costs: list[float | None] = []
    net_returns: list[float | None] = []
    effective_w1_list: list[float] = []
    effective_w2_list: list[float] = []
    net_exposures: list[float] = []
    gross_exposures: list[float] = []

    is_seeded = initial_effective_weights is not None
    has_initialised_position = is_seeded
    equity = 1.0
    if initial_effective_weights is not None:
        leg_1_value = _safe_finite_float(initial_effective_weights[0])
        leg_2_value = _safe_finite_float(initial_effective_weights[1])
    else:
        leg_1_value = 0.0
        leg_2_value = 0.0
    bankrupt = False

    for idx in range(n_rows):
        if freeze_post_bankruptcy and bankrupt:
            gross_returns.append(0.0)
            turnovers.append(0.0)
            tx_costs.append(0.0)
            net_returns.append(0.0)
            effective_w1_list.append(0.0)
            effective_w2_list.append(0.0)
            net_exposures.append(0.0)
            gross_exposures.append(0.0)
            continue

        raw_w1 = _optional_finite_float(leg_1_weights[idx])
        raw_w2 = _optional_finite_float(leg_2_weights[idx])
        if not has_initialised_position and (raw_w1 is None or raw_w2 is None):
            is_initial_position = False
            target_w1 = 0.0
            target_w2 = 0.0
        else:
            is_initial_position = not has_initialised_position
            has_initialised_position = True
            target_w1 = 0.0 if raw_w1 is None else raw_w1
            target_w2 = 0.0 if raw_w2 is None else raw_w2
        raw_chg_1 = leg_1_weight_changes[idx]
        raw_chg_2 = leg_2_weight_changes[idx]
        prev_w1 = leg_1_value / equity
        prev_w2 = leg_2_value / equity

        if prev_w1 == 0.0 and prev_w2 == 0.0:
            gross_ret = 0.0
            pre_v1 = 0.0
            pre_v2 = 0.0
            pre_equity = equity
            bankruptcy_tol = _BANKRUPTCY_EPS * equity
        else:
            r1 = _optional_finite_float(asset_1_returns[idx]) if prev_w1 != 0.0 else 0.0
            r2 = _optional_finite_float(asset_2_returns[idx]) if prev_w2 != 0.0 else 0.0
            if r1 is None or r2 is None:
                gross_ret = 0.0
                pre_v1 = leg_1_value
                pre_v2 = leg_2_value
                pre_equity = equity
                bankruptcy_tol = _BANKRUPTCY_EPS * max(
                    abs(leg_1_value) + abs(leg_2_value), equity
                )
            else:
                contrib_1 = prev_w1 * r1 if prev_w1 != 0.0 else 0.0
                contrib_2 = prev_w2 * r2 if prev_w2 != 0.0 else 0.0
                candidate_gross = contrib_1 + contrib_2
                candidate_v1 = leg_1_value * (1.0 + r1) if prev_w1 != 0.0 else 0.0
                candidate_v2 = leg_2_value * (1.0 + r2) if prev_w2 != 0.0 else 0.0
                candidate_equity = (
                    equity
                    + (leg_1_value * r1 if prev_w1 != 0.0 else 0.0)
                    + (leg_2_value * r2 if prev_w2 != 0.0 else 0.0)
                )
                if (
                    math.isfinite(candidate_gross)
                    and math.isfinite(candidate_v1)
                    and math.isfinite(candidate_v2)
                    and math.isfinite(candidate_equity)
                ):
                    pre_v1 = candidate_v1
                    pre_v2 = candidate_v2
                    pre_equity = candidate_equity
                    bankruptcy_tol = _BANKRUPTCY_EPS * max(
                        abs(pre_v1) + abs(pre_v2),
                        abs(leg_1_value) + abs(leg_2_value),
                        equity,
                    )
                    if 0.0 < pre_equity <= bankruptcy_tol:
                        pre_equity = 0.0
                        gross_ret = -1.0
                    elif pre_equity <= 0.0:
                        gross_ret = min(candidate_gross, -1.0)
                    else:
                        gross_ret = candidate_gross
                else:
                    gross_ret = 0.0
                    pre_v1 = leg_1_value
                    pre_v2 = leg_2_value
                    pre_equity = equity
                    bankruptcy_tol = _BANKRUPTCY_EPS * max(
                        abs(leg_1_value) + abs(leg_2_value), equity
                    )

        pre_bankrupt = pre_equity <= 0.0 or not math.isfinite(pre_equity)
        if not pre_bankrupt:
            cand_w1 = pre_v1 / pre_equity
            cand_w2 = pre_v2 / pre_equity
            if math.isfinite(cand_w1) and math.isfinite(cand_w2):
                pre_w1, pre_w2 = cand_w1, cand_w2
            else:
                pre_w1, pre_w2 = prev_w1, prev_w2
        else:
            pre_w1, pre_w2 = prev_w1, prev_w2

        if raw_chg_1 is None or raw_chg_2 is None:
            is_trade = False
            turnover_val: float | None = None
            tx_cost_val: float | None = None
            net_ret_val: float | None = None
            is_bankrupt_now = pre_bankrupt
        else:
            chg_1 = _safe_finite_float(raw_chg_1)
            chg_2 = _safe_finite_float(raw_chg_2)
            if chg_1 != 0.0 or chg_2 != 0.0:
                is_trade = True
                turnover = abs(target_w1 - pre_w1) + abs(target_w2 - pre_w2)
                tx_cost = max(1.0 + gross_ret, 0.0) * turnover * cost_rate
                net_ret = gross_ret - tx_cost
                post_equity = equity * (1.0 + net_ret)
                if not pre_bankrupt and 0.0 < post_equity <= bankruptcy_tol:
                    post_equity = 0.0
                    net_ret = -1.0
                    tx_cost = gross_ret - net_ret
                is_bankrupt_now = (
                    pre_bankrupt or post_equity <= 0.0 or not math.isfinite(post_equity)
                )
                turnover_val = turnover
                tx_cost_val = tx_cost
                net_ret_val = net_ret
            else:
                is_trade = False
                turnover_val = 0.0
                tx_cost_val = 0.0
                net_ret_val = gross_ret
                is_bankrupt_now = pre_bankrupt

        if is_bankrupt_now:
            eff_w1, eff_w2 = 0.0, 0.0
            if freeze_post_bankruptcy:
                bankrupt = True
                equity = 0.0
                leg_1_value = 0.0
                leg_2_value = 0.0
            else:
                equity = 1.0
                leg_1_value = target_w1
                leg_2_value = target_w2
        elif is_trade or is_initial_position:
            equity = 1.0
            leg_1_value = target_w1
            leg_2_value = target_w2
            eff_w1, eff_w2 = target_w1, target_w2
        else:
            equity = pre_equity
            leg_1_value = pre_v1
            leg_2_value = pre_v2
            if equity > _RENORMALISE_MAX_EQUITY or equity < _RENORMALISE_MIN_EQUITY:
                leg_1_value = pre_w1
                leg_2_value = pre_w2
                equity = 1.0
            eff_w1, eff_w2 = pre_w1, pre_w2

        gross_returns.append(gross_ret)
        turnovers.append(turnover_val)
        tx_costs.append(tx_cost_val)
        net_returns.append(net_ret_val)
        effective_w1_list.append(eff_w1)
        effective_w2_list.append(eff_w2)
        net_exposures.append(eff_w1 + eff_w2)
        gross_exposures.append(abs(eff_w1) + abs(eff_w2))

    return PairsAccountingResult(
        gross_strategy_returns=gross_returns,
        trade_turnover=turnovers,
        transaction_costs=tx_costs,
        strategy_returns=net_returns,
        effective_leg_1_weight=effective_w1_list,
        effective_leg_2_weight=effective_w2_list,
        net_exposure=net_exposures,
        gross_exposure=gross_exposures,
    )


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

    try:
        annualised_return = (1 + total_return) ** (TRADING_DAYS_PER_YEAR / periods) - 1
    except OverflowError:
        return float("nan")

    calmar = float(annualised_return / abs(max_drawdown))
    return calmar if math.isfinite(calmar) else float("nan")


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
            "effective_weight",
            "effective_leg_1_weight",
            "effective_leg_2_weight",
            "net_exposure",
            "gross_exposure",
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


def _can_use_vectorised_long_only(
    signals: pl.DataFrame,
    asset_returns: pl.Series,
    cost_rate: float,
) -> bool:
    """Return whether single-asset signals qualify for zero-drift fast path.

    Unlevered binary long-only strategies (signals strictly in ``{0.0, 1.0}``)
    experience zero fixed-share weight drift whenever all finite returns stay
    strictly solvent and bounded, allowing exact vectorised Polars accounting.

    Args:
        signals: Strategy output containing ``signal`` and ``position_change``.
        asset_returns: Simple per-bar asset returns aligned with ``signals``.
        cost_rate: Combined transaction cost and slippage rate in decimal form.

    Returns:
        True when vectorised long-only accounting matches
        ``simulate_single_asset_positions``.
    """
    if (
        signals.is_empty()
        or cost_rate >= 1.0 - 1e-6
        or signals["signal"].null_count() > 0
    ):
        return False

    sig = pl.col("sig")
    pos = pl.col("pos")
    prev_sig = sig.shift(1)
    ret = pl.col("ret")

    check_frame = pl.DataFrame(
        {
            "sig": signals["signal"].cast(pl.Float64),
            "pos": signals["position_change"].cast(pl.Float64),
            "ret": asset_returns.cast(pl.Float64),
        }
    )
    is_eligible = check_frame.select(
        (
            (sig.is_not_null() & ((sig == 0.0) | (sig == 1.0))).all()
            & (
                pl.when(prev_sig.is_null())
                .then(pos.is_null() | pos.is_finite())
                .otherwise(
                    pos.is_not_null()
                    & pos.is_finite()
                    & ((pos != 0.0) == (sig != prev_sig))
                )
            ).all()
            & (
                ~(ret.is_not_null() & ret.is_finite())
                | (((1.0 + ret) * (1.0 - cost_rate) > 1e-9) & (ret < 1e100))
            ).all()
        ).alias("ok")
    )["ok"][0]
    return bool(is_eligible)


def _calculate_vectorised_long_only_portfolio(
    signals: pl.DataFrame,
    asset_returns: pl.Series,
    cost_rate: float,
) -> pl.DataFrame:
    """Compute zero-drift single-asset accounting for binary {0, 1} signals.

    Args:
        signals: Strategy output containing ``signal`` and ``position_change``.
        asset_returns: Simple per-bar asset returns aligned with ``signals``.
        cost_rate: Combined transaction cost and slippage rate in decimal form.

    Returns:
        Portfolio DataFrame with return, turnover, cost, effective weight, and
        exposure columns matching ``simulate_single_asset_positions``.
    """
    sig = pl.col("signal").cast(pl.Float64)
    pos = pl.col("position_change").cast(pl.Float64)
    prev_sig = sig.shift(1).fill_null(0.0)
    ret = pl.col("asset_returns")

    gross_ret = (
        pl.when(prev_sig == 0.0)
        .then(0.0)
        .when(ret.is_not_null() & ret.is_finite())
        .then(ret)
        .otherwise(0.0)
    )
    turnover = (
        pl.when(pos.is_null())
        .then(pl.lit(None, dtype=pl.Float64))
        .when(pos != 0.0)
        .then((sig - prev_sig).abs())
        .otherwise(0.0)
    )
    return (
        signals.lazy()
        .with_columns(asset_returns.cast(pl.Float64).alias("asset_returns"))
        .with_columns(
            [
                gross_ret.cast(pl.Float64).alias("gross_strategy_returns"),
                turnover.cast(pl.Float64).alias("trade_turnover"),
            ]
        )
        .with_columns(
            [
                (
                    (1.0 + pl.col("gross_strategy_returns")).clip(lower_bound=0.0)
                    * pl.col("trade_turnover")
                    * cost_rate
                )
                .cast(pl.Float64)
                .alias("transaction_costs"),
            ]
        )
        .with_columns(
            [
                (pl.col("gross_strategy_returns") - pl.col("transaction_costs"))
                .cast(pl.Float64)
                .alias("strategy_returns"),
                sig.alias("effective_weight"),
                sig.alias("net_exposure"),
                sig.alias("gross_exposure"),
            ]
        )
        .collect()
    )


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
        Calculate fixed-share returns for single-asset strategies.

        Args:
            signals: The trading signals generated by the strategy.
            freeze_post_bankruptcy: Whether to freeze activity strictly after
                cumulative equity hits zero.

        Returns:
            A DataFrame containing calculated returns and related metrics.
        """
        close = self.data["Close"].cast(pl.Float64)
        prev_close = close.shift(1)
        asset_returns = (close - prev_close) / prev_close
        cost_rate = (self.transaction_cost_bps + self.slippage_bps) / 10_000

        if _can_use_vectorised_long_only(signals, asset_returns, cost_rate):
            portfolio = _calculate_vectorised_long_only_portfolio(
                signals, asset_returns, cost_rate
            )
            return self._add_cumulative_returns(
                portfolio, freeze_post_bankruptcy=freeze_post_bankruptcy
            )

        accounting = simulate_single_asset_positions(
            signals["signal"].to_list(),
            signals["position_change"].to_list(),
            asset_returns.to_list(),
            cost_rate,
            freeze_post_bankruptcy=freeze_post_bankruptcy,
        )
        portfolio = signals.with_columns(
            [
                pl.col("position_change"),
                asset_returns.cast(pl.Float64).alias("asset_returns"),
                pl.Series(
                    "gross_strategy_returns",
                    accounting.gross_strategy_returns,
                    dtype=pl.Float64,
                ),
                pl.Series(
                    "trade_turnover",
                    accounting.trade_turnover,
                    dtype=pl.Float64,
                ),
                pl.Series(
                    "transaction_costs",
                    accounting.transaction_costs,
                    dtype=pl.Float64,
                ),
                pl.Series(
                    "strategy_returns",
                    accounting.strategy_returns,
                    dtype=pl.Float64,
                ),
                pl.Series(
                    "effective_weight",
                    accounting.effective_weight,
                    dtype=pl.Float64,
                ),
                pl.Series(
                    "net_exposure",
                    accounting.net_exposure,
                    dtype=pl.Float64,
                ),
                pl.Series(
                    "gross_exposure",
                    accounting.gross_exposure,
                    dtype=pl.Float64,
                ),
            ]
        )

        return self._add_cumulative_returns(
            portfolio, freeze_post_bankruptcy=freeze_post_bankruptcy
        )

    def _calculate_pairs_returns(
        self, signals: pl.DataFrame, *, freeze_post_bankruptcy: bool = True
    ) -> pl.DataFrame:
        """
        Calculate fixed-share returns for hedge-ratio-weighted pairs strategies.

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

        close_1 = self.data["Close_1"].cast(pl.Float64)
        prev_close_1 = close_1.shift(1)
        asset_1_returns = (close_1 - prev_close_1) / prev_close_1
        close_2 = self.data["Close_2"].cast(pl.Float64)
        prev_close_2 = close_2.shift(1)
        asset_2_returns = (close_2 - prev_close_2) / prev_close_2
        cost_rate = (self.transaction_cost_bps + self.slippage_bps) / 10_000

        accounting = simulate_pairs_positions(
            signals["leg_1_weight"].to_list(),
            signals["leg_2_weight"].to_list(),
            signals["leg_1_weight_change"].to_list(),
            signals["leg_2_weight_change"].to_list(),
            asset_1_returns.to_list(),
            asset_2_returns.to_list(),
            cost_rate,
            freeze_post_bankruptcy=freeze_post_bankruptcy,
        )
        portfolio = signals.with_columns(
            [
                asset_1_returns.cast(pl.Float64).alias("asset_1_returns"),
                asset_2_returns.cast(pl.Float64).alias("asset_2_returns"),
            ]
        ).with_columns(
            [
                (
                    pl.col("leg_1_weight") * pl.col("asset_1_returns")
                    + pl.col("leg_2_weight") * pl.col("asset_2_returns")
                ).alias("asset_returns"),
                pl.Series(
                    "gross_strategy_returns",
                    accounting.gross_strategy_returns,
                    dtype=pl.Float64,
                ),
                pl.Series(
                    "trade_turnover",
                    accounting.trade_turnover,
                    dtype=pl.Float64,
                ),
                pl.Series(
                    "pair_turnover",
                    accounting.trade_turnover,
                    dtype=pl.Float64,
                ),
                pl.Series(
                    "transaction_costs",
                    accounting.transaction_costs,
                    dtype=pl.Float64,
                ),
                pl.Series(
                    "strategy_returns",
                    accounting.strategy_returns,
                    dtype=pl.Float64,
                ),
                pl.Series(
                    "effective_leg_1_weight",
                    accounting.effective_leg_1_weight,
                    dtype=pl.Float64,
                ),
                pl.Series(
                    "effective_leg_2_weight",
                    accounting.effective_leg_2_weight,
                    dtype=pl.Float64,
                ),
                pl.Series(
                    "net_exposure",
                    accounting.net_exposure,
                    dtype=pl.Float64,
                ),
                pl.Series(
                    "gross_exposure",
                    accounting.gross_exposure,
                    dtype=pl.Float64,
                ),
            ]
        )

        return self._add_cumulative_returns(
            portfolio, freeze_post_bankruptcy=freeze_post_bankruptcy
        )

    def _add_cumulative_returns(
        self,
        portfolio: pl.DataFrame | pl.LazyFrame,
        *,
        freeze_post_bankruptcy: bool = True,
    ) -> pl.DataFrame:
        """Add cumulative returns, equity curve, and optional bankruptcy freeze."""
        result = (
            portfolio.collect() if isinstance(portfolio, pl.LazyFrame) else portfolio
        )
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
        all_alive = prior_alive.all()
        alive_results = self.results if all_alive else self.results.filter(prior_alive)
        total_costs = float(alive_results["transaction_costs"].cast(pl.Float64).sum())
        total_turnover = float(alive_results["trade_turnover"].cast(pl.Float64).sum())
        trade_events = float(alive_results.filter(pl.col("trade_turnover") > 0).height)

        # Measure the risk-adjusted return. Zero out post-bankruptcy bars,
        # floor the wipeout bar at -100%, and invalidate non-negative risk
        # ratios on bankrupt runs so a pre-wipeout windfall bar cannot yield a
        # positive Sharpe or Sortino ratio after total wipeout.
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
        is_bankrupt = math.isfinite(total_return) and total_return <= -1.0
        if is_bankrupt:
            if math.isfinite(sharpe_ratio) and sharpe_ratio >= 0.0:
                sharpe_ratio = float("nan")
            if math.isfinite(sortino_ratio) and sortino_ratio >= 0.0:
                sortino_ratio = float("nan")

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
        metrics = {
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
        if "net_exposure" in self.results.columns:
            abs_net = alive_results["net_exposure"].cast(pl.Float64).abs()
            finite_abs_net = abs_net.filter(abs_net.is_not_null() & abs_net.is_finite())
            if finite_abs_net.is_empty():
                metrics["Mean Abs Net Exposure"] = 0.0
                metrics["Max Abs Net Exposure"] = 0.0
            else:
                metrics["Mean Abs Net Exposure"] = float(
                    cast(float, finite_abs_net.mean())
                )
                metrics["Max Abs Net Exposure"] = float(
                    cast(float, finite_abs_net.max())
                )

        return metrics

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
