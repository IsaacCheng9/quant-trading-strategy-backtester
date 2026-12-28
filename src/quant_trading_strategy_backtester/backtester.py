"""
A backtesting framework for quantitative trading strategies.

It provides a Backtester class that can run a given trading strategy on
historical data and calculate various performance metrics. This framework is
designed to work with the strategy templates defined in a different module in
this repository.
"""

import copy
import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, cast

import numpy as np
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
_METRIC_DENOM_EPS = 1e-12
_RENORMALISE_MIN_EQUITY = 1e-100
_RENORMALISE_MAX_EQUITY = 1e100

OPTIMISATION_METRICS: tuple[str, ...] = (
    "Sharpe Ratio",
    "Sortino Ratio",
    "Calmar Ratio",
    "Total Return",
)
DEFAULT_OPTIMISATION_METRIC = "Sharpe Ratio"
EXECUTION_PRICE_MODES: tuple[str, ...] = ("close", "next_open")
DEFAULT_EXECUTION_PRICE = "close"


def validate_execution_price(execution_price: str = DEFAULT_EXECUTION_PRICE) -> None:
    """Validate that execution_price is a supported execution timing mode.

    Args:
        execution_price: Execution price mode (``close`` or ``next_open``).

    Raises:
        ValueError: If ``execution_price`` is not supported.
    """
    if execution_price not in EXECUTION_PRICE_MODES:
        raise ValueError(
            f"Unsupported execution_price '{execution_price}'. "
            f"Expected one of: {', '.join(EXECUTION_PRICE_MODES)}"
        )


def _validate_positive_finite_price_column(data: pl.DataFrame, column: str) -> None:
    """Validate that a required OHLC price column exists and is positive finite."""
    if column not in data.columns:
        raise ValueError(
            f"Next-open execution requires '{column}' column in price data"
        )
    if data.is_empty():
        return
    series = data[column]
    if not series.dtype.is_numeric():
        raise ValueError(
            f"Next-open execution requires strictly positive finite '{column}' prices"
        )
    as_float = series.cast(pl.Float64)
    if not (as_float.is_not_null() & as_float.is_finite() & (as_float > 0.0)).all():
        raise ValueError(
            f"Next-open execution requires strictly positive finite '{column}' prices"
        )


def validate_optimisation_options(
    optimisation_metric: str = DEFAULT_OPTIMISATION_METRIC,
    min_trades: int = 0,
) -> None:
    """Validate optimisation objective metric name and minimum trade filter.

    Args:
        optimisation_metric: Name of the metric used to rank candidates.
        min_trades: Minimum number of trade events required per candidate.

    Raises:
        ValueError: If ``optimisation_metric`` is unsupported or
            ``min_trades`` is negative or not an integer.
    """
    if optimisation_metric not in OPTIMISATION_METRICS:
        raise ValueError(
            f"Unsupported optimisation_metric '{optimisation_metric}'. "
            f"Expected one of: {', '.join(OPTIMISATION_METRICS)}"
        )
    if (
        isinstance(min_trades, bool)
        or not isinstance(min_trades, int)
        or min_trades < 0
    ):
        raise ValueError("min_trades must be a non-negative integer")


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
    open_pre_trade_returns: list[float] | None = None
    open_exit_returns: list[float] | None = None
    open_post_trade_returns: list[float] | None = None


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
    open_pre_trade_returns: list[float] | None = None
    open_exit_returns: list[float] | None = None
    open_post_trade_returns: list[float] | None = None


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
    gross_returns: list[float] = [0.0] * n_rows
    turnovers: list[float | None] = [0.0] * n_rows
    tx_costs: list[float | None] = [0.0] * n_rows
    net_returns: list[float | None] = [0.0] * n_rows
    effective_weights: list[float] = [0.0] * n_rows
    net_exposures: list[float] = [0.0] * n_rows
    gross_exposures: list[float] = [0.0] * n_rows

    isfinite = math.isfinite
    bankruptcy_eps = _BANKRUPTCY_EPS
    renorm_max = _RENORMALISE_MAX_EQUITY
    renorm_min = _RENORMALISE_MIN_EQUITY

    is_seeded = initial_effective_weight is not None
    has_initialised_position = is_seeded
    equity = 1.0
    leg_value = _safe_finite_float(initial_effective_weight) if is_seeded else 0.0
    bankrupt = False

    for idx in range(n_rows):
        if freeze_post_bankruptcy and bankrupt:
            break

        s_val = signals[idx]
        if s_val is None:
            raw_signal: float | None = None
        elif type(s_val) is float:
            raw_signal = s_val if isfinite(s_val) else None
        else:
            f_val = float(s_val)
            raw_signal = f_val if isfinite(f_val) else None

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
            bankruptcy_tol = bankruptcy_eps * equity
        else:
            r_val = asset_returns[idx]
            if r_val is None:
                ret: float | None = None
            elif type(r_val) is float:
                ret = r_val if isfinite(r_val) else None
            else:
                rf_val = float(r_val)
                ret = rf_val if isfinite(rf_val) else None

            if ret is None:
                gross_ret = 0.0
                pre_leg_value = leg_value
                pre_equity = equity
                bankruptcy_tol = bankruptcy_eps * max(abs(leg_value), equity)
            else:
                candidate_gross = prev_weight * ret
                candidate_leg_value = leg_value * (1.0 + ret)
                candidate_equity = equity + leg_value * ret
                if (
                    isfinite(candidate_gross)
                    and isfinite(candidate_leg_value)
                    and isfinite(candidate_equity)
                ):
                    pre_leg_value = candidate_leg_value
                    pre_equity = candidate_equity
                    bankruptcy_tol = bankruptcy_eps * max(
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
                    bankruptcy_tol = bankruptcy_eps * max(abs(leg_value), equity)

        pre_bankrupt = pre_equity <= 0.0 or not isfinite(pre_equity)
        if not pre_bankrupt:
            candidate_pre_weight = pre_leg_value / pre_equity
            pre_weight = (
                candidate_pre_weight if isfinite(candidate_pre_weight) else prev_weight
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
            if type(raw_pos_change) is float:
                pos_change_val = raw_pos_change if isfinite(raw_pos_change) else 0.0
            else:
                pf_val = float(raw_pos_change)
                pos_change_val = pf_val if isfinite(pf_val) else 0.0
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
                    pre_bankrupt or post_equity <= 0.0 or not isfinite(post_equity)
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
            if equity > renorm_max or equity < renorm_min:
                leg_value = pre_weight
                equity = 1.0
            eff_w = pre_weight

        gross_returns[idx] = gross_ret
        turnovers[idx] = turnover_val
        tx_costs[idx] = tx_cost_val
        net_returns[idx] = net_ret_val
        effective_weights[idx] = eff_w
        net_exposures[idx] = eff_w
        gross_exposures[idx] = abs(eff_w)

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
    gross_returns: list[float] = [0.0] * n_rows
    turnovers: list[float | None] = [0.0] * n_rows
    tx_costs: list[float | None] = [0.0] * n_rows
    net_returns: list[float | None] = [0.0] * n_rows
    effective_w1_list: list[float] = [0.0] * n_rows
    effective_w2_list: list[float] = [0.0] * n_rows
    net_exposures: list[float] = [0.0] * n_rows
    gross_exposures: list[float] = [0.0] * n_rows

    isfinite = math.isfinite
    bankruptcy_eps = _BANKRUPTCY_EPS
    renorm_max = _RENORMALISE_MAX_EQUITY
    renorm_min = _RENORMALISE_MIN_EQUITY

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
            break

        w1_val = leg_1_weights[idx]
        if w1_val is None:
            raw_w1: float | None = None
        elif type(w1_val) is float:
            raw_w1 = w1_val if isfinite(w1_val) else None
        else:
            fw1 = float(w1_val)
            raw_w1 = fw1 if isfinite(fw1) else None

        w2_val = leg_2_weights[idx]
        if w2_val is None:
            raw_w2: float | None = None
        elif type(w2_val) is float:
            raw_w2 = w2_val if isfinite(w2_val) else None
        else:
            fw2 = float(w2_val)
            raw_w2 = fw2 if isfinite(fw2) else None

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
            bankruptcy_tol = bankruptcy_eps * equity
        else:
            if prev_w1 != 0.0:
                r1_val = asset_1_returns[idx]
                if r1_val is None:
                    r1: float | None = None
                elif type(r1_val) is float:
                    r1 = r1_val if isfinite(r1_val) else None
                else:
                    fr1 = float(r1_val)
                    r1 = fr1 if isfinite(fr1) else None
            else:
                r1 = 0.0

            if prev_w2 != 0.0:
                r2_val = asset_2_returns[idx]
                if r2_val is None:
                    r2: float | None = None
                elif type(r2_val) is float:
                    r2 = r2_val if isfinite(r2_val) else None
                else:
                    fr2 = float(r2_val)
                    r2 = fr2 if isfinite(fr2) else None
            else:
                r2 = 0.0

            if r1 is None or r2 is None:
                gross_ret = 0.0
                pre_v1 = leg_1_value
                pre_v2 = leg_2_value
                pre_equity = equity
                bankruptcy_tol = bankruptcy_eps * max(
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
                    isfinite(candidate_gross)
                    and isfinite(candidate_v1)
                    and isfinite(candidate_v2)
                    and isfinite(candidate_equity)
                ):
                    pre_v1 = candidate_v1
                    pre_v2 = candidate_v2
                    pre_equity = candidate_equity
                    bankruptcy_tol = bankruptcy_eps * max(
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
                    bankruptcy_tol = bankruptcy_eps * max(
                        abs(leg_1_value) + abs(leg_2_value), equity
                    )

        pre_bankrupt = pre_equity <= 0.0 or not isfinite(pre_equity)
        if not pre_bankrupt:
            cand_w1 = pre_v1 / pre_equity
            cand_w2 = pre_v2 / pre_equity
            if isfinite(cand_w1) and isfinite(cand_w2):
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
            if type(raw_chg_1) is float:
                chg_1 = raw_chg_1 if isfinite(raw_chg_1) else 0.0
            else:
                fc1 = float(raw_chg_1)
                chg_1 = fc1 if isfinite(fc1) else 0.0
            if type(raw_chg_2) is float:
                chg_2 = raw_chg_2 if isfinite(raw_chg_2) else 0.0
            else:
                fc2 = float(raw_chg_2)
                chg_2 = fc2 if isfinite(fc2) else 0.0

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
                    pre_bankrupt or post_equity <= 0.0 or not isfinite(post_equity)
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
            if equity > renorm_max or equity < renorm_min:
                leg_1_value = pre_w1
                leg_2_value = pre_w2
                equity = 1.0
            eff_w1, eff_w2 = pre_w1, pre_w2

        gross_returns[idx] = gross_ret
        turnovers[idx] = turnover_val
        tx_costs[idx] = tx_cost_val
        net_returns[idx] = net_ret_val
        effective_w1_list[idx] = eff_w1
        effective_w2_list[idx] = eff_w2
        net_exposures[idx] = eff_w1 + eff_w2
        gross_exposures[idx] = abs(eff_w1) + abs(eff_w2)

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


def _parse_finite_optional(value: Any) -> float | None:
    """Parse an arbitrary scalar to a finite float or None."""
    if value is None:
        return None
    if type(value) is float:
        return value if math.isfinite(value) else None
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


def simulate_single_asset_next_open_positions(
    signals: Sequence[Any],
    position_changes: Sequence[Any],
    overnight_returns: Sequence[Any],
    intraday_returns: Sequence[Any],
    cost_rate: float,
    *,
    close_returns: Sequence[Any] | None = None,
    initial_effective_weight: float | None = None,
    signals_already_shifted: bool = False,
    freeze_post_bankruptcy: bool = True,
) -> SingleAssetAccountingResult:
    """Simulate two-phase fixed-share single-asset accounting at next open.

    Signals decided at ``Close_{t}`` execute strictly at ``Open_{t+1}`` so
    there is zero look-ahead bias. On each bar ``t``:
    1. Existing holdings earn overnight return ``Open_t / Close_{t-1} - 1``.
    2. Any pending signal change from bar ``t - 1`` trades at ``Open_t``
       against post-overnight drifted equity.
    3. Resulting holdings earn intraday return ``Close_t / Open_t - 1``.

    Args:
        signals: Target directional signals. When ``signals_already_shifted``
            is False, bar ``t`` executes ``signals[t - 1]``; when True, bar
            ``t`` executes ``signals[t]`` (used for fold reconciliation).
        position_changes: Signal changes corresponding to ``signals``.
        overnight_returns: Per-bar overnight returns ``Open_t / Close_{t-1} - 1``.
        intraday_returns: Per-bar intraday returns ``Close_t / Open_t - 1``.
        cost_rate: Combined transaction cost and slippage rate in decimal form.
        close_returns: Optional close-to-close returns
            ``Close_t / Close_{t-1} - 1`` used on non-trade hold bars that
            survive overnight so unchanged closes yield exact ``0.0`` return.
        initial_effective_weight: Optional effective weight carried across a
            fold boundary into bar 0.
        signals_already_shifted: Whether ``signals`` and ``position_changes``
            are already aligned to the execution bar.
        freeze_post_bankruptcy: Whether to freeze activity strictly after
            equity reaches zero.

    Returns:
        A ``SingleAssetAccountingResult`` containing return, turnover, cost,
        effective weight, and exposure series.
    """
    n_rows = len(signals)
    gross_returns: list[float] = [0.0] * n_rows
    turnovers: list[float | None] = [0.0] * n_rows
    tx_costs: list[float | None] = [0.0] * n_rows
    net_returns: list[float | None] = [0.0] * n_rows
    effective_weights: list[float] = [0.0] * n_rows
    net_exposures: list[float] = [0.0] * n_rows
    gross_exposures: list[float] = [0.0] * n_rows
    open_pre_trade_returns: list[float] = [0.0] * n_rows
    open_exit_returns: list[float] = [0.0] * n_rows
    open_post_trade_returns: list[float] = [0.0] * n_rows

    isfinite = math.isfinite
    bankruptcy_eps = _BANKRUPTCY_EPS
    renorm_max = _RENORMALISE_MAX_EQUITY
    renorm_min = _RENORMALISE_MIN_EQUITY

    is_seeded = initial_effective_weight is not None
    has_initialised_position = is_seeded
    equity = 1.0
    leg_value = _safe_finite_float(initial_effective_weight) if is_seeded else 0.0
    bankrupt = False

    for idx in range(n_rows):
        if freeze_post_bankruptcy and bankrupt:
            break

        if signals_already_shifted:
            raw_signal = _parse_finite_optional(signals[idx])
            raw_pos_change = position_changes[idx]
        elif idx == 0:
            raw_signal = None
            raw_pos_change = 0.0
        else:
            raw_signal = _parse_finite_optional(signals[idx - 1])
            raw_pos_change = position_changes[idx - 1]

        is_initial_position = not has_initialised_position and raw_signal is not None
        if is_initial_position:
            has_initialised_position = True
        target_weight = 0.0 if raw_signal is None else raw_signal

        start_equity = equity
        prev_weight = leg_value / start_equity

        # Phase 1: Overnight drift (Close_{idx-1} -> Open_{idx}).
        r_on: float | None = None
        if prev_weight == 0.0:
            r_on_port = 0.0
            open_leg_value = 0.0
            open_equity = start_equity
            open_tol = bankruptcy_eps * start_equity
        else:
            r_on = _parse_finite_optional(overnight_returns[idx])
            if r_on is None:
                r_on_port = 0.0
                open_leg_value = leg_value
                open_equity = start_equity
                open_tol = bankruptcy_eps * max(abs(leg_value), start_equity)
            else:
                cand_on_port = prev_weight * r_on
                cand_open_leg = leg_value * (1.0 + r_on)
                cand_open_eq = start_equity + leg_value * r_on
                if (
                    isfinite(cand_on_port)
                    and isfinite(cand_open_leg)
                    and isfinite(cand_open_eq)
                ):
                    open_leg_value = cand_open_leg
                    open_equity = cand_open_eq
                    open_tol = bankruptcy_eps * max(
                        abs(open_leg_value), abs(leg_value), start_equity
                    )
                    if 0.0 < open_equity <= open_tol:
                        open_equity = 0.0
                        r_on_port = -1.0
                    elif open_equity <= 0.0:
                        r_on_port = min(cand_on_port, -1.0)
                    else:
                        r_on_port = cand_on_port
                else:
                    r_on_port = 0.0
                    open_leg_value = leg_value
                    open_equity = start_equity
                    open_tol = bankruptcy_eps * max(abs(leg_value), start_equity)

        open_bankrupt = open_equity <= 0.0 or not isfinite(open_equity)
        if not open_bankrupt:
            cand_w_open = open_leg_value / open_equity
            w_open = cand_w_open if isfinite(cand_w_open) else prev_weight
        else:
            w_open = prev_weight

        # Phase 2: Trade execution at Open_{idx}.
        is_initial_entry = is_initial_position and target_weight != 0.0
        if raw_pos_change is None:
            is_trade = is_initial_entry or (prev_weight == 0.0 and target_weight != 0.0)
        else:
            parsed_chg = _parse_finite_optional(raw_pos_change)
            pos_change_val = 0.0 if parsed_chg is None else parsed_chg
            is_trade = (pos_change_val != 0.0) or is_initial_entry

        if open_bankrupt:
            gross_ret = r_on_port
            if is_trade:
                turnover_val: float | None = abs(target_weight - w_open)
                tx_cost_val: float | None = 0.0
                net_ret_val: float | None = gross_ret
            else:
                turnover_val = 0.0
                tx_cost_val = 0.0
                net_ret_val = gross_ret
            eff_w = 0.0
            if freeze_post_bankruptcy:
                bankrupt = True
                equity = 0.0
                leg_value = 0.0
            else:
                equity = 1.0
                leg_value = target_weight
            gross_returns[idx] = gross_ret
            turnovers[idx] = turnover_val
            tx_costs[idx] = tx_cost_val
            net_returns[idx] = net_ret_val
            effective_weights[idx] = eff_w
            net_exposures[idx] = eff_w
            gross_exposures[idx] = abs(eff_w)
            open_pre_trade_returns[idx] = -1.0
            open_exit_returns[idx] = -1.0
            open_post_trade_returns[idx] = -1.0
            continue

        open_pre_ret = open_equity / start_equity - 1.0
        turnover = abs(target_weight - w_open) if is_trade else 0.0
        if is_trade:
            raw_post_open_eq = open_equity * (1.0 - turnover * cost_rate)
            if 0.0 < raw_post_open_eq <= open_tol:
                post_open_equity = 0.0
                net_open_ret = -1.0
            elif raw_post_open_eq <= 0.0 or not isfinite(raw_post_open_eq):
                post_open_equity = raw_post_open_eq
                cand_net_open = (
                    raw_post_open_eq / start_equity - 1.0
                    if isfinite(raw_post_open_eq)
                    else -1.0
                )
                net_open_ret = min(cand_net_open, -1.0)
            else:
                post_open_equity = raw_post_open_eq
                net_open_ret = raw_post_open_eq / start_equity - 1.0
            post_open_bankrupt = post_open_equity <= 0.0 or not isfinite(
                post_open_equity
            )
            open_post_ret = (
                -1.0 if post_open_bankrupt else (post_open_equity / start_equity - 1.0)
            )
            if target_weight == 0.0:
                open_exit_ret = open_post_ret
            elif w_open * target_weight < 0.0:
                exit_turnover = min(turnover, abs(w_open))
                raw_exit_eq = open_equity * (1.0 - exit_turnover * cost_rate)
                if raw_exit_eq <= open_tol or not isfinite(raw_exit_eq):
                    open_exit_ret = -1.0
                else:
                    open_exit_ret = raw_exit_eq / start_equity - 1.0
            else:
                open_exit_ret = open_pre_ret
            gross_open_leg = target_weight * open_equity
            post_open_leg = (
                0.0 if post_open_bankrupt else (target_weight * post_open_equity)
            )
        elif is_initial_position:
            post_open_equity = open_equity
            post_open_bankrupt = False
            net_open_ret = r_on_port
            open_post_ret = open_pre_ret
            open_exit_ret = open_pre_ret
            gross_open_leg = target_weight * open_equity
            post_open_leg = gross_open_leg
        else:
            post_open_equity = open_equity
            post_open_bankrupt = False
            net_open_ret = r_on_port
            open_post_ret = open_pre_ret
            open_exit_ret = open_pre_ret
            gross_open_leg = open_leg_value
            post_open_leg = open_leg_value

        # Phase 3: Intraday move (Open_{idx} -> Close_{idx}).
        r_id = _parse_finite_optional(intraday_returns[idx])
        r_cc = (
            _parse_finite_optional(close_returns[idx])
            if (
                close_returns is not None
                and not is_trade
                and not is_initial_position
                and prev_weight != 0.0
                and r_on is not None
                and r_id is not None
            )
            else None
        )

        # Compute no-cost gross closing equity. When holding fixed shares
        # across an unchanged bar, evaluate close-to-close directly so
        # identical closes yield exact 0.0 return without split-ratio dust.
        direct_hold_close_leg: float | None = None
        if r_cc is not None:
            cand_gross_leg = leg_value * (1.0 + r_cc)
            cand_gross_eq = start_equity + leg_value * r_cc
            if isfinite(cand_gross_leg) and isfinite(cand_gross_eq):
                gross_tol = bankruptcy_eps * max(
                    abs(cand_gross_leg), abs(leg_value), start_equity
                )
                gross_close_eq = (
                    0.0 if 0.0 < cand_gross_eq <= gross_tol else cand_gross_eq
                )
                direct_hold_close_leg = cand_gross_leg
            else:
                gross_close_eq = open_equity
        elif gross_open_leg == 0.0 or r_id is None:
            gross_close_eq = open_equity
        else:
            cand_gross_leg = gross_open_leg * (1.0 + r_id)
            cand_gross_eq = open_equity + gross_open_leg * r_id
            if isfinite(cand_gross_leg) and isfinite(cand_gross_eq):
                gross_tol = bankruptcy_eps * max(
                    abs(cand_gross_leg), abs(gross_open_leg), open_equity, start_equity
                )
                if 0.0 < cand_gross_eq <= gross_tol:
                    gross_close_eq = 0.0
                else:
                    gross_close_eq = cand_gross_eq
            else:
                gross_close_eq = open_equity

        if gross_close_eq == 0.0:
            gross_ret = -1.0
        elif gross_close_eq < 0.0:
            gross_ret = min(gross_close_eq / start_equity - 1.0, -1.0)
        else:
            gross_ret = gross_close_eq / start_equity - 1.0

        if post_open_bankrupt:
            net_ret_val = min(net_open_ret, gross_ret)
            tx_cost_val = gross_ret - net_ret_val
            turnover_val = turnover
            eff_w = 0.0
            if freeze_post_bankruptcy:
                bankrupt = True
                equity = 0.0
                leg_value = 0.0
            else:
                equity = 1.0
                leg_value = target_weight
            gross_returns[idx] = gross_ret
            turnovers[idx] = turnover_val
            tx_costs[idx] = tx_cost_val
            net_returns[idx] = net_ret_val
            effective_weights[idx] = eff_w
            net_exposures[idx] = eff_w
            gross_exposures[idx] = abs(eff_w)
            open_pre_trade_returns[idx] = open_pre_ret
            open_exit_returns[idx] = open_exit_ret
            open_post_trade_returns[idx] = open_post_ret
            continue

        if direct_hold_close_leg is not None:
            close_leg = direct_hold_close_leg
            close_equity = gross_close_eq
        elif post_open_leg == 0.0 or r_id is None:
            close_leg = post_open_leg
            close_equity = post_open_equity
        else:
            cand_close_leg = post_open_leg * (1.0 + r_id)
            cand_close_eq = post_open_equity + post_open_leg * r_id
            if isfinite(cand_close_leg) and isfinite(cand_close_eq):
                close_leg = cand_close_leg
                close_equity = cand_close_eq
                close_tol = bankruptcy_eps * max(
                    abs(close_leg), abs(post_open_leg), post_open_equity, start_equity
                )
                if 0.0 < close_equity <= close_tol:
                    close_equity = 0.0
            else:
                close_leg = post_open_leg
                close_equity = post_open_equity

        is_bankrupt_now = close_equity <= 0.0 or not isfinite(close_equity)
        if is_trade:
            if close_equity == 0.0:
                cand_net = -1.0
            elif close_equity < 0.0:
                cand_net = min(close_equity / start_equity - 1.0, -1.0)
            else:
                cand_net = close_equity / start_equity - 1.0
            if cost_rate == 0.0:
                net_ret_val = gross_ret
                tx_cost_val = 0.0
            else:
                net_ret_val = min(cand_net, gross_ret)
                tx_cost_val = gross_ret - net_ret_val
            turnover_val = turnover
        else:
            turnover_val = 0.0
            tx_cost_val = 0.0
            net_ret_val = gross_ret

        if is_bankrupt_now:
            eff_w = 0.0
            if freeze_post_bankruptcy:
                bankrupt = True
                equity = 0.0
                leg_value = 0.0
            else:
                equity = 1.0
                leg_value = target_weight
        else:
            cand_eff_w = close_leg / close_equity
            fallback_w = target_weight if (is_trade or is_initial_position) else w_open
            eff_w = cand_eff_w if isfinite(cand_eff_w) else fallback_w
            if (
                is_trade
                or is_initial_position
                or close_equity > renorm_max
                or close_equity < renorm_min
            ):
                equity = 1.0
                leg_value = eff_w
            else:
                equity = close_equity
                leg_value = close_leg

        gross_returns[idx] = gross_ret
        turnovers[idx] = turnover_val
        tx_costs[idx] = tx_cost_val
        net_returns[idx] = net_ret_val
        effective_weights[idx] = eff_w
        net_exposures[idx] = eff_w
        gross_exposures[idx] = abs(eff_w)
        open_pre_trade_returns[idx] = open_pre_ret
        open_exit_returns[idx] = open_exit_ret
        open_post_trade_returns[idx] = open_post_ret

    return SingleAssetAccountingResult(
        gross_strategy_returns=gross_returns,
        trade_turnover=turnovers,
        transaction_costs=tx_costs,
        strategy_returns=net_returns,
        effective_weight=effective_weights,
        net_exposure=net_exposures,
        gross_exposure=gross_exposures,
        open_pre_trade_returns=open_pre_trade_returns,
        open_exit_returns=open_exit_returns,
        open_post_trade_returns=open_post_trade_returns,
    )


def simulate_pairs_next_open_positions(
    leg_1_weights: Sequence[Any],
    leg_2_weights: Sequence[Any],
    leg_1_weight_changes: Sequence[Any],
    leg_2_weight_changes: Sequence[Any],
    overnight_1_returns: Sequence[Any],
    overnight_2_returns: Sequence[Any],
    intraday_1_returns: Sequence[Any],
    intraday_2_returns: Sequence[Any],
    cost_rate: float,
    *,
    close_1_returns: Sequence[Any] | None = None,
    close_2_returns: Sequence[Any] | None = None,
    initial_effective_weights: tuple[float, float] | None = None,
    signals_already_shifted: bool = False,
    freeze_post_bankruptcy: bool = True,
) -> PairsAccountingResult:
    """Simulate two-phase fixed-share pairs accounting at next open.

    Leg weight targets decided at ``Close_{t}`` execute strictly at
    ``Open_{t+1}``. Overnight moves drift both legs from ``Close_{t-1}`` to
    ``Open_t``, pending leg weight changes trade at ``Open_t`` against drifted
    open weights, and post-open holdings earn intraday returns from ``Open_t``
    to ``Close_t``.

    Args:
        leg_1_weights: Target leg 1 weights.
        leg_2_weights: Target leg 2 weights.
        leg_1_weight_changes: Target leg 1 weight changes.
        leg_2_weight_changes: Target leg 2 weight changes.
        overnight_1_returns: Per-bar overnight returns for asset 1.
        overnight_2_returns: Per-bar overnight returns for asset 2.
        intraday_1_returns: Per-bar intraday returns for asset 1.
        intraday_2_returns: Per-bar intraday returns for asset 2.
        cost_rate: Combined transaction cost and slippage rate in decimal form.
        close_1_returns: Optional close-to-close returns for asset 1 used on
            non-trade hold bars that survive overnight.
        close_2_returns: Optional close-to-close returns for asset 2 used on
            non-trade hold bars that survive overnight.
        initial_effective_weights: Optional drifted ``(w1, w2)`` carried across
            a fold boundary into bar 0.
        signals_already_shifted: Whether leg weight series are already aligned
            to the execution bar.
        freeze_post_bankruptcy: Whether to freeze activity strictly after
            equity reaches zero.

    Returns:
        A ``PairsAccountingResult`` containing return, turnover, cost,
        effective leg weight, and exposure series.
    """
    n_rows = len(leg_1_weights)
    gross_returns: list[float] = [0.0] * n_rows
    turnovers: list[float | None] = [0.0] * n_rows
    tx_costs: list[float | None] = [0.0] * n_rows
    net_returns: list[float | None] = [0.0] * n_rows
    effective_w1_list: list[float] = [0.0] * n_rows
    effective_w2_list: list[float] = [0.0] * n_rows
    net_exposures: list[float] = [0.0] * n_rows
    gross_exposures: list[float] = [0.0] * n_rows
    open_pre_trade_returns: list[float] = [0.0] * n_rows
    open_exit_returns: list[float] = [0.0] * n_rows
    open_post_trade_returns: list[float] = [0.0] * n_rows

    isfinite = math.isfinite
    bankruptcy_eps = _BANKRUPTCY_EPS
    renorm_max = _RENORMALISE_MAX_EQUITY
    renorm_min = _RENORMALISE_MIN_EQUITY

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
            break

        if signals_already_shifted:
            raw_w1 = _parse_finite_optional(leg_1_weights[idx])
            raw_w2 = _parse_finite_optional(leg_2_weights[idx])
            raw_chg_1 = leg_1_weight_changes[idx]
            raw_chg_2 = leg_2_weight_changes[idx]
        elif idx == 0:
            raw_w1 = None
            raw_w2 = None
            raw_chg_1 = 0.0
            raw_chg_2 = 0.0
        else:
            raw_w1 = _parse_finite_optional(leg_1_weights[idx - 1])
            raw_w2 = _parse_finite_optional(leg_2_weights[idx - 1])
            raw_chg_1 = leg_1_weight_changes[idx - 1]
            raw_chg_2 = leg_2_weight_changes[idx - 1]

        if not has_initialised_position and (raw_w1 is None or raw_w2 is None):
            is_initial_position = False
            target_w1 = 0.0
            target_w2 = 0.0
        else:
            is_initial_position = not has_initialised_position
            has_initialised_position = True
            target_w1 = 0.0 if raw_w1 is None else raw_w1
            target_w2 = 0.0 if raw_w2 is None else raw_w2

        start_equity = equity
        prev_w1 = leg_1_value / start_equity
        prev_w2 = leg_2_value / start_equity

        # Phase 1: Overnight drift (Close_{idx-1} -> Open_{idx}).
        r1_on: float | None = None
        r2_on: float | None = None
        if prev_w1 == 0.0 and prev_w2 == 0.0:
            r_on_port = 0.0
            open_v1 = 0.0
            open_v2 = 0.0
            open_equity = start_equity
            open_tol = bankruptcy_eps * start_equity
        else:
            r1_on = (
                _parse_finite_optional(overnight_1_returns[idx])
                if prev_w1 != 0.0
                else 0.0
            )
            r2_on = (
                _parse_finite_optional(overnight_2_returns[idx])
                if prev_w2 != 0.0
                else 0.0
            )
            if r1_on is None or r2_on is None:
                r_on_port = 0.0
                open_v1 = leg_1_value
                open_v2 = leg_2_value
                open_equity = start_equity
                open_tol = bankruptcy_eps * max(
                    abs(leg_1_value) + abs(leg_2_value), start_equity
                )
            else:
                contrib_1 = prev_w1 * r1_on if prev_w1 != 0.0 else 0.0
                contrib_2 = prev_w2 * r2_on if prev_w2 != 0.0 else 0.0
                cand_on_port = contrib_1 + contrib_2
                cand_v1 = leg_1_value * (1.0 + r1_on) if prev_w1 != 0.0 else 0.0
                cand_v2 = leg_2_value * (1.0 + r2_on) if prev_w2 != 0.0 else 0.0
                cand_eq = (
                    start_equity
                    + (leg_1_value * r1_on if prev_w1 != 0.0 else 0.0)
                    + (leg_2_value * r2_on if prev_w2 != 0.0 else 0.0)
                )
                if (
                    isfinite(cand_on_port)
                    and isfinite(cand_v1)
                    and isfinite(cand_v2)
                    and isfinite(cand_eq)
                ):
                    open_v1 = cand_v1
                    open_v2 = cand_v2
                    open_equity = cand_eq
                    open_tol = bankruptcy_eps * max(
                        abs(open_v1) + abs(open_v2),
                        abs(leg_1_value) + abs(leg_2_value),
                        start_equity,
                    )
                    if 0.0 < open_equity <= open_tol:
                        open_equity = 0.0
                        r_on_port = -1.0
                    elif open_equity <= 0.0:
                        r_on_port = min(cand_on_port, -1.0)
                    else:
                        r_on_port = cand_on_port
                else:
                    r_on_port = 0.0
                    open_v1 = leg_1_value
                    open_v2 = leg_2_value
                    open_equity = start_equity
                    open_tol = bankruptcy_eps * max(
                        abs(leg_1_value) + abs(leg_2_value), start_equity
                    )

        open_bankrupt = open_equity <= 0.0 or not isfinite(open_equity)
        if not open_bankrupt:
            cand_w1 = open_v1 / open_equity
            cand_w2 = open_v2 / open_equity
            if isfinite(cand_w1) and isfinite(cand_w2):
                w1_open, w2_open = cand_w1, cand_w2
            else:
                w1_open, w2_open = prev_w1, prev_w2
        else:
            w1_open, w2_open = prev_w1, prev_w2

        # Phase 2: Trade execution at Open_{idx}.
        has_nonzero_target = target_w1 != 0.0 or target_w2 != 0.0
        is_initial_entry = is_initial_position and has_nonzero_target
        if raw_chg_1 is None or raw_chg_2 is None:
            is_trade = is_initial_entry or (
                prev_w1 == 0.0 and prev_w2 == 0.0 and has_nonzero_target
            )
        else:
            p1 = _parse_finite_optional(raw_chg_1)
            p2 = _parse_finite_optional(raw_chg_2)
            chg_1 = 0.0 if p1 is None else p1
            chg_2 = 0.0 if p2 is None else p2
            is_trade = (chg_1 != 0.0 or chg_2 != 0.0) or is_initial_entry

        if open_bankrupt:
            gross_ret = r_on_port
            if is_trade:
                turnover_val: float | None = abs(target_w1 - w1_open) + abs(
                    target_w2 - w2_open
                )
                tx_cost_val: float | None = 0.0
                net_ret_val: float | None = gross_ret
            else:
                turnover_val = 0.0
                tx_cost_val = 0.0
                net_ret_val = gross_ret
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
            gross_returns[idx] = gross_ret
            turnovers[idx] = turnover_val
            tx_costs[idx] = tx_cost_val
            net_returns[idx] = net_ret_val
            effective_w1_list[idx] = eff_w1
            effective_w2_list[idx] = eff_w2
            net_exposures[idx] = 0.0
            gross_exposures[idx] = 0.0
            open_pre_trade_returns[idx] = -1.0
            open_exit_returns[idx] = -1.0
            open_post_trade_returns[idx] = -1.0
            continue

        open_pre_ret = open_equity / start_equity - 1.0
        turnover = (
            abs(target_w1 - w1_open) + abs(target_w2 - w2_open) if is_trade else 0.0
        )
        if is_trade:
            raw_post_open_eq = open_equity * (1.0 - turnover * cost_rate)
            if 0.0 < raw_post_open_eq <= open_tol:
                post_open_equity = 0.0
                net_open_ret = -1.0
            elif raw_post_open_eq <= 0.0 or not isfinite(raw_post_open_eq):
                post_open_equity = raw_post_open_eq
                cand_net_open = (
                    raw_post_open_eq / start_equity - 1.0
                    if isfinite(raw_post_open_eq)
                    else -1.0
                )
                net_open_ret = min(cand_net_open, -1.0)
            else:
                post_open_equity = raw_post_open_eq
                net_open_ret = raw_post_open_eq / start_equity - 1.0
            post_open_bankrupt = post_open_equity <= 0.0 or not isfinite(
                post_open_equity
            )
            open_post_ret = (
                -1.0 if post_open_bankrupt else (post_open_equity / start_equity - 1.0)
            )
            if target_w1 == 0.0 and target_w2 == 0.0:
                open_exit_ret = open_post_ret
            elif (w1_open * target_w1 < 0.0) or (w2_open * target_w2 < 0.0):
                exit_turnover = min(turnover, abs(w1_open) + abs(w2_open))
                raw_exit_eq = open_equity * (1.0 - exit_turnover * cost_rate)
                if raw_exit_eq <= open_tol or not isfinite(raw_exit_eq):
                    open_exit_ret = -1.0
                else:
                    open_exit_ret = raw_exit_eq / start_equity - 1.0
            else:
                open_exit_ret = open_pre_ret
            gross_open_v1 = target_w1 * open_equity
            gross_open_v2 = target_w2 * open_equity
            post_open_v1 = 0.0 if post_open_bankrupt else (target_w1 * post_open_equity)
            post_open_v2 = 0.0 if post_open_bankrupt else (target_w2 * post_open_equity)
        elif is_initial_position:
            post_open_equity = open_equity
            post_open_bankrupt = False
            net_open_ret = r_on_port
            open_post_ret = open_pre_ret
            open_exit_ret = open_pre_ret
            gross_open_v1 = target_w1 * open_equity
            gross_open_v2 = target_w2 * open_equity
            post_open_v1 = gross_open_v1
            post_open_v2 = gross_open_v2
        else:
            post_open_equity = open_equity
            post_open_bankrupt = False
            net_open_ret = r_on_port
            open_post_ret = open_pre_ret
            open_exit_ret = open_pre_ret
            gross_open_v1 = open_v1
            gross_open_v2 = open_v2
            post_open_v1 = open_v1
            post_open_v2 = open_v2

        # Phase 3: Intraday move (Open_{idx} -> Close_{idx}).
        r1_id = (
            _parse_finite_optional(intraday_1_returns[idx])
            if (gross_open_v1 != 0.0 or post_open_v1 != 0.0)
            else 0.0
        )
        r2_id = (
            _parse_finite_optional(intraday_2_returns[idx])
            if (gross_open_v2 != 0.0 or post_open_v2 != 0.0)
            else 0.0
        )
        use_direct_pairs_cc = (
            close_1_returns is not None
            and close_2_returns is not None
            and not is_trade
            and not is_initial_position
            and (prev_w1 != 0.0 or prev_w2 != 0.0)
            and r1_on is not None
            and r2_on is not None
            and r1_id is not None
            and r2_id is not None
        )
        r1_cc: float | None = None
        r2_cc: float | None = None
        if use_direct_pairs_cc:
            assert close_1_returns is not None and close_2_returns is not None
            r1_cc = (
                _parse_finite_optional(close_1_returns[idx]) if prev_w1 != 0.0 else 0.0
            )
            r2_cc = (
                _parse_finite_optional(close_2_returns[idx]) if prev_w2 != 0.0 else 0.0
            )

        # Compute no-cost gross closing equity. When holding fixed shares
        # across an unchanged bar, evaluate close-to-close directly so
        # identical closes yield exact 0.0 return without split-ratio dust.
        direct_hold_close_v: tuple[float, float] | None = None
        if r1_cc is not None and r2_cc is not None:
            cg_v1 = leg_1_value * (1.0 + r1_cc) if prev_w1 != 0.0 else 0.0
            cg_v2 = leg_2_value * (1.0 + r2_cc) if prev_w2 != 0.0 else 0.0
            cg_eq = (
                start_equity
                + (leg_1_value * r1_cc if prev_w1 != 0.0 else 0.0)
                + (leg_2_value * r2_cc if prev_w2 != 0.0 else 0.0)
            )
            if isfinite(cg_v1) and isfinite(cg_v2) and isfinite(cg_eq):
                gross_tol = bankruptcy_eps * max(
                    abs(cg_v1) + abs(cg_v2),
                    abs(leg_1_value) + abs(leg_2_value),
                    start_equity,
                )
                gross_close_eq = 0.0 if 0.0 < cg_eq <= gross_tol else cg_eq
                direct_hold_close_v = (cg_v1, cg_v2)
            else:
                gross_close_eq = open_equity
        elif (gross_open_v1 == 0.0 and gross_open_v2 == 0.0) or (
            r1_id is None or r2_id is None
        ):
            gross_close_eq = open_equity
        else:
            cg_v1 = gross_open_v1 * (1.0 + r1_id) if gross_open_v1 != 0.0 else 0.0
            cg_v2 = gross_open_v2 * (1.0 + r2_id) if gross_open_v2 != 0.0 else 0.0
            cg_eq = (
                open_equity
                + (gross_open_v1 * r1_id if gross_open_v1 != 0.0 else 0.0)
                + (gross_open_v2 * r2_id if gross_open_v2 != 0.0 else 0.0)
            )
            if isfinite(cg_v1) and isfinite(cg_v2) and isfinite(cg_eq):
                gross_tol = bankruptcy_eps * max(
                    abs(cg_v1) + abs(cg_v2),
                    abs(gross_open_v1) + abs(gross_open_v2),
                    open_equity,
                    start_equity,
                )
                gross_close_eq = 0.0 if 0.0 < cg_eq <= gross_tol else cg_eq
            else:
                gross_close_eq = open_equity

        if gross_close_eq == 0.0:
            gross_ret = -1.0
        elif gross_close_eq < 0.0:
            gross_ret = min(gross_close_eq / start_equity - 1.0, -1.0)
        else:
            gross_ret = gross_close_eq / start_equity - 1.0

        if post_open_bankrupt:
            net_ret_val = min(net_open_ret, gross_ret)
            tx_cost_val = gross_ret - net_ret_val
            turnover_val = turnover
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
            gross_returns[idx] = gross_ret
            turnovers[idx] = turnover_val
            tx_costs[idx] = tx_cost_val
            net_returns[idx] = net_ret_val
            effective_w1_list[idx] = eff_w1
            effective_w2_list[idx] = eff_w2
            net_exposures[idx] = 0.0
            gross_exposures[idx] = 0.0
            open_pre_trade_returns[idx] = open_pre_ret
            open_exit_returns[idx] = open_exit_ret
            open_post_trade_returns[idx] = open_post_ret
            continue

        if direct_hold_close_v is not None:
            close_v1, close_v2 = direct_hold_close_v
            close_equity = gross_close_eq
        elif (post_open_v1 == 0.0 and post_open_v2 == 0.0) or (
            r1_id is None or r2_id is None
        ):
            close_v1 = post_open_v1
            close_v2 = post_open_v2
            close_equity = post_open_equity
        else:
            cn_v1 = post_open_v1 * (1.0 + r1_id) if post_open_v1 != 0.0 else 0.0
            cn_v2 = post_open_v2 * (1.0 + r2_id) if post_open_v2 != 0.0 else 0.0
            cn_eq = (
                post_open_equity
                + (post_open_v1 * r1_id if post_open_v1 != 0.0 else 0.0)
                + (post_open_v2 * r2_id if post_open_v2 != 0.0 else 0.0)
            )
            if isfinite(cn_v1) and isfinite(cn_v2) and isfinite(cn_eq):
                close_v1 = cn_v1
                close_v2 = cn_v2
                close_equity = cn_eq
                close_tol = bankruptcy_eps * max(
                    abs(close_v1) + abs(close_v2),
                    abs(post_open_v1) + abs(post_open_v2),
                    post_open_equity,
                    start_equity,
                )
                if 0.0 < close_equity <= close_tol:
                    close_equity = 0.0
            else:
                close_v1 = post_open_v1
                close_v2 = post_open_v2
                close_equity = post_open_equity

        is_bankrupt_now = close_equity <= 0.0 or not isfinite(close_equity)
        if is_trade:
            if close_equity == 0.0:
                cand_net = -1.0
            elif close_equity < 0.0:
                cand_net = min(close_equity / start_equity - 1.0, -1.0)
            else:
                cand_net = close_equity / start_equity - 1.0
            if cost_rate == 0.0:
                net_ret_val = gross_ret
                tx_cost_val = 0.0
            else:
                net_ret_val = min(cand_net, gross_ret)
                tx_cost_val = gross_ret - net_ret_val
            turnover_val = turnover
        else:
            turnover_val = 0.0
            tx_cost_val = 0.0
            net_ret_val = gross_ret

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
        else:
            cw1 = close_v1 / close_equity
            cw2 = close_v2 / close_equity
            fb1 = target_w1 if (is_trade or is_initial_position) else w1_open
            fb2 = target_w2 if (is_trade or is_initial_position) else w2_open
            if isfinite(cw1) and isfinite(cw2):
                eff_w1, eff_w2 = cw1, cw2
            else:
                eff_w1, eff_w2 = fb1, fb2
            if (
                is_trade
                or is_initial_position
                or close_equity > renorm_max
                or close_equity < renorm_min
            ):
                equity = 1.0
                leg_1_value = eff_w1
                leg_2_value = eff_w2
            else:
                equity = close_equity
                leg_1_value = close_v1
                leg_2_value = close_v2

        gross_returns[idx] = gross_ret
        turnovers[idx] = turnover_val
        tx_costs[idx] = tx_cost_val
        net_returns[idx] = net_ret_val
        effective_w1_list[idx] = eff_w1
        effective_w2_list[idx] = eff_w2
        net_exposures[idx] = eff_w1 + eff_w2
        gross_exposures[idx] = abs(eff_w1) + abs(eff_w2)
        open_pre_trade_returns[idx] = open_pre_ret
        open_exit_returns[idx] = open_exit_ret
        open_post_trade_returns[idx] = open_post_ret

    return PairsAccountingResult(
        gross_strategy_returns=gross_returns,
        trade_turnover=turnovers,
        transaction_costs=tx_costs,
        strategy_returns=net_returns,
        effective_leg_1_weight=effective_w1_list,
        effective_leg_2_weight=effective_w2_list,
        net_exposure=net_exposures,
        gross_exposure=gross_exposures,
        open_pre_trade_returns=open_pre_trade_returns,
        open_exit_returns=open_exit_returns,
        open_post_trade_returns=open_post_trade_returns,
    )


@dataclass(frozen=True)
class PrecomputedSingleAssetReturns:
    """Store strictly causal per-bar asset returns for cached grid search.

    Attributes:
        returns_list: Simple per-bar asset returns as a Python list.
        returns_array: Simple per-bar returns as a float64 NumPy array with
            nulls represented as NaN.
        finite_mask: Boolean NumPy array marking finite asset return bars.
    """

    returns_list: list[float | None]
    returns_array: np.ndarray
    finite_mask: np.ndarray

    def is_long_only_solvent(self, cost_rate: float, *, end: int | None = None) -> bool:
        """Return whether binary {0, 1} signals qualify for NumPy fast path."""
        if cost_rate >= 1.0 - 1e-6:
            return False
        ret = self.returns_array if end is None else self.returns_array[:end]
        finite = self.finite_mask if end is None else self.finite_mask[:end]
        if ret.size == 0 or not finite.any():
            return True
        finite_ret = ret[finite]
        return bool(
            ((1.0 + finite_ret) * (1.0 - cost_rate) > 1e-9).all()
            and (finite_ret < 1e100).all()
        )


@dataclass(frozen=True)
class PrecomputedPairsAssetReturns:
    """Store strictly causal per-bar pair asset returns for cached grid search.

    Attributes:
        asset_1_returns: Simple per-bar returns for ``Close_1``.
        asset_2_returns: Simple per-bar returns for ``Close_2``.
    """

    asset_1_returns: list[float | None]
    asset_2_returns: list[float | None]


def precompute_single_asset_returns(
    data: pl.DataFrame,
) -> PrecomputedSingleAssetReturns:
    """Compute simple single-asset returns once for repeated grid evaluations.

    Args:
        data: Price DataFrame containing a ``Close`` column.

    Returns:
        A ``PrecomputedSingleAssetReturns`` bundle matching ``Backtester``.
    """
    close = data["Close"].cast(pl.Float64)
    prev_close = close.shift(1)
    asset_returns = (close - prev_close) / prev_close
    returns_list: list[float | None] = asset_returns.to_list()
    returns_array = (
        asset_returns.fill_null(float("nan")).to_numpy().astype(np.float64, copy=False)
    )
    finite_mask = np.isfinite(returns_array)
    return PrecomputedSingleAssetReturns(
        returns_list=returns_list,
        returns_array=returns_array,
        finite_mask=finite_mask,
    )


def precompute_pairs_asset_returns(
    data: pl.DataFrame,
) -> PrecomputedPairsAssetReturns:
    """Compute simple pair asset returns once for repeated grid evaluations.

    Args:
        data: Pair price DataFrame containing ``Close_1`` and ``Close_2``.

    Returns:
        A ``PrecomputedPairsAssetReturns`` bundle matching ``Backtester``.
    """
    close_1 = data["Close_1"].cast(pl.Float64)
    prev_close_1 = close_1.shift(1)
    asset_1_returns: list[float | None] = (
        (close_1 - prev_close_1) / prev_close_1
    ).to_list()
    close_2 = data["Close_2"].cast(pl.Float64)
    prev_close_2 = close_2.shift(1)
    asset_2_returns: list[float | None] = (
        (close_2 - prev_close_2) / prev_close_2
    ).to_list()
    return PrecomputedPairsAssetReturns(
        asset_1_returns=asset_1_returns,
        asset_2_returns=asset_2_returns,
    )


def score_optimisation_returns(
    strategy_returns: np.ndarray,
    *,
    cumulative_returns: np.ndarray | None = None,
    risk_free_return_rate_annual: float = 0.0,
    include_initial_period: bool = False,
    optimisation_metric: str = DEFAULT_OPTIMISATION_METRIC,
    trade_events: float | None = None,
) -> dict[str, float]:
    """Score strategy returns for candidate ranking across supported objectives.

    Matches ``Backtester.get_performance_metrics`` on ``Total Return``,
    ``Sharpe Ratio``, ``Sortino Ratio``, and ``Calmar Ratio``, including
    post-bankruptcy zeroing, wipeout-bar -100% clipping, and invalidation of
    non-negative Sharpe and Sortino ratios on bankrupt runs.

    Args:
        strategy_returns: Float64 array of per-bar net strategy returns (with
            any Polars nulls encoded as NaN).
        cumulative_returns: Optional precomputed cumulative growth array. When
            omitted, computed from ``strategy_returns``.
        risk_free_return_rate_annual: Annualised risk-free rate.
        include_initial_period: Whether row 0 is included in risk and Calmar
            period statistics.
        optimisation_metric: Primary objective metric name to ensure is
            computed and returned.
        trade_events: Optional precomputed count of alive bars with positive
            trade turnover. Included as ``Trade Events`` when provided.

    Returns:
        A dictionary containing ``Total Return``, ``Sharpe Ratio``, the
        requested ``optimisation_metric`` when distinct, and ``Trade Events``
        when ``trade_events`` is provided.

    Raises:
        ValueError: If ``optimisation_metric`` is not supported.
    """
    validate_optimisation_options(optimisation_metric)
    n_rows = strategy_returns.size
    if n_rows == 0:
        empty_metrics: dict[str, float] = {
            "Total Return": float("nan"),
            "Sharpe Ratio": float("nan"),
        }
        if optimisation_metric not in empty_metrics:
            empty_metrics[optimisation_metric] = float("nan")
        if trade_events is not None:
            empty_metrics["Trade Events"] = float(trade_events)
        return empty_metrics

    if cumulative_returns is None:
        null_mask = np.isnan(strategy_returns)
        growth = np.maximum(1.0 + strategy_returns, 0.0)
        if not null_mask.any():
            cum_arr = np.cumprod(growth)
            total_return = float(cum_arr[-1]) - 1.0
            dead_now = cum_arr <= 0.0
            valid_cum = cum_arr
        else:
            cum_arr = np.cumprod(np.where(null_mask, 1.0, growth))
            dead_now = (cum_arr <= 0.0) & ~null_mask
            if bool(dead_now.any()):
                total_return = -1.0
            elif bool(null_mask[-1]):
                total_return = float("nan")
            else:
                total_return = float(cum_arr[-1]) - 1.0
            valid_cum = cum_arr[~null_mask]
    else:
        cum_arr = cumulative_returns
        dead_now = cum_arr <= 0.0
        total_return = -1.0 if bool(dead_now.any()) else float(cum_arr[-1]) - 1.0
        valid_cum = cum_arr[~np.isnan(cum_arr)]

    eff = np.maximum(strategy_returns, -1.0)
    if dead_now.any():
        first_dead = int(np.argmax(dead_now))
        if first_dead + 1 < n_rows:
            eff = eff.copy()
            eff[first_dead + 1 :] = 0.0

    risk_returns = eff if include_initial_period else eff[1:]
    rf_daily = (1.0 + risk_free_return_rate_annual) ** (
        1.0 / TRADING_DAYS_PER_YEAR
    ) - 1.0
    excess = risk_returns - rf_daily if rf_daily != 0.0 else risk_returns
    finite_mask = np.isfinite(excess)
    finite_excess = excess if finite_mask.all() else excess[finite_mask]
    is_bankrupt = math.isfinite(total_return) and total_return <= -1.0

    returns_mean = float("nan")
    if finite_excess.size >= 1:
        with np.errstate(over="ignore", invalid="ignore"):
            returns_mean = float(np.mean(finite_excess))

    if finite_excess.size < 2:
        sharpe_ratio = float("nan")
    else:
        with np.errstate(over="ignore", invalid="ignore"):
            returns_std = float(np.std(finite_excess, ddof=1))
        if not math.isfinite(returns_std) or math.isclose(
            returns_std, 0.0, abs_tol=_METRIC_DENOM_EPS
        ):
            sharpe_ratio = float("nan")
        else:
            sharpe_ratio = float(
                (TRADING_DAYS_PER_YEAR**0.5) * returns_mean / returns_std
            )

    if is_bankrupt and math.isfinite(sharpe_ratio) and sharpe_ratio >= 0.0:
        sharpe_ratio = float("nan")

    metrics: dict[str, float] = {
        "Total Return": total_return,
        "Sharpe Ratio": sharpe_ratio,
    }

    if optimisation_metric == "Sortino Ratio":
        if finite_excess.size == 0:
            sortino_ratio = float("nan")
        else:
            downside = np.minimum(finite_excess, 0.0)
            with np.errstate(over="ignore", invalid="ignore"):
                downside_dev = float(np.sqrt(np.mean(downside * downside)))
            if not math.isfinite(downside_dev) or math.isclose(
                downside_dev, 0.0, abs_tol=_METRIC_DENOM_EPS
            ):
                sortino_ratio = float("nan")
            else:
                sortino_ratio = float(
                    (TRADING_DAYS_PER_YEAR**0.5) * returns_mean / downside_dev
                )
        if is_bankrupt and math.isfinite(sortino_ratio) and sortino_ratio >= 0.0:
            sortino_ratio = float("nan")
        metrics["Sortino Ratio"] = sortino_ratio
    elif optimisation_metric == "Calmar Ratio":
        if valid_cum.size == 0 or is_bankrupt or not math.isfinite(total_return):
            calmar_ratio = float("nan")
        else:
            running_peak = np.maximum(np.maximum.accumulate(valid_cum), 1.0)
            with np.errstate(over="ignore", invalid="ignore"):
                drawdowns = valid_cum / running_peak - 1.0
                finite_dd = drawdowns[np.isfinite(drawdowns)]
                max_drawdown = (
                    float(np.min(finite_dd)) if finite_dd.size > 0 else float("nan")
                )
            calmar_periods = n_rows if include_initial_period else max(n_rows - 1, 1)
            calmar_ratio = _calculate_calmar_ratio(
                total_return, max_drawdown, calmar_periods
            )
        metrics["Calmar Ratio"] = calmar_ratio

    if trade_events is not None:
        metrics["Trade Events"] = float(trade_events)

    return metrics


def _simulate_single_asset_net_returns(
    signals: Sequence[float | None],
    position_changes: Sequence[float | None],
    asset_returns: Sequence[float | None],
    cost_rate: float,
    n_rows: int,
) -> tuple[list[float], int]:
    """Simulate fixed-share single-asset net returns and trade count."""
    net_returns: list[float] = [0.0] * n_rows
    trade_events = 0
    isfinite = math.isfinite
    bankruptcy_eps = _BANKRUPTCY_EPS
    renorm_max = _RENORMALISE_MAX_EQUITY
    renorm_min = _RENORMALISE_MIN_EQUITY

    has_initialised_position = False
    equity = 1.0
    leg_value = 0.0
    bankrupt = False

    for idx in range(n_rows):
        if bankrupt:
            break

        s_val = signals[idx]
        raw_signal = s_val if s_val is not None and isfinite(s_val) else None
        is_initial_position = not has_initialised_position and raw_signal is not None
        if is_initial_position:
            has_initialised_position = True
        target_weight = 0.0 if raw_signal is None else raw_signal
        pos_change_raw = position_changes[idx]
        prev_weight = leg_value / equity

        if prev_weight == 0.0:
            gross_ret = 0.0
            pre_leg_value = 0.0
            pre_equity = equity
            bankruptcy_tol = bankruptcy_eps * equity
        else:
            r_val = asset_returns[idx]
            if r_val is None or not isfinite(r_val):
                gross_ret = 0.0
                pre_leg_value = leg_value
                pre_equity = equity
                bankruptcy_tol = bankruptcy_eps * max(abs(leg_value), equity)
            else:
                candidate_gross = prev_weight * r_val
                candidate_leg_value = leg_value * (1.0 + r_val)
                candidate_equity = equity + leg_value * r_val
                if (
                    isfinite(candidate_gross)
                    and isfinite(candidate_leg_value)
                    and isfinite(candidate_equity)
                ):
                    pre_leg_value = candidate_leg_value
                    pre_equity = candidate_equity
                    bankruptcy_tol = bankruptcy_eps * max(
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
                    bankruptcy_tol = bankruptcy_eps * max(abs(leg_value), equity)

        pre_bankrupt = pre_equity <= 0.0 or not isfinite(pre_equity)
        if not pre_bankrupt:
            candidate_pre_weight = pre_leg_value / pre_equity
            pre_weight = (
                candidate_pre_weight if isfinite(candidate_pre_weight) else prev_weight
            )
        else:
            pre_weight = prev_weight

        if pos_change_raw is None:
            is_trade = False
            net_ret = float("nan")
            is_bankrupt_now = pre_bankrupt
        else:
            pos_change_val = pos_change_raw if isfinite(pos_change_raw) else 0.0
            if pos_change_val != 0.0:
                is_trade = True
                turnover = abs(target_weight - pre_weight)
                if isfinite(turnover) and turnover > 0.0:
                    trade_events += 1
                tx_cost = max(1.0 + gross_ret, 0.0) * turnover * cost_rate
                net_ret = gross_ret - tx_cost
                post_equity = equity * (1.0 + net_ret)
                if not pre_bankrupt and 0.0 < post_equity <= bankruptcy_tol:
                    post_equity = 0.0
                    net_ret = -1.0
                is_bankrupt_now = (
                    pre_bankrupt or post_equity <= 0.0 or not isfinite(post_equity)
                )
            else:
                is_trade = False
                net_ret = gross_ret
                is_bankrupt_now = pre_bankrupt

        if is_bankrupt_now:
            bankrupt = True
            equity = 0.0
            leg_value = 0.0
        elif is_trade or is_initial_position:
            equity = 1.0
            leg_value = target_weight
        else:
            equity = pre_equity
            leg_value = pre_leg_value
            if equity > renorm_max or equity < renorm_min:
                leg_value = pre_weight
                equity = 1.0

        net_returns[idx] = net_ret

    return net_returns, trade_events


def _simulate_pairs_net_returns(
    leg_1_weights: Sequence[float | None],
    leg_2_weights: Sequence[float | None],
    leg_1_weight_changes: Sequence[float | None],
    leg_2_weight_changes: Sequence[float | None],
    asset_1_returns: Sequence[float | None],
    asset_2_returns: Sequence[float | None],
    cost_rate: float,
    n_rows: int,
) -> tuple[list[float], int]:
    """Simulate fixed-share pairs net returns and trade count."""
    net_returns: list[float] = [0.0] * n_rows
    trade_events = 0
    isfinite = math.isfinite
    bankruptcy_eps = _BANKRUPTCY_EPS
    renorm_max = _RENORMALISE_MAX_EQUITY
    renorm_min = _RENORMALISE_MIN_EQUITY

    has_initialised_position = False
    equity = 1.0
    leg_1_value = 0.0
    leg_2_value = 0.0
    bankrupt = False

    for idx in range(n_rows):
        if bankrupt:
            break

        w1_val = leg_1_weights[idx]
        w2_val = leg_2_weights[idx]
        raw_w1 = w1_val if w1_val is not None and isfinite(w1_val) else None
        raw_w2 = w2_val if w2_val is not None and isfinite(w2_val) else None
        if not has_initialised_position and (raw_w1 is None or raw_w2 is None):
            is_initial_position = False
            target_w1 = 0.0
            target_w2 = 0.0
        else:
            is_initial_position = not has_initialised_position
            has_initialised_position = True
            target_w1 = 0.0 if raw_w1 is None else raw_w1
            target_w2 = 0.0 if raw_w2 is None else raw_w2

        prev_w1 = leg_1_value / equity
        prev_w2 = leg_2_value / equity

        if prev_w1 == 0.0 and prev_w2 == 0.0:
            gross_ret = 0.0
            pre_v1 = 0.0
            pre_v2 = 0.0
            pre_equity = equity
            bankruptcy_tol = bankruptcy_eps * equity
        else:
            r1 = asset_1_returns[idx] if prev_w1 != 0.0 else 0.0
            r2 = asset_2_returns[idx] if prev_w2 != 0.0 else 0.0
            if r1 is None or r2 is None or not (isfinite(r1) and isfinite(r2)):
                gross_ret = 0.0
                pre_v1 = leg_1_value
                pre_v2 = leg_2_value
                pre_equity = equity
                bankruptcy_tol = bankruptcy_eps * max(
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
                    isfinite(candidate_gross)
                    and isfinite(candidate_v1)
                    and isfinite(candidate_v2)
                    and isfinite(candidate_equity)
                ):
                    pre_v1 = candidate_v1
                    pre_v2 = candidate_v2
                    pre_equity = candidate_equity
                    bankruptcy_tol = bankruptcy_eps * max(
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
                    bankruptcy_tol = bankruptcy_eps * max(
                        abs(leg_1_value) + abs(leg_2_value), equity
                    )

        pre_bankrupt = pre_equity <= 0.0 or not isfinite(pre_equity)
        if not pre_bankrupt:
            cand_w1 = pre_v1 / pre_equity
            cand_w2 = pre_v2 / pre_equity
            if isfinite(cand_w1) and isfinite(cand_w2):
                pre_w1, pre_w2 = cand_w1, cand_w2
            else:
                pre_w1, pre_w2 = prev_w1, prev_w2
        else:
            pre_w1, pre_w2 = prev_w1, prev_w2

        raw_chg_1 = leg_1_weight_changes[idx]
        raw_chg_2 = leg_2_weight_changes[idx]
        if raw_chg_1 is None or raw_chg_2 is None:
            is_trade = False
            net_ret = float("nan")
            is_bankrupt_now = pre_bankrupt
        else:
            chg_1 = raw_chg_1 if isfinite(raw_chg_1) else 0.0
            chg_2 = raw_chg_2 if isfinite(raw_chg_2) else 0.0
            if chg_1 != 0.0 or chg_2 != 0.0:
                is_trade = True
                turnover = abs(target_w1 - pre_w1) + abs(target_w2 - pre_w2)
                if isfinite(turnover) and turnover > 0.0:
                    trade_events += 1
                tx_cost = max(1.0 + gross_ret, 0.0) * turnover * cost_rate
                net_ret = gross_ret - tx_cost
                post_equity = equity * (1.0 + net_ret)
                if not pre_bankrupt and 0.0 < post_equity <= bankruptcy_tol:
                    post_equity = 0.0
                    net_ret = -1.0
                is_bankrupt_now = (
                    pre_bankrupt or post_equity <= 0.0 or not isfinite(post_equity)
                )
            else:
                is_trade = False
                net_ret = gross_ret
                is_bankrupt_now = pre_bankrupt

        if is_bankrupt_now:
            bankrupt = True
            equity = 0.0
            leg_1_value = 0.0
            leg_2_value = 0.0
        elif is_trade or is_initial_position:
            equity = 1.0
            leg_1_value = target_w1
            leg_2_value = target_w2
        else:
            equity = pre_equity
            leg_1_value = pre_v1
            leg_2_value = pre_v2
            if equity > renorm_max or equity < renorm_min:
                leg_1_value = pre_w1
                leg_2_value = pre_w2
                equity = 1.0

        net_returns[idx] = net_ret

    return net_returns, trade_events


def score_binary_long_only_signals(
    signals: np.ndarray,
    position_changes: np.ndarray,
    precomputed: PrecomputedSingleAssetReturns,
    cost_rate: float,
    *,
    end: int | None = None,
    long_only_solvent: bool | None = None,
    optimisation_metric: str = DEFAULT_OPTIMISATION_METRIC,
) -> dict[str, float]:
    """Score binary {0, 1} long-only signals without building a DataFrame.

    Args:
        signals: Float64 array of binary {0.0, 1.0} signals.
        position_changes: Float64 array of signal step changes.
        precomputed: Precomputed single-asset return bundle.
        cost_rate: Combined transaction cost and slippage rate in decimal form.
        end: Optional prefix length to evaluate.
        long_only_solvent: Optional pre-checked result of
            ``precomputed.is_long_only_solvent(cost_rate, end=end)``.
        optimisation_metric: Objective metric name to compute alongside
            ``Total Return``, ``Sharpe Ratio``, and ``Trade Events``.

    Returns:
        A dictionary containing ``Total Return``, ``Sharpe Ratio``,
        ``Trade Events``, and the requested ``optimisation_metric``.
    """
    validate_optimisation_options(optimisation_metric)
    n_rows = signals.size if end is None else min(end, signals.size)
    if n_rows <= 0:
        return score_optimisation_returns(
            np.empty(0, dtype=np.float64),
            optimisation_metric=optimisation_metric,
            trade_events=0.0,
        )

    sig = signals[:n_rows]
    pos_chg = position_changes[:n_rows]
    is_solvent = (
        precomputed.is_long_only_solvent(cost_rate, end=n_rows)
        if long_only_solvent is None
        else long_only_solvent
    )
    if is_solvent:
        prev_sig = np.empty(n_rows, dtype=np.float64)
        prev_sig[0] = 0.0
        prev_sig[1:] = sig[:-1]
        ret = precomputed.returns_array[:n_rows]
        ret_valid = precomputed.finite_mask[:n_rows]
        gross_ret = np.where((prev_sig != 0.0) & ret_valid, ret, 0.0)
        valid_trade = np.isfinite(pos_chg) & (pos_chg != 0.0)
        turnover = np.where(valid_trade, np.abs(sig - prev_sig), 0.0)
        trade_events = float(np.count_nonzero(np.isfinite(turnover) & (turnover > 0.0)))
        tx_costs = np.maximum(1.0 + gross_ret, 0.0) * turnover * cost_rate
        net_ret = gross_ret - tx_costs
        return score_optimisation_returns(
            net_ret,
            optimisation_metric=optimisation_metric,
            trade_events=trade_events,
        )

    net_list, trade_count = _simulate_single_asset_net_returns(
        sig.tolist(),
        pos_chg.tolist(),
        precomputed.returns_list,
        cost_rate,
        n_rows,
    )
    return score_optimisation_returns(
        np.asarray(net_list, dtype=np.float64),
        optimisation_metric=optimisation_metric,
        trade_events=float(trade_count),
    )


def score_single_asset_signals(
    signals: Sequence[float | None],
    position_changes: Sequence[float | None],
    precomputed: PrecomputedSingleAssetReturns,
    cost_rate: float,
    *,
    end: int | None = None,
    optimisation_metric: str = DEFAULT_OPTIMISATION_METRIC,
) -> dict[str, float]:
    """Score general single-asset signals using fixed-share accounting.

    Args:
        signals: Target directional position signals for each bar.
        position_changes: Target signal step changes.
        precomputed: Precomputed single-asset return bundle.
        cost_rate: Combined transaction cost and slippage rate in decimal form.
        end: Optional prefix length to evaluate.
        optimisation_metric: Objective metric name to compute alongside
            ``Total Return``, ``Sharpe Ratio``, and ``Trade Events``.

    Returns:
        A dictionary containing ``Total Return``, ``Sharpe Ratio``,
        ``Trade Events``, and the requested ``optimisation_metric``.
    """
    validate_optimisation_options(optimisation_metric)
    n_rows = len(signals) if end is None else min(end, len(signals))
    if n_rows <= 0:
        return score_optimisation_returns(
            np.empty(0, dtype=np.float64),
            optimisation_metric=optimisation_metric,
            trade_events=0.0,
        )
    net_list, trade_count = _simulate_single_asset_net_returns(
        signals,
        position_changes,
        precomputed.returns_list,
        cost_rate,
        n_rows,
    )
    return score_optimisation_returns(
        np.asarray(net_list, dtype=np.float64),
        optimisation_metric=optimisation_metric,
        trade_events=float(trade_count),
    )


def score_pairs_signals(
    leg_1_weights: Sequence[float | None],
    leg_2_weights: Sequence[float | None],
    leg_1_weight_changes: Sequence[float | None],
    leg_2_weight_changes: Sequence[float | None],
    precomputed: PrecomputedPairsAssetReturns,
    cost_rate: float,
    *,
    end: int | None = None,
    optimisation_metric: str = DEFAULT_OPTIMISATION_METRIC,
) -> dict[str, float]:
    """Score pairs trading leg weights using fixed-share accounting.

    Args:
        leg_1_weights: Target leg 1 weights for each bar.
        leg_2_weights: Target leg 2 weights for each bar.
        leg_1_weight_changes: Leg 1 weight step changes.
        leg_2_weight_changes: Leg 2 weight step changes.
        precomputed: Precomputed pair asset returns bundle.
        cost_rate: Combined transaction cost and slippage rate in decimal form.
        end: Optional prefix length to evaluate.
        optimisation_metric: Objective metric name to compute alongside
            ``Total Return``, ``Sharpe Ratio``, and ``Trade Events``.

    Returns:
        A dictionary containing ``Total Return``, ``Sharpe Ratio``,
        ``Trade Events``, and the requested ``optimisation_metric``.
    """
    validate_optimisation_options(optimisation_metric)
    n_rows = len(leg_1_weights) if end is None else min(end, len(leg_1_weights))
    if n_rows <= 0:
        return score_optimisation_returns(
            np.empty(0, dtype=np.float64),
            optimisation_metric=optimisation_metric,
            trade_events=0.0,
        )
    net_list, trade_count = _simulate_pairs_net_returns(
        leg_1_weights,
        leg_2_weights,
        leg_1_weight_changes,
        leg_2_weight_changes,
        precomputed.asset_1_returns,
        precomputed.asset_2_returns,
        cost_rate,
        n_rows,
    )
    return score_optimisation_returns(
        np.asarray(net_list, dtype=np.float64),
        optimisation_metric=optimisation_metric,
        trade_events=float(trade_count),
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
    "Execution Price": pl.Float64,
    "Execution Price 1": pl.Float64,
    "Execution Price 2": pl.Float64,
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

    has_decision_z_score = "decision_z_score" in results.columns

    for row_idx, row in enumerate(results.iter_rows(named=True)):
        if bankrupt:
            break

        sig_opt = _optional_finite_float(row["signal"])
        signal = 0.0 if sig_opt is None else sig_opt
        pos_change_opt = _optional_finite_float(row["position_change"])
        position_change = 0.0 if pos_change_opt is None else pos_change_opt
        turnover = float(row["trade_turnover"] or 0.0)
        equity_value = row["equity_curve"]
        row_is_bankrupt = equity_value is not None and float(equity_value) <= 0.0

        if bool(row.get("_omitted_bankruptcy_attribution")):
            previous_signal = signal
            if row_is_bankrupt:
                bankrupt = True
            continue

        # Recover previous_signal on every row with an explicit position or
        # leg-weight change so boundary rows and sparse validation gaps never
        # misclassify flips as rebalances.
        inferred_prev: float | None = None
        if sig_opt is not None and pos_change_opt is not None:
            raw_prev = signal - pos_change_opt
            inferred_prev = 0.0 if abs(raw_prev) <= 1e-12 else raw_prev
        elif (
            row.get("leg_1_weight") is not None
            and row.get("leg_1_weight_change") is not None
        ):
            w1_opt = _optional_finite_float(row.get("leg_1_weight"))
            dw1_opt = _optional_finite_float(row.get("leg_1_weight_change"))
            if w1_opt is not None and dw1_opt is not None:
                prev_w1 = w1_opt - dw1_opt
                inferred_prev = (
                    0.0 if abs(prev_w1) <= 1e-12 else (1.0 if prev_w1 > 0.0 else -1.0)
                )
        if inferred_prev is not None:
            if row_idx > 0 and abs(inferred_prev - previous_signal) > 1e-12:
                position_start_date = None
            previous_signal = inferred_prev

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
                "Z-Score": (
                    _optional_float(row, "decision_z_score")
                    if has_decision_z_score
                    else _optional_float(row, "z_score")
                ),
                "Execution Price": _optional_float(row, "execution_fill_price")
                if row.get("execution_fill_price") is not None
                else _optional_float(row, "Close"),
                "Execution Price 1": _optional_float(row, "execution_fill_price_1")
                if row.get("execution_fill_price_1") is not None
                else _optional_float(row, "Close_1"),
                "Execution Price 2": _optional_float(row, "execution_fill_price_2")
                if row.get("execution_fill_price_2") is not None
                else _optional_float(row, "Close_2"),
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


def _empty_round_trip_trade_analytics() -> dict[str, float]:
    """Return default round-trip trade analytics when no trades closed."""
    return {
        "Closed Trades": 0.0,
        "Win Rate": float("nan"),
        "Profit Factor": float("nan"),
        "Average Win": float("nan"),
        "Average Loss": float("nan"),
        "Median Holding Period (Bars)": float("nan"),
    }


def _resolve_initial_bar_entry_equity(
    equities: Sequence[Any],
    cum_returns: Sequence[Any],
    strategy_returns: Sequence[Any] | None,
    initial_capital: float | None,
    open_idx: int = 0,
) -> float | None:
    """Resolve pre-cost entry equity when no prior bar equity is available."""
    if (
        initial_capital is not None
        and math.isfinite(initial_capital)
        and initial_capital > 0.0
    ):
        return float(initial_capital)

    eq_open = _optional_finite_float(equities[open_idx])
    if eq_open is None or eq_open <= 0.0:
        return None

    if strategy_returns is not None:
        ret_open = _optional_finite_float(strategy_returns[open_idx])
        if ret_open is not None and (1.0 + ret_open) > 0.0:
            candidate = eq_open / (1.0 + ret_open)
            if math.isfinite(candidate) and candidate > 0.0:
                return candidate

    cum_open = _optional_finite_float(cum_returns[open_idx])
    if cum_open is not None and cum_open > 0.0:
        candidate = eq_open / cum_open
        if math.isfinite(candidate) and candidate > 0.0:
            return candidate

    return eq_open


def _infer_previous_signal_sign(
    idx: int,
    sig_val: float | None,
    position_changes: Sequence[Any] | None,
    leg_1_weights: Sequence[Any] | None,
    leg_1_weight_changes: Sequence[Any] | None,
) -> tuple[bool, int]:
    """Infer prior directional sign from explicit position or leg changes."""
    pos_change = (
        _optional_finite_float(position_changes[idx])
        if position_changes is not None
        else None
    )
    if pos_change is not None and sig_val is not None:
        prev_sig = sig_val - pos_change
        prev_sign = 0 if abs(prev_sig) <= 1e-12 else (1 if prev_sig > 0.0 else -1)
        return True, prev_sign
    if leg_1_weights is not None and leg_1_weight_changes is not None:
        w1 = _optional_finite_float(leg_1_weights[idx])
        dw1 = _optional_finite_float(leg_1_weight_changes[idx])
        if w1 is not None and dw1 is not None:
            prev_w1 = w1 - dw1
            prev_sign = 0 if abs(prev_w1) <= 1e-12 else (1 if prev_w1 > 0.0 else -1)
            return True, prev_sign
    return False, 0


def calculate_round_trip_trade_analytics(
    results: pl.DataFrame,
    initial_capital: float | None = None,
) -> dict[str, float]:
    """Calculate closed round-trip trade statistics from backtest results.

    Reconstruct closed round-trip trades from the directional ``signal``,
    ``equity_curve``, and ``cumulative_returns`` columns:
    - A round-trip opens when transitioning from flat (0) to non-zero, using
      pre-entry equity (``equity_curve[open_idx - 1]``, ``last_valid_equity``
      across equity gaps, or pre-cost entry equity from ``initial_capital`` or
      bar-level recovery when no prior valid equity exists, including
      post-warmup entries) so both entry and exit transaction costs are
      included in trade returns.
    - A round-trip closes when returning to flat (0), with holding period
      ``close_idx - open_idx`` bars.
    - On a direction flip (positive to negative or vice versa), the prior
      round-trip closes at the flip bar's post-trade ``equity_curve`` and a
      new round-trip opens immediately at that same post-trade equity.
    - If bankruptcy occurs (``cumulative_returns <= 0.0`` or
      ``equity_curve <= 0.0``) while a trade is open, that trade closes on the
      wipeout bar with return ``-1.0`` and processing stops immediately so
      post-bankruptcy bars are never counted.
    - For ``next_open`` results (when open-phase equity columns
      ``open_pre_trade_equity``, ``open_exit_equity``, and
      ``open_post_trade_equity`` are present), each bar is processed in strict
      chronological order: overnight bankruptcy at ``Open_t``, open-phase
      exits/flips/entries at ``Open_t`` (closing prior positions at
      ``open_exit_equity`` before any new intraday exposure), and post-cost
      open or intraday bankruptcy at ``Close_t`` (closing even a same-bar
      opening position with return ``-1.0`` and holding period
      ``max(idx - open_idx, 1)``).
    - Any open (unclosed) trade still active on the final bar is excluded.

    Args:
        results: Backtest results DataFrame containing ``signal``,
            ``equity_curve``, and ``cumulative_returns`` columns.
        initial_capital: Optional starting capital used for pre-cost entry
            equity recovery whenever no prior valid equity exists (including
            bar-0 and post-warmup entries).

    Returns:
        Dictionary with ``Closed Trades``, ``Win Rate``, ``Profit Factor``,
        ``Average Win``, ``Average Loss``, and
        ``Median Holding Period (Bars)``.

    Raises:
        ValueError: If a non-empty ``results`` DataFrame is missing required
            columns.
    """
    if results.is_empty():
        return _empty_round_trip_trade_analytics()

    required_columns = {"signal", "equity_curve", "cumulative_returns"}
    missing_columns = required_columns - set(results.columns)
    if missing_columns:
        raise ValueError(
            "Round-trip trade analytics require backtest result columns: "
            f"{sorted(missing_columns)}"
        )

    signals = results["signal"].cast(pl.Float64).to_list()
    equities = results["equity_curve"].cast(pl.Float64).to_list()
    cum_returns = results["cumulative_returns"].cast(pl.Float64).to_list()
    strategy_returns = (
        results["strategy_returns"].cast(pl.Float64).to_list()
        if "strategy_returns" in results.columns
        else None
    )
    position_changes = (
        results["position_change"].cast(pl.Float64).to_list()
        if "position_change" in results.columns
        else None
    )
    leg_1_weights = (
        results["leg_1_weight"].cast(pl.Float64).to_list()
        if "leg_1_weight" in results.columns
        else None
    )
    leg_1_weight_changes = (
        results["leg_1_weight_change"].cast(pl.Float64).to_list()
        if "leg_1_weight_change" in results.columns
        else None
    )
    omitted_bankruptcy_flags = (
        results["_omitted_bankruptcy_attribution"].to_list()
        if "_omitted_bankruptcy_attribution" in results.columns
        else None
    )
    omitted_bankruptcy_signals = (
        results["_omitted_bankruptcy_signal"].cast(pl.Float64).to_list()
        if "_omitted_bankruptcy_signal" in results.columns
        else None
    )
    has_next_open_equity = (
        "open_pre_trade_equity" in results.columns
        and "open_exit_equity" in results.columns
        and "open_post_trade_equity" in results.columns
    )
    open_pre_equities = (
        results["open_pre_trade_equity"].cast(pl.Float64).to_list()
        if has_next_open_equity
        else None
    )
    open_exit_equities = (
        results["open_exit_equity"].cast(pl.Float64).to_list()
        if has_next_open_equity
        else None
    )
    open_post_equities = (
        results["open_post_trade_equity"].cast(pl.Float64).to_list()
        if has_next_open_equity
        else None
    )

    open_idx: int | None = None
    open_sign = 0
    entry_equity: float | None = None
    last_valid_equity: float | None = None
    trade_returns: list[float] = []
    holding_periods: list[int] = []

    for idx in range(len(signals)):
        sig_val = _optional_finite_float(signals[idx])
        curr_sign = (
            0 if sig_val is None or sig_val == 0.0 else (1 if sig_val > 0.0 else -1)
        )
        cum_val = _optional_finite_float(cum_returns[idx])
        eq_val = _optional_finite_float(equities[idx])

        if (
            open_pre_equities is not None
            and open_exit_equities is not None
            and open_post_equities is not None
        ):
            open_pre_eq = _optional_finite_float(open_pre_equities[idx])
            open_exit_eq = _optional_finite_float(open_exit_equities[idx])
            open_post_eq = _optional_finite_float(open_post_equities[idx])
            is_omitted_bankruptcy = (
                bool(omitted_bankruptcy_flags[idx])
                if omitted_bankruptcy_flags is not None
                else False
            )
            omitted_sig_val = (
                _optional_finite_float(omitted_bankruptcy_signals[idx])
                if is_omitted_bankruptcy and omitted_bankruptcy_signals is not None
                else None
            )
            close_bankrupt = (cum_val is not None and cum_val <= 0.0) or (
                eq_val is not None and eq_val <= 0.0
            )
            has_known_prev = False
            prev_sign = 0
            if not is_omitted_bankruptcy:
                has_known_prev, prev_sign = _infer_previous_signal_sign(
                    idx,
                    sig_val,
                    position_changes,
                    leg_1_weights,
                    leg_1_weight_changes,
                )

            # 1. Overnight bankruptcy at Open_idx before open-phase trades.
            if open_pre_eq is not None and open_pre_eq <= 0.0:
                if open_idx is not None:
                    trade_returns.append(-1.0)
                    holding_periods.append(max(idx - open_idx, 1))
                elif idx == 0 and (
                    (has_known_prev and prev_sign != 0)
                    or (not has_known_prev and (curr_sign != 0 or open_pre_eq <= 0.0))
                ):
                    trade_returns.append(-1.0)
                    holding_periods.append(1)
                break

            if is_omitted_bankruptcy and omitted_sig_val is None:
                if open_idx is not None:
                    trade_returns.append(-1.0)
                    holding_periods.append(max(idx - open_idx, 1))
                elif idx == 0 and curr_sign != 0:
                    trade_returns.append(-1.0)
                    holding_periods.append(1)
                break

            if is_omitted_bankruptcy and omitted_sig_val is not None:
                target_sign = (
                    0
                    if omitted_sig_val == 0.0
                    else (1 if omitted_sig_val > 0.0 else -1)
                )
            else:
                target_sign = curr_sign

            # 2. Trade execution at Open_idx (entries, exits, and flips).
            if open_idx is None:
                if target_sign != 0:
                    if has_known_prev and prev_sign != 0 and prev_sign != target_sign:
                        # Boundary or post-gap flip from an opposite carried
                        # position: exclude prior exit cost from the new trade.
                        if open_exit_eq is not None and open_exit_eq <= 0.0:
                            if idx == 0:
                                trade_returns.append(-1.0)
                                holding_periods.append(1)
                            break
                        open_idx = idx
                        open_sign = target_sign
                        if open_exit_eq is not None and open_exit_eq > 0.0:
                            entry_equity = open_exit_eq
                        elif open_pre_eq is not None and open_pre_eq > 0.0:
                            entry_equity = open_pre_eq
                        else:
                            entry_equity = _resolve_initial_bar_entry_equity(
                                equities,
                                cum_returns,
                                strategy_returns,
                                initial_capital,
                                open_idx=idx,
                            )
                    elif idx == 0 and has_known_prev and prev_sign == target_sign:
                        # Carried-in hold on bar 0: anchor to pre-bar-0
                        # capital so bar-0 overnight PnL is preserved.
                        open_idx = idx
                        open_sign = target_sign
                        resolved_initial = _resolve_initial_bar_entry_equity(
                            equities,
                            cum_returns,
                            strategy_returns,
                            initial_capital,
                            open_idx=idx,
                        )
                        if resolved_initial is not None and resolved_initial > 0.0:
                            entry_equity = resolved_initial
                        elif open_pre_eq is not None and open_pre_eq > 0.0:
                            entry_equity = open_pre_eq
                        else:
                            entry_equity = last_valid_equity
                    else:
                        open_idx = idx
                        open_sign = target_sign
                        if open_pre_eq is not None and open_pre_eq > 0.0:
                            entry_equity = open_pre_eq
                        elif last_valid_equity is not None:
                            entry_equity = last_valid_equity
                        else:
                            entry_equity = _resolve_initial_bar_entry_equity(
                                equities,
                                cum_returns,
                                strategy_returns,
                                initial_capital,
                                open_idx=idx,
                            )
            elif target_sign == 0:
                close_eq = open_post_eq if open_post_eq is not None else open_exit_eq
                if (close_eq is not None and close_eq <= 0.0) or close_bankrupt:
                    trade_returns.append(-1.0)
                    holding_periods.append(max(idx - open_idx, 1))
                    break
                if (
                    entry_equity is not None
                    and entry_equity > 0.0
                    and close_eq is not None
                ):
                    trade_returns.append(close_eq / entry_equity - 1.0)
                    holding_periods.append(idx - open_idx)
                open_idx = None
                open_sign = 0
                entry_equity = None
            elif target_sign != open_sign:
                if open_exit_eq is not None and open_exit_eq <= 0.0:
                    trade_returns.append(-1.0)
                    holding_periods.append(max(idx - open_idx, 1))
                    break
                if (
                    entry_equity is not None
                    and entry_equity > 0.0
                    and open_exit_eq is not None
                ):
                    trade_returns.append(open_exit_eq / entry_equity - 1.0)
                    holding_periods.append(idx - open_idx)
                open_idx = idx
                open_sign = target_sign
                entry_equity = (
                    open_exit_eq
                    if open_exit_eq is not None and open_exit_eq > 0.0
                    else None
                )
            elif has_known_prev and prev_sign != target_sign:
                # Sparse gap omitted an intervening transition so this bar's
                # executed flip or re-entry lands back on open_sign.
                close_eq = open_exit_eq if prev_sign != 0 else open_pre_eq
                if close_eq is not None and close_eq <= 0.0:
                    trade_returns.append(-1.0)
                    holding_periods.append(max(idx - open_idx, 1))
                    break
                if (
                    entry_equity is not None
                    and entry_equity > 0.0
                    and close_eq is not None
                ):
                    trade_returns.append(close_eq / entry_equity - 1.0)
                    holding_periods.append(idx - open_idx)
                open_idx = idx
                open_sign = target_sign
                entry_equity = (
                    close_eq if close_eq is not None and close_eq > 0.0 else None
                )

            # 3. Post-cost open or intraday bankruptcy at Close_idx.
            post_open_bankrupt = open_post_eq is not None and open_post_eq <= 0.0
            if post_open_bankrupt or close_bankrupt or is_omitted_bankruptcy:
                if open_idx is not None:
                    trade_returns.append(-1.0)
                    holding_periods.append(max(idx - open_idx, 1))
                elif idx == 0 and has_known_prev and prev_sign != 0:
                    trade_returns.append(-1.0)
                    holding_periods.append(1)
                break

            if eq_val is not None and eq_val > 0.0:
                last_valid_equity = eq_val
            continue

        is_bankrupt = (cum_val is not None and cum_val <= 0.0) or (
            eq_val is not None and eq_val <= 0.0
        )

        if is_bankrupt:
            if open_idx is not None:
                trade_returns.append(-1.0)
                holding_periods.append(idx - open_idx)
            break

        has_known_prev, prev_sign = _infer_previous_signal_sign(
            idx,
            sig_val,
            position_changes,
            leg_1_weights,
            leg_1_weight_changes,
        )

        if open_idx is None:
            if curr_sign != 0:
                open_idx = idx
                open_sign = curr_sign
                prev_eq = _optional_finite_float(equities[idx - 1]) if idx > 0 else None
                if prev_eq is not None and prev_eq > 0.0:
                    entry_equity = prev_eq
                elif last_valid_equity is not None:
                    entry_equity = last_valid_equity
                else:
                    entry_equity = _resolve_initial_bar_entry_equity(
                        equities,
                        cum_returns,
                        strategy_returns,
                        initial_capital,
                        open_idx=idx,
                    )
        elif curr_sign == 0:
            if entry_equity is not None and entry_equity > 0.0 and eq_val is not None:
                trade_returns.append(eq_val / entry_equity - 1.0)
                holding_periods.append(idx - open_idx)
            open_idx = None
            open_sign = 0
            entry_equity = None
        elif curr_sign != open_sign:
            if entry_equity is not None and entry_equity > 0.0 and eq_val is not None:
                trade_returns.append(eq_val / entry_equity - 1.0)
                holding_periods.append(idx - open_idx)
            open_idx = idx
            open_sign = curr_sign
            entry_equity = eq_val if eq_val is not None and eq_val > 0.0 else None
        elif has_known_prev and prev_sign != curr_sign:
            close_eq = (
                eq_val
                if prev_sign != 0
                else (
                    _optional_finite_float(equities[idx - 1])
                    if idx > 0
                    else last_valid_equity
                )
            )
            if entry_equity is not None and entry_equity > 0.0 and close_eq is not None:
                trade_returns.append(close_eq / entry_equity - 1.0)
                holding_periods.append(idx - open_idx)
            open_idx = idx
            open_sign = curr_sign
            entry_equity = close_eq if close_eq is not None and close_eq > 0.0 else None

        if eq_val is not None and eq_val > 0.0:
            last_valid_equity = eq_val

    n_closed = len(trade_returns)
    if n_closed == 0:
        return _empty_round_trip_trade_analytics()

    wins = [ret for ret in trade_returns if ret > 0.0]
    losses = [ret for ret in trade_returns if ret < 0.0]
    winning_sum = sum(wins)
    losing_sum = sum(losses)

    if losing_sum < 0.0:
        profit_factor = winning_sum / abs(losing_sum)
    elif winning_sum > 0.0:
        profit_factor = float("inf")
    else:
        profit_factor = float("nan")

    return {
        "Closed Trades": float(n_closed),
        "Win Rate": len(wins) / n_closed,
        "Profit Factor": profit_factor,
        "Average Win": (winning_sum / len(wins)) if wins else float("nan"),
        "Average Loss": (losing_sum / len(losses)) if losses else float("nan"),
        "Median Holding Period (Bars)": float(statistics.median(holding_periods)),
    }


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
    if row.get("decision_z_score") is not None or row.get("z_score") is not None:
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
    if not math.isfinite(returns_std) or math.isclose(
        returns_std, 0.0, abs_tol=_METRIC_DENOM_EPS
    ):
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
    if not math.isfinite(downside_deviation) or math.isclose(
        downside_deviation, 0.0, abs_tol=_METRIC_DENOM_EPS
    ):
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
        or math.isclose(max_drawdown, 0.0, abs_tol=_METRIC_DENOM_EPS)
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
    enriched = results.with_columns(
        [
            gross_growth.cum_prod().alias("gross_cumulative_returns"),
            net_growth.cum_prod().alias("cumulative_returns"),
            (initial_capital * net_growth.cum_prod()).alias("equity_curve"),
            pl.col("transaction_costs").cum_sum().alias("cumulative_transaction_costs"),
        ]
    )
    if (
        "open_pre_trade_returns" in enriched.columns
        and "open_exit_returns" in enriched.columns
        and "open_post_trade_returns" in enriched.columns
    ):
        prev_equity = (
            pl.col("cumulative_returns")
            .cast(pl.Float64)
            .forward_fill()
            .shift(1, fill_value=1.0)
            .fill_null(1.0)
            * initial_capital
        )
        enriched = enriched.with_columns(
            [
                (
                    prev_equity
                    * (1.0 + pl.col("open_pre_trade_returns").cast(pl.Float64)).clip(
                        lower_bound=0.0
                    )
                ).alias("open_pre_trade_equity"),
                (
                    prev_equity
                    * (1.0 + pl.col("open_exit_returns").cast(pl.Float64)).clip(
                        lower_bound=0.0
                    )
                ).alias("open_exit_equity"),
                (
                    prev_equity
                    * (1.0 + pl.col("open_post_trade_returns").cast(pl.Float64)).clip(
                        lower_bound=0.0
                    )
                ).alias("open_post_trade_equity"),
            ]
        )
    return enriched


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
            "open_pre_trade_returns",
            "open_exit_returns",
            "open_post_trade_returns",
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
        execution_price: str = DEFAULT_EXECUTION_PRICE,
    ) -> None:
        if not math.isfinite(initial_capital) or initial_capital <= 0:
            raise ValueError("initial_capital must be finite and greater than 0")
        if not math.isfinite(transaction_cost_bps) or transaction_cost_bps < 0:
            raise ValueError("transaction_cost_bps must be finite and non-negative")
        if not math.isfinite(slippage_bps) or slippage_bps < 0:
            raise ValueError("slippage_bps must be finite and non-negative")
        validate_execution_price(execution_price)

        self.data = data
        self.strategy = strategy
        self.initial_capital = initial_capital
        self.transaction_cost_bps = transaction_cost_bps
        self.slippage_bps = slippage_bps
        self.execution_price = execution_price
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

        if self.execution_price == "next_open":
            _validate_positive_finite_price_column(self.data, "Open")
            _validate_positive_finite_price_column(self.data, "Close")
            open_prices = self.data["Open"].cast(pl.Float64)
            overnight_returns = (open_prices - prev_close) / prev_close
            intraday_returns = (close - open_prices) / open_prices
            raw_signals = signals["signal"].cast(pl.Float64).to_list()
            raw_pos_changes = signals["position_change"].cast(pl.Float64).to_list()
            accounting = simulate_single_asset_next_open_positions(
                raw_signals,
                raw_pos_changes,
                overnight_returns.to_list(),
                intraday_returns.to_list(),
                cost_rate,
                close_returns=asset_returns.to_list(),
                freeze_post_bankruptcy=freeze_post_bankruptcy,
            )
            executed_signals = [0.0, *raw_signals[:-1]] if raw_signals else []
            executed_pos_changes: list[float | None] = (
                [0.0, *raw_pos_changes[:-1]] if raw_pos_changes else []
            )
            seen_initial_single = False
            prev_exec_sig = 0.0
            for exec_idx in range(1, len(executed_signals)):
                sig_val = _parse_finite_optional(executed_signals[exec_idx])
                chg_val = _parse_finite_optional(executed_pos_changes[exec_idx])
                is_init_single = not seen_initial_single and sig_val is not None
                if is_init_single:
                    seen_initial_single = True
                if (
                    sig_val is not None
                    and sig_val != 0.0
                    and (
                        (is_init_single and (chg_val is None or chg_val == 0.0))
                        or (
                            executed_pos_changes[exec_idx] is None
                            and prev_exec_sig == 0.0
                        )
                    )
                ):
                    executed_pos_changes[exec_idx] = sig_val
                prev_exec_sig = 0.0 if sig_val is None else sig_val
            portfolio = signals.with_columns(
                [
                    open_prices.alias("Open"),
                    open_prices.alias("execution_fill_price"),
                    pl.Series("signal", executed_signals, dtype=pl.Float64),
                    pl.Series(
                        "position_change", executed_pos_changes, dtype=pl.Float64
                    ),
                    asset_returns.cast(pl.Float64).alias("asset_returns"),
                    overnight_returns.cast(pl.Float64).alias("overnight_returns"),
                    intraday_returns.cast(pl.Float64).alias("intraday_returns"),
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
                    pl.Series(
                        "open_pre_trade_returns",
                        accounting.open_pre_trade_returns,
                        dtype=pl.Float64,
                    ),
                    pl.Series(
                        "open_exit_returns",
                        accounting.open_exit_returns,
                        dtype=pl.Float64,
                    ),
                    pl.Series(
                        "open_post_trade_returns",
                        accounting.open_post_trade_returns,
                        dtype=pl.Float64,
                    ),
                ]
            )
            return self._add_cumulative_returns(
                portfolio, freeze_post_bankruptcy=freeze_post_bankruptcy
            )

        if _can_use_vectorised_long_only(signals, asset_returns, cost_rate):
            portfolio = _calculate_vectorised_long_only_portfolio(
                signals, asset_returns, cost_rate
            )
            return self._add_cumulative_returns(
                portfolio, freeze_post_bankruptcy=freeze_post_bankruptcy
            )

        accounting = simulate_single_asset_positions(
            signals["signal"].cast(pl.Float64).to_list(),
            signals["position_change"].cast(pl.Float64).to_list(),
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

        if self.execution_price == "next_open":
            _validate_positive_finite_price_column(self.data, "Open_1")
            _validate_positive_finite_price_column(self.data, "Open_2")
            _validate_positive_finite_price_column(self.data, "Close_1")
            _validate_positive_finite_price_column(self.data, "Close_2")
            open_1 = self.data["Open_1"].cast(pl.Float64)
            open_2 = self.data["Open_2"].cast(pl.Float64)
            overnight_1_returns = (open_1 - prev_close_1) / prev_close_1
            overnight_2_returns = (open_2 - prev_close_2) / prev_close_2
            intraday_1_returns = (close_1 - open_1) / open_1
            intraday_2_returns = (close_2 - open_2) / open_2
            raw_signals = signals["signal"].cast(pl.Float64).to_list()
            raw_pos_changes = signals["position_change"].cast(pl.Float64).to_list()
            raw_w1 = signals["leg_1_weight"].cast(pl.Float64).to_list()
            raw_w2 = signals["leg_2_weight"].cast(pl.Float64).to_list()
            raw_dw1 = signals["leg_1_weight_change"].cast(pl.Float64).to_list()
            raw_dw2 = signals["leg_2_weight_change"].cast(pl.Float64).to_list()
            accounting = simulate_pairs_next_open_positions(
                raw_w1,
                raw_w2,
                raw_dw1,
                raw_dw2,
                overnight_1_returns.to_list(),
                overnight_2_returns.to_list(),
                intraday_1_returns.to_list(),
                intraday_2_returns.to_list(),
                cost_rate,
                close_1_returns=asset_1_returns.to_list(),
                close_2_returns=asset_2_returns.to_list(),
                freeze_post_bankruptcy=freeze_post_bankruptcy,
            )
            executed_signals = [0.0, *raw_signals[:-1]] if raw_signals else []
            executed_pos_changes: list[float | None] = (
                [0.0, *raw_pos_changes[:-1]] if raw_pos_changes else []
            )
            executed_w1 = [0.0, *raw_w1[:-1]] if raw_w1 else []
            executed_w2 = [0.0, *raw_w2[:-1]] if raw_w2 else []
            executed_dw1: list[float | None] = [0.0, *raw_dw1[:-1]] if raw_dw1 else []
            executed_dw2: list[float | None] = [0.0, *raw_dw2[:-1]] if raw_dw2 else []
            seen_initial_pairs = False
            prev_exec_w1 = 0.0
            prev_exec_w2 = 0.0
            for exec_idx in range(1, len(executed_w1)):
                w1_val = _parse_finite_optional(executed_w1[exec_idx])
                w2_val = _parse_finite_optional(executed_w2[exec_idx])
                dw1_val = _parse_finite_optional(executed_dw1[exec_idx])
                dw2_val = _parse_finite_optional(executed_dw2[exec_idx])
                has_both_legs = w1_val is not None and w2_val is not None
                is_init_pairs = not seen_initial_pairs and has_both_legs
                if is_init_pairs:
                    seen_initial_pairs = True
                if has_both_legs and (w1_val != 0.0 or w2_val != 0.0):
                    missing_leg_chg = (
                        executed_dw1[exec_idx] is None or executed_dw2[exec_idx] is None
                    )
                    zero_init_chg = (dw1_val is None or dw1_val == 0.0) and (
                        dw2_val is None or dw2_val == 0.0
                    )
                    if (is_init_pairs and zero_init_chg) or (
                        missing_leg_chg and prev_exec_w1 == 0.0 and prev_exec_w2 == 0.0
                    ):
                        executed_dw1[exec_idx] = w1_val
                        executed_dw2[exec_idx] = w2_val
                        sig_val = _parse_finite_optional(executed_signals[exec_idx])
                        pos_val = _parse_finite_optional(executed_pos_changes[exec_idx])
                        if (
                            sig_val is not None
                            and sig_val != 0.0
                            and (pos_val is None or pos_val == 0.0)
                        ):
                            executed_pos_changes[exec_idx] = sig_val
                if has_both_legs:
                    assert w1_val is not None and w2_val is not None
                    prev_exec_w1 = w1_val
                    prev_exec_w2 = w2_val
                else:
                    prev_exec_w1 = 0.0
                    prev_exec_w2 = 0.0
            pairs_open_columns: list[pl.Expr | pl.Series] = [
                open_1.alias("Open_1"),
                open_2.alias("Open_2"),
                open_1.alias("execution_fill_price_1"),
                open_2.alias("execution_fill_price_2"),
                pl.Series("signal", executed_signals, dtype=pl.Float64),
                pl.Series("position_change", executed_pos_changes, dtype=pl.Float64),
                pl.Series("leg_1_weight", executed_w1, dtype=pl.Float64),
                pl.Series("leg_2_weight", executed_w2, dtype=pl.Float64),
                pl.Series("leg_1_weight_change", executed_dw1, dtype=pl.Float64),
                pl.Series("leg_2_weight_change", executed_dw2, dtype=pl.Float64),
                asset_1_returns.cast(pl.Float64).alias("asset_1_returns"),
                asset_2_returns.cast(pl.Float64).alias("asset_2_returns"),
                overnight_1_returns.cast(pl.Float64).alias("overnight_1_returns"),
                overnight_2_returns.cast(pl.Float64).alias("overnight_2_returns"),
                intraday_1_returns.cast(pl.Float64).alias("intraday_1_returns"),
                intraday_2_returns.cast(pl.Float64).alias("intraday_2_returns"),
            ]
            if "z_score" in signals.columns:
                pairs_open_columns.append(
                    pl.col("z_score")
                    .cast(pl.Float64)
                    .shift(1)
                    .alias("decision_z_score")
                )
            portfolio = signals.with_columns(pairs_open_columns).with_columns(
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
                    pl.Series(
                        "open_pre_trade_returns",
                        accounting.open_pre_trade_returns,
                        dtype=pl.Float64,
                    ),
                    pl.Series(
                        "open_exit_returns",
                        accounting.open_exit_returns,
                        dtype=pl.Float64,
                    ),
                    pl.Series(
                        "open_post_trade_returns",
                        accounting.open_post_trade_returns,
                        dtype=pl.Float64,
                    ),
                ]
            )
            return self._add_cumulative_returns(
                portfolio, freeze_post_bankruptcy=freeze_post_bankruptcy
            )

        accounting = simulate_pairs_positions(
            signals["leg_1_weight"].cast(pl.Float64).to_list(),
            signals["leg_2_weight"].cast(pl.Float64).to_list(),
            signals["leg_1_weight_change"].cast(pl.Float64).to_list(),
            signals["leg_2_weight_change"].cast(pl.Float64).to_list(),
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

        raw_cum = self.results["cumulative_returns"].cast(pl.Float64)
        raw_gross_cum = self.results["gross_cumulative_returns"].cast(pl.Float64)
        has_bankruptcy = (raw_cum <= 0.0).fill_null(False).any()
        last_cum = raw_cum.tail(1).item()
        if has_bankruptcy:
            total_return = -1.0
        elif last_cum is None:
            total_return = float("nan")
        else:
            total_return = float(last_cum) - 1.0
        last_gross_cum = raw_gross_cum.tail(1).item()
        gross_total_return = (
            float("nan") if last_gross_cum is None else float(last_gross_cum) - 1.0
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
        raw_max_drawdown = drawdowns.cast(pl.Float64).min()
        max_drawdown = (
            0.0 if raw_max_drawdown is None else float(cast(float, raw_max_drawdown))
        )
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

    def get_trade_analytics(self) -> dict[str, float] | None:
        """Calculate closed round-trip trade analytics for the completed run.

        Delegates to ``calculate_round_trip_trade_analytics`` using the
        backtester's ``initial_capital`` so bar-0 entries include entry costs.
        Open trades active at the final bar are excluded.

        Returns:
            Dictionary of round-trip trade statistics, or None if the backtest
            has not been run yet or produced empty results.
        """
        if self.results is None or self.results.is_empty():
            return None

        return calculate_round_trip_trade_analytics(
            self.results, initial_capital=self.initial_capital
        )

    def get_optimisation_metrics(
        self,
        risk_free_return_rate_annual: float = 0.0,
        include_initial_period: bool = False,
        *,
        optimisation_metric: str = DEFAULT_OPTIMISATION_METRIC,
        include_trade_events: bool = False,
    ) -> dict[str, float] | None:
        """Calculate lightweight ranking metrics for candidate optimisation.

        Matches ``get_performance_metrics`` on ``Total Return``,
        ``Sharpe Ratio``, ``Sortino Ratio``, ``Calmar Ratio``, and optionally
        ``Trade Events`` (including bankruptcy invalidation) with minimal
        overhead.

        Args:
            risk_free_return_rate_annual: Annualised risk-free return rate.
            include_initial_period: Whether row 0 represents a full return
                period rather than a cold-start row.
            optimisation_metric: Primary objective metric name to compute.
            include_trade_events: Whether to compute and include
                ``Trade Events`` over alive bars.

        Returns:
            A dictionary with ``Total Return``, ``Sharpe Ratio``, the
            requested ``optimisation_metric`` when distinct, and
            ``Trade Events`` when requested, or None if the backtest has not
            been run yet or produced empty results.
        """
        validate_optimisation_options(optimisation_metric)
        if self.results is None or self.results.is_empty():
            return None

        cumulative_returns = (
            self.results["cumulative_returns"]
            .cast(pl.Float64)
            .fill_null(float("nan"))
            .to_numpy()
            .astype(np.float64, copy=False)
        )
        strategy_returns = (
            self.results["strategy_returns"]
            .cast(pl.Float64)
            .fill_null(float("nan"))
            .to_numpy()
            .astype(np.float64, copy=False)
        )
        trade_events: float | None = None
        if include_trade_events:
            prior_alive = self.results.select(
                _prior_alive_expr().alias("_prior_alive")
            )["_prior_alive"]
            alive_results = (
                self.results if prior_alive.all() else self.results.filter(prior_alive)
            )
            trade_events = float(
                alive_results.filter(pl.col("trade_turnover") > 0).height
            )
        return score_optimisation_returns(
            strategy_returns,
            cumulative_returns=cumulative_returns,
            risk_free_return_rate_annual=risk_free_return_rate_annual,
            include_initial_period=include_initial_period,
            optimisation_metric=optimisation_metric,
            trade_events=trade_events,
        )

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
        if self.execution_price != DEFAULT_EXECUTION_PRICE:
            strategy_params["execution_price"] = self.execution_price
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
