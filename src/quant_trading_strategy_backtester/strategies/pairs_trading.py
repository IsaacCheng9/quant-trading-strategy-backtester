"""Implement a pairs trading strategy for two correlated financial assets."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import polars as pl

from quant_trading_strategy_backtester.strategies.base import BaseStrategy
from quant_trading_strategy_backtester.strategy_params import (
    validate_strategy_params,
)

# Relative variance tolerance for guarding floating-point cancellation on
# collinear or constant-spread series.
_SPREAD_VARIANCE_REL_TOL = 1e-13


@dataclass(frozen=True)
class PairsIndicatorCache:
    """Store strictly causal rolling OLS pair statistics for grid search.

    Attributes:
        n_rows: Number of rows in the source pair DataFrame.
        close_1: Float64 Close_1 values with nulls replaced by 0.0.
        close_2: Float64 Close_2 values with nulls replaced by 0.0.
        window_stats: Mapping from window size to ``(hedge_ratios, z_scores,
            row_valid)`` lists where ``row_valid`` guarantees finite positive
            prices, positive beta, positive spread std, finite z-score, and
            positive finite gross notional.
    """

    n_rows: int
    close_1: list[float]
    close_2: list[float]
    window_stats: dict[int, tuple[list[float], list[float], list[bool]]]


class PairsTradingStrategy(BaseStrategy):
    """Implement an OLS hedge-ratio-weighted pairs trading strategy.

    This strategy estimates a positive rolling OLS hedge ratio, calculates the
    hedge-ratio-adjusted spread, and uses spread z-scores to enter, exit, or
    flip positions while locking leg weights at entry or flip. Raw OLS
    hedge-ratio weights are generally not dollar-neutral because leg notionals
    depend on ``Close_1`` versus ``hedge_ratio * Close_2``; set
    ``max_net_exposure`` in ``params`` (for example ``0.0`` for dollar-neutral
    sizing) to cap entry net exposure while keeping gross exposure at 1.0.

    Attributes:
        params: A dictionary containing the strategy parameters.
        window: Rolling lookback window for hedge ratio and spread statistics.
        entry_z_score: Z-score threshold for entering or flipping a trade.
        exit_z_score: Z-score threshold for exiting an open trade.
        max_net_exposure: Optional cap in [0.0, 1.0] on absolute net exposure
            at entry or flip, or None for uncapped OLS hedge-ratio weights.
    """

    def __init__(self, params: dict[str, Any]):
        validate_strategy_params("Pairs Trading", params)
        super().__init__(params)
        # Lookback period for the rolling hedge ratio and spread statistics.
        self.window = int(params["window"])
        # Z-score threshold for entering or flipping a trade.
        self.entry_z_score = float(params["entry_z_score"])
        # Z-score threshold for exiting an open trade.
        self.exit_z_score = float(params["exit_z_score"])
        # Optional cap on |leg_1_weight + leg_2_weight| at entry or flip.
        raw_max_net_exposure = params.get("max_net_exposure")
        self.max_net_exposure: float | None = (
            None if raw_max_net_exposure is None else float(raw_max_net_exposure)
        )

    def generate_signals(
        self,
        data: pl.DataFrame,
        initial_state: tuple[float, float, float] | None = None,
        state_start_index: int = 0,
    ) -> pl.DataFrame:
        """Generate trading signals based on the pairs trading strategy.

        Calculates the rolling OLS hedge ratio and spread between two assets,
        computes the window-consistent spread mean, sample standard deviation,
        and z-score using the current window's hedge ratio across the lookback
        window, and generates stateful signals and entry-locked leg weights
        using the entry and exit thresholds.

        Trading Logic:
            - Requires a finite positive rolling hedge ratio and positive
              spread standard deviation; invalid rows exit to flat.
            - Flat to short (-1) when z-score > entry_z_score; flat to long
              (1) when z-score < -entry_z_score.
            - Long flips to short (-1) when z-score > entry_z_score and exits
              to flat (0) when z-score >= -exit_z_score.
            - Short flips to long (1) when z-score < -entry_z_score and exits
              to flat (0) when z-score <= exit_z_score.
            - Leg weights are normalised by gross notional on entry or flip
              and held constant until the signal changes. When
              ``max_net_exposure`` is set, entry leg weights are clamped so
              ``|leg_1_weight + leg_2_weight| <= max_net_exposure`` while
              preserving leg signs and gross exposure of 1.0.

        Args:
            data: A DataFrame containing the price data. Must have 'Close_1'
                and 'Close_2' columns representing the closing prices of the
                two assets.
            initial_state: Optional tuple ``(signal, leg_1_weight,
                leg_2_weight)`` seeded immediately before
                ``state_start_index`` so walk-forward folds inherit actual
                prior portfolio state and locked leg weights.
            state_start_index: Zero-based row index at which ``initial_state``
                is seeded into the stateful signal machine.

        Returns:
            A DataFrame containing the generated trading signals.
            Columns include:
            - 'hedge_ratio': The rolling OLS beta of asset 1 against asset 2.
            - 'spread': The hedge-ratio-adjusted spread between the two assets.
            - 'spread_mean': The lookback mean of the spread evaluated using
              the current window's 'hedge_ratio'.
            - 'spread_std': The lookback sample standard deviation (ddof=1) of
              the spread evaluated using the current window's 'hedge_ratio'.
            - 'z_score': The standardised score of the spread.
            - 'signal': The trading signal (-1, 0, or 1).
            - 'leg_1_weight' and 'leg_2_weight': The entry-locked normalised
              position weights for each leg.
            - 'leg_1_weight_change' and 'leg_2_weight_change': Period changes
              in each leg weight from a flat or seeded starting position.
            - 'position_change': The change in signal from the previous period.

        Raises:
            ValueError: If required columns are missing, ``state_start_index``
                is negative, or ``initial_state`` contains non-finite values.
        """
        if state_start_index < 0:
            raise ValueError("state_start_index must be non-negative")
        seed_state: tuple[float, float, float] | None = None
        if initial_state is not None:
            init_sig, init_w1, init_w2 = initial_state
            if not (
                math.isfinite(init_sig)
                and math.isfinite(init_w1)
                and math.isfinite(init_w2)
            ):
                raise ValueError("initial_state values must be finite")
            seed_state = (float(init_sig), float(init_w1), float(init_w2))

        if data.is_empty():
            return pl.DataFrame(
                schema=[
                    ("Date", pl.Date),
                    ("Close_1", pl.Float64),
                    ("Close_2", pl.Float64),
                    ("hedge_ratio", pl.Float64),
                    ("spread", pl.Float64),
                    ("spread_mean", pl.Float64),
                    ("spread_std", pl.Float64),
                    ("z_score", pl.Float64),
                    ("signal", pl.Float64),
                    ("leg_1_weight", pl.Float64),
                    ("leg_2_weight", pl.Float64),
                    ("leg_1_weight_change", pl.Float64),
                    ("leg_2_weight_change", pl.Float64),
                    ("position_change", pl.Float64),
                ]
            )
        if "Close_1" not in data.columns or "Close_2" not in data.columns:
            raise ValueError("Data must contain 'Close_1' and 'Close_2' columns")

        indicators: pl.DataFrame = self._with_window_indicators(
            data.select(
                [
                    pl.col("Date"),
                    pl.col("Close_1").cast(pl.Float64),
                    pl.col("Close_2").cast(pl.Float64),
                ]
            ).lazy(),
            self.window,
        ).collect()

        signal_values, leg_1_weights, leg_2_weights = self._generate_stateful_signals(
            indicators,
            initial_state=seed_state,
            state_start_index=state_start_index,
        )
        seed_sig = seed_state[0] if seed_state is not None else None
        seed_w1 = seed_state[1] if seed_state is not None else None
        seed_w2 = seed_state[2] if seed_state is not None else None
        position_changes = self._calculate_changes(
            signal_values,
            seed_value=seed_sig,
            state_start_index=state_start_index,
        )
        leg_1_weight_changes = self._calculate_changes(
            leg_1_weights,
            seed_value=seed_w1,
            state_start_index=state_start_index,
        )
        leg_2_weight_changes = self._calculate_changes(
            leg_2_weights,
            seed_value=seed_w2,
            state_start_index=state_start_index,
        )

        return indicators.with_columns(
            [
                pl.Series("signal", signal_values, dtype=pl.Float64),
                pl.Series("leg_1_weight", leg_1_weights, dtype=pl.Float64),
                pl.Series("leg_2_weight", leg_2_weights, dtype=pl.Float64),
                pl.Series(
                    "leg_1_weight_change",
                    leg_1_weight_changes,
                    dtype=pl.Float64,
                ),
                pl.Series(
                    "leg_2_weight_change",
                    leg_2_weight_changes,
                    dtype=pl.Float64,
                ),
                pl.Series("position_change", position_changes, dtype=pl.Float64),
            ]
        )

    @staticmethod
    def _with_window_indicators(
        lf: pl.LazyFrame,
        window: int,
        *,
        include_row_valid: bool = False,
    ) -> pl.LazyFrame:
        """Attach rolling OLS hedge ratio, spread stats, and z-score columns.

        Args:
            lf: LazyFrame containing ``Close_1`` and ``Close_2`` columns.
            window: Rolling lookback window size.
            include_row_valid: When True, also attach a ``_row_valid`` boolean
                column checking positive finite prices, positive beta, positive
                spread std, finite z-score, and positive finite gross notional.

        Returns:
            LazyFrame with indicator columns attached and temporary moment
            columns dropped.
        """
        prices_are_valid = (
            pl.col("Close_1").is_not_null()
            & pl.col("Close_1").is_finite()
            & (pl.col("Close_1") > 0)
            & pl.col("Close_2").is_not_null()
            & pl.col("Close_2").is_finite()
            & (pl.col("Close_2") > 0)
        )
        hedge_ratio_is_valid = (
            pl.col("hedge_ratio").is_not_null()
            & pl.col("hedge_ratio").is_finite()
            & (pl.col("hedge_ratio") > 0)
        )
        valid_spread_band = (
            prices_are_valid
            & hedge_ratio_is_valid
            & pl.col("spread").is_not_null()
            & pl.col("spread").is_finite()
            & pl.col("spread_mean").is_not_null()
            & pl.col("spread_mean").is_finite()
            & pl.col("spread_std").is_not_null()
            & pl.col("spread_std").is_finite()
            & (pl.col("spread_std") > 0)
        )

        # Estimate rolling moments (ddof=1) for OLS beta and spread stats.
        plan = (
            lf.with_columns(
                [
                    pl.col("Close_1")
                    .rolling_mean(window_size=window, min_samples=window)
                    .alias("close_1_mean"),
                    pl.col("Close_2")
                    .rolling_mean(window_size=window, min_samples=window)
                    .alias("close_2_mean"),
                    pl.col("Close_1")
                    .rolling_var(window_size=window, min_samples=window)
                    .alias("close_1_variance"),
                    pl.col("Close_2")
                    .rolling_var(window_size=window, min_samples=window)
                    .alias("close_2_variance"),
                    pl.rolling_cov(
                        "Close_1",
                        "Close_2",
                        window_size=window,
                        min_samples=window,
                    ).alias("close_covariance"),
                ]
            )
            .with_columns(
                [
                    pl.when(
                        pl.col("close_2_variance").is_not_null()
                        & pl.col("close_2_variance").is_finite()
                        & (pl.col("close_2_variance") > 0)
                        & pl.col("close_covariance").is_not_null()
                        & pl.col("close_covariance").is_finite()
                    )
                    .then(pl.col("close_covariance") / pl.col("close_2_variance"))
                    .otherwise(None)
                    .alias("hedge_ratio")
                ]
            )
            # Evaluate spread and its lookback mean/variance with beta_t.
            .with_columns(
                [
                    (
                        pl.col("Close_1") - pl.col("hedge_ratio") * pl.col("Close_2")
                    ).alias("spread"),
                    pl.when(
                        pl.col("hedge_ratio").is_not_null()
                        & pl.col("hedge_ratio").is_finite()
                    )
                    .then(
                        pl.col("close_1_mean")
                        - pl.col("hedge_ratio") * pl.col("close_2_mean")
                    )
                    .otherwise(None)
                    .alias("spread_mean"),
                    pl.when(
                        pl.col("hedge_ratio").is_not_null()
                        & pl.col("hedge_ratio").is_finite()
                    )
                    .then(
                        pl.col("close_1_variance")
                        - 2.0 * pl.col("hedge_ratio") * pl.col("close_covariance")
                        + pl.col("hedge_ratio").pow(2) * pl.col("close_2_variance")
                    )
                    .otherwise(None)
                    .alias("spread_variance"),
                ]
            )
            # Clamp near-zero residual variance to 0.0 to avoid rounding noise.
            .with_columns(
                [
                    pl.when(
                        pl.col("spread_variance").is_null()
                        | ~pl.col("spread_variance").is_finite()
                        | pl.col("close_1_variance").is_null()
                        | ~pl.col("close_1_variance").is_finite()
                        | pl.col("close_1_mean").is_null()
                        | ~pl.col("close_1_mean").is_finite()
                        | pl.col("close_2_mean").is_null()
                        | ~pl.col("close_2_mean").is_finite()
                    )
                    .then(None)
                    .when(
                        pl.col("spread_variance")
                        <= _SPREAD_VARIANCE_REL_TOL
                        * (
                            pl.col("close_1_variance")
                            + pl.col("close_1_mean").pow(2)
                            + (
                                pl.col("hedge_ratio")
                                * pl.col("close_1_mean")
                                * pl.col("close_2_mean")
                            ).abs()
                        )
                    )
                    .then(0.0)
                    .otherwise(pl.col("spread_variance").sqrt())
                    .alias("spread_std")
                ]
            )
            # Calculate z-score, guarding zero std and non-positive beta.
            .with_columns(
                [
                    pl.when(valid_spread_band)
                    .then(
                        (pl.col("spread") - pl.col("spread_mean"))
                        / pl.col("spread_std")
                    )
                    .otherwise(0.0)
                    .alias("z_score")
                ]
            )
        )
        if include_row_valid:
            gross_notional = (
                pl.col("Close_1").abs()
                + (pl.col("hedge_ratio") * pl.col("Close_2")).abs()
            )
            plan = plan.with_columns(
                [
                    (
                        valid_spread_band
                        & pl.col("z_score").is_not_null()
                        & pl.col("z_score").is_finite()
                        & gross_notional.is_not_null()
                        & gross_notional.is_finite()
                        & (gross_notional > 0.0)
                    ).alias("_row_valid")
                ]
            )
        return plan.drop(
            [
                "close_1_mean",
                "close_2_mean",
                "close_1_variance",
                "close_2_variance",
                "close_covariance",
                "spread_variance",
            ]
        )

    @classmethod
    def precompute_indicators(
        cls,
        data: pl.DataFrame,
        windows: Sequence[int],
    ) -> PairsIndicatorCache:
        """Precompute strictly causal rolling OLS indicators per unique window.

        Args:
            data: Pair price DataFrame containing ``Close_1`` and ``Close_2``.
            windows: Candidate rolling lookback windows to precompute.

        Returns:
            A ``PairsIndicatorCache`` storing Float64 pair closes and
            per-window hedge ratios, z-scores, and row validity masks.

        Raises:
            ValueError: If ``Close_1`` or ``Close_2`` is missing on non-empty
                data.
        """
        unique_windows = tuple(dict.fromkeys(windows))
        if data.is_empty():
            return PairsIndicatorCache(
                n_rows=0,
                close_1=[],
                close_2=[],
                window_stats={window: ([], [], []) for window in unique_windows},
            )
        if "Close_1" not in data.columns or "Close_2" not in data.columns:
            raise ValueError("Data must contain 'Close_1' and 'Close_2' columns")

        base_prices = data.select(
            [
                pl.col("Close_1").cast(pl.Float64).alias("Close_1"),
                pl.col("Close_2").cast(pl.Float64).alias("Close_2"),
            ]
        )
        close_1_list: list[float] = base_prices["Close_1"].fill_null(0.0).to_list()
        close_2_list: list[float] = base_prices["Close_2"].fill_null(0.0).to_list()

        window_stats: dict[int, tuple[list[float], list[float], list[bool]]] = {}
        for window in unique_windows:
            computed = (
                cls._with_window_indicators(
                    base_prices.lazy(),
                    window,
                    include_row_valid=True,
                )
                .select(["hedge_ratio", "z_score", "_row_valid"])
                .collect()
            )
            hedge_ratios: list[float] = computed["hedge_ratio"].fill_null(0.0).to_list()
            z_scores: list[float] = computed["z_score"].fill_null(0.0).to_list()
            row_valid: list[bool] = computed["_row_valid"].to_list()
            window_stats[window] = (hedge_ratios, z_scores, row_valid)

        return PairsIndicatorCache(
            n_rows=base_prices.height,
            close_1=close_1_list,
            close_2=close_2_list,
            window_stats=window_stats,
        )

    def generate_signals_from_cache(
        self,
        cache: PairsIndicatorCache,
        *,
        end: int | None = None,
    ) -> tuple[list[float], list[float], list[float], list[float], list[float]]:
        """Generate stateful pair signals and entry-locked leg weights from cache.

        Args:
            cache: Precomputed pairs indicator cache.
            end: Optional prefix length to evaluate (for causal expanding
                walk-forward folds). Defaults to the full cached length.

        Returns:
            A tuple ``(signals, leg_1_weights, leg_2_weights,
            leg_1_weight_changes, leg_2_weight_changes)`` matching
            ``generate_signals(data[:end])``.
        """
        n_rows = cache.n_rows if end is None else min(end, cache.n_rows)
        if n_rows <= 0:
            return [], [], [], [], []

        close_1_list = cache.close_1
        close_2_list = cache.close_2
        hedge_ratios, z_scores, row_valid = cache.window_stats[self.window]

        entry_z = self.entry_z_score
        neg_entry_z = -entry_z
        exit_z = self.exit_z_score
        neg_exit_z = -exit_z
        max_net = self.max_net_exposure
        copysign = math.copysign

        signals: list[float] = [0.0] * n_rows
        leg_1_weights: list[float] = [0.0] * n_rows
        leg_2_weights: list[float] = [0.0] * n_rows
        leg_1_changes: list[float] = [0.0] * n_rows
        leg_2_changes: list[float] = [0.0] * n_rows

        signal = 0.0
        leg_1_weight = 0.0
        leg_2_weight = 0.0
        prev_w1 = 0.0
        prev_w2 = 0.0

        for idx in range(n_rows):
            if not row_valid[idx]:
                signal = 0.0
                leg_1_weight = 0.0
                leg_2_weight = 0.0
            else:
                z_score = z_scores[idx]
                if signal > 0.0:
                    if z_score > entry_z:
                        new_signal = -1.0
                    elif z_score >= neg_exit_z:
                        new_signal = 0.0
                    else:
                        new_signal = 1.0
                elif signal < 0.0:
                    if z_score < neg_entry_z:
                        new_signal = 1.0
                    elif z_score <= exit_z:
                        new_signal = 0.0
                    else:
                        new_signal = -1.0
                elif z_score > entry_z:
                    new_signal = -1.0
                elif z_score < neg_entry_z:
                    new_signal = 1.0
                else:
                    new_signal = 0.0

                if new_signal == 0.0:
                    leg_1_weight = 0.0
                    leg_2_weight = 0.0
                elif new_signal != signal:
                    leg_1_notional = abs(close_1_list[idx])
                    leg_2_notional = abs(hedge_ratios[idx] * close_2_list[idx])
                    gross_notional = leg_1_notional + leg_2_notional
                    leg_1_weight = new_signal * leg_1_notional / gross_notional
                    leg_2_weight = -new_signal * leg_2_notional / gross_notional
                    if max_net is not None:
                        raw_net = leg_1_weight + leg_2_weight
                        if abs(raw_net) > max_net:
                            clamped_net = (
                                0.0 if max_net == 0.0 else copysign(max_net, raw_net)
                            )
                            leg_1_weight = 0.5 * (new_signal + clamped_net)
                            leg_2_weight = 0.5 * (-new_signal + clamped_net)
                signal = new_signal

            signals[idx] = signal
            leg_1_weights[idx] = leg_1_weight
            leg_2_weights[idx] = leg_2_weight
            if leg_1_weight != prev_w1:
                leg_1_changes[idx] = leg_1_weight - prev_w1
                prev_w1 = leg_1_weight
            if leg_2_weight != prev_w2:
                leg_2_changes[idx] = leg_2_weight - prev_w2
                prev_w2 = leg_2_weight

        return signals, leg_1_weights, leg_2_weights, leg_1_changes, leg_2_changes

    def _generate_stateful_signals(
        self,
        indicators: pl.DataFrame,
        initial_state: tuple[float, float, float] | None = None,
        state_start_index: int = 0,
    ) -> tuple[list[float], list[float], list[float]]:
        """Generate stateful pair signals and entry-locked leg weights."""
        n_rows = indicators.height
        if n_rows == 0:
            return [], [], []

        cast_frame = indicators.select(
            [
                pl.col("Close_1").cast(pl.Float64, strict=False),
                pl.col("Close_2").cast(pl.Float64, strict=False),
                pl.col("hedge_ratio").cast(pl.Float64, strict=False),
                pl.col("spread").cast(pl.Float64, strict=False),
                pl.col("spread_mean").cast(pl.Float64, strict=False),
                pl.col("spread_std").cast(pl.Float64, strict=False),
                pl.col("z_score").cast(pl.Float64, strict=False),
            ]
        )
        close_1_list: list[float | None] = cast_frame["Close_1"].to_list()
        close_2_list: list[float | None] = cast_frame["Close_2"].to_list()
        hedge_ratios: list[float | None] = cast_frame["hedge_ratio"].to_list()
        spreads: list[float | None] = cast_frame["spread"].to_list()
        spread_means: list[float | None] = cast_frame["spread_mean"].to_list()
        spread_stds: list[float | None] = cast_frame["spread_std"].to_list()
        z_scores: list[float | None] = cast_frame["z_score"].to_list()

        isfinite = math.isfinite
        signal = 0.0
        leg_1_weight = 0.0
        leg_2_weight = 0.0

        signals: list[float] = [0.0] * n_rows
        leg_1_weights: list[float] = [0.0] * n_rows
        leg_2_weights: list[float] = [0.0] * n_rows

        for idx in range(n_rows):
            if initial_state is not None and idx == state_start_index:
                signal, leg_1_weight, leg_2_weight = initial_state

            close_1 = close_1_list[idx]
            close_2 = close_2_list[idx]
            hedge_ratio = hedge_ratios[idx]
            spread = spreads[idx]
            spread_mean = spread_means[idx]
            spread_std = spread_stds[idx]
            z_score = z_scores[idx]

            if (
                close_1 is None
                or close_2 is None
                or hedge_ratio is None
                or spread is None
                or spread_mean is None
                or spread_std is None
                or z_score is None
                or not (
                    isfinite(close_1)
                    and close_1 > 0.0
                    and isfinite(close_2)
                    and close_2 > 0.0
                    and isfinite(hedge_ratio)
                    and hedge_ratio > 0.0
                    and isfinite(spread)
                    and isfinite(spread_mean)
                    and isfinite(spread_std)
                    and spread_std > 0.0
                    and isfinite(z_score)
                )
            ):
                signal = 0.0
                leg_1_weight = 0.0
                leg_2_weight = 0.0
            else:
                leg_1_notional = abs(close_1)
                leg_2_notional = abs(hedge_ratio * close_2)
                gross_notional = leg_1_notional + leg_2_notional

                if not isfinite(gross_notional) or gross_notional <= 0.0:
                    signal = 0.0
                    leg_1_weight = 0.0
                    leg_2_weight = 0.0
                else:
                    new_signal = self._next_signal(signal, z_score)
                    if new_signal == 0.0:
                        leg_1_weight = 0.0
                        leg_2_weight = 0.0
                    elif new_signal != signal:
                        leg_1_weight, leg_2_weight = self._size_entry_weights(
                            new_signal, leg_1_notional, leg_2_notional, gross_notional
                        )
                    signal = new_signal

            signals[idx] = signal
            leg_1_weights[idx] = leg_1_weight
            leg_2_weights[idx] = leg_2_weight

        return signals, leg_1_weights, leg_2_weights

    def _size_entry_weights(
        self,
        new_signal: float,
        leg_1_notional: float,
        leg_2_notional: float,
        gross_notional: float,
    ) -> tuple[float, float]:
        """Compute normalised entry leg weights with optional net-exposure cap.

        Start from OLS hedge-ratio weights summing to 1.0 in gross exposure.
        When ``max_net_exposure`` is set and ``|w1 + w2|`` exceeds the cap,
        solve for opposite-sign weights with ``|w1| + |w2| == 1.0`` and
        ``w1 + w2 == copysign(max_net_exposure, raw_net)``.

        Args:
            new_signal: Entry direction (+1.0 for long spread, -1.0 for short).
            leg_1_notional: Positive notional of leg 1.
            leg_2_notional: Positive hedge-ratio-scaled notional of leg 2.
            gross_notional: Sum of leg 1 and leg 2 notionals.

        Returns:
            A tuple ``(leg_1_weight, leg_2_weight)``.
        """
        leg_1_weight = new_signal * leg_1_notional / gross_notional
        leg_2_weight = -new_signal * leg_2_notional / gross_notional

        if self.max_net_exposure is None:
            return leg_1_weight, leg_2_weight

        raw_net = leg_1_weight + leg_2_weight
        if abs(raw_net) <= self.max_net_exposure:
            return leg_1_weight, leg_2_weight

        clamped_net = (
            0.0
            if self.max_net_exposure == 0.0
            else math.copysign(self.max_net_exposure, raw_net)
        )
        return (
            0.5 * (new_signal + clamped_net),
            0.5 * (-new_signal + clamped_net),
        )

    def _next_signal(self, current_signal: float, z_score: float) -> float:
        """Return the next signal state from the current signal and z-score."""
        if current_signal > 0.0:
            if z_score > self.entry_z_score:
                return -1.0
            if z_score >= -self.exit_z_score:
                return 0.0
            return 1.0

        if current_signal < 0.0:
            if z_score < -self.entry_z_score:
                return 1.0
            if z_score <= self.exit_z_score:
                return 0.0
            return -1.0

        if z_score > self.entry_z_score:
            return -1.0
        if z_score < -self.entry_z_score:
            return 1.0
        return 0.0

    @staticmethod
    def _calculate_changes(
        values: list[float],
        seed_value: float | None = None,
        state_start_index: int = 0,
    ) -> list[float]:
        """Calculate step changes from a flat or seeded starting value."""
        previous_value = 0.0
        changes: list[float] = []
        for idx, value in enumerate(values):
            if seed_value is not None and idx == state_start_index:
                previous_value = seed_value
            changes.append(value - previous_value)
            previous_value = value

        return changes
