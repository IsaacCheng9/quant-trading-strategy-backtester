"""
Calculate benchmark-relative performance metrics.
"""

import datetime
import math
from collections.abc import Sequence

import numpy as np
import polars as pl

from quant_trading_strategy_backtester.backtester import TRADING_DAYS_PER_YEAR

BENCHMARK_TICKER = "SPY"
_EULER_GAMMA = 0.5772156649015329


def calculate_benchmark_relative_metrics(
    strategy_results: pl.DataFrame,
    benchmark_data: pl.DataFrame,
    risk_free_return_rate_annual: float = 0.0,
    prior_date: datetime.date | datetime.datetime | None = None,
) -> dict[str, float]:
    """Calculate strategy performance relative to a benchmark return stream.

    Args:
        strategy_results: Backtest results containing Date and
            strategy_returns.
        benchmark_data: Benchmark price data containing Date and Close.
        risk_free_return_rate_annual: Annualised risk-free return rate.
        prior_date: Optional trading date immediately preceding row 0 of
            strategy_results (used to align validation-boundary returns).

    Returns:
        Benchmark-relative metrics dictionary. Strategy Aligned Total Return,
        Benchmark Total Return, and Excess Return compound over the shared
        calendar span, whereas Beta, Alpha (annualised alpha), Information
        Ratio, and Benchmark Observations use matched daily return intervals.

    Raises:
        ValueError: If required columns are missing.
    """
    _validate_columns(strategy_results, {"Date", "strategy_returns"}, "strategy")
    _validate_columns(benchmark_data, {"Date", "Close"}, "benchmark")

    if strategy_results.is_empty() or benchmark_data.is_empty():
        return _undefined_metrics(0)

    normalised_prior_date = (
        _normalise_prior_date(prior_date) if prior_date is not None else None
    )

    strategy_previous_date = pl.col("Date").shift(1)
    if normalised_prior_date is not None:
        strategy_previous_date = (
            pl.when(pl.int_range(pl.len()) == 0)
            .then(pl.lit(normalised_prior_date, dtype=pl.Date))
            .otherwise(strategy_previous_date)
        )

    strategy_returns_data = (
        _prepare_sorted_frame(strategy_results, "strategy_returns")
        .with_row_index("_row_id")
        .with_columns(strategy_previous_date.alias("strategy_previous_date"))
    )
    benchmark_prices = _prepare_sorted_frame(benchmark_data, "Close")
    if strategy_returns_data.is_empty() or benchmark_prices.is_empty():
        return _undefined_metrics(0)

    prev_close = pl.col("Close").shift(1)
    valid_benchmark_return = (
        pl.col("Close").is_not_null()
        & pl.col("Close").is_finite()
        & (pl.col("Close") > 0.0)
        & prev_close.is_not_null()
        & prev_close.is_finite()
        & (prev_close > 0.0)
    )
    benchmark_returns = benchmark_prices.with_columns(
        [
            pl.col("Date").shift(1).alias("benchmark_previous_date"),
            pl.when(valid_benchmark_return)
            .then((pl.col("Close") / prev_close) - 1)
            .otherwise(None)
            .alias("benchmark_returns"),
        ]
    ).select(["Date", "benchmark_previous_date", "benchmark_returns"])

    # Keep only strictly increasing daily intervals before joining on Date so
    # repeated dates on both sides stay 1-to-1 with zero Cartesian fan-out.
    daily_strategy_returns = strategy_returns_data.filter(
        pl.col("strategy_previous_date").is_not_null()
        & (pl.col("strategy_previous_date") < pl.col("Date"))
    )
    daily_benchmark_returns = benchmark_returns.filter(
        pl.col("benchmark_previous_date").is_not_null()
        & (pl.col("benchmark_previous_date") < pl.col("Date"))
    )
    aligned_returns = (
        daily_strategy_returns.join(daily_benchmark_returns, on="Date", how="inner")
        .filter(pl.col("strategy_previous_date") == pl.col("benchmark_previous_date"))
        .drop_nulls(["strategy_returns", "benchmark_returns"])
        .filter(
            pl.col("strategy_returns").is_finite()
            & pl.col("benchmark_returns").is_finite()
        )
        .sort("Date")
    )

    if aligned_returns.height < 2:
        return _undefined_metrics(aligned_returns.height)

    valid_benchmark = benchmark_prices.filter(
        pl.col("Close").is_not_null()
        & pl.col("Close").is_finite()
        & (pl.col("Close") > 0.0)
    )
    valid_benchmark_dates = valid_benchmark.select("Date").unique()
    shared_dates = (
        strategy_returns_data.select("Date")
        .unique()
        .join(valid_benchmark_dates, on="Date", how="semi")
        .sort("Date")
    )
    valid_shared_dates = (
        strategy_returns_data.filter(
            pl.col("strategy_returns").is_not_null()
            & pl.col("strategy_returns").is_finite()
        )
        .select("Date")
        .unique()
        .join(valid_benchmark_dates, on="Date", how="semi")
        .sort("Date")
    )

    first_shared_date: datetime.date = shared_dates["Date"][0]
    last_shared_date: datetime.date = valid_shared_dates["Date"][-1]
    first_strategy_date: datetime.date = strategy_returns_data["Date"][0]
    first_strategy_return = strategy_returns_data["strategy_returns"][0]
    has_valid_first_strategy_return = first_strategy_return is not None and (
        math.isfinite(float(first_strategy_return))
    )
    if (
        normalised_prior_date is not None
        and has_valid_first_strategy_return
        and normalised_prior_date < first_strategy_date
        and valid_benchmark.filter(pl.col("Date") == normalised_prior_date).height > 0
    ):
        span_start_date = normalised_prior_date
    else:
        span_start_date = first_shared_date

    span_strategy_df = strategy_returns_data.filter(
        (pl.col("Date") > span_start_date)
        & (pl.col("Date") <= last_shared_date)
        & pl.col("strategy_returns").is_not_null()
        & pl.col("strategy_returns").is_finite()
    )
    # aligned_returns.height >= 2 guarantees at least two matched rows lie
    # strictly after span_start_date, so span_strategy_df and any leading-gap
    # candidate benchmark start dates are always non-empty.
    first_valid_prev_date: datetime.date = span_strategy_df["strategy_previous_date"][0]
    if span_start_date < first_valid_prev_date < last_shared_date:
        span_start_date = valid_benchmark.filter(
            (pl.col("Date") >= first_valid_prev_date)
            & (pl.col("Date") < last_shared_date)
        )["Date"][0]
        span_strategy_df = span_strategy_df.filter(pl.col("Date") > span_start_date)

    span_strategy_returns = span_strategy_df["strategy_returns"].to_numpy()
    # Absorb bankruptcy at 0 equity across the full shared span so wipeout
    # returns cannot flip sign or accrue phantom post-bankruptcy gains.
    span_strategy_growth = np.cumprod(np.maximum(1.0 + span_strategy_returns, 0.0))
    span_prior_alive = np.concatenate(([True], span_strategy_growth[:-1] > 0.0))
    span_effective_df = pl.DataFrame(
        {
            "_row_id": span_strategy_df["_row_id"],
            "effective_strategy_returns": np.where(
                span_prior_alive, np.maximum(span_strategy_returns, -1.0), 0.0
            ),
        }
    )

    strategy_total_return = float(span_strategy_growth[-1] - 1.0)
    start_benchmark_close = float(
        valid_benchmark.filter(pl.col("Date") == span_start_date)["Close"][-1]
    )
    end_benchmark_close = _select_end_benchmark_close(
        valid_benchmark.filter(pl.col("Date") == last_shared_date),
        span_strategy_df["_raw_ts"][-1],
        int(span_strategy_df["_date_seq"][-1]),
    )
    benchmark_total_return = end_benchmark_close / start_benchmark_close - 1.0
    excess_return = strategy_total_return - benchmark_total_return

    aligned_effective = aligned_returns.join(
        span_effective_df.select(["_row_id", "effective_strategy_returns"]),
        on="_row_id",
        how="inner",
    ).sort(["Date", "_row_id"])

    effective_strategy_returns = aligned_effective[
        "effective_strategy_returns"
    ].to_numpy()
    benchmark_returns_array = aligned_effective["benchmark_returns"].to_numpy()

    periods = TRADING_DAYS_PER_YEAR
    rf_daily = (1 + risk_free_return_rate_annual) ** (1 / periods) - 1
    strategy_excess_returns = effective_strategy_returns - rf_daily
    benchmark_excess_returns = benchmark_returns_array - rf_daily

    beta = _calculate_beta(strategy_excess_returns, benchmark_excess_returns)
    alpha = (
        float(
            (
                np.mean(strategy_excess_returns)
                - beta * np.mean(benchmark_excess_returns)
            )
            * periods
        )
        if math.isfinite(beta)
        else float("nan")
    )
    information_ratio = _calculate_information_ratio(
        effective_strategy_returns - benchmark_returns_array
    )

    return {
        "Strategy Aligned Total Return": strategy_total_return,
        "Benchmark Total Return": benchmark_total_return,
        "Excess Return": excess_return,
        "Beta": beta,
        "Alpha": alpha,
        "Information Ratio": information_ratio,
        "Benchmark Observations": float(len(effective_strategy_returns)),
    }


def _select_end_benchmark_close(
    valid_end_rows: pl.DataFrame,
    last_valid_strategy_ts: datetime.datetime | None,
    last_valid_strategy_date_seq: int,
) -> float:
    """Select the benchmark close on last_shared_date matching strategy end."""
    if valid_end_rows.height == 1:
        return float(valid_end_rows["Close"][0])

    if last_valid_strategy_ts is not None and valid_end_rows["_raw_ts"][0] is not None:
        eligible_end_rows = valid_end_rows.filter(
            pl.col("_raw_ts") <= last_valid_strategy_ts
        )
        selected_end_rows = (
            eligible_end_rows if not eligible_end_rows.is_empty() else valid_end_rows
        )
        return float(selected_end_rows["Close"][-1])

    end_index = min(last_valid_strategy_date_seq, valid_end_rows.height - 1)
    return float(valid_end_rows["Close"][end_index])


def _prepare_sorted_frame(data: pl.DataFrame, value_column: str) -> pl.DataFrame:
    """Extract, chronologically sort, and normalise Date to pl.Date."""
    date_dtype = data["Date"].dtype
    if isinstance(date_dtype, pl.Datetime):
        raw_ts = pl.col("Date")
        if date_dtype.time_zone is not None:
            raw_ts = raw_ts.dt.convert_time_zone("UTC").dt.replace_time_zone(None)
        prepared = (
            data.select(
                [
                    pl.col("Date"),
                    raw_ts.dt.cast_time_unit("us").alias("_raw_ts"),
                    pl.col(value_column).cast(pl.Float64),
                ]
            )
            .drop_nulls(["Date"])
            .sort("Date", maintain_order=True)
            .with_columns(_normalise_date_column(date_dtype))
        )
    else:
        prepared = (
            data.select(
                [
                    _normalise_date_column(date_dtype),
                    pl.lit(None, dtype=pl.Datetime("us")).alias("_raw_ts"),
                    pl.col(value_column).cast(pl.Float64),
                ]
            )
            .drop_nulls(["Date"])
            .sort("Date", maintain_order=True)
        )
    return prepared.with_columns(pl.int_range(pl.len()).over("Date").alias("_date_seq"))


def _normalise_date_column(date_dtype: pl.DataType) -> pl.Expr:
    """Return an expression that normalises the Date column to pl.Date."""
    if date_dtype == pl.Date:
        return pl.col("Date")
    if isinstance(date_dtype, pl.Datetime):
        return pl.col("Date").dt.date().alias("Date")
    if date_dtype == pl.String:
        return pl.col("Date").str.to_date().alias("Date")
    return pl.col("Date").cast(pl.Date).alias("Date")


def _normalise_prior_date(
    prior_date: datetime.date | datetime.datetime,
) -> datetime.date:
    """Convert a prior date or datetime scalar to a plain datetime.date."""
    if isinstance(prior_date, datetime.datetime):
        return prior_date.date()
    return prior_date


def _validate_columns(
    data: pl.DataFrame, required_columns: set[str], label: str
) -> None:
    """Raise if a DataFrame is missing required columns."""
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        raise ValueError(
            f"{label.title()} data missing required columns: {sorted(missing_columns)}"
        )


def _calculate_beta(
    strategy_excess_returns: np.ndarray, benchmark_excess_returns: np.ndarray
) -> float:
    """Calculate strategy beta to the benchmark return stream."""
    benchmark_variance = float(np.var(benchmark_excess_returns, ddof=1))
    if not math.isfinite(benchmark_variance) or np.isclose(benchmark_variance, 0.0):
        return float("nan")

    covariance = float(np.cov(strategy_excess_returns, benchmark_excess_returns)[0, 1])
    return covariance / benchmark_variance


def _calculate_information_ratio(active_returns: np.ndarray) -> float:
    """Calculate annualised information ratio from active returns."""
    active_return_std = float(np.std(active_returns, ddof=1))
    if not math.isfinite(active_return_std) or np.isclose(active_return_std, 0.0):
        return float("nan")

    return float(
        (TRADING_DAYS_PER_YEAR**0.5)
        * float(np.mean(active_returns))
        / active_return_std
    )


def _undefined_metrics(observations: int) -> dict[str, float]:
    """Return undefined benchmark-relative metrics with an observation count."""
    return {
        "Strategy Aligned Total Return": float("nan"),
        "Benchmark Total Return": float("nan"),
        "Excess Return": float("nan"),
        "Beta": float("nan"),
        "Alpha": float("nan"),
        "Information Ratio": float("nan"),
        "Benchmark Observations": float(observations),
    }


def _norm_ppf(probability: float) -> float:
    """Compute the standard normal quantile using Acklam's approximation.

    Uses Peter Acklam's rational approximation with relative error below
    1.15e-9 across ``(0, 1)`` and zero external dependencies.

    Args:
        probability: Cumulative probability strictly inside ``(0, 1)``.

    Returns:
        Standard normal z-score ``z`` such that ``Phi(z) == probability``.

    Raises:
        ValueError: If ``probability`` is not strictly inside ``(0, 1)``.
    """
    if not math.isfinite(probability) or probability <= 0.0 or probability >= 1.0:
        raise ValueError("probability must be finite and strictly inside (0, 1)")

    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )

    p_low = 0.02425
    p_high = 1.0 - p_low

    if probability < p_low:
        q = math.sqrt(-2.0 * math.log(probability))
        numerator = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        denominator = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        return numerator / denominator

    if probability <= p_high:
        q = probability - 0.5
        r = q * q
        numerator = (
            ((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]
        ) * q
        denominator = ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        return numerator / denominator

    q = math.sqrt(-2.0 * math.log(1.0 - probability))
    numerator = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
    denominator = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    return -numerator / denominator


def calculate_deflated_sharpe_ratio(
    returns: Sequence[float] | np.ndarray,
    n_trials: int,
    annualisation_factor: float = 252.0,
    risk_free_rate_annual: float = 0.0,
    sharpe_variance: float | None = None,
) -> float:
    """Calculate the Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio.

    Estimate the probability that the observed non-annualised Sharpe ratio
    exceeds the expected maximum Sharpe ratio across ``n_trials`` independent
    in-sample trials, accounting for sample skewness and non-excess kurtosis.

    Args:
        returns: Per-period strategy return observations.
        n_trials: Number of independent strategy/parameter trials evaluated
            in-sample (must be at least 1). When ``n_trials == 1``, the result
            reduces to the Probabilistic Sharpe Ratio against a 0 benchmark.
        annualisation_factor: Number of return periods per year (default 252).
        risk_free_rate_annual: Annualised risk-free return rate (default 0.0).
        sharpe_variance: Optional variance of non-annualised per-period trial
            Sharpe ratios. Defaults to ``1 / (n_obs - 1)`` when omitted or
            non-positive.

    Returns:
        Deflated Sharpe Ratio probability in ``[0.0, 1.0]``, or ``NaN`` when
        fewer than 3 finite observations exist, standard deviation is zero, or
        the moment-adjusted variance denominator is non-positive.

    Raises:
        ValueError: If ``n_trials < 1``, ``annualisation_factor <= 0``, or
            ``risk_free_rate_annual <= -1``.
    """
    if isinstance(n_trials, bool) or n_trials < 1:
        raise ValueError("n_trials must be an integer >= 1")
    if not math.isfinite(annualisation_factor) or annualisation_factor <= 0.0:
        raise ValueError("annualisation_factor must be finite and positive")
    if not math.isfinite(risk_free_rate_annual) or risk_free_rate_annual <= -1.0:
        raise ValueError("risk_free_rate_annual must be finite and greater than -1")

    raw_array = np.asarray(returns, dtype=np.float64)
    finite_returns = raw_array[np.isfinite(raw_array)]
    n_obs = finite_returns.size
    if n_obs < 3:
        return float("nan")

    rf_period = (1.0 + risk_free_rate_annual) ** (1.0 / annualisation_factor) - 1.0
    excess = finite_returns - rf_period if rf_period != 0.0 else finite_returns

    with np.errstate(over="ignore", invalid="ignore"):
        mean_excess = float(np.mean(excess))
        std_excess = float(np.std(excess, ddof=1))
        std_pop = float(np.std(excess, ddof=0))

    if (
        not math.isfinite(std_excess)
        or math.isclose(std_excess, 0.0, abs_tol=1e-12)
        or not math.isfinite(std_pop)
        or std_pop <= 0.0
    ):
        return float("nan")

    sr_hat = mean_excess / std_excess
    standardised = (excess - mean_excess) / std_pop
    with np.errstate(over="ignore", invalid="ignore"):
        gamma_3 = float(np.mean(standardised**3))
        gamma_4 = float(np.mean(standardised**4))

    if not (
        math.isfinite(sr_hat) and math.isfinite(gamma_3) and math.isfinite(gamma_4)
    ):
        return float("nan")

    if n_trials == 1:
        sr_star = 0.0
    else:
        var_sr = (
            float(sharpe_variance)
            if (
                sharpe_variance is not None
                and math.isfinite(sharpe_variance)
                and sharpe_variance > 0.0
            )
            else 1.0 / (n_obs - 1)
        )
        sr_star = math.sqrt(var_sr) * (
            (1.0 - _EULER_GAMMA) * _norm_ppf(1.0 - 1.0 / n_trials)
            + _EULER_GAMMA * _norm_ppf(1.0 - 1.0 / (n_trials * math.e))
        )

    denom_sq = 1.0 - gamma_3 * sr_hat + ((gamma_4 - 1.0) / 4.0) * (sr_hat**2)
    if not math.isfinite(denom_sq) or denom_sq <= 0.0:
        return float("nan")

    z_score = (sr_hat - sr_star) * math.sqrt(n_obs - 1) / math.sqrt(denom_sq)
    if not math.isfinite(z_score):
        return float("nan")

    dsr = 0.5 * (1.0 + math.erf(z_score / math.sqrt(2.0)))
    return min(max(dsr, 0.0), 1.0)
