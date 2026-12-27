"""
Tests for benchmark-relative reporting.
"""

import datetime
import math

import numpy as np
import polars as pl
import pytest

from quant_trading_strategy_backtester.backtester import TRADING_DAYS_PER_YEAR
from quant_trading_strategy_backtester.benchmark import (
    _norm_ppf,
    calculate_benchmark_relative_metrics,
    calculate_deflated_sharpe_ratio,
)


def test_calculate_benchmark_relative_metrics() -> None:
    """Verify benchmark-relative metrics are calculated from aligned returns."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(4)]
    strategy_returns = np.array([0.0, 0.02, -0.01, 0.03])
    benchmark_returns = np.array([0.0, 0.01, 0.0, 0.02])
    strategy_results = pl.DataFrame(
        {"Date": dates, "strategy_returns": strategy_returns}
    )
    benchmark_data = pl.DataFrame(
        {
            "Date": dates,
            "Close": [100.0, 101.0, 101.0, 103.02],
        }
    )

    metrics = calculate_benchmark_relative_metrics(strategy_results, benchmark_data)

    # Cold-start row 0 has no prior return period and is excluded.
    aligned_strategy = strategy_returns[1:]
    aligned_benchmark = benchmark_returns[1:]
    strategy_total_return = float(np.prod(1 + aligned_strategy) - 1)
    benchmark_total_return = float(np.prod(1 + aligned_benchmark) - 1)
    beta = float(np.cov(aligned_strategy, aligned_benchmark)[0, 1]) / float(
        np.var(aligned_benchmark, ddof=1)
    )
    alpha = float(
        (np.mean(aligned_strategy) - beta * np.mean(aligned_benchmark))
        * TRADING_DAYS_PER_YEAR
    )
    active_returns = aligned_strategy - aligned_benchmark
    information_ratio = float(
        (TRADING_DAYS_PER_YEAR**0.5)
        * float(np.mean(active_returns))
        / float(np.std(active_returns, ddof=1))
    )

    assert metrics["Strategy Aligned Total Return"] == pytest.approx(
        strategy_total_return
    )
    assert metrics["Benchmark Total Return"] == pytest.approx(benchmark_total_return)
    assert metrics["Excess Return"] == pytest.approx(
        strategy_total_return - benchmark_total_return
    )
    assert metrics["Beta"] == pytest.approx(beta)
    assert metrics["Alpha"] == pytest.approx(alpha)
    assert metrics["Information Ratio"] == pytest.approx(information_ratio)
    assert metrics["Benchmark Observations"] == 3


def test_calculate_benchmark_relative_metrics_drops_mismatched_return_periods() -> None:
    """Verify benchmark metrics ignore mismatched return intervals."""
    strategy_results = pl.DataFrame(
        {
            "Date": [
                datetime.date(2020, 1, 1),
                datetime.date(2020, 1, 2),
                datetime.date(2020, 1, 3),
            ],
            "strategy_returns": [0.0, 0.02, 0.03],
        }
    )
    benchmark_data = pl.DataFrame(
        {
            "Date": [
                datetime.date(2020, 1, 1),
                datetime.date(2020, 1, 3),
            ],
            "Close": [100.0, 101.0],
        }
    )

    metrics = calculate_benchmark_relative_metrics(strategy_results, benchmark_data)

    assert math.isnan(metrics["Strategy Aligned Total Return"])
    assert math.isnan(metrics["Benchmark Total Return"])
    assert metrics["Benchmark Observations"] == 0


def test_calculate_benchmark_relative_metrics_handles_constant_benchmark() -> None:
    """Verify undefined relative metrics are displayed as NaN when needed."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(3)]
    strategy_results = pl.DataFrame(
        {"Date": dates, "strategy_returns": [0.0, 0.01, -0.005]}
    )
    benchmark_data = pl.DataFrame({"Date": dates, "Close": [100.0, 100.0, 100.0]})

    metrics = calculate_benchmark_relative_metrics(strategy_results, benchmark_data)

    assert math.isnan(metrics["Beta"])
    assert math.isnan(metrics["Alpha"])
    assert math.isfinite(metrics["Information Ratio"])
    assert metrics["Benchmark Observations"] == 2


def test_calculate_benchmark_relative_metrics_requires_columns() -> None:
    """Verify missing strategy or benchmark columns fail clearly."""
    data = pl.DataFrame({"Date": [datetime.date(2020, 1, 1)]})

    with pytest.raises(ValueError, match="Strategy"):
        calculate_benchmark_relative_metrics(data, data.with_columns(pl.lit(1.0)))

    with pytest.raises(ValueError, match="Benchmark"):
        calculate_benchmark_relative_metrics(
            data.with_columns(pl.lit(0.0).alias("strategy_returns")),
            data,
        )


def test_calculate_benchmark_relative_metrics_with_prior_date_captures_day_zero() -> (
    None
):
    """Verify prior_date aligns real day-0 returns on pl.Date columns."""
    prior_date = datetime.date(2020, 1, 1)
    validation_dates = [
        datetime.date(2020, 1, 2),
        datetime.date(2020, 1, 3),
        datetime.date(2020, 1, 4),
    ]
    strategy_returns = np.array([0.04, -0.01, 0.02])
    benchmark_closes = [100.0, 105.0, 102.9, 104.958]
    benchmark_returns = np.array([0.05, -0.02, 0.02])

    strategy_results = pl.DataFrame(
        {"Date": validation_dates, "strategy_returns": strategy_returns}
    )
    benchmark_data = pl.DataFrame(
        {
            "Date": [prior_date, *validation_dates],
            "Close": benchmark_closes,
        }
    )

    metrics = calculate_benchmark_relative_metrics(
        strategy_results,
        benchmark_data,
        prior_date=prior_date,
    )

    expected_strategy_total = float(np.prod(1 + strategy_returns) - 1)
    expected_benchmark_total = float(np.prod(1 + benchmark_returns) - 1)
    expected_beta = float(np.cov(strategy_returns, benchmark_returns)[0, 1]) / float(
        np.var(benchmark_returns, ddof=1)
    )

    assert metrics["Benchmark Observations"] == 3
    assert metrics["Strategy Aligned Total Return"] == pytest.approx(
        expected_strategy_total
    )
    assert metrics["Benchmark Total Return"] == pytest.approx(expected_benchmark_total)
    assert metrics["Excess Return"] == pytest.approx(
        expected_strategy_total - expected_benchmark_total
    )
    assert metrics["Beta"] == pytest.approx(expected_beta)


def test_calculate_benchmark_relative_metrics_with_prior_date_timezone_datetime() -> (
    None
):
    """Verify prior_date works on timezone-aware pl.Datetime Date columns."""
    prior_dt = datetime.datetime(2020, 1, 1, 0, 0, tzinfo=datetime.UTC)
    validation_dts = [
        datetime.datetime(2020, 1, 2, 0, 0, tzinfo=datetime.UTC),
        datetime.datetime(2020, 1, 3, 0, 0, tzinfo=datetime.UTC),
        datetime.datetime(2020, 1, 4, 0, 0, tzinfo=datetime.UTC),
    ]
    strategy_results = pl.DataFrame(
        {
            "Date": validation_dts,
            "strategy_returns": [0.02, -0.01, 0.03],
        }
    )
    benchmark_data = pl.DataFrame(
        {
            "Date": [prior_dt, *validation_dts],
            "Close": [100.0, 102.0, 100.98, 104.0094],
        }
    )

    # Pass both datetime and plain date forms of prior_date.
    metrics_from_dt = calculate_benchmark_relative_metrics(
        strategy_results,
        benchmark_data,
        prior_date=prior_dt,
    )
    metrics_from_date = calculate_benchmark_relative_metrics(
        strategy_results,
        benchmark_data,
        prior_date=prior_dt.date(),
    )

    expected_benchmark_total = 104.0094 / 100.0 - 1
    assert metrics_from_dt["Benchmark Observations"] == 3
    assert metrics_from_dt["Benchmark Total Return"] == pytest.approx(
        expected_benchmark_total
    )
    assert metrics_from_dt["Beta"] == pytest.approx(1.0)
    assert metrics_from_date["Benchmark Observations"] == 3
    assert metrics_from_date["Benchmark Total Return"] == pytest.approx(
        expected_benchmark_total
    )


def test_calculate_benchmark_relative_metrics_drops_day_zero_if_prior_missing() -> None:
    """Verify row 0 is dropped when benchmark lacks prior_date."""
    prior_date = datetime.date(2020, 1, 1)
    validation_dates = [
        datetime.date(2020, 1, 2),
        datetime.date(2020, 1, 3),
        datetime.date(2020, 1, 4),
    ]
    strategy_results = pl.DataFrame(
        {
            "Date": validation_dates,
            "strategy_returns": [0.05, 0.02, -0.01],
        }
    )
    # Benchmark starts on validation day 0 without prior_date.
    benchmark_data = pl.DataFrame(
        {
            "Date": validation_dates,
            "Close": [100.0, 101.0, 100.0],
        }
    )

    metrics = calculate_benchmark_relative_metrics(
        strategy_results,
        benchmark_data,
        prior_date=prior_date,
    )

    # Only days 1 and 2 have matching prior dates; day 0 is dropped.
    expected_strategy_total = (1.02 * 0.99) - 1
    expected_benchmark_total = (100.0 / 100.0) - 1
    assert metrics["Benchmark Observations"] == 2
    assert metrics["Strategy Aligned Total Return"] == pytest.approx(
        expected_strategy_total
    )
    assert metrics["Benchmark Total Return"] == pytest.approx(expected_benchmark_total)


def test_calculate_benchmark_relative_metrics_excludes_cold_start_vs_prior_date() -> (
    None
):
    """Verify cold-start row 0 is excluded unless prior_date is provided."""
    prior_date = datetime.date(2020, 1, 1)
    dates = [
        datetime.date(2020, 1, 2),
        datetime.date(2020, 1, 3),
        datetime.date(2020, 1, 4),
        datetime.date(2020, 1, 5),
    ]
    # Row 0 has a distinct return (-0.05) to make inclusion vs exclusion clear.
    strategy_returns = np.array([-0.05, 0.02, -0.01, 0.03])
    strategy_results = pl.DataFrame(
        {"Date": dates, "strategy_returns": strategy_returns}
    )
    cold_benchmark = pl.DataFrame(
        {
            "Date": dates,
            "Close": [100.0, 101.0, 100.495, 103.50985],
        }
    )
    validation_benchmark = pl.DataFrame(
        {
            "Date": [prior_date, *dates],
            "Close": [100.0, 98.0, 98.98, 98.4851, 101.439653],
        }
    )

    cold_metrics = calculate_benchmark_relative_metrics(
        strategy_results, cold_benchmark
    )
    validation_metrics = calculate_benchmark_relative_metrics(
        strategy_results, validation_benchmark, prior_date=prior_date
    )

    expected_cold_strategy = float(np.prod(1 + strategy_returns[1:]) - 1)
    expected_validation_strategy = float(np.prod(1 + strategy_returns) - 1)

    assert cold_metrics["Benchmark Observations"] == 3
    assert cold_metrics["Strategy Aligned Total Return"] == pytest.approx(
        expected_cold_strategy
    )
    assert validation_metrics["Benchmark Observations"] == 4
    assert validation_metrics["Strategy Aligned Total Return"] == pytest.approx(
        expected_validation_strategy
    )
    assert cold_metrics["Beta"] != pytest.approx(validation_metrics["Beta"])
    assert cold_metrics["Alpha"] != pytest.approx(validation_metrics["Alpha"])
    assert cold_metrics["Information Ratio"] != pytest.approx(
        validation_metrics["Information Ratio"]
    )


def test_calculate_benchmark_relative_metrics_clamps_bankrupt_compounding() -> None:
    """Verify bankrupt strategy returns clamp at -100% without sign flips."""
    dates = [
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 2),
        datetime.date(2020, 1, 3),
        datetime.date(2020, 1, 4),
    ]
    # Two <-100% days would multiply to a positive factor without clamping.
    strategy_results = pl.DataFrame(
        {
            "Date": dates,
            "strategy_returns": [0.0, -1.5, 0.5, -1.5],
        }
    )
    benchmark_data = pl.DataFrame(
        {
            "Date": dates,
            "Close": [100.0, 102.0, 104.04, 105.0804],
        }
    )

    metrics = calculate_benchmark_relative_metrics(strategy_results, benchmark_data)

    expected_benchmark = 105.0804 / 100.0 - 1.0
    assert metrics["Strategy Aligned Total Return"] == pytest.approx(-1.0)
    assert metrics["Benchmark Total Return"] == pytest.approx(expected_benchmark)
    assert metrics["Excess Return"] == pytest.approx(-1.0 - expected_benchmark)


def test_calculate_benchmark_relative_metrics_normalises_mixed_date_dtypes() -> None:
    """Verify mixed pl.Date, Datetime('ns'), and tz-aware Datetime join cleanly."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(4)]
    ns_datetimes = pl.Series("Date", dates).cast(pl.Datetime("ns"))
    utc_datetimes = pl.Series(
        "Date",
        [
            datetime.datetime(d.year, d.month, d.day, 0, 0, tzinfo=datetime.UTC)
            for d in dates
        ],
    )
    strategy_returns = [0.0, 0.02, -0.01, 0.03]
    benchmark_closes = [100.0, 101.0, 101.0, 103.02]

    baseline = calculate_benchmark_relative_metrics(
        pl.DataFrame({"Date": dates, "strategy_returns": strategy_returns}),
        pl.DataFrame({"Date": dates, "Close": benchmark_closes}),
    )
    mixed_ns_vs_date = calculate_benchmark_relative_metrics(
        pl.DataFrame({"Date": ns_datetimes, "strategy_returns": strategy_returns}),
        pl.DataFrame({"Date": dates, "Close": benchmark_closes}),
    )
    mixed_date_vs_utc = calculate_benchmark_relative_metrics(
        pl.DataFrame({"Date": dates, "strategy_returns": strategy_returns}),
        pl.DataFrame({"Date": utc_datetimes, "Close": benchmark_closes}),
    )
    mixed_ns_vs_utc = calculate_benchmark_relative_metrics(
        pl.DataFrame({"Date": ns_datetimes, "strategy_returns": strategy_returns}),
        pl.DataFrame({"Date": utc_datetimes, "Close": benchmark_closes}),
    )

    for variant in (mixed_ns_vs_date, mixed_date_vs_utc, mixed_ns_vs_utc):
        for key, expected in baseline.items():
            assert variant[key] == pytest.approx(expected)


def test_benchmark_metrics_exclude_interior_null_benchmark_close() -> None:
    """Verify interior null benchmark Close values are excluded, not zero-filled."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(6)]
    strategy_results = pl.DataFrame(
        {
            "Date": dates,
            "strategy_returns": [0.0, 0.02, 0.05, 0.03, 0.01, -0.02],
        }
    )
    # Day 2 Close is null, so day 2 (null / 102) and day 3 (105 / null) must
    # both be excluded from daily observations instead of becoming synthetic 0%.
    benchmark_data = pl.DataFrame(
        {
            "Date": dates,
            "Close": pl.Series(
                [100.0, 102.0, None, 105.0, 107.1, 106.029], dtype=pl.Float64
            ),
        }
    )

    metrics = calculate_benchmark_relative_metrics(strategy_results, benchmark_data)

    # Valid matched daily intervals are days 1, 4, and 5 (3 observations).
    matched_strategy = np.array([0.02, 0.01, -0.02])
    matched_benchmark = np.array(
        [
            102.0 / 100.0 - 1.0,
            107.1 / 105.0 - 1.0,
            106.029 / 107.1 - 1.0,
        ]
    )
    expected_beta = float(np.cov(matched_strategy, matched_benchmark)[0, 1]) / float(
        np.var(matched_benchmark, ddof=1)
    )
    expected_strategy_total = float(
        np.prod(1.0 + np.array([0.02, 0.05, 0.03, 0.01, -0.02])) - 1.0
    )
    expected_benchmark_total = 106.029 / 100.0 - 1.0

    assert metrics["Benchmark Observations"] == 3
    assert metrics["Beta"] == pytest.approx(expected_beta)
    assert metrics["Strategy Aligned Total Return"] == pytest.approx(
        expected_strategy_total
    )
    assert metrics["Benchmark Total Return"] == pytest.approx(expected_benchmark_total)
    assert metrics["Excess Return"] == pytest.approx(
        expected_strategy_total - expected_benchmark_total
    )


def test_calculate_benchmark_relative_metrics_cross_calendar_crypto_vs_spy() -> None:
    """Verify 7-day crypto vs 5-day SPY preserves full shared span returns."""
    # Mon 2020-01-06 through Tue 2020-01-14 (includes Sat 1/11 and Sun 1/12).
    crypto_dates = [
        datetime.date(2020, 1, 6) + datetime.timedelta(days=i) for i in range(9)
    ]
    crypto_returns = [0.0, 0.02, -0.01, 0.03, 0.01, 0.10, -0.05, 0.04, 0.02]
    strategy_results = pl.DataFrame(
        {"Date": crypto_dates, "strategy_returns": crypto_returns}
    )

    # SPY trades Mon-Fri only (no Sat 1/11 or Sun 1/12); Mon 1/13 jumps +5%.
    spy_dates = [
        datetime.date(2020, 1, 6),
        datetime.date(2020, 1, 7),
        datetime.date(2020, 1, 8),
        datetime.date(2020, 1, 9),
        datetime.date(2020, 1, 10),
        datetime.date(2020, 1, 13),
        datetime.date(2020, 1, 14),
    ]
    spy_closes = [100.0, 101.0, 100.0, 102.0, 103.0, 108.15, 109.2315]
    benchmark_data = pl.DataFrame({"Date": spy_dates, "Close": spy_closes})

    metrics = calculate_benchmark_relative_metrics(strategy_results, benchmark_data)

    # Matched daily intervals exclude Mon 1/13 (prev Sun 1/12 != prev Fri 1/10):
    # Tue 1/7, Wed 1/8, Thu 1/9, Fri 1/10, Tue 1/14 -> 5 observations.
    matched_strategy = np.array([0.02, -0.01, 0.03, 0.01, 0.02])
    matched_benchmark = np.array(
        [
            101.0 / 100.0 - 1.0,
            100.0 / 101.0 - 1.0,
            102.0 / 100.0 - 1.0,
            103.0 / 102.0 - 1.0,
            109.2315 / 108.15 - 1.0,
        ]
    )
    expected_beta = float(np.cov(matched_strategy, matched_benchmark)[0, 1]) / float(
        np.var(matched_benchmark, ddof=1)
    )
    expected_alpha = float(
        (np.mean(matched_strategy) - expected_beta * np.mean(matched_benchmark))
        * TRADING_DAYS_PER_YEAR
    )
    active = matched_strategy - matched_benchmark
    expected_ir = float(
        (TRADING_DAYS_PER_YEAR**0.5)
        * float(np.mean(active))
        / float(np.std(active, ddof=1))
    )

    # Cumulative returns span full [Mon 1/6, Tue 1/14], including weekend + Mon.
    expected_strategy_total = float(np.prod(1.0 + np.array(crypto_returns[1:])) - 1.0)
    expected_benchmark_total = 109.2315 / 100.0 - 1.0

    assert metrics["Benchmark Observations"] == 5
    assert metrics["Beta"] == pytest.approx(expected_beta)
    assert metrics["Alpha"] == pytest.approx(expected_alpha)
    assert metrics["Information Ratio"] == pytest.approx(expected_ir)
    assert metrics["Strategy Aligned Total Return"] == pytest.approx(
        expected_strategy_total
    )
    assert metrics["Benchmark Total Return"] == pytest.approx(expected_benchmark_total)
    assert metrics["Excess Return"] == pytest.approx(
        expected_strategy_total - expected_benchmark_total
    )


def test_benchmark_metrics_cross_calendar_with_prior_date_and_bankruptcy() -> None:
    """Verify cross-calendar span respects prior_date and absorbs weekend wipeout."""
    prior_date = datetime.date(2020, 1, 6)
    crypto_dates = [
        datetime.date(2020, 1, 7) + datetime.timedelta(days=i) for i in range(8)
    ]
    # Saturday (index 4, 2020-01-11) triggers bankruptcy (-1.5), followed by
    # synthetic positive returns that must be absorbed at zero.
    crypto_returns = [0.02, -0.01, 0.03, 0.01, -1.5, 0.5, 0.2, 0.1]
    spy_dates = [
        datetime.date(2020, 1, 6),
        datetime.date(2020, 1, 7),
        datetime.date(2020, 1, 8),
        datetime.date(2020, 1, 9),
        datetime.date(2020, 1, 10),
        datetime.date(2020, 1, 13),
        datetime.date(2020, 1, 14),
    ]
    spy_closes = [100.0, 101.0, 100.0, 102.0, 103.0, 105.0, 106.05]

    metrics = calculate_benchmark_relative_metrics(
        pl.DataFrame({"Date": crypto_dates, "strategy_returns": crypto_returns}),
        pl.DataFrame({"Date": spy_dates, "Close": spy_closes}),
        prior_date=prior_date,
    )

    expected_benchmark_total = 106.05 / 100.0 - 1.0
    matched_strategy = np.array([0.02, -0.01, 0.03, 0.01, 0.0])
    matched_benchmark = np.array(
        [
            101.0 / 100.0 - 1.0,
            100.0 / 101.0 - 1.0,
            102.0 / 100.0 - 1.0,
            103.0 / 102.0 - 1.0,
            106.05 / 105.0 - 1.0,
        ]
    )
    expected_beta = float(np.cov(matched_strategy, matched_benchmark)[0, 1]) / float(
        np.var(matched_benchmark, ddof=1)
    )
    expected_alpha = float(
        (np.mean(matched_strategy) - expected_beta * np.mean(matched_benchmark))
        * TRADING_DAYS_PER_YEAR
    )
    active = matched_strategy - matched_benchmark
    expected_ir = float(
        (TRADING_DAYS_PER_YEAR**0.5)
        * float(np.mean(active))
        / float(np.std(active, ddof=1))
    )
    unabsorbed_strategy = np.array([0.02, -0.01, 0.03, 0.01, 0.1])
    unabsorbed_beta = float(
        np.cov(unabsorbed_strategy, matched_benchmark)[0, 1]
    ) / float(np.var(matched_benchmark, ddof=1))

    assert metrics["Benchmark Observations"] == 5
    assert metrics["Strategy Aligned Total Return"] == pytest.approx(-1.0)
    assert metrics["Benchmark Total Return"] == pytest.approx(expected_benchmark_total)
    assert metrics["Excess Return"] == pytest.approx(-1.0 - expected_benchmark_total)
    assert metrics["Beta"] == pytest.approx(expected_beta)
    assert metrics["Beta"] != pytest.approx(unabsorbed_beta)
    assert metrics["Alpha"] == pytest.approx(expected_alpha)
    assert metrics["Information Ratio"] == pytest.approx(expected_ir)


def test_benchmark_metrics_cross_calendar_exchange_holidays() -> None:
    """Verify LSE vs US holiday divergence preserves full shared span returns."""
    # LSE trades on Fri 2020-07-03 while US markets are closed for
    # Independence Day.
    lse_dates = [
        datetime.date(2020, 7, 1),  # Wed
        datetime.date(2020, 7, 2),  # Thu
        datetime.date(2020, 7, 3),  # Fri (US closed for Independence Day)
        datetime.date(2020, 7, 6),  # Mon
        datetime.date(2020, 7, 7),  # Tue
    ]
    lse_returns = [0.0, 0.01, 0.04, -0.02, 0.03]
    spy_dates = [
        datetime.date(2020, 7, 1),  # Wed
        datetime.date(2020, 7, 2),  # Thu
        datetime.date(2020, 7, 6),  # Mon (prev Thu != LSE prev Fri)
        datetime.date(2020, 7, 7),  # Tue
    ]
    spy_closes = [100.0, 101.0, 104.03, 105.0703]

    metrics = calculate_benchmark_relative_metrics(
        pl.DataFrame({"Date": lse_dates, "strategy_returns": lse_returns}),
        pl.DataFrame({"Date": spy_dates, "Close": spy_closes}),
    )

    # Matched daily intervals: Thu 7/2 and Tue 7/7 (2 observations).
    expected_strategy_total = float(np.prod(1.0 + np.array(lse_returns[1:])) - 1.0)
    expected_benchmark_total = 105.0703 / 100.0 - 1.0

    assert metrics["Benchmark Observations"] == 2
    assert metrics["Strategy Aligned Total Return"] == pytest.approx(
        expected_strategy_total
    )
    assert metrics["Benchmark Total Return"] == pytest.approx(expected_benchmark_total)
    assert metrics["Excess Return"] == pytest.approx(
        expected_strategy_total - expected_benchmark_total
    )


@pytest.mark.parametrize("trailing_value", [None, float("nan"), float("inf")])
def test_benchmark_metrics_trailing_invalid_strategy_returns_sync_horizon(
    trailing_value: float | None,
) -> None:
    """Verify trailing null/NaN/inf strategy returns cap the benchmark horizon."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(5)]
    strategy_results = pl.DataFrame(
        {
            "Date": dates,
            "strategy_returns": pl.Series(
                [0.0, 0.02, -0.01, 0.03, trailing_value], dtype=pl.Float64
            ),
        }
    )
    # Large benchmark jump on the invalid final day must not enter the span.
    benchmark_data = pl.DataFrame(
        {
            "Date": dates,
            "Close": [100.0, 101.0, 101.0, 103.02, 130.0],
        }
    )

    metrics = calculate_benchmark_relative_metrics(strategy_results, benchmark_data)

    expected_strategy_total = (1.02 * 0.99 * 1.03) - 1.0
    expected_benchmark_total = 103.02 / 100.0 - 1.0
    assert metrics["Benchmark Observations"] == 3
    assert metrics["Strategy Aligned Total Return"] == pytest.approx(
        expected_strategy_total
    )
    assert metrics["Benchmark Total Return"] == pytest.approx(expected_benchmark_total)
    assert metrics["Excess Return"] == pytest.approx(
        expected_strategy_total - expected_benchmark_total
    )


@pytest.mark.parametrize("leading_value", [None, float("nan"), float("inf")])
def test_benchmark_metrics_leading_invalid_strategy_return_with_prior_date(
    leading_value: float | None,
) -> None:
    """Verify invalid row-0 return with prior_date does not widen benchmark span."""
    prior_date = datetime.date(2020, 1, 1)
    validation_dates = [
        datetime.date(2020, 1, 2),
        datetime.date(2020, 1, 3),
        datetime.date(2020, 1, 4),
    ]
    strategy_results = pl.DataFrame(
        {
            "Date": validation_dates,
            "strategy_returns": pl.Series(
                [leading_value, 0.02, -0.01], dtype=pl.Float64
            ),
        }
    )
    # Benchmark jumps +10% between prior_date and validation day 0, then
    # matches strategy returns exactly on days 1 and 2.
    benchmark_data = pl.DataFrame(
        {
            "Date": [prior_date, *validation_dates],
            "Close": [100.0, 110.0, 112.2, 111.078],
        }
    )

    metrics = calculate_benchmark_relative_metrics(
        strategy_results,
        benchmark_data,
        prior_date=prior_date,
    )

    expected_total = (1.02 * 0.99) - 1.0
    assert metrics["Benchmark Observations"] == 2
    assert metrics["Strategy Aligned Total Return"] == pytest.approx(expected_total)
    assert metrics["Benchmark Total Return"] == pytest.approx(expected_total)
    assert metrics["Excess Return"] == pytest.approx(0.0)


def test_benchmark_metrics_duplicate_dates_do_not_fan_out_observations() -> None:
    """Verify joining effective span returns by _row_id prevents date fan-out."""
    strategy_results = pl.DataFrame(
        {
            "Date": [
                datetime.date(2020, 1, 1),
                datetime.date(2020, 1, 2),
                datetime.date(2020, 1, 2),
                datetime.date(2020, 1, 3),
            ],
            "strategy_returns": [0.0, 0.02, 0.01, 0.03],
        }
    )
    benchmark_data = pl.DataFrame(
        {
            "Date": [
                datetime.date(2020, 1, 1),
                datetime.date(2020, 1, 2),
                datetime.date(2020, 1, 3),
            ],
            "Close": [100.0, 101.0, 103.02],
        }
    )

    metrics = calculate_benchmark_relative_metrics(strategy_results, benchmark_data)

    # Matched daily intervals are row 1 (1/2, prev 1/1) and row 3 (1/3, prev 1/2).
    # Row 2 (1/2, prev 1/2) must not fan out row 1 during the effective join.
    matched_strategy = np.array([0.02, 0.03])
    matched_benchmark = np.array([0.01, 0.02])
    expected_beta = float(np.cov(matched_strategy, matched_benchmark)[0, 1]) / float(
        np.var(matched_benchmark, ddof=1)
    )
    expected_alpha = float(
        (np.mean(matched_strategy) - expected_beta * np.mean(matched_benchmark))
        * TRADING_DAYS_PER_YEAR
    )
    expected_strategy_total = (1.02 * 1.01 * 1.03) - 1.0
    expected_benchmark_total = 103.02 / 100.0 - 1.0

    assert metrics["Benchmark Observations"] == 2
    assert metrics["Beta"] == pytest.approx(expected_beta)
    assert metrics["Alpha"] == pytest.approx(expected_alpha)
    assert metrics["Strategy Aligned Total Return"] == pytest.approx(
        expected_strategy_total
    )
    assert metrics["Benchmark Total Return"] == pytest.approx(expected_benchmark_total)
    assert metrics["Excess Return"] == pytest.approx(
        expected_strategy_total - expected_benchmark_total
    )

    # Degenerate duplicate-date inputs still return undefined metrics cleanly.
    single_date_metrics = calculate_benchmark_relative_metrics(
        pl.DataFrame(
            {
                "Date": [datetime.date(2020, 1, 1)] * 3,
                "strategy_returns": [0.0, 0.01, 0.02],
            }
        ),
        pl.DataFrame(
            {
                "Date": [datetime.date(2020, 1, 1)] * 2,
                "Close": [100.0, 101.0],
            }
        ),
    )
    assert math.isnan(single_date_metrics["Strategy Aligned Total Return"])
    assert math.isnan(single_date_metrics["Beta"])
    assert single_date_metrics["Benchmark Observations"] == 0

    boundary_dup_metrics = calculate_benchmark_relative_metrics(
        pl.DataFrame(
            {
                "Date": [
                    datetime.date(2020, 1, 1),
                    datetime.date(2020, 1, 1),
                    datetime.date(2020, 1, 2),
                ],
                "strategy_returns": [0.0, 0.01, 0.02],
            }
        ),
        pl.DataFrame(
            {
                "Date": [
                    datetime.date(2020, 1, 1),
                    datetime.date(2020, 1, 1),
                    datetime.date(2020, 1, 2),
                ],
                "Close": [100.0, 101.0, 103.02],
            }
        ),
    )
    assert math.isnan(boundary_dup_metrics["Beta"])
    assert boundary_dup_metrics["Benchmark Observations"] == 1


@pytest.mark.parametrize(
    "invalid_value", [None, float("nan"), float("inf"), float("-inf")]
)
def test_benchmark_metrics_cold_start_leading_invalid_return_syncs_span(
    invalid_value: float | None,
) -> None:
    """Verify cold-start invalid row 1 advances benchmark span start."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(4)]
    strategy_results = pl.DataFrame(
        {
            "Date": dates,
            "strategy_returns": pl.Series(
                [0.0, invalid_value, 0.02, -0.01], dtype=pl.Float64
            ),
        }
    )
    # Benchmark jumps +10% on invalid row 1, then matches strategy exactly.
    benchmark_data = pl.DataFrame(
        {
            "Date": dates,
            "Close": [100.0, 110.0, 112.2, 111.078],
        }
    )

    metrics = calculate_benchmark_relative_metrics(strategy_results, benchmark_data)

    expected_total = (1.02 * 0.99) - 1.0
    assert metrics["Benchmark Observations"] == 2
    assert metrics["Strategy Aligned Total Return"] == pytest.approx(expected_total)
    assert metrics["Benchmark Total Return"] == pytest.approx(expected_total)
    assert metrics["Excess Return"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "second_invalid", [None, float("nan"), float("inf"), float("-inf")]
)
def test_benchmark_metrics_two_leading_invalid_returns_with_prior_date(
    second_invalid: float | None,
) -> None:
    """Verify two consecutive leading invalid returns with prior_date sync span."""
    prior_date = datetime.date(2020, 1, 1)
    validation_dates = [
        datetime.date(2020, 1, 2),
        datetime.date(2020, 1, 3),
        datetime.date(2020, 1, 4),
        datetime.date(2020, 1, 5),
    ]
    strategy_results = pl.DataFrame(
        {
            "Date": validation_dates,
            "strategy_returns": pl.Series(
                [None, second_invalid, 0.02, -0.01], dtype=pl.Float64
            ),
        }
    )
    benchmark_data = pl.DataFrame(
        {
            "Date": [prior_date, *validation_dates],
            "Close": [95.0, 100.0, 110.0, 112.2, 111.078],
        }
    )

    metrics = calculate_benchmark_relative_metrics(
        strategy_results,
        benchmark_data,
        prior_date=prior_date,
    )

    expected_total = (1.02 * 0.99) - 1.0
    assert metrics["Benchmark Observations"] == 2
    assert metrics["Strategy Aligned Total Return"] == pytest.approx(expected_total)
    assert metrics["Benchmark Total Return"] == pytest.approx(expected_total)
    assert metrics["Excess Return"] == pytest.approx(0.0)


def test_benchmark_metrics_duplicate_dates_both_sides_match_unique_control() -> None:
    """Verify repeated dates on both sides stay 1-to-1 with unique control."""
    d1 = datetime.date(2020, 1, 1)
    d2 = datetime.date(2020, 1, 2)
    d3 = datetime.date(2020, 1, 3)

    control = calculate_benchmark_relative_metrics(
        pl.DataFrame({"Date": [d1, d2, d3], "strategy_returns": [0.0, 0.02, 0.04]}),
        pl.DataFrame({"Date": [d1, d2, d3], "Close": [100.0, 101.0, 103.02]}),
    )
    duplicated = calculate_benchmark_relative_metrics(
        pl.DataFrame(
            {
                "Date": [d1, d2, d2, d2, d3],
                "strategy_returns": [0.0, 0.02, 0.005, -0.004, 0.04],
            }
        ),
        pl.DataFrame(
            {
                "Date": [d1, d2, d2, d2, d3],
                "Close": [100.0, 101.0, 101.5, 101.0, 103.02],
            }
        ),
    )

    assert duplicated["Benchmark Observations"] == 2.0
    assert duplicated["Beta"] == pytest.approx(control["Beta"])
    assert duplicated["Alpha"] == pytest.approx(control["Alpha"])
    assert math.isfinite(duplicated["Information Ratio"])
    assert duplicated["Information Ratio"] == pytest.approx(
        control["Information Ratio"]
    )


def test_benchmark_metrics_four_identical_dates_both_sides_undefined_zero_obs() -> None:
    """Verify four identical dates on both sides return undefined with 0 obs."""
    same_dates = [datetime.date(2020, 1, 1)] * 4
    metrics = calculate_benchmark_relative_metrics(
        pl.DataFrame(
            {
                "Date": same_dates,
                "strategy_returns": [0.0, 0.01, 0.02, 0.03],
            }
        ),
        pl.DataFrame(
            {
                "Date": same_dates,
                "Close": [100.0, 101.0, 102.0, 103.0],
            }
        ),
    )

    assert metrics["Benchmark Observations"] == 0.0
    for key, value in metrics.items():
        if key != "Benchmark Observations":
            assert math.isnan(value)


def test_benchmark_metrics_intraday_timestamps_same_day_do_not_multiply() -> None:
    """Verify distinct intraday timestamps on the same day do not fan out."""
    intraday_dts = [
        datetime.datetime(2020, 1, 1, 9, 30, tzinfo=datetime.UTC),
        datetime.datetime(2020, 1, 1, 16, 0, tzinfo=datetime.UTC),
        datetime.datetime(2020, 1, 2, 9, 30, tzinfo=datetime.UTC),
        datetime.datetime(2020, 1, 2, 16, 0, tzinfo=datetime.UTC),
        datetime.datetime(2020, 1, 3, 9, 30, tzinfo=datetime.UTC),
        datetime.datetime(2020, 1, 3, 16, 0, tzinfo=datetime.UTC),
    ]
    strategy_results = pl.DataFrame(
        {
            "Date": intraday_dts,
            "strategy_returns": [0.0, 0.005, 0.02, -0.003, 0.03, 0.004],
        }
    )
    benchmark_data = pl.DataFrame(
        {
            "Date": intraday_dts,
            "Close": [99.0, 100.0, 101.0, 101.0, 103.02, 103.5],
        }
    )
    control = calculate_benchmark_relative_metrics(
        pl.DataFrame(
            {
                "Date": [
                    datetime.date(2020, 1, 1),
                    datetime.date(2020, 1, 2),
                    datetime.date(2020, 1, 3),
                ],
                "strategy_returns": [0.0, 0.02, 0.03],
            }
        ),
        pl.DataFrame(
            {
                "Date": [
                    datetime.date(2020, 1, 1),
                    datetime.date(2020, 1, 2),
                    datetime.date(2020, 1, 3),
                ],
                "Close": [100.0, 101.0, 103.02],
            }
        ),
    )

    metrics = calculate_benchmark_relative_metrics(strategy_results, benchmark_data)

    assert metrics["Benchmark Observations"] == 2.0
    assert metrics["Beta"] == pytest.approx(control["Beta"])
    assert metrics["Alpha"] == pytest.approx(control["Alpha"])


def test_benchmark_metrics_duplicate_starting_dates_sync_cumulative_returns() -> None:
    """Verify repeated starting dates use the final start close for benchmark."""
    dates = [
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 2),
        datetime.date(2020, 1, 3),
    ]
    strategy_results = pl.DataFrame(
        {
            "Date": dates,
            "strategy_returns": [0.0, 0.10, 0.02, -0.01],
        }
    )
    benchmark_data = pl.DataFrame(
        {
            "Date": dates,
            "Close": [100.0, 110.0, 112.2, 111.078],
        }
    )

    metrics = calculate_benchmark_relative_metrics(strategy_results, benchmark_data)

    expected_total = (1.02 * 0.99) - 1.0
    assert metrics["Benchmark Observations"] == 2.0
    assert metrics["Strategy Aligned Total Return"] == pytest.approx(expected_total)
    assert metrics["Benchmark Total Return"] == pytest.approx(expected_total)
    assert metrics["Excess Return"] == pytest.approx(0.0)


@pytest.mark.parametrize("null_date_dtype", [pl.Date, pl.Null])
def test_benchmark_metrics_all_null_dates_return_undefined_zero_obs(
    null_date_dtype: pl.DataType,
) -> None:
    """Verify entirely null Date columns return undefined metrics with 0 obs."""
    valid_dates = [
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 2),
        datetime.date(2020, 1, 3),
    ]
    null_dates = pl.Series("Date", [None, None, None], dtype=null_date_dtype)

    null_strategy_metrics = calculate_benchmark_relative_metrics(
        pl.DataFrame({"Date": null_dates, "strategy_returns": [0.0, 0.01, 0.02]}),
        pl.DataFrame({"Date": valid_dates, "Close": [100.0, 101.0, 103.02]}),
    )
    null_benchmark_metrics = calculate_benchmark_relative_metrics(
        pl.DataFrame({"Date": valid_dates, "strategy_returns": [0.0, 0.01, 0.02]}),
        pl.DataFrame({"Date": null_dates, "Close": [100.0, 101.0, 103.02]}),
    )

    for metrics in (null_strategy_metrics, null_benchmark_metrics):
        assert metrics["Benchmark Observations"] == 0.0
        for key, value in metrics.items():
            if key != "Benchmark Observations":
                assert math.isnan(value)


def test_benchmark_metrics_iso_date_strings_join_against_pl_date() -> None:
    """Verify ISO date string columns cast cleanly to pl.Date for joins."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(4)]
    iso_dates = [d.isoformat() for d in dates]
    strategy_returns = [0.0, 0.02, -0.01, 0.03]
    benchmark_closes = [100.0, 101.0, 101.0, 103.02]

    baseline = calculate_benchmark_relative_metrics(
        pl.DataFrame({"Date": dates, "strategy_returns": strategy_returns}),
        pl.DataFrame({"Date": dates, "Close": benchmark_closes}),
    )
    str_strategy_vs_date_benchmark = calculate_benchmark_relative_metrics(
        pl.DataFrame({"Date": iso_dates, "strategy_returns": strategy_returns}),
        pl.DataFrame({"Date": dates, "Close": benchmark_closes}),
    )
    date_strategy_vs_str_benchmark = calculate_benchmark_relative_metrics(
        pl.DataFrame({"Date": dates, "strategy_returns": strategy_returns}),
        pl.DataFrame({"Date": iso_dates, "Close": benchmark_closes}),
    )

    expected_strategy_total = (1.02 * 0.99 * 1.03) - 1.0
    expected_benchmark_total = 103.02 / 100.0 - 1.0
    for variant in (str_strategy_vs_date_benchmark, date_strategy_vs_str_benchmark):
        assert variant["Benchmark Observations"] == 3.0
        assert variant["Strategy Aligned Total Return"] == pytest.approx(
            expected_strategy_total
        )
        assert variant["Benchmark Total Return"] == pytest.approx(
            expected_benchmark_total
        )
        for key, expected in baseline.items():
            assert variant[key] == pytest.approx(expected)


@pytest.mark.parametrize("omit_benchmark_date", [False, True])
def test_benchmark_metrics_leading_gap_with_missing_benchmark_close_syncs_span(
    omit_benchmark_date: bool,
) -> None:
    """Verify missing benchmark close on leading gap date advances span start."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(5)]
    strategy_results = pl.DataFrame(
        {
            "Date": dates,
            "strategy_returns": pl.Series(
                [0.0, None, 0.0, 0.02, -0.01], dtype=pl.Float64
            ),
        }
    )
    if omit_benchmark_date:
        benchmark_data = pl.DataFrame(
            {
                "Date": [dates[0], dates[2], dates[3], dates[4]],
                "Close": [100.0, 110.0, 112.2, 111.078],
            }
        )
    else:
        benchmark_data = pl.DataFrame(
            {
                "Date": dates,
                "Close": pl.Series(
                    [100.0, None, 110.0, 112.2, 111.078], dtype=pl.Float64
                ),
            }
        )

    metrics = calculate_benchmark_relative_metrics(strategy_results, benchmark_data)

    expected_total = (1.02 * 0.99) - 1.0
    assert metrics["Benchmark Observations"] == 2.0
    assert metrics["Strategy Aligned Total Return"] == pytest.approx(expected_total)
    assert metrics["Benchmark Total Return"] == pytest.approx(expected_total)
    assert metrics["Excess Return"] == pytest.approx(0.0)


def test_benchmark_metrics_trailing_invalid_duplicate_date_caps_end_close() -> None:
    """Verify trailing invalid duplicate on pl.Date does not extend end close."""
    d1 = datetime.date(2020, 1, 1)
    d2 = datetime.date(2020, 1, 2)
    d3 = datetime.date(2020, 1, 3)
    dates = [d1, d2, d3, d3]
    strategy_results = pl.DataFrame(
        {
            "Date": dates,
            "strategy_returns": pl.Series([0.0, 0.02, -0.01, None], dtype=pl.Float64),
        }
    )
    benchmark_data = pl.DataFrame(
        {
            "Date": dates,
            "Close": [100.0, 102.0, 100.98, 130.0],
        }
    )

    metrics = calculate_benchmark_relative_metrics(strategy_results, benchmark_data)

    expected_total = (1.02 * 0.99) - 1.0
    assert metrics["Benchmark Observations"] == 2.0
    assert metrics["Strategy Aligned Total Return"] == pytest.approx(expected_total)
    assert metrics["Benchmark Total Return"] == pytest.approx(expected_total)
    assert metrics["Excess Return"] == pytest.approx(0.0)


def test_benchmark_metrics_trailing_invalid_intraday_datetime_caps_end_close() -> None:
    """Verify trailing invalid intraday timestamp does not extend end close."""
    dts = [
        datetime.datetime(2020, 1, 1, 16, 0, tzinfo=datetime.UTC),
        datetime.datetime(2020, 1, 2, 16, 0, tzinfo=datetime.UTC),
        datetime.datetime(2020, 1, 3, 14, 0, tzinfo=datetime.UTC),
        datetime.datetime(2020, 1, 3, 16, 0, tzinfo=datetime.UTC),
    ]
    strategy_results = pl.DataFrame(
        {
            "Date": dts,
            "strategy_returns": pl.Series([0.0, 0.02, -0.01, None], dtype=pl.Float64),
        }
    )
    benchmark_data = pl.DataFrame(
        {
            "Date": dts,
            "Close": [100.0, 102.0, 100.98, 130.0],
        }
    )

    metrics = calculate_benchmark_relative_metrics(strategy_results, benchmark_data)

    expected_total = (1.02 * 0.99) - 1.0
    assert metrics["Benchmark Observations"] == 2.0
    assert metrics["Strategy Aligned Total Return"] == pytest.approx(expected_total)
    assert metrics["Benchmark Total Return"] == pytest.approx(expected_total)
    assert metrics["Excess Return"] == pytest.approx(0.0)

    # When all valid benchmark timestamps on last_shared_date are strictly
    # later than the final valid strategy timestamp, fall back to the day's
    # last benchmark close.
    later_benchmark = pl.DataFrame(
        {
            "Date": [
                datetime.datetime(2020, 1, 1, 16, 0, tzinfo=datetime.UTC),
                datetime.datetime(2020, 1, 2, 16, 0, tzinfo=datetime.UTC),
                datetime.datetime(2020, 1, 3, 15, 0, tzinfo=datetime.UTC),
                datetime.datetime(2020, 1, 3, 16, 0, tzinfo=datetime.UTC),
            ],
            "Close": [100.0, 102.0, 100.98, 105.0],
        }
    )
    fallback_metrics = calculate_benchmark_relative_metrics(
        strategy_results, later_benchmark
    )
    assert fallback_metrics["Benchmark Total Return"] == pytest.approx(0.05)


def test_benchmark_metrics_multi_session_intraday_minute_bars() -> None:
    """Verify multi-session minute bars stay linear without Cartesian blow-up."""
    sessions = 5
    bars_per_session = 390
    timestamps: list[datetime.datetime] = []
    strategy_returns: list[float] = []
    benchmark_closes: list[float] = []
    price = 100.0
    for day in range(sessions):
        session_start = datetime.datetime(2020, 1, 6 + day, 9, 30, tzinfo=datetime.UTC)
        for minute in range(bars_per_session):
            timestamps.append(session_start + datetime.timedelta(minutes=minute))
            if day == 0 and minute == 0:
                ret = 0.0
            else:
                # Deterministic alternating small returns across sessions.
                ret = 0.0001 if (day + minute) % 2 == 0 else -0.00005
                price *= 1.0 + ret
            strategy_returns.append(ret)
            benchmark_closes.append(price)

    strategy_results = pl.DataFrame(
        {"Date": timestamps, "strategy_returns": strategy_returns}
    )
    benchmark_data = pl.DataFrame({"Date": timestamps, "Close": benchmark_closes})

    metrics = calculate_benchmark_relative_metrics(strategy_results, benchmark_data)

    # First session is span_start_date; compounding spans sessions 1..4.
    session_1_start = bars_per_session
    expected_total = benchmark_closes[-1] / benchmark_closes[session_1_start - 1] - 1.0
    assert metrics["Benchmark Observations"] == float(sessions - 1)
    assert metrics["Strategy Aligned Total Return"] == pytest.approx(expected_total)
    assert metrics["Benchmark Total Return"] == pytest.approx(expected_total)
    assert metrics["Excess Return"] == pytest.approx(0.0, abs=1e-12)


def test_benchmark_metrics_empty_inputs_return_undefined_zero_obs() -> None:
    """Verify empty strategy or benchmark frames return undefined metrics."""
    empty_strategy = pl.DataFrame(
        schema={"Date": pl.Date, "strategy_returns": pl.Float64}
    )
    empty_benchmark = pl.DataFrame(schema={"Date": pl.Date, "Close": pl.Float64})
    valid_strategy = pl.DataFrame(
        {"Date": [datetime.date(2020, 1, 1)], "strategy_returns": [0.0]}
    )
    valid_benchmark = pl.DataFrame(
        {"Date": [datetime.date(2020, 1, 1)], "Close": [100.0]}
    )

    for strat_df, bench_df in (
        (empty_strategy, valid_benchmark),
        (valid_strategy, empty_benchmark),
    ):
        metrics = calculate_benchmark_relative_metrics(strat_df, bench_df)
        assert metrics["Benchmark Observations"] == 0.0
        for key, value in metrics.items():
            if key != "Benchmark Observations":
                assert math.isnan(value)


def test_norm_ppf_matches_normal_cdf_across_domain() -> None:
    """Verify Acklam inverse normal CDF round-trips within 1.15e-9."""
    test_probabilities = [
        1e-9,
        1e-6,
        0.001,
        0.01,
        0.02424,
        0.02425,
        0.1,
        0.25,
        0.5,
        0.75,
        0.9,
        0.97575,
        0.97576,
        0.99,
        0.999,
        1.0 - 1e-6,
        1.0 - 1e-9,
    ]
    for prob in test_probabilities:
        z = _norm_ppf(prob)
        recovered = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
        assert recovered == pytest.approx(prob, abs=1.15e-9)

    assert _norm_ppf(0.5) == pytest.approx(0.0, abs=1e-12)
    assert _norm_ppf(0.05) == pytest.approx(-_norm_ppf(0.95), abs=1e-9)

    for bad_p in (0.0, 1.0, -0.1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="strictly inside"):
            _norm_ppf(bad_p)


def test_calculate_deflated_sharpe_ratio_monotonic_in_trials_and_variance() -> None:
    """Verify higher trial count and higher Sharpe variance both lower DSR."""
    rng = np.random.default_rng(42)
    returns = rng.normal(loc=0.0012, scale=0.01, size=252)

    dsr_1 = calculate_deflated_sharpe_ratio(returns, n_trials=1)
    dsr_5 = calculate_deflated_sharpe_ratio(returns, n_trials=5)
    dsr_50 = calculate_deflated_sharpe_ratio(returns, n_trials=50)
    dsr_500 = calculate_deflated_sharpe_ratio(returns, n_trials=500)

    assert 0.0 <= dsr_500 < dsr_50 < dsr_5 < dsr_1 <= 1.0

    # Higher variance across trials increases expected max Sharpe, lowering DSR.
    dsr_low_var = calculate_deflated_sharpe_ratio(
        returns, n_trials=20, sharpe_variance=0.0005
    )
    dsr_high_var = calculate_deflated_sharpe_ratio(
        returns, n_trials=20, sharpe_variance=0.01
    )
    assert dsr_high_var < dsr_low_var

    # Non-positive sharpe_variance falls back to default 1 / (n_obs - 1).
    dsr_default = calculate_deflated_sharpe_ratio(returns, n_trials=20)
    dsr_zero_var = calculate_deflated_sharpe_ratio(
        returns, n_trials=20, sharpe_variance=0.0
    )
    dsr_neg_var = calculate_deflated_sharpe_ratio(
        returns, n_trials=20, sharpe_variance=-0.5
    )
    assert dsr_zero_var == pytest.approx(dsr_default)
    assert dsr_neg_var == pytest.approx(dsr_default)

    # Higher risk-free rate reduces excess returns and lowers DSR.
    dsr_rf = calculate_deflated_sharpe_ratio(
        returns, n_trials=10, risk_free_rate_annual=0.05
    )
    dsr_no_rf = calculate_deflated_sharpe_ratio(
        returns, n_trials=10, risk_free_rate_annual=0.0
    )
    assert dsr_rf < dsr_no_rf


def test_calculate_deflated_sharpe_ratio_single_trial_matches_psr() -> None:
    """Verify n_trials=1 equals the Probabilistic Sharpe Ratio formula."""
    returns = np.array([0.01, -0.005, 0.02, 0.005, -0.01, 0.015, 0.008, -0.002])
    dsr = calculate_deflated_sharpe_ratio(returns, n_trials=1)
    dsr_with_var = calculate_deflated_sharpe_ratio(
        returns, n_trials=1, sharpe_variance=0.5
    )

    mean_r = float(np.mean(returns))
    std_r = float(np.std(returns, ddof=1))
    std_pop = float(np.std(returns, ddof=0))
    sr_hat = mean_r / std_r
    z_vals = (returns - mean_r) / std_pop
    g3 = float(np.mean(z_vals**3))
    g4 = float(np.mean(z_vals**4))
    denom = math.sqrt(1.0 - g3 * sr_hat + ((g4 - 1.0) / 4.0) * sr_hat**2)
    z_psr = sr_hat * math.sqrt(len(returns) - 1) / denom
    expected_psr = 0.5 * (1.0 + math.erf(z_psr / math.sqrt(2.0)))

    assert dsr == pytest.approx(expected_psr)
    assert dsr_with_var == pytest.approx(expected_psr)

    # Small-N bimodal series preserves Pearson's inequality (gamma_4 >= 1).
    bimodal_dsr = calculate_deflated_sharpe_ratio(
        np.array([0.1, 0.11, 0.1, 0.11]), n_trials=1
    )
    assert math.isfinite(bimodal_dsr)
    assert bimodal_dsr == pytest.approx(1.0)


def test_calculate_deflated_sharpe_ratio_degenerate_and_invalid_inputs() -> None:
    """Verify degenerate series return NaN and invalid args raise ValueError."""
    assert math.isnan(calculate_deflated_sharpe_ratio([], n_trials=1))
    assert math.isnan(calculate_deflated_sharpe_ratio([0.01, 0.02], n_trials=1))
    assert math.isnan(
        calculate_deflated_sharpe_ratio([0.01, float("nan"), float("inf")], n_trials=1)
    )
    assert math.isnan(calculate_deflated_sharpe_ratio([0.01, 0.01, 0.01], n_trials=5))

    # Non-finite values are filtered before computing DSR on valid remainder.
    valid = [0.01, -0.005, 0.02, 0.008, -0.003]
    padded = [float("nan"), *valid, float("inf")]
    assert calculate_deflated_sharpe_ratio(padded, n_trials=5) == pytest.approx(
        calculate_deflated_sharpe_ratio(valid, n_trials=5)
    )

    with pytest.raises(ValueError, match="n_trials"):
        calculate_deflated_sharpe_ratio(valid, n_trials=0)
    with pytest.raises(ValueError, match="n_trials"):
        calculate_deflated_sharpe_ratio(valid, n_trials=-2)
    with pytest.raises(ValueError, match="n_trials"):
        calculate_deflated_sharpe_ratio(valid, n_trials=True)
    with pytest.raises(ValueError, match="annualisation_factor"):
        calculate_deflated_sharpe_ratio(valid, n_trials=1, annualisation_factor=0.0)
    with pytest.raises(ValueError, match="annualisation_factor"):
        calculate_deflated_sharpe_ratio(valid, n_trials=1, annualisation_factor=-252.0)
    with pytest.raises(ValueError, match="risk_free_rate_annual"):
        calculate_deflated_sharpe_ratio(valid, n_trials=1, risk_free_rate_annual=-1.0)
