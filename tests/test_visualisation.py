"""Tests for visualisation helpers."""

import datetime
import math

import pandas as pd
import polars as pl
import pytest

from quant_trading_strategy_backtester import visualisation
from quant_trading_strategy_backtester.visualisation import (
    calculate_monthly_returns,
    display_returns_by_month,
)


def test_calculate_monthly_returns_includes_day_one_return() -> None:
    """Verify day-1 return is in single-month and cumulative returns."""
    daily_returns = [-0.01, 0.05, 0.02]
    results = pl.DataFrame(
        {
            "Date": [
                datetime.date(2024, 1, 2),
                datetime.date(2024, 1, 3),
                datetime.date(2024, 1, 4),
            ],
            "strategy_returns": daily_returns,
        }
    )

    monthly = calculate_monthly_returns(results)

    expected = round((math.prod(1 + r for r in daily_returns) - 1) * 100, 2)
    assert monthly["Month (YYYY-MM)"].to_list() == ["2024-01"]
    assert monthly["Monthly Return (%)"].to_list() == pytest.approx([expected])
    assert monthly["Cumulative Return (%)"].to_list() == pytest.approx([expected])
    assert expected == 6.03


def test_calculate_monthly_returns_multi_month_captures_boundary_and_compounds() -> (
    None
):
    """Verify month-boundary returns and unrounded cumulative compounding."""
    jan_returns = [-0.005, 0.02, 0.01]
    feb_returns = [0.04, -0.01]
    mar_returns = [0.0155, 0.01]
    all_returns = jan_returns + feb_returns + mar_returns

    results = pl.DataFrame(
        {
            "Date": [
                datetime.date(2024, 1, 2),
                datetime.date(2024, 1, 15),
                datetime.date(2024, 1, 31),
                datetime.date(2024, 2, 1),
                datetime.date(2024, 2, 20),
                datetime.date(2024, 3, 1),
                datetime.date(2024, 3, 28),
            ],
            "strategy_returns": all_returns,
        }
    )

    monthly = calculate_monthly_returns(results)

    jan_factor = math.prod(1 + r for r in jan_returns)
    feb_factor = math.prod(1 + r for r in feb_returns)
    mar_factor = math.prod(1 + r for r in mar_returns)
    overall_return = round((math.prod(1 + r for r in all_returns) - 1) * 100, 2)

    assert monthly["Month (YYYY-MM)"].to_list() == ["2024-01", "2024-02", "2024-03"]
    assert monthly["Monthly Return (%)"].to_list() == pytest.approx(
        [
            round((jan_factor - 1) * 100, 2),
            round((feb_factor - 1) * 100, 2),
            round((mar_factor - 1) * 100, 2),
        ]
    )
    # Compounding unrounded factors gives 5.54% in 2024-02 rather than 5.53%.
    assert monthly["Cumulative Return (%)"].to_list() == pytest.approx(
        [
            round((jan_factor - 1) * 100, 2),
            round((jan_factor * feb_factor - 1) * 100, 2),
            overall_return,
        ]
    )
    assert monthly["Cumulative Return (%)"][1] == 5.54
    assert monthly["Cumulative Return (%)"][-1] == overall_return


def test_calculate_monthly_returns_sorts_unsorted_dates() -> None:
    """Verify unsorted input dates produce chronologically ordered months."""
    results = pl.DataFrame(
        {
            "Date": [
                datetime.date(2024, 3, 15),
                datetime.date(2024, 1, 20),
                datetime.date(2024, 2, 2),
                datetime.date(2024, 1, 2),
                datetime.date(2024, 3, 1),
                datetime.date(2024, 2, 1),
            ],
            "strategy_returns": [0.01, 0.02, -0.01, -0.005, 0.0155, 0.04],
        }
    )

    monthly = calculate_monthly_returns(results)

    jan_factor = (1 - 0.005) * (1 + 0.02)
    feb_factor = (1 + 0.04) * (1 - 0.01)
    mar_factor = (1 + 0.0155) * (1 + 0.01)

    assert monthly["Month (YYYY-MM)"].to_list() == ["2024-01", "2024-02", "2024-03"]
    assert monthly["Monthly Return (%)"].to_list() == pytest.approx(
        [
            round((jan_factor - 1) * 100, 2),
            round((feb_factor - 1) * 100, 2),
            round((mar_factor - 1) * 100, 2),
        ]
    )
    assert monthly["Cumulative Return (%)"].to_list() == pytest.approx(
        [
            round((jan_factor - 1) * 100, 2),
            round((jan_factor * feb_factor - 1) * 100, 2),
            round((jan_factor * feb_factor * mar_factor - 1) * 100, 2),
        ]
    )


def test_calculate_monthly_returns_empty_dataframe() -> None:
    """Verify empty input returns an empty DataFrame with expected columns."""
    empty_results = pl.DataFrame(
        schema={"Date": pl.Date, "strategy_returns": pl.Float64}
    )

    monthly = calculate_monthly_returns(empty_results)

    assert monthly.is_empty()
    assert monthly.columns == [
        "Month (YYYY-MM)",
        "Monthly Return (%)",
        "Cumulative Return (%)",
    ]


def test_display_returns_by_month_renders_calculated_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify display_returns_by_month delegates to calculate_monthly_returns."""
    captured: dict[str, object] = {}

    monkeypatch.setattr(
        visualisation.st,
        "subheader",
        lambda text: captured.setdefault("subheader", text),
    )
    monkeypatch.setattr(
        visualisation.st,
        "write",
        lambda text: captured.setdefault("write", text),
    )
    monkeypatch.setattr(
        visualisation.st,
        "dataframe",
        lambda df, **kwargs: captured.update({"df": df, "kwargs": kwargs}),
    )

    results = pl.DataFrame(
        {
            "Date": [datetime.date(2024, 1, 2), datetime.date(2024, 2, 1)],
            "strategy_returns": [0.02, 0.03],
        }
    )
    display_returns_by_month(results)

    assert captured["subheader"] == "Returns by Month"
    assert isinstance(captured["df"], pd.DataFrame)
    assert captured["df"].to_dict(orient="list") == {
        "Month (YYYY-MM)": ["2024-01", "2024-02"],
        "Monthly Return (%)": [2.0, 3.0],
        "Cumulative Return (%)": [2.0, 5.06],
    }
    assert captured["kwargs"] == {"width": "content", "hide_index": True}

    captured.clear()
    display_returns_by_month(
        pl.DataFrame(schema={"Date": pl.Date, "strategy_returns": pl.Float64})
    )
    assert captured["write"] == "No data available for monthly performance calculation."


def test_calculate_monthly_returns_clamps_bankrupt_compounding() -> None:
    """Verify bankruptcy clamps monthly and cumulative returns cleanly."""
    results = pl.DataFrame(
        {
            "Date": [
                datetime.date(2024, 1, 2),
                datetime.date(2024, 1, 15),
                datetime.date(2024, 1, 20),
                datetime.date(2024, 2, 1),
                datetime.date(2024, 3, 1),
            ],
            "strategy_returns": [0.05, -1.5, 0.2, 0.1, -1.5],
        }
    )

    monthly = calculate_monthly_returns(results)

    assert monthly["Month (YYYY-MM)"].to_list() == ["2024-01", "2024-02", "2024-03"]
    assert monthly["Monthly Return (%)"].to_list() == pytest.approx([-100.0, 0.0, 0.0])
    assert monthly["Cumulative Return (%)"].to_list() == pytest.approx(
        [-100.0, -100.0, -100.0]
    )


def test_plot_equity_curve_separates_exits_to_flat_from_short_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify closing a long position is marked as exit rather than short."""
    figs: list[object] = []
    monkeypatch.setattr(visualisation.st, "subheader", lambda *_a, **_k: None)
    monkeypatch.setattr(visualisation.st, "plotly_chart", figs.append)

    dates = [datetime.date(2024, 1, day) for day in range(1, 6)]
    results = pl.DataFrame(
        {
            "Date": dates,
            "equity_curve": [100_000.0, 101_000.0, 102_000.0, 101_500.0, 103_000.0],
            "signal": [1.0, 0.0, -1.0, 0.0, 1.0],
            "position_change": [1.0, -1.0, -1.0, 1.0, 1.0],
        }
    )

    visualisation.plot_equity_curve(results, "AAPL", "Apple Inc.", is_pairs=False)
    visualisation.plot_equity_curve(
        results, "AAPL vs. MSFT", "Apple vs. Microsoft", is_pairs=True
    )

    single_traces = {trace.name: list(trace.x) for trace in figs[0].data}  # type: ignore[attr-defined]
    assert single_traces["Buy"] == [dates[0], dates[4]]
    assert single_traces["Sell"] == [dates[2]]
    assert single_traces["Exit to Flat"] == [dates[1], dates[3]]

    pairs_traces = {trace.name: list(trace.x) for trace in figs[1].data}  # type: ignore[attr-defined]
    assert pairs_traces["Long Spread"] == [dates[0], dates[4]]
    assert pairs_traces["Short Spread"] == [dates[2]]
    assert pairs_traces["Exit Spread"] == [dates[1], dates[3]]


def test_plot_equity_curve_classifies_partial_position_reductions_by_direction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify partial position reductions use position_change direction."""
    figs: list[object] = []
    monkeypatch.setattr(visualisation.st, "subheader", lambda *_a, **_k: None)
    monkeypatch.setattr(visualisation.st, "plotly_chart", figs.append)

    dates = [datetime.date(2024, 1, day) for day in range(1, 7)]
    results = pl.DataFrame(
        {
            "Date": dates,
            "equity_curve": [
                100_000.0,
                101_000.0,
                101_500.0,
                100_800.0,
                101_200.0,
                102_000.0,
            ],
            "signal": [1.0, 0.5, 0.0, -1.0, -0.5, 0.0],
            "position_change": [1.0, -0.5, -0.5, -1.0, 0.5, 0.5],
        }
    )

    visualisation.plot_equity_curve(results, "AAPL", "Apple Inc.", is_pairs=False)
    visualisation.plot_equity_curve(
        results, "AAPL vs. MSFT", "Apple vs. Microsoft", is_pairs=True
    )

    single_traces = {trace.name: list(trace.x) for trace in figs[0].data}  # type: ignore[attr-defined]
    assert single_traces["Buy"] == [dates[0], dates[4]]
    assert single_traces["Sell"] == [dates[1], dates[3]]
    assert single_traces["Exit to Flat"] == [dates[2], dates[5]]

    pairs_traces = {trace.name: list(trace.x) for trace in figs[1].data}  # type: ignore[attr-defined]
    assert pairs_traces["Long Spread"] == [dates[0], dates[4]]
    assert pairs_traces["Short Spread"] == [dates[1], dates[3]]
    assert pairs_traces["Exit Spread"] == [dates[2], dates[5]]


def test_plot_equity_curve_without_signal_column_uses_position_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify plot_equity_curve falls back to position_change without signal."""
    figs: list[object] = []
    monkeypatch.setattr(visualisation.st, "subheader", lambda *_a, **_k: None)
    monkeypatch.setattr(visualisation.st, "plotly_chart", figs.append)

    dates = [datetime.date(2024, 1, day) for day in range(1, 5)]
    results = pl.DataFrame(
        {
            "Date": dates,
            "equity_curve": [100_000.0, 101_000.0, 100_500.0, 102_000.0],
            "position_change": [1.0, 0.0, -1.0, 1.0],
        }
    )

    visualisation.plot_equity_curve(results, "AAPL", "Apple Inc.", is_pairs=False)
    visualisation.plot_equity_curve(
        results, "AAPL vs. MSFT", "Apple vs. Microsoft", is_pairs=True
    )

    single_traces = {trace.name: list(trace.x) for trace in figs[0].data}  # type: ignore[attr-defined]
    assert single_traces["Buy"] == [dates[0], dates[3]]
    assert single_traces["Sell"] == [dates[2]]
    assert "Exit to Flat" not in single_traces

    pairs_traces = {trace.name: list(trace.x) for trace in figs[1].data}  # type: ignore[attr-defined]
    assert pairs_traces["Long Spread"] == [dates[0], dates[3]]
    assert pairs_traces["Short Spread"] == [dates[2]]
    assert "Exit Spread" not in pairs_traces


def test_plot_pairs_spread_separates_exit_spread_from_short_spread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify closing a long spread plots as Exit Spread, not Short Spread."""
    figs: list[object] = []
    monkeypatch.setattr(visualisation.st, "subheader", lambda *_a, **_k: None)
    monkeypatch.setattr(visualisation.st, "plotly_chart", figs.append)

    dates = [datetime.date(2024, 1, day) for day in range(1, 5)]
    results = pl.DataFrame(
        {
            "Date": dates,
            "z_score": [-2.3, -0.2, 2.4, 0.1],
            "signal": [1.0, 0.0, -1.0, 0.0],
            "position_change": [1.0, -1.0, -1.0, 1.0],
        }
    )

    visualisation.plot_pairs_spread(
        results,
        "AAPL vs. MSFT",
        "Apple vs. Microsoft",
        entry_z_score=2.0,
        exit_z_score=0.5,
    )

    traces = {trace.name: list(trace.x) for trace in figs[0].data}  # type: ignore[attr-defined]
    assert traces["Long Spread"] == [dates[0]]
    assert traces["Short Spread"] == [dates[2]]
    assert traces["Exit Spread"] == [dates[1], dates[3]]


def test_plot_equity_curve_benchmark_overlay_dollar_and_percentage_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify benchmark overlay normalises cleanly in dollar and % modes."""
    figs: list[object] = []
    monkeypatch.setattr(visualisation.st, "subheader", lambda *_a, **_k: None)
    monkeypatch.setattr(visualisation.st, "plotly_chart", figs.append)

    dates = [datetime.date(2024, 1, day) for day in range(1, 5)]
    # Mix timezone-aware Datetime in results with plain Date in benchmark.
    dt_dates = [
        datetime.datetime(d.year, d.month, d.day, 0, 0, tzinfo=datetime.UTC)
        for d in dates
    ]
    results = pl.DataFrame(
        {
            "Date": dt_dates,
            "equity_curve": [10_000.0, 10_500.0, 10_200.0, 11_000.0],
            "cumulative_returns": [1.0, 1.05, 1.02, 1.10],
            "signal": [1.0, 1.0, 1.0, 1.0],
            "position_change": [1.0, 0.0, 0.0, 0.0],
        }
    )
    benchmark_data = pl.DataFrame(
        {
            "Date": [datetime.date(2023, 12, 29), *dates],
            "Close": [95.0, 100.0, 102.0, 101.0, 110.0],
        }
    )

    # Dollar mode normalises benchmark to initial_capital on first aligned date.
    visualisation.plot_equity_curve(
        results,
        "AAPL",
        "Apple Inc.",
        benchmark_data=benchmark_data,
        benchmark_ticker="qqq",
        initial_capital=10_000.0,
        percentage_mode=False,
    )
    dollar_fig = figs[0]
    dollar_traces = {t.name: t for t in dollar_fig.data}  # type: ignore[attr-defined]
    assert "QQQ Benchmark" in dollar_traces
    bench_trace = dollar_traces["QQQ Benchmark"]
    assert bench_trace.line.dash == "dash"
    assert list(bench_trace.y) == pytest.approx(
        [10_000.0, 10_200.0, 10_100.0, 11_000.0]
    )
    assert dollar_fig.layout.yaxis.title.text == "Portfolio Value"  # type: ignore[attr-defined]

    # Percentage mode normalises both strategy and benchmark to start at 0%.
    visualisation.plot_equity_curve(
        results,
        "AAPL",
        "Apple Inc.",
        benchmark_data=benchmark_data,
        benchmark_ticker="QQQ",
        initial_capital=10_000.0,
        percentage_mode=True,
    )
    pct_fig = figs[1]
    pct_traces = {t.name: t for t in pct_fig.data}  # type: ignore[attr-defined]
    assert list(pct_traces["Equity"].y) == pytest.approx([0.0, 5.0, 2.0, 10.0])
    assert list(pct_traces["QQQ Benchmark"].y) == pytest.approx([0.0, 2.0, 1.0, 10.0])
    assert pct_fig.layout.yaxis.title.text == "Cumulative Return (%)"  # type: ignore[attr-defined]


def test_plot_equity_curve_skips_empty_or_disjoint_benchmark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify missing, empty, or disjoint benchmark data skips overlay cleanly."""
    figs: list[object] = []
    monkeypatch.setattr(visualisation.st, "subheader", lambda *_a, **_k: None)
    monkeypatch.setattr(visualisation.st, "plotly_chart", figs.append)

    dates = [datetime.date(2024, 1, day) for day in range(1, 4)]
    results = pl.DataFrame(
        {
            "Date": dates,
            "equity_curve": [10_000.0, 10_100.0, 10_200.0],
            "signal": [1.0, 1.0, 1.0],
            "position_change": [1.0, 0.0, 0.0],
        }
    )
    empty_bench = pl.DataFrame(schema={"Date": pl.Date, "Close": pl.Float64})
    disjoint_bench = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, 1), datetime.date(2020, 1, 2)],
            "Close": [100.0, 101.0],
        }
    )
    single_overlap = pl.DataFrame(
        {
            "Date": [dates[0], datetime.date(2024, 2, 1)],
            "Close": [100.0, 105.0],
        }
    )

    for bench in (None, empty_bench, disjoint_bench, single_overlap):
        visualisation.plot_equity_curve(
            results,
            "AAPL",
            "Apple Inc.",
            benchmark_data=bench,
            benchmark_ticker="SPY",
        )

    for fig in figs:
        trace_names = [t.name for t in fig.data]  # type: ignore[attr-defined]
        assert "SPY Benchmark" not in trace_names


def test_plot_underwater_drawdown_matches_peak_drawdown_and_caps_at_zero() -> None:
    """Verify underwater drawdown values stay <= 0% and match peak drawdown."""
    dates = [datetime.date(2024, 1, day) for day in range(1, 6)]
    # Bar 0 dips below initial_capital=10_000 due to entry cost; bar 2 peaks at
    # 12_000; bar 3 falls 25% to 9_000; bar 4 recovers to 10_800 (-10%).
    results = pl.DataFrame(
        {
            "Date": dates,
            "equity_curve": [9_900.0, 10_500.0, 12_000.0, 9_000.0, 10_800.0],
        }
    )

    fig = visualisation.plot_underwater_drawdown(
        results, initial_capital=10_000.0, ticker_label="AAPL"
    )
    fig_dict = fig.to_dict()
    assert fig_dict["layout"]["title"]["text"] == "Underwater Drawdown (AAPL)"
    assert fig_dict["layout"]["xaxis"]["title"]["text"] == "Date"
    assert fig_dict["layout"]["yaxis"]["title"]["text"] == "Drawdown (%)"
    assert fig_dict["layout"]["yaxis"]["range"][1] == 0.0
    assert len(fig_dict["data"]) == 1
    trace = fig_dict["data"][0]
    assert trace["fill"] == "tozeroy"
    y_vals = list(trace["y"])
    assert all(val <= 0.0 for val in y_vals)
    assert y_vals == pytest.approx([-1.0, 0.0, 0.0, -25.0, -10.0])

    # Empty frame returns a valid figure without crashing.
    empty_fig = visualisation.plot_underwater_drawdown(
        pl.DataFrame(schema={"Date": pl.Date, "equity_curve": pl.Float64}),
        initial_capital=10_000.0,
        ticker_label="AAPL",
    )
    empty_dict = empty_fig.to_dict()
    assert empty_dict["layout"]["title"]["text"] == "Underwater Drawdown (AAPL)"
    assert empty_dict["layout"]["yaxis"]["range"][1] == 0.0

    with pytest.raises(ValueError, match="initial_capital"):
        visualisation.plot_underwater_drawdown(results, 0.0, "AAPL")
    with pytest.raises(ValueError, match="Underwater drawdown requires"):
        visualisation.plot_underwater_drawdown(
            pl.DataFrame({"Date": dates}), 10_000.0, "AAPL"
        )


def test_plot_parameter_sensitivity_heatmap_2d_3d_and_degenerate() -> None:
    """Verify 2D, 3D sliced, and degenerate parameter sensitivity heatmaps."""
    # Degenerate: empty or fewer than 2 varying parameters -> None.
    assert (
        visualisation.plot_parameter_sensitivity_heatmap([], "Mean Reversion") is None
    )
    single_axis = [
        {"window": 10, "std_dev": 2.0, "Sharpe Ratio": 0.5, "Total Return": 0.1},
        {"window": 20, "std_dev": 2.0, "Sharpe Ratio": 0.8, "Total Return": 0.2},
    ]
    assert (
        visualisation.plot_parameter_sensitivity_heatmap(single_axis, "Mean Reversion")
        is None
    )

    # 2D grid (Moving Average Crossover).
    grid_2d = [
        {
            "short_window": 5,
            "long_window": 20,
            "Sharpe Ratio": 0.7,
            "Total Return": 0.12,
        },
        {
            "short_window": 5,
            "long_window": 40,
            "Sharpe Ratio": 1.1,
            "Total Return": 0.22,
        },
        {
            "short_window": 10,
            "long_window": 20,
            "Sharpe Ratio": 0.9,
            "Total Return": 0.15,
        },
        {
            "short_window": 10,
            "long_window": 40,
            "Sharpe Ratio": 1.4,
            "Total Return": 0.30,
        },
    ]
    fig_2d = visualisation.plot_parameter_sensitivity_heatmap(
        grid_2d, "Moving Average Crossover"
    )
    assert fig_2d is not None
    fig_2d_dict = fig_2d.to_dict()
    assert (
        fig_2d_dict["layout"]["title"]["text"]
        == "Moving Average Crossover: Parameter Sensitivity Heatmap (Sharpe Ratio)"
    )
    assert fig_2d_dict["layout"]["xaxis"]["title"]["text"] == "Short Window"
    assert fig_2d_dict["layout"]["yaxis"]["title"]["text"] == "Long Window"
    heatmap_2d = fig_2d_dict["data"][0]
    assert list(heatmap_2d["x"]) == [5, 10]
    assert list(heatmap_2d["y"]) == [20, 40]
    assert [list(row) for row in heatmap_2d["z"]][0] == pytest.approx([0.7, 0.9])
    assert [list(row) for row in heatmap_2d["z"]][1] == pytest.approx([1.1, 1.4])

    # 3D grid (Pairs Trading): slices window at best_params and plots entry vs exit.
    grid_3d = [
        {
            "window": 20,
            "entry_z_score": 1.5,
            "exit_z_score": 0.5,
            "Sharpe Ratio": 0.6,
            "Total Return": 0.08,
        },
        {
            "window": 20,
            "entry_z_score": 2.0,
            "exit_z_score": 0.5,
            "Sharpe Ratio": 0.9,
            "Total Return": 0.12,
        },
        {
            "window": 20,
            "entry_z_score": 2.0,
            "exit_z_score": 1.0,
            "Sharpe Ratio": 0.8,
            "Total Return": 0.10,
        },
        {
            "window": 40,
            "entry_z_score": 1.5,
            "exit_z_score": 0.5,
            "Sharpe Ratio": 1.2,
            "Total Return": 0.18,
        },
        {
            "window": 40,
            "entry_z_score": 2.0,
            "exit_z_score": 0.5,
            "Sharpe Ratio": 1.6,
            "Total Return": 0.25,
        },
        {
            "window": 40,
            "entry_z_score": 2.0,
            "exit_z_score": 1.0,
            "Sharpe Ratio": 1.3,
            "Total Return": 0.20,
        },
    ]
    fig_3d = visualisation.plot_parameter_sensitivity_heatmap(
        grid_3d,
        "Pairs Trading",
        best_params={"window": 40, "entry_z_score": 2.0, "exit_z_score": 0.5},
    )
    assert fig_3d is not None
    fig_3d_dict = fig_3d.to_dict()
    assert "Window = 40" in fig_3d_dict["layout"]["title"]["text"]
    assert (
        "Parameter Sensitivity Heatmap (Sharpe Ratio"
        in fig_3d_dict["layout"]["title"]["text"]
    )
    assert fig_3d_dict["layout"]["xaxis"]["title"]["text"] == "Entry Z-Score"
    assert fig_3d_dict["layout"]["yaxis"]["title"]["text"] == "Exit Z-Score"
    heatmap_3d = fig_3d_dict["data"][0]
    assert list(heatmap_3d["x"]) == [1.5, 2.0]
    assert list(heatmap_3d["y"]) == [0.5, 1.0]
    # (1.5, 1.0) was not in grid_3d so it must remain NaN; valid cells match.
    z_rows = [list(row) for row in heatmap_3d["z"]]
    assert z_rows[0] == pytest.approx([1.2, 1.6])
    assert math.isnan(z_rows[1][0])
    assert z_rows[1][1] == pytest.approx(1.3)

    # Generic 3D non-pairs grid without best_params slices at highest finite
    # metric and chooses the two axes with the most distinct values.
    generic_3d = [
        {"alpha_param": 1, "beta_param": 10, "gamma_param": 100, "Sharpe Ratio": 0.4},
        {"alpha_param": 2, "beta_param": 10, "gamma_param": 100, "Sharpe Ratio": 0.6},
        {"alpha_param": 3, "beta_param": 20, "gamma_param": 100, "Sharpe Ratio": 0.9},
        {"alpha_param": 1, "beta_param": 10, "gamma_param": 200, "Sharpe Ratio": 1.8},
        {"alpha_param": 2, "beta_param": 20, "gamma_param": 200, "Sharpe Ratio": 1.5},
        {
            "alpha_param": 3,
            "beta_param": 20,
            "gamma_param": 200,
            "Sharpe Ratio": float("nan"),
        },
    ]
    fig_generic = visualisation.plot_parameter_sensitivity_heatmap(
        generic_3d, "Custom Strategy"
    )
    assert fig_generic is not None
    gen_dict = fig_generic.to_dict()
    assert "Gamma Param = 200" in gen_dict["layout"]["title"]["text"]
    assert gen_dict["layout"]["xaxis"]["title"]["text"] == "Alpha Param"
    assert gen_dict["layout"]["yaxis"]["title"]["text"] == "Beta Param"

    # Benchmark overlay also handles ISO date strings and inferred baseline.
    iso_dates = ["2024-01-01", "2024-01-02", "2024-01-03"]
    iso_results = pl.DataFrame(
        {
            "Date": [datetime.date(2024, 1, d) for d in range(1, 4)],
            "equity_curve": [9_990.0, 10_090.0, 10_190.0],
            "cumulative_returns": [0.999, 1.009, 1.019],
            "signal": [1.0, 1.0, 1.0],
            "position_change": [1.0, 0.0, 0.0],
        }
    )
    iso_bench = pl.DataFrame({"Date": iso_dates, "Close": [100.0, 102.0, 105.0]})
    overlay = visualisation._align_benchmark_overlay(
        iso_results,
        iso_bench,
        visualisation._resolve_baseline_capital(iso_results, None),
        percentage_mode=False,
    )
    assert overlay is not None
    assert overlay[1] == pytest.approx([10_000.0, 10_200.0, 10_500.0])


def test_display_trade_analytics_formats_inf_and_nan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify display_trade_analytics formats NaN as N/A and inf as Inf."""
    recorded: dict[str, str] = {}

    class _FakeCol:
        def metric(self, label: str, value: str) -> None:
            recorded[label] = value

    monkeypatch.setattr(visualisation.st, "subheader", lambda *_a, **_k: None)
    monkeypatch.setattr(
        visualisation.st, "columns", lambda n: [_FakeCol() for _ in range(n)]
    )

    visualisation.display_trade_analytics(
        {
            "Closed Trades": 4.0,
            "Win Rate": 1.0,
            "Profit Factor": float("inf"),
            "Average Win": 0.0525,
            "Average Loss": float("nan"),
            "Median Holding Period (Bars)": 3.5,
        }
    )

    assert recorded == {
        "Closed Trades": "4",
        "Win Rate": "100.00%",
        "Profit Factor": "Inf",
        "Average Win": "5.25%",
        "Average Loss": "N/A",
        "Median Holding Period (Bars)": "3.5",
    }


def test_align_benchmark_overlay_sorts_shuffled_dates_and_intraday_timestamps() -> None:
    """Verify benchmark alignment sorts shuffled dates and intraday closes."""
    d1 = datetime.date(2024, 1, 1)
    d2 = datetime.date(2024, 1, 2)
    d3 = datetime.date(2024, 1, 3)

    # Shuffled results and benchmark dates must sort chronologically and anchor
    # to the earliest shared trading date.
    shuffled_results = pl.DataFrame(
        {
            "Date": [d3, d1, d2],
            "equity_curve": [10_200.0, 10_000.0, 10_100.0],
        }
    )
    shuffled_bench = pl.DataFrame(
        {
            "Date": [d2, d3, d1],
            "Close": [110.0, 120.0, 100.0],
        }
    )
    overlay = visualisation._align_benchmark_overlay(
        shuffled_results, shuffled_bench, base_capital=10_000.0, percentage_mode=False
    )
    assert overlay is not None
    bench_dates, bench_values = overlay
    assert bench_dates == [d1, d2, d3]
    assert bench_values == pytest.approx([10_000.0, 11_000.0, 12_000.0])

    # Unsorted intraday timestamps on the same day must select the latest
    # timestamp's close (16:00), not whichever row appeared last in input order.
    unsorted_intraday_bench = pl.DataFrame(
        {
            "Date": [
                datetime.datetime(2024, 1, 2, 16, 0, tzinfo=datetime.UTC),
                datetime.datetime(2024, 1, 1, 16, 0, tzinfo=datetime.UTC),
                datetime.datetime(2024, 1, 1, 9, 30, tzinfo=datetime.UTC),
                datetime.datetime(2024, 1, 2, 9, 30, tzinfo=datetime.UTC),
                datetime.datetime(2024, 1, 3, 16, 0, tzinfo=datetime.UTC),
                datetime.datetime(2024, 1, 3, 9, 30, tzinfo=datetime.UTC),
            ],
            "Close": [110.0, 100.0, 95.0, 105.0, 120.0, 115.0],
        }
    )
    intraday_overlay = visualisation._align_benchmark_overlay(
        shuffled_results,
        unsorted_intraday_bench,
        base_capital=10_000.0,
        percentage_mode=True,
    )
    assert intraday_overlay is not None
    intraday_dates, intraday_values = intraday_overlay
    assert intraday_dates == [d1, d2, d3]
    assert intraday_values == pytest.approx([0.0, 10.0, 20.0])


def test_plot_parameter_sensitivity_heatmap_4d_recomputes_slice_fallback() -> None:
    """Verify 4D slicing recomputes fallback best_row over filtered_rows."""
    # Global best row is at window=20, lookback=100 (Sharpe 2.5), while
    # window=40 only has lookback=200 (best Sharpe 1.7) and lookback=300 (1.1).
    grid_4d = [
        {
            "window": 20,
            "lookback": 100,
            "entry_z_score": 1.5,
            "exit_z_score": 0.5,
            "Sharpe Ratio": 2.5,
        },
        {
            "window": 20,
            "lookback": 100,
            "entry_z_score": 2.0,
            "exit_z_score": 1.0,
            "Sharpe Ratio": 2.2,
        },
        {
            "window": 40,
            "lookback": 200,
            "entry_z_score": 1.5,
            "exit_z_score": 0.5,
            "Sharpe Ratio": 1.4,
        },
        {
            "window": 40,
            "lookback": 200,
            "entry_z_score": 2.0,
            "exit_z_score": 0.5,
            "Sharpe Ratio": 1.7,
        },
        {
            "window": 40,
            "lookback": 200,
            "entry_z_score": 2.0,
            "exit_z_score": 1.0,
            "Sharpe Ratio": 1.3,
        },
        {
            "window": 40,
            "lookback": 300,
            "entry_z_score": 1.5,
            "exit_z_score": 0.5,
            "Sharpe Ratio": 1.1,
        },
    ]

    # best_params hits on slice key 1 (window=40) and misses on slice key 2
    # (lookback=999). Fallback must pick lookback=200 from window=40 rows
    # instead of global best_row's lookback=100 (which would yield empty rows).
    fig = visualisation.plot_parameter_sensitivity_heatmap(
        grid_4d,
        "Pairs Trading",
        best_params={"window": 40, "lookback": 999},
    )
    assert fig is not None
    fig_dict = fig.to_dict()
    title = fig_dict["layout"]["title"]["text"]
    assert "Window = 40" in title
    assert "Lookback = 200" in title
    heatmap = fig_dict["data"][0]
    assert list(heatmap["x"]) == [1.5, 2.0]
    assert list(heatmap["y"]) == [0.5, 1.0]
    z_rows = [list(row) for row in heatmap["z"]]
    assert z_rows[0] == pytest.approx([1.4, 1.7])
    assert math.isnan(z_rows[1][0])
    assert z_rows[1][1] == pytest.approx(1.3)


@pytest.mark.parametrize("extra_objective", ["Sortino Ratio", "Calmar Ratio"])
def test_plot_parameter_sensitivity_heatmap_excludes_alternative_objectives(
    extra_objective: str,
) -> None:
    """Verify Sortino/Calmar columns are excluded when plotting Sharpe Ratio."""
    one_param_grid = [
        {
            "window": 10,
            "std_dev": 1.0,
            "Total Return": 0.10,
            "Sharpe Ratio": 0.9,
            extra_objective: 1.2,
        },
        {
            "window": 20,
            "std_dev": 1.0,
            "Total Return": 0.15,
            "Sharpe Ratio": 1.1,
            extra_objective: 1.6,
        },
    ]
    assert (
        visualisation.plot_parameter_sensitivity_heatmap(
            one_param_grid,
            "Mean Reversion",
            metric="Sharpe Ratio",
        )
        is None
    )

    two_param_grid = [
        {
            "window": 10,
            "std_dev": 1.0,
            "Total Return": 0.10,
            "Sharpe Ratio": 0.9,
            extra_objective: 1.2,
        },
        {
            "window": 10,
            "std_dev": 2.0,
            "Total Return": 0.12,
            "Sharpe Ratio": 1.0,
            extra_objective: 1.4,
        },
        {
            "window": 20,
            "std_dev": 1.0,
            "Total Return": 0.14,
            "Sharpe Ratio": 1.1,
            extra_objective: 1.5,
        },
        {
            "window": 20,
            "std_dev": 2.0,
            "Total Return": 0.18,
            "Sharpe Ratio": 1.3,
            extra_objective: 1.8,
        },
    ]
    fig = visualisation.plot_parameter_sensitivity_heatmap(
        two_param_grid,
        "Mean Reversion",
        metric="Sharpe Ratio",
    )
    assert fig is not None
    layout = fig.to_dict()["layout"]
    assert layout["xaxis"]["title"]["text"] == "Window"
    assert layout["yaxis"]["title"]["text"] == "Standard Deviation"
