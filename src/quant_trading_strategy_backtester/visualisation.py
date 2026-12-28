"""
Contains functions to display backtest results using Streamlit and Plotly.
"""

import math
from collections.abc import Mapping
from typing import Any, cast

import plotly.graph_objects as go
import polars as pl
import streamlit as st

from quant_trading_strategy_backtester.backtester import (
    OPTIMISATION_METRICS,
    build_trade_ledger,
)

_PARAM_LABELS: dict[str, str] = {
    "short_window": "Short Window",
    "long_window": "Long Window",
    "window": "Window",
    "std_dev": "Standard Deviation",
    "entry_z_score": "Entry Z-Score",
    "exit_z_score": "Exit Z-Score",
}
_HEATMAP_METRIC_KEYS = frozenset(OPTIMISATION_METRICS)


def _format_metric(value: float, format_spec: str) -> str:
    """Format finite metrics and display undefined metrics clearly."""
    if not math.isfinite(value):
        return "N/A"

    return f"{value:{format_spec}}"


def _format_profit_factor(value: float) -> str:
    """Format Profit Factor, displaying positive infinity as 'Inf'."""
    if math.isinf(value) and value > 0.0:
        return "Inf"
    return _format_metric(value, ".2f")


def _normalise_date_expr(date_dtype: pl.DataType) -> pl.Expr:
    """Return a Polars expression that normalises Date to pl.Date."""
    if date_dtype == pl.Date:
        return pl.col("Date")
    if isinstance(date_dtype, pl.Datetime):
        return pl.col("Date").dt.date()
    if date_dtype == pl.String:
        return pl.col("Date").str.to_date()
    return pl.col("Date").cast(pl.Date)


def _format_param_label(param_name: str) -> str:
    """Convert a snake_case parameter name to a Title Case chart label."""
    if param_name in _PARAM_LABELS:
        return _PARAM_LABELS[param_name]
    return " ".join(part.capitalize() for part in param_name.split("_") if part)


def display_trade_analytics(trade_analytics: Mapping[str, float]) -> None:
    """Display closed round-trip trade analytics in the Streamlit UI.

    Args:
        trade_analytics: Dictionary returned by
            ``calculate_round_trip_trade_analytics``.
    """
    st.subheader("Trade Analytics")
    closed_col, win_rate_col, profit_factor_col = st.columns(3)
    closed_col.metric(
        "Closed Trades",
        _format_metric(trade_analytics["Closed Trades"], ".0f"),
    )
    win_rate_col.metric(
        "Win Rate",
        _format_metric(trade_analytics["Win Rate"], ".2%"),
    )
    profit_factor_col.metric(
        "Profit Factor",
        _format_profit_factor(trade_analytics["Profit Factor"]),
    )

    avg_win_col, avg_loss_col, holding_col = st.columns(3)
    avg_win_col.metric(
        "Average Win",
        _format_metric(trade_analytics["Average Win"], ".2%"),
    )
    avg_loss_col.metric(
        "Average Loss",
        _format_metric(trade_analytics["Average Loss"], ".2%"),
    )
    holding_col.metric(
        "Median Holding Period (Bars)",
        _format_metric(trade_analytics["Median Holding Period (Bars)"], ".1f"),
    )


def display_performance_metrics(
    metrics: dict[str, float], company_name: str | None
) -> None:
    """
    Displays key performance metrics of the backtest.

    Args:
        metrics: A dictionary containing performance metrics.
        company_name: The full name of the company or companies.
    """
    st.header(f"Backtest Results for {company_name}")
    total_return_col, sharpe_ratio_col, max_drawdown_col = st.columns(3)
    total_return_col.metric(
        "Total Return", _format_metric(metrics["Total Return"], ".4%")
    )
    sharpe_ratio_col.metric(
        "Sharpe Ratio", _format_metric(metrics["Sharpe Ratio"], ".4f")
    )
    max_drawdown_col.metric(
        "Max Drawdown", _format_metric(metrics["Max Drawdown"], ".4%")
    )

    if {
        "Sortino Ratio",
        "Calmar Ratio",
        "Max Drawdown Duration",
    }.issubset(metrics):
        sortino_col, calmar_col, drawdown_duration_col = st.columns(3)
        sortino_col.metric(
            "Sortino Ratio", _format_metric(metrics["Sortino Ratio"], ".4f")
        )
        calmar_col.metric(
            "Calmar Ratio", _format_metric(metrics["Calmar Ratio"], ".4f")
        )
        drawdown_duration_col.metric(
            "Max Drawdown Duration",
            _format_metric(metrics["Max Drawdown Duration"], ".0f"),
        )

    if {
        "Gross Total Return",
        "Total Costs",
        "Cost Drag",
        "Trade Events",
        "Total Turnover",
    }.issubset(metrics):
        gross_return_col, cost_drag_col, total_costs_col = st.columns(3)
        gross_return_col.metric(
            "Gross Total Return",
            _format_metric(metrics["Gross Total Return"], ".4%"),
        )
        cost_drag_col.metric("Cost Drag", _format_metric(metrics["Cost Drag"], ".4%"))
        total_costs_col.metric(
            "Total Costs", _format_metric(metrics["Total Costs"], ".4%")
        )

        trade_events_col, turnover_col, _ = st.columns(3)
        trade_events_col.metric(
            "Trade Events", _format_metric(metrics["Trade Events"], ".0f")
        )
        turnover_col.metric(
            "Total Turnover", _format_metric(metrics["Total Turnover"], ".4f")
        )


def display_benchmark_metrics(metrics: dict[str, float], benchmark_ticker: str) -> None:
    """
    Display benchmark-relative performance metrics.

    Args:
        metrics: A dictionary containing benchmark-relative metrics.
        benchmark_ticker: The ticker symbol used as the benchmark.
    """
    st.subheader(f"Benchmark Comparison vs. {benchmark_ticker}")
    benchmark_return_col, excess_return_col, beta_col = st.columns(3)
    benchmark_return_col.metric(
        "Benchmark Return", _format_metric(metrics["Benchmark Total Return"], ".4%")
    )
    excess_return_col.metric(
        "Excess Return", _format_metric(metrics["Excess Return"], ".4%")
    )
    beta_col.metric("Beta", _format_metric(metrics["Beta"], ".4f"))

    alpha_col, information_ratio_col, observations_col = st.columns(3)
    alpha_col.metric("Annualised Alpha", _format_metric(metrics["Alpha"], ".4%"))
    information_ratio_col.metric(
        "Information Ratio", _format_metric(metrics["Information Ratio"], ".4f")
    )
    observations_col.metric(
        "Aligned Days", _format_metric(metrics["Benchmark Observations"], ".0f")
    )


def _split_trade_markers(
    results: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Split trade events into buy/long, sell/short, and exits to flat.

    When a signal column is present, transitions to signal == 0 are separated
    first as exits to flat, and remaining non-flat trades are classified by
    the sign of position_change so partial reductions reflect trade direction.

    Args:
        results: Backtest results containing position_change and optional
            signal columns.

    Returns:
        A tuple of (buys_or_longs, sells_or_shorts, exits_to_flat).
    """
    if "signal" in results.columns:
        changed = pl.col("position_change") != 0
        is_exit = changed & (pl.col("signal") == 0).fill_null(False)
        exits = results.filter(is_exit)
        non_flat = changed & ~is_exit
        longs = results.filter(non_flat & (pl.col("position_change") > 0))
        shorts = results.filter(non_flat & (pl.col("position_change") < 0))
        return longs, shorts, exits

    longs = results.filter(pl.col("position_change") > 0)
    shorts = results.filter(pl.col("position_change") < 0)
    exits = results.head(0)
    return longs, shorts, exits


def _resolve_baseline_capital(
    results: pl.DataFrame, initial_capital: float | None
) -> float:
    """Return starting capital for equity normalisation and percentage mode."""
    if (
        initial_capital is not None
        and math.isfinite(initial_capital)
        and initial_capital > 0.0
    ):
        return float(initial_capital)

    if not results.is_empty() and "equity_curve" in results.columns:
        eq0 = results["equity_curve"].cast(pl.Float64)[0]
        if eq0 is not None and math.isfinite(float(eq0)) and float(eq0) > 0.0:
            if "cumulative_returns" in results.columns:
                cum0 = results["cumulative_returns"].cast(pl.Float64)[0]
                if (
                    cum0 is not None
                    and math.isfinite(float(cum0))
                    and float(cum0) > 0.0
                ):
                    candidate = float(eq0) / float(cum0)
                    if math.isfinite(candidate) and candidate > 0.0:
                        return candidate
            return float(eq0)

    return 1.0


def _align_benchmark_overlay(
    results: pl.DataFrame,
    benchmark_data: pl.DataFrame | None,
    base_capital: float,
    percentage_mode: bool,
) -> tuple[list[Any], list[float]] | None:
    """Align and normalise benchmark closes to backtest dates for overlay.

    Args:
        results: Backtest results containing a ``Date`` column.
        benchmark_data: Optional benchmark DataFrame with ``Date`` and
            ``Close``.
        base_capital: Starting portfolio capital for dollar-mode scaling.
        percentage_mode: Whether to express benchmark values as cumulative
            percentage returns starting at 0%.

    Returns:
        Tuple of ``(dates, values)`` when at least 2 valid shared trading
        dates exist, otherwise None.
    """
    if (
        benchmark_data is None
        or benchmark_data.is_empty()
        or results.is_empty()
        or "Date" not in results.columns
        or not {"Date", "Close"}.issubset(benchmark_data.columns)
    ):
        return None

    benchmark_clean = (
        benchmark_data.sort("Date")
        .select(
            [
                _normalise_date_expr(benchmark_data["Date"].dtype).alias("_norm_date"),
                pl.col("Close").cast(pl.Float64).alias("Close"),
            ]
        )
        .filter(
            pl.col("_norm_date").is_not_null()
            & pl.col("Close").is_not_null()
            & pl.col("Close").is_finite()
            & (pl.col("Close") > 0.0)
        )
        .sort("_norm_date", maintain_order=True)
        .group_by("_norm_date", maintain_order=True)
        .agg(pl.col("Close").last())
    )
    if benchmark_clean.height < 2:
        return None

    results_dates = (
        results.select(
            [
                pl.col("Date"),
                _normalise_date_expr(results["Date"].dtype).alias("_norm_date"),
            ]
        )
        .filter(pl.col("_norm_date").is_not_null())
        .unique(subset=["_norm_date"], keep="last", maintain_order=True)
    )
    aligned = results_dates.join(benchmark_clean, on="_norm_date", how="inner").sort(
        "_norm_date"
    )
    if aligned.height < 2:
        return None

    first_close = float(aligned["Close"][0])
    if not math.isfinite(first_close) or first_close <= 0.0:
        return None

    if percentage_mode:
        y_values = ((aligned["Close"] / first_close - 1.0) * 100.0).to_list()
    else:
        y_values = (base_capital * (aligned["Close"] / first_close)).to_list()

    return aligned["Date"].to_list(), [float(v) for v in y_values]


def plot_equity_curve(
    results: pl.DataFrame,
    ticker_display: str,
    company_name: str | None,
    is_pairs: bool = False,
    benchmark_data: pl.DataFrame | None = None,
    benchmark_ticker: str = "SPY",
    initial_capital: float | None = None,
    percentage_mode: bool = False,
) -> None:
    """Plot the equity curve with trade markers and optional benchmark overlay.

    Args:
        results: The backtest results DataFrame.
        ticker_display: The stock ticker symbol or pair to display.
        company_name: The full name of the company or companies.
        is_pairs: Whether this is a pairs trading strategy. Changes
            marker labels from Buy/Sell/Exit to Flat to Long/Short/Exit Spread.
        benchmark_data: Optional benchmark DataFrame with ``Date`` and
            ``Close`` columns. Skipped cleanly when None, empty, or sharing
            fewer than 2 valid dates with ``results``.
        benchmark_ticker: Ticker label used for the benchmark overlay trace.
        initial_capital: Optional starting capital used to normalise the
            benchmark overlay and percentage-mode curve.
        percentage_mode: When True, display cumulative percentage returns
            starting at 0% instead of portfolio dollar values.
    """
    st.subheader("Equity Curve")
    fig = go.Figure()

    base_capital = _resolve_baseline_capital(results, initial_capital)
    if percentage_mode and not results.is_empty():
        plot_results = results.with_columns(
            (
                ((pl.col("equity_curve").cast(pl.Float64) / base_capital) - 1.0) * 100.0
            ).alias("_plot_y")
        )
    else:
        plot_results = results.with_columns(
            pl.col("equity_curve").cast(pl.Float64).alias("_plot_y")
        )

    fig.add_trace(
        go.Scatter(
            x=plot_results["Date"].to_list(),
            y=plot_results["_plot_y"].to_list(),
            mode="lines",
            name="Equity",
        )
    )

    overlay = _align_benchmark_overlay(
        results, benchmark_data, base_capital, percentage_mode
    )
    if overlay is not None:
        bench_dates, bench_values = overlay
        resolved_benchmark = benchmark_ticker.strip().upper() or "SPY"
        fig.add_trace(
            go.Scatter(
                x=bench_dates,
                y=bench_values,
                mode="lines",
                line={"dash": "dash", "color": "#7f8c8d"},
                name=f"{resolved_benchmark} Benchmark",
            )
        )

    # Overlay trade markers where position changes, separating exits to flat.
    long_label = "Long Spread" if is_pairs else "Buy"
    short_label = "Short Spread" if is_pairs else "Sell"
    exit_label = "Exit Spread" if is_pairs else "Exit to Flat"
    longs, shorts, exits = _split_trade_markers(plot_results)

    if not longs.is_empty():
        fig.add_trace(
            go.Scatter(
                x=longs["Date"].to_list(),
                y=longs["_plot_y"].to_list(),
                mode="markers",
                marker={"size": 6, "color": "green", "opacity": 0.7},
                name=long_label,
            )
        )
    if not shorts.is_empty():
        fig.add_trace(
            go.Scatter(
                x=shorts["Date"].to_list(),
                y=shorts["_plot_y"].to_list(),
                mode="markers",
                marker={"size": 6, "color": "red", "opacity": 0.7},
                name=short_label,
            )
        )
    if not exits.is_empty():
        fig.add_trace(
            go.Scatter(
                x=exits["Date"].to_list(),
                y=exits["_plot_y"].to_list(),
                mode="markers",
                marker={"size": 6, "color": "orange", "symbol": "x", "opacity": 0.8},
                name=exit_label,
            )
        )

    fig.update_layout(
        title=f"{company_name} ({ticker_display}) Equity Curve",
        xaxis_title="Date",
        yaxis_title="Cumulative Return (%)" if percentage_mode else "Portfolio Value",
    )
    st.plotly_chart(fig)


def plot_underwater_drawdown(
    results: pl.DataFrame,
    initial_capital: float,
    ticker_label: str,
) -> go.Figure:
    """Build an underwater percentage drawdown figure from backtest results.

    Compute percentage drawdown as ``(equity_curve / running_peak - 1.0) * 100``
    where ``running_peak = equity_curve.cum_max().clip(lower_bound=initial_capital)``,
    matching ``Backtester.get_performance_metrics``.

    Args:
        results: Backtest results DataFrame containing ``Date`` and
            ``equity_curve`` columns.
        initial_capital: Starting portfolio capital for running-peak baseline.
        ticker_label: Label appended to the Title Case chart title.

    Returns:
        A Plotly ``Figure`` showing the filled underwater drawdown curve with
        y-axis capped at or below 0%.

    Raises:
        ValueError: If ``initial_capital`` is not finite and positive, or if
            required columns are missing.
    """
    if not math.isfinite(initial_capital) or initial_capital <= 0.0:
        raise ValueError("initial_capital must be finite and greater than 0")
    missing_columns = {"Date", "equity_curve"} - set(results.columns)
    if missing_columns:
        raise ValueError(
            f"Underwater drawdown requires columns: {sorted(missing_columns)}"
        )

    fig = go.Figure()
    if results.is_empty():
        fig.update_layout(
            title=f"Underwater Drawdown ({ticker_label})",
            xaxis_title="Date",
            yaxis_title="Drawdown (%)",
            yaxis={"range": [-100.0, 0.0]},
        )
        return fig

    equity_curve = results["equity_curve"].cast(pl.Float64)
    running_peak = equity_curve.cum_max().clip(lower_bound=initial_capital)
    drawdown_pct = ((equity_curve / running_peak - 1.0) * 100.0).clip(upper_bound=0.0)
    min_dd_raw = drawdown_pct.min()
    min_dd = (
        float(cast(float, min_dd_raw))
        if min_dd_raw is not None and math.isfinite(float(cast(float, min_dd_raw)))
        else 0.0
    )
    y_lower = min(min_dd * 1.05, -1.0) if min_dd < 0.0 else -1.0

    fig.add_trace(
        go.Scatter(
            x=results["Date"].to_list(),
            y=drawdown_pct.to_list(),
            mode="lines",
            fill="tozeroy",
            line={"color": "#c0392b"},
            fillcolor="rgba(192, 57, 43, 0.25)",
            name="Drawdown (%)",
        )
    )
    fig.update_layout(
        title=f"Underwater Drawdown ({ticker_label})",
        xaxis_title="Date",
        yaxis_title="Drawdown (%)",
        yaxis={"range": [y_lower, 0.0]},
    )
    return fig


def plot_parameter_sensitivity_heatmap(
    grid_results: list[dict[str, Any]],
    strategy_type: str,
    metric: str = "Sharpe Ratio",
    best_params: Mapping[str, Any] | None = None,
) -> go.Figure | None:
    """Build a 2D parameter sensitivity heatmap from grid-search evaluations.

    For 2 varying parameters, plots the full 2D grid directly. For 3 or more
    varying parameters (such as Pairs Trading with ``window``,
    ``entry_z_score``, and ``exit_z_score``), slices fixed values for the
    remaining parameter(s) at ``best_params`` (falling back to the highest
    finite ``metric`` row) and includes the fixed slice value(s) in the Title
    Case chart title.

    Args:
        grid_results: List of parameter-and-metric dictionaries emitted by
            in-sample grid search.
        strategy_type: Strategy name included in the Title Case chart title.
        metric: Metric key to plot on the color scale (default
            ``"Sharpe Ratio"``).
        best_params: Optional winning parameter dictionary used to select
            slice values when 3 or more parameters vary.

    Returns:
        A Plotly ``Figure`` containing a ``go.Heatmap``, or None when
        ``grid_results`` is empty or has fewer than 2 varying parameters.
    """
    if not grid_results:
        return None

    excluded_keys = _HEATMAP_METRIC_KEYS | {metric}
    param_keys: list[str] = []
    seen_keys: set[str] = set()
    for row in grid_results:
        for key in row:
            if key not in excluded_keys and key not in seen_keys:
                seen_keys.add(key)
                param_keys.append(key)

    distinct_values: dict[str, list[Any]] = {}
    for key in param_keys:
        values = list(dict.fromkeys(row[key] for row in grid_results if key in row))
        distinct_values[key] = values

    varying_params = [key for key in param_keys if len(distinct_values[key]) >= 2]
    if len(varying_params) < 2:
        return None

    if len(varying_params) == 2:
        x_param, y_param = varying_params[0], varying_params[1]
        slice_params: list[str] = []
    else:
        if "entry_z_score" in varying_params and "exit_z_score" in varying_params:
            x_param, y_param = "entry_z_score", "exit_z_score"
        else:
            ranked = sorted(
                varying_params,
                key=lambda key: (-len(distinct_values[key]), varying_params.index(key)),
            )
            x_param, y_param = ranked[0], ranked[1]
        slice_params = [key for key in varying_params if key not in (x_param, y_param)]

    fixed_values: dict[str, Any] = {}
    filtered_rows = list(grid_results)
    if slice_params:
        for key in slice_params:
            if (
                best_params is not None
                and key in best_params
                and any(row.get(key) == best_params[key] for row in filtered_rows)
            ):
                fixed_values[key] = best_params[key]
            else:
                best_row = max(
                    filtered_rows,
                    key=lambda row: (
                        float(row[metric])
                        if row.get(metric) is not None
                        and math.isfinite(float(row[metric]))
                        else float("-inf")
                    ),
                )
                fixed_values[key] = best_row.get(key)
            filtered_rows = [
                row for row in filtered_rows if row.get(key) == fixed_values[key]
            ]
            if not filtered_rows:
                return None

    x_vals = sorted({row[x_param] for row in filtered_rows if x_param in row})
    y_vals = sorted({row[y_param] for row in filtered_rows if y_param in row})
    if not x_vals or not y_vals:
        return None

    x_index = {val: idx for idx, val in enumerate(x_vals)}
    y_index = {val: idx for idx, val in enumerate(y_vals)}
    z_matrix: list[list[float]] = [[float("nan") for _ in x_vals] for _ in y_vals]

    for row in filtered_rows:
        if x_param not in row or y_param not in row:
            continue
        raw_val = row.get(metric)
        if raw_val is None:
            continue
        numeric_val = float(raw_val)
        if math.isfinite(numeric_val):
            z_matrix[y_index[row[y_param]]][x_index[row[x_param]]] = numeric_val

    if slice_params:
        slice_desc = ", ".join(
            f"{_format_param_label(key)} = {fixed_values[key]}" for key in slice_params
        )
        title = (
            f"{strategy_type}: Parameter Sensitivity Heatmap ({metric}, {slice_desc})"
        )
    else:
        title = f"{strategy_type}: Parameter Sensitivity Heatmap ({metric})"

    fig = go.Figure(
        data=go.Heatmap(
            x=x_vals,
            y=y_vals,
            z=z_matrix,
            colorscale="RdYlGn",
            colorbar={"title": metric},
            hoverongaps=False,
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title=_format_param_label(x_param),
        yaxis_title=_format_param_label(y_param),
    )
    return fig


def plot_strategy_returns(
    results: pl.DataFrame, ticker_display: str, company_name: str | None
) -> None:
    """
    Plots the strategy returns over time.

    Args:
        results: The backtest results DataFrame.
        ticker_display: The stock ticker symbol or pair to display.
        company_name: The full name of the company or companies.
    """
    st.subheader("Strategy Returns")
    fig = go.Figure(
        data=go.Scatter(
            x=results["Date"].to_list(),
            y=(results["strategy_returns"] * 100).to_list(),  # Convert to percentage
            mode="lines",
        )
    )
    fig.update_layout(
        title=f"{company_name} ({ticker_display}) Strategy Daily Returns",
        xaxis_title="Date",
        yaxis_title="Returns (%)",
        yaxis_tickformat=".2f",  # Format y-axis ticks to 2 decimal places
    )
    st.plotly_chart(fig)


def plot_pairs_spread(
    results: pl.DataFrame,
    ticker_display: str,
    company_name: str | None,
    entry_z_score: float,
    exit_z_score: float,
) -> None:
    """
    Plot the z-score of the pairs spread with entry/exit threshold
    bands and position markers.

    Args:
        results: The backtest results DataFrame (must contain
            'z_score' and 'signal' columns).
        ticker_display: The stock ticker pair to display.
        company_name: The full name of the companies.
        entry_z_score: The z-score threshold for entering a trade.
        exit_z_score: The z-score threshold for exiting a trade.
    """
    if "z_score" not in results.columns:
        return

    st.subheader("Pairs Spread Z-Score")
    dates = results["Date"].to_list()
    z_scores = results["z_score"].to_list()

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=z_scores,
            mode="lines",
            name="Z-Score",
        )
    )

    # Draw step-function threshold bands when walk-forward folds vary params.
    has_per_row_thresholds = (
        "entry_z_score" in results.columns and "exit_z_score" in results.columns
    )
    thresholds_vary = has_per_row_thresholds and (
        results["entry_z_score"].n_unique() > 1
        or results["exit_z_score"].n_unique() > 1
    )
    if thresholds_vary:
        entry_series = results["entry_z_score"].cast(pl.Float64).to_list()
        exit_series = results["exit_z_score"].cast(pl.Float64).to_list()
        for values, label, dash in [
            (entry_series, "Entry (+)", "dash"),
            ([-val for val in entry_series], "Entry (-)", "dash"),
            (exit_series, "Exit (+)", "dot"),
            ([-val for val in exit_series], "Exit (-)", "dot"),
        ]:
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=values,
                    mode="lines",
                    line={"dash": dash, "color": "grey", "shape": "hv"},
                    opacity=0.6,
                    name=label,
                )
            )
    else:
        for val, label, dash in [
            (entry_z_score, f"Entry ({entry_z_score})", "dash"),
            (-entry_z_score, f"Entry ({-entry_z_score})", "dash"),
            (exit_z_score, f"Exit ({exit_z_score})", "dot"),
            (-exit_z_score, f"Exit ({-exit_z_score})", "dot"),
        ]:
            fig.add_hline(
                y=val,
                line_dash=dash,
                line_color="grey",
                opacity=0.6,
                annotation_text=label,
            )

    # Mark position changes on the z-score line, separating exits to flat.
    longs, shorts, exits = _split_trade_markers(results)

    if not longs.is_empty():
        fig.add_trace(
            go.Scatter(
                x=longs["Date"].to_list(),
                y=longs["z_score"].to_list(),
                mode="markers",
                marker={"size": 6, "color": "green", "opacity": 0.7},
                name="Long Spread",
            )
        )
    if not shorts.is_empty():
        fig.add_trace(
            go.Scatter(
                x=shorts["Date"].to_list(),
                y=shorts["z_score"].to_list(),
                mode="markers",
                marker={"size": 6, "color": "red", "opacity": 0.7},
                name="Short Spread",
            )
        )
    if not exits.is_empty():
        fig.add_trace(
            go.Scatter(
                x=exits["Date"].to_list(),
                y=exits["z_score"].to_list(),
                mode="markers",
                marker={"size": 6, "color": "orange", "symbol": "x", "opacity": 0.8},
                name="Exit Spread",
            )
        )

    fig.update_layout(
        title=(f"{company_name} ({ticker_display}) Pairs Spread Z-Score"),
        xaxis_title="Date",
        yaxis_title="Z-Score",
    )
    st.plotly_chart(fig)


def calculate_monthly_returns(results: pl.DataFrame) -> pl.DataFrame:
    """Calculate compounded monthly and cumulative returns from results.

    Args:
        results: The backtest results DataFrame containing Date and
            strategy_returns columns.

    Returns:
        A DataFrame with Month (YYYY-MM), Monthly Return (%), and
        Cumulative Return (%) columns sorted chronologically.
    """
    if results.is_empty():
        return pl.DataFrame(
            schema={
                "Month (YYYY-MM)": pl.String,
                "Monthly Return (%)": pl.Float64,
                "Cumulative Return (%)": pl.Float64,
            }
        )

    daily_factor = (1 + pl.col("strategy_returns").cast(pl.Float64)).clip(
        lower_bound=0.0
    )
    return (
        results.lazy()
        .sort("Date")
        .with_columns(
            daily_factor.alias("_daily_factor"),
            daily_factor.cum_prod().alias("_cum_growth"),
        )
        .with_columns(
            pl.when(pl.col("_cum_growth").shift(1, fill_value=1.0) > 0.0)
            .then(pl.col("_daily_factor"))
            .otherwise(1.0)
            .alias("_effective_factor")
        )
        .group_by(
            pl.col("Date").dt.strftime("%Y-%m").alias("Month (YYYY-MM)"),
            maintain_order=True,
        )
        .agg(pl.col("_effective_factor").product().alias("monthly_factor"))
        .with_columns(
            [
                ((pl.col("monthly_factor") - 1) * 100)
                .round(2)
                .alias("Monthly Return (%)"),
                ((pl.col("monthly_factor").cum_prod() - 1) * 100)
                .round(2)
                .alias("Cumulative Return (%)"),
            ]
        )
        .select(["Month (YYYY-MM)", "Monthly Return (%)", "Cumulative Return (%)"])
        .collect()
    )


def display_returns_by_month(results: pl.DataFrame) -> None:
    """Display monthly and cumulative returns for each month in the backtest.

    Args:
        results: The backtest results DataFrame.
    """
    st.subheader("Returns by Month")
    monthly_returns = calculate_monthly_returns(results)
    if monthly_returns.is_empty():
        st.write("No data available for monthly performance calculation.")
        return

    st.dataframe(
        monthly_returns.to_pandas(),
        width="content",
        hide_index=True,
    )


def display_trade_ledger(results: pl.DataFrame) -> None:
    """
    Display cost attribution and trade ledger rows from backtest results.

    Args:
        results: The backtest results DataFrame.
    """
    st.subheader("Cost Attribution")
    if results.is_empty():
        st.write("No data available for cost attribution.")
        return

    total_costs = float(results["transaction_costs"].cast(pl.Float64).sum())
    total_turnover = float(results["trade_turnover"].cast(pl.Float64).sum())
    trade_events = results.filter(pl.col("trade_turnover") > 0).height

    costs_col, turnover_col, events_col = st.columns(3)
    costs_col.metric("Total Costs", f"{total_costs:.4%}")
    turnover_col.metric("Total Turnover", f"{total_turnover:.4f}")
    events_col.metric("Trade Events", f"{trade_events}")

    st.subheader("Trade Ledger")
    ledger = build_trade_ledger(results)
    if ledger.is_empty():
        st.write("No trades were generated for this backtest.")
        return

    display_columns = [
        "Date",
        "Action",
        "Reason",
        "Signal",
        "Turnover",
        "Gross Return",
        "Transaction Costs",
        "Net Return",
        "Cumulative Costs",
        "Equity",
        "Holding Period Days",
    ]
    optional_columns = ["Leg 1 Weight", "Leg 2 Weight", "Z-Score"]
    display_columns.extend(
        column
        for column in optional_columns
        if column in ledger.columns and ledger[column].null_count() < ledger.height
    )

    ledger_display = ledger.select(display_columns).with_columns(
        [
            pl.col("Turnover").round(4),
            (pl.col("Gross Return") * 100).round(4).alias("Gross Return (%)"),
            (pl.col("Transaction Costs") * 100).round(4).alias("Transaction Costs (%)"),
            (pl.col("Net Return") * 100).round(4).alias("Net Return (%)"),
            (pl.col("Cumulative Costs") * 100).round(4).alias("Cumulative Costs (%)"),
            pl.col("Equity").round(2),
        ]
    )
    ledger_display = ledger_display.drop(
        [
            "Gross Return",
            "Transaction Costs",
            "Net Return",
            "Cumulative Costs",
        ]
    )

    st.dataframe(
        ledger_display.to_pandas(),
        width="stretch",
        hide_index=True,
    )


def display_walk_forward_results(fold_results: list[dict[str, Any]]) -> None:
    """Display per-fold walk-forward validation results in the Streamlit UI.

    Args:
        fold_results: Per-fold result dictionaries from
            walk_forward_optimise().
    """
    with st.expander("Walk-Forward Validation Details"):
        for fold in fold_results:
            st.subheader(f"Fold {fold['fold']}")
            st.write(
                f"Train: {fold['train_rows']} rows, Test: {fold['test_rows']} rows"
            )
            st.write(f"Best params: {fold['params']}")
            col1, col2 = st.columns(2)
            col1.metric(
                "In-Sample Sharpe",
                _format_metric(fold["in_sample_sharpe"], ".4f"),
            )
            col2.metric(
                "Out-of-Sample Sharpe",
                _format_metric(fold["oos_metrics"]["Sharpe Ratio"], ".4f"),
            )
