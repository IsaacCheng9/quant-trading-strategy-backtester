"""Tests for Streamlit app helpers."""

import dataclasses
import datetime
import math
import random
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import polars as pl
import pytest
from streamlit.testing.v1 import AppTest

from quant_trading_strategy_backtester import (
    app,
    benchmark,
    cointegration,
    data,
    optimiser,
    storage,
    streamlit_ui,
    visualisation,
)
from quant_trading_strategy_backtester.app import (
    _build_save_key,
    _display_benchmark_comparison,
    _format_historical_sharpe,
    _get_benchmark_date_range,
    _get_final_backtest_data,
    _get_prior_date,
    _get_strategy_store,
    _streamlit_progress,
    prepare_pairs_trading_strategy_without_optimisation,
    prepare_single_ticker_strategy,
)
from quant_trading_strategy_backtester.optimiser import (
    WALK_FORWARD_FOLDS,
    stitch_walk_forward_oos_results,
    walk_forward_optimise,
)
from quant_trading_strategy_backtester.storage import (
    InMemoryStrategyStore,
    SQLiteStrategyStore,
    StrategyRecord,
)
from quant_trading_strategy_backtester.streamlit_ui import BacktestConfig


def test_get_benchmark_date_range_returns_inclusive_dates() -> None:
    """Verify benchmark loading requests inclusive start and end dates."""
    data = pl.DataFrame(
        {
            "Date": [
                datetime.datetime(2020, 1, 2, 0, 0, tzinfo=datetime.UTC),
                datetime.datetime(2020, 1, 3, 0, 0, tzinfo=datetime.UTC),
            ],
            "Close": [100.0, 101.0],
        }
    )

    start_date, end_date = _get_benchmark_date_range(data)

    assert start_date == datetime.date(2020, 1, 2)
    assert end_date == datetime.date(2020, 1, 3)


def test_build_save_key_changes_with_dates_modes_and_assumptions() -> None:
    """Verify save keys distinguish dates, modes, assumptions, and params."""
    base_kwargs = {
        "strategy_type": "Moving Average Crossover",
        "strategy_params": {"short_window": 5, "long_window": 20},
        "tickers": "AAPL",
        "start_date": datetime.date(2020, 1, 1),
        "end_date": datetime.date(2020, 12, 31),
        "optimise": False,
        "walk_forward": False,
        "auto_select_tickers": False,
        "initial_capital": 100_000.0,
        "transaction_cost_bps": 5.0,
        "slippage_bps": 3.0,
    }
    base_key = _build_save_key(**base_kwargs)

    # Reordered dict keys should map to the same canonical key.
    reordered_key = _build_save_key(
        **{
            **base_kwargs,
            "strategy_params": {"long_window": 20, "short_window": 5},
        }
    )
    assert reordered_key == base_key

    assert (
        _build_save_key(**{**base_kwargs, "start_date": datetime.date(2021, 1, 1)})
        != base_key
    )
    assert (
        _build_save_key(**{**base_kwargs, "end_date": datetime.date(2021, 12, 31)})
        != base_key
    )
    assert _build_save_key(**{**base_kwargs, "optimise": True}) != base_key
    assert _build_save_key(**{**base_kwargs, "walk_forward": True}) != base_key
    assert _build_save_key(**{**base_kwargs, "auto_select_tickers": True}) != base_key
    assert _build_save_key(**{**base_kwargs, "initial_capital": 250_000.0}) != base_key
    assert _build_save_key(**{**base_kwargs, "transaction_cost_bps": 10.0}) != base_key
    assert _build_save_key(**{**base_kwargs, "slippage_bps": 8.0}) != base_key
    assert (
        _build_save_key(
            **{**base_kwargs, "training_start_date": datetime.date(2019, 1, 1)}
        )
        != base_key
    )


def test_format_historical_sharpe() -> None:
    """Verify Sharpe formatting handles zero, finite, NaN, inf, and None."""
    assert _format_historical_sharpe(0.0) == "0.00"
    assert _format_historical_sharpe(1.234) == "1.23"
    assert _format_historical_sharpe(-0.5) == "-0.50"
    assert _format_historical_sharpe(float("nan")) == "N/A"
    assert _format_historical_sharpe(float("inf")) == "N/A"
    assert _format_historical_sharpe(float("-inf")) == "N/A"
    assert _format_historical_sharpe(None) == "N/A"


def test_get_strategy_store_selects_in_memory_on_streamlit_cloud(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Streamlit Cloud environment selects InMemoryStrategyStore."""
    monkeypatch.setenv("STREAMLIT_SHARING_MODE", "streamlit")
    monkeypatch.delenv("STREAMLIT_CLOUD", raising=False)
    fake_session_state: dict[str, object] = {}
    monkeypatch.setattr(app.st, "session_state", fake_session_state)

    store = _get_strategy_store()

    assert isinstance(store, InMemoryStrategyStore)
    assert "strategy_results" in fake_session_state


def test_get_strategy_store_selects_sqlite_locally(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify local writable environment selects SQLiteStrategyStore."""
    _clear_cloud_env(monkeypatch, tmp_path)

    store = _get_strategy_store()

    assert isinstance(store, SQLiteStrategyStore)


def test_get_strategy_store_falls_back_to_in_memory_when_cwd_read_only(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify read-only working directory falls back to session-state store."""
    _clear_cloud_env(monkeypatch, tmp_path)
    access_calls: list[tuple[Path, int]] = []

    def fake_access(path: Path, mode: int) -> bool:
        access_calls.append((path, mode))
        return False

    monkeypatch.setattr(app.os, "access", fake_access)
    fake_session_state: dict[str, object] = {}
    monkeypatch.setattr(app.st, "session_state", fake_session_state)

    store = _get_strategy_store()

    assert isinstance(store, InMemoryStrategyStore)
    assert "strategy_results" in fake_session_state
    assert access_calls == [(tmp_path, app.os.W_OK)]


def test_get_benchmark_date_range_starts_from_prior_date() -> None:
    """Verify benchmark loading starts on prior_date for validation slices."""
    validation_data = pl.DataFrame(
        {
            "Date": [
                datetime.date(2020, 1, 6),
                datetime.date(2020, 1, 7),
            ],
            "Close": [101.0, 102.0],
        }
    )

    start_date, end_date = _get_benchmark_date_range(
        validation_data,
        prior_date=datetime.date(2020, 1, 3),
    )

    assert start_date == datetime.date(2020, 1, 3)
    assert end_date == datetime.date(2020, 1, 7)


def test_get_prior_date_returns_previous_date_for_validation_slice() -> None:
    """Verify _get_prior_date finds the last date strictly before a slice."""
    dates = [
        datetime.datetime(2020, 1, 1, 0, 0, tzinfo=datetime.UTC),
        datetime.datetime(2020, 1, 2, 0, 0, tzinfo=datetime.UTC),
        datetime.datetime(2020, 1, 3, 0, 0, tzinfo=datetime.UTC),
        datetime.datetime(2020, 1, 6, 0, 0, tzinfo=datetime.UTC),
    ]
    full_data = pl.DataFrame({"Date": dates, "Close": [100.0, 101.0, 102.0, 103.0]})
    validation_slice = full_data[2:]

    assert _get_prior_date(full_data, validation_slice) == dates[1]
    assert _get_prior_date(full_data, full_data) is None


def test_display_benchmark_comparison_passes_prior_date_for_validation(
    monkeypatch,
) -> None:
    """Verify benchmark comparison fetches and aligns from prior_date."""
    dates = [
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 2),
        datetime.date(2020, 1, 3),
        datetime.date(2020, 1, 4),
    ]
    full_data = pl.DataFrame({"Date": dates, "Close": [100.0, 102.0, 104.0, 106.0]})
    validation_data = full_data[1:]
    results = pl.DataFrame({"Date": dates[1:], "strategy_returns": [0.02, 0.01, 0.03]})

    loaded_range: list[tuple[datetime.date, datetime.date]] = []
    displayed_metrics: list[dict[str, float]] = []

    def mock_load_benchmark(
        ticker: str, start_date: datetime.date, end_date: datetime.date
    ) -> pl.DataFrame:
        loaded_range.append((start_date, end_date))
        return pl.DataFrame(
            {
                "Date": dates,
                "Close": [100.0, 104.0, 106.08, 108.2016],
            }
        )

    def mock_display_metrics(metrics: dict[str, float], ticker: str) -> None:
        displayed_metrics.append(metrics)

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.load_yfinance_data_one_ticker",
        mock_load_benchmark,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.display_benchmark_metrics",
        mock_display_metrics,
    )

    _display_benchmark_comparison(results, validation_data, full_data=full_data)

    assert loaded_range == [(datetime.date(2020, 1, 1), datetime.date(2020, 1, 4))]
    assert len(displayed_metrics) == 1
    assert displayed_metrics[0]["Benchmark Observations"] == 3
    assert displayed_metrics[0]["Benchmark Total Return"] == pytest.approx(
        108.2016 / 100.0 - 1
    )


def test_streamlit_progress_updates_and_clears_widgets(monkeypatch) -> None:
    """Verify _streamlit_progress updates widgets and clears them on exit."""
    events: list[tuple[str, object]] = []

    class FakeProgressBar:
        def progress(self, value: float) -> None:
            events.append(("progress", value))

        def empty(self) -> None:
            events.append(("progress_empty", None))

    class FakeStatusText:
        def text(self, message: str) -> None:
            events.append(("text", message))

        def empty(self) -> None:
            events.append(("text_empty", None))

    monkeypatch.setattr(app.st, "progress", lambda _val: FakeProgressBar())
    monkeypatch.setattr(app.st, "empty", lambda: FakeStatusText())

    with (
        pytest.raises(RuntimeError, match="boom"),
        _streamlit_progress() as progress_cb,
    ):
        progress_cb(1, 2, "Halfway")
        raise RuntimeError("boom")

    assert events == [
        ("text", "Halfway"),
        ("progress", 0.5),
        ("progress_empty", None),
        ("text_empty", None),
    ]


def test_display_walk_forward_results_formats_non_finite_sharpes_as_na(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify display_walk_forward_results renders NaN and inf as N/A."""
    rendered_metrics: list[tuple[str, str]] = []

    class FakeExpander:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_args: object) -> None:
            return None

    class FakeCol:
        def metric(self, label: str, value: str) -> None:
            rendered_metrics.append((label, value))

    monkeypatch.setattr(visualisation.st, "expander", lambda _label: FakeExpander())
    monkeypatch.setattr(visualisation.st, "subheader", lambda *_a, **_k: None)
    monkeypatch.setattr(visualisation.st, "write", lambda *_a, **_k: None)
    monkeypatch.setattr(
        visualisation.st,
        "columns",
        lambda _n: (FakeCol(), FakeCol()),
    )

    visualisation.display_walk_forward_results(
        [
            {
                "fold": 1,
                "train_rows": 20,
                "test_rows": 10,
                "params": {"window": 5},
                "in_sample_sharpe": 1.23456,
                "oos_metrics": {"Sharpe Ratio": float("nan")},
            },
            {
                "fold": 2,
                "train_rows": 30,
                "test_rows": 10,
                "params": {"window": 10},
                "in_sample_sharpe": float("inf"),
                "oos_metrics": {"Sharpe Ratio": -0.5},
            },
        ]
    )

    assert rendered_metrics == [
        ("In-Sample Sharpe", "1.2346"),
        ("Out-of-Sample Sharpe", "N/A"),
        ("In-Sample Sharpe", "N/A"),
        ("Out-of-Sample Sharpe", "-0.5000"),
    ]


def test_app_injects_cached_loaders_into_optimiser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify app preparation injects Streamlit cached loaders into optimiser."""
    captured: dict[str, object] = {}

    def fake_optimise_pairs(*args: object, **kwargs: object):
        captured["load_two_tickers"] = kwargs.get("load_two_tickers")
        captured["load_many_tickers"] = kwargs.get("load_many_tickers")
        captured["same_company_check"] = kwargs.get("same_company_check")
        return (
            ("AAPL", "MSFT"),
            {"window": 20, "entry_z_score": 2.0, "exit_z_score": 0.5},
            {},
        )

    monkeypatch.setattr(
        app,
        "_cached_get_top_sp500_companies",
        lambda _n: [("AAPL", 2.0), ("MSFT", 1.0)],
    )
    monkeypatch.setattr(app, "optimise_pairs_trading_tickers", fake_optimise_pairs)
    monkeypatch.setattr(
        app,
        "_cached_load_yfinance_data_two_tickers",
        lambda *_a, **_k: pl.DataFrame(
            {
                "Date": [datetime.date(2020, 1, 1), datetime.date(2020, 1, 2)],
                "Close_1": [100.0, 101.0],
                "Close_2": [200.0, 202.0],
            }
        ),
    )

    app.prepare_pairs_trading_strategy_with_optimisation(
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 31),
        {"window": 20, "entry_z_score": 2.0, "exit_z_score": 0.5},
        optimise=False,
    )

    assert captured["load_two_tickers"] is None
    assert captured["load_many_tickers"] is app._cached_load_yfinance_data_many_tickers
    assert captured["same_company_check"] is app._cached_is_same_company


def test_cached_load_yfinance_data_many_tickers_caches_batch_downloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _cached_load_yfinance_data_many_tickers caches repeated calls."""
    calls: list[tuple[str, ...]] = []
    expected = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, 1), datetime.date(2020, 1, 2)],
            "AAPL": [100.0, 101.0],
            "MSFT": [200.0, 202.0],
        }
    )

    def fake_load_many(tickers, start_date, end_date):
        calls.append(tuple(tickers))
        return expected

    monkeypatch.setattr(app, "load_yfinance_data_many_tickers", fake_load_many)

    first = app._cached_load_yfinance_data_many_tickers(
        ("AAPL", "MSFT"),
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 3),
    )
    second = app._cached_load_yfinance_data_many_tickers(
        ("AAPL", "MSFT"),
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 3),
    )

    assert calls == [("AAPL", "MSFT")]
    assert first.equals(expected)
    assert second.equals(expected)


def test_get_final_backtest_data_walk_forward_returns_stitched_oos_slice(
    monkeypatch,
) -> None:
    """Verify walk-forward final data covers all OOS folds and remainder."""
    info_messages: list[str] = []
    monkeypatch.setattr(app.st, "info", info_messages.append)

    n_rows = 63
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    data = pl.DataFrame({"Date": dates, "Close": [100.0 + i for i in range(n_rows)]})

    oos_data = _get_final_backtest_data(
        data, use_validation_data=True, walk_forward=True
    )

    # 63 // 6 = 10 initial training rows; 53 stitched OOS rows across 5 folds.
    assert len(oos_data) == 53
    assert oos_data["Date"][0] == dates[10]
    assert oos_data["Date"][-1] == dates[-1]
    assert len(info_messages) == 1
    assert "stitched walk-forward out-of-sample" in info_messages[0]
    assert "53 rows" in info_messages[0]
    assert f"{WALK_FORWARD_FOLDS} expanding folds" in info_messages[0]


def test_prepare_single_ticker_strategy_returns_stitched_walk_forward_oos(
    monkeypatch,
) -> None:
    """Verify walk-forward single-ticker prep retains stitched OOS output."""
    n_rows = 90
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    data = pl.DataFrame(
        {"Date": dates, "Close": [100.0 + i * 0.5 for i in range(n_rows)]}
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.load_yfinance_data_one_ticker",
        lambda *_args, **_kwargs: data,
    )

    returned_data, ticker_display, best_params, walk_forward_oos = (
        prepare_single_ticker_strategy(
            "AAPL",
            dates[0],
            dates[-1],
            "Moving Average Crossover",
            {"short_window": [3, 5], "long_window": [10, 15]},
            optimise=True,
            walk_forward=True,
        )
    )

    assert len(returned_data) == n_rows
    assert ticker_display == "AAPL"
    assert set(best_params.keys()) == {"short_window", "long_window"}
    assert walk_forward_oos is not None
    stitched_results, stitched_metrics = walk_forward_oos
    # 90 // 6 = 15 initial training rows; 75 stitched OOS rows.
    assert len(stitched_results) == 75
    assert stitched_results["Date"][0] == dates[15]
    assert stitched_results["Date"][-1] == dates[-1]
    assert "Total Return" in stitched_metrics


def test_prepare_pairs_strategy_without_auto_select_returns_stitched_walk_forward_oos(
    monkeypatch,
) -> None:
    """Verify walk-forward manual pairs prep retains stitched OOS output."""
    n_rows = 72
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    pair_data = pl.DataFrame(
        {
            "Date": dates,
            "Close_1": [100.0 + i * 0.2 for i in range(n_rows)],
            "Close_2": [200.0 + i * 0.4 for i in range(n_rows)],
        }
    )
    expected_results = pl.DataFrame(
        {
            "Date": dates[12:],
            "strategy_returns": [0.01] * 60,
            "gross_strategy_returns": [0.01] * 60,
            "transaction_costs": [0.0] * 60,
            "trade_turnover": [0.0] * 60,
            "cumulative_returns": [1.01] * 60,
            "gross_cumulative_returns": [1.01] * 60,
            "equity_curve": [101000.0] * 60,
            "cumulative_transaction_costs": [0.0] * 60,
        }
    )
    expected_metrics = {
        "Total Return": 0.25,
        "Sharpe Ratio": 1.4,
        "Max Drawdown": -0.05,
    }

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.load_yfinance_data_two_tickers",
        lambda *_args, **_kwargs: pair_data,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app._display_cointegration_result",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.run_walk_forward_optimisation",
        lambda *_args, **_kwargs: (
            {"window": 10, "entry_z_score": 2.0, "exit_z_score": 0.5},
            expected_results,
            expected_metrics,
        ),
    )

    _, ticker_display, best_params, walk_forward_oos = (
        prepare_pairs_trading_strategy_without_optimisation(
            ("AAPL", "MSFT"),
            dates[0],
            dates[-1],
            {"window": [10], "entry_z_score": [2.0], "exit_z_score": [0.5]},
            optimise=True,
            walk_forward=True,
        )
    )

    assert ticker_display == "AAPL vs. MSFT"
    assert best_params == {"window": 10, "entry_z_score": 2.0, "exit_z_score": 0.5}
    assert walk_forward_oos is not None
    assert walk_forward_oos[0].equals(expected_results)
    assert walk_forward_oos[1] == expected_metrics


def test_main_displays_and_saves_stitched_walk_forward_results(monkeypatch) -> None:
    """Verify app.main displays, plots, and saves stitched OOS results."""
    n_rows = 90
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    data = pl.DataFrame(
        {"Date": dates, "Close": [100.0 + i * 0.5 for i in range(n_rows)]}
    )
    param_ranges: dict[str, range | list[int | float]] = {
        "short_window": [3, 5],
        "long_window": [10, 15],
    }
    expected_params, expected_metrics, fold_results = walk_forward_optimise(
        data,
        "Moving Average Crossover",
        param_ranges,
        tickers="AAPL",
    )
    expected_results, _ = stitch_walk_forward_oos_results(fold_results)

    captured: dict[str, Any] = {}
    fake_session_state: dict[str, Any] = {}
    config = BacktestConfig(
        ticker="AAPL",
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Moving Average Crossover",
        auto_select_tickers=False,
        optimise=True,
        walk_forward=True,
        strategy_params=param_ranges,
    )

    monkeypatch.setattr(app.st, "session_state", fake_session_state)
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.get_sidebar_inputs",
        lambda: (config, True),
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.load_yfinance_data_one_ticker",
        lambda *_args, **_kwargs: data,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.get_full_company_name",
        lambda ticker: f"{ticker} Inc.",
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app._cached_evaluate_validation_period",
        lambda *_args, **_kwargs: pytest.fail(
            "Walk-forward flow must not re-evaluate only the final fold"
        ),
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.display_performance_metrics",
        lambda metrics, _company: captured.__setitem__("metrics", metrics),
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app._compute_benchmark_comparison",
        lambda results, backtest_data, full_data=None: (
            captured.update(
                benchmark_rows=len(results),
                benchmark_data_rows=len(backtest_data),
                benchmark_full_data_rows=len(full_data) if full_data is not None else 0,
            ),
            (None, None),
        )[1],
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.plot_equity_curve",
        lambda results, *_args, **_kwargs: captured.__setitem__(
            "equity_results", results
        ),
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.plot_strategy_returns",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.display_returns_by_month",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.display_trade_ledger",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.display_historical_results",
        lambda *_args, **_kwargs: None,
    )
    saved_store = InMemoryStrategyStore()
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app._get_strategy_store",
        lambda: saved_store,
    )

    app.main()

    assert captured["metrics"] == pytest.approx(expected_metrics, nan_ok=True)
    assert captured["equity_results"].equals(expected_results)
    assert captured["benchmark_rows"] == len(expected_results)
    assert captured["benchmark_data_rows"] == len(expected_results)
    assert captured["benchmark_full_data_rows"] == len(data)

    saved_records = saved_store.list_recent()
    assert len(saved_records) == 1
    saved = saved_records[0]
    assert saved.name == "MovingAverageCrossoverStrategy"
    assert saved.start_date == expected_results["Date"][0]
    assert saved.end_date == expected_results["Date"][-1]
    assert saved.total_return == pytest.approx(expected_metrics["Total Return"])
    assert saved.max_drawdown == pytest.approx(expected_metrics["Max Drawdown"])
    assert saved.sharpe_ratio == pytest.approx(expected_metrics["Sharpe Ratio"])
    assert saved.parameters == {
        **expected_params,
        "evaluation_mode": "walk_forward",
        "walk_forward_folds": WALK_FORWARD_FOLDS,
        "training_start_date": dates[0].isoformat(),
    }


def test_stitched_pairs_walk_forward_plots_varying_threshold_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify varying walk-forward pair thresholds render step traces."""
    fold_1_results = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, 1), datetime.date(2020, 1, 2)],
            "z_score": [-2.2, -0.3],
            "signal": [1.0, 0.0],
            "position_change": [1.0, -1.0],
            "gross_strategy_returns": [0.0, 0.02],
            "strategy_returns": [0.0, 0.019],
            "transaction_costs": [0.001, 0.001],
            "trade_turnover": [1.0, 1.0],
            "gross_cumulative_returns": [1.0, 1.02],
            "cumulative_returns": [1.0, 1.019],
            "cumulative_transaction_costs": [0.001, 0.002],
            "equity_curve": [100_000.0, 101_900.0],
        }
    )
    fold_2_results = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, 3), datetime.date(2020, 1, 4)],
            "z_score": [1.6, 0.2],
            "signal": [-1.0, 0.0],
            "position_change": [-1.0, 1.0],
            "gross_strategy_returns": [0.0, 0.01],
            "strategy_returns": [0.0, 0.009],
            "transaction_costs": [0.001, 0.001],
            "trade_turnover": [1.0, 1.0],
            "gross_cumulative_returns": [1.0, 1.01],
            "cumulative_returns": [1.0, 1.009],
            "cumulative_transaction_costs": [0.001, 0.002],
            "equity_curve": [100_000.0, 100_900.0],
        }
    )
    stitched, _ = optimiser.stitch_walk_forward_oos_results(
        [
            {
                "fold": 1,
                "params": {"window": 10, "entry_z_score": 2.0, "exit_z_score": 0.5},
                "oos_results": fold_1_results,
            },
            {
                "fold": 2,
                "params": {"window": 20, "entry_z_score": 1.5, "exit_z_score": 0.2},
                "oos_results": fold_2_results,
            },
        ]
    )

    assert stitched["entry_z_score"].to_list() == [2.0, 2.0, 1.5, 1.5]
    assert stitched["exit_z_score"].to_list() == [0.5, 0.5, 0.2, 0.2]

    plotted_figs: list[object] = []
    monkeypatch.setattr(visualisation.st, "subheader", lambda *_a, **_k: None)
    monkeypatch.setattr(
        visualisation.st,
        "plotly_chart",
        lambda fig: plotted_figs.append(fig),
    )

    visualisation.plot_pairs_spread(
        stitched,
        "AAPL vs. MSFT",
        "Apple vs. Microsoft",
        entry_z_score=1.5,
        exit_z_score=0.2,
    )

    assert len(plotted_figs) == 1
    fig = plotted_figs[0]
    step_traces = [
        trace
        for trace in fig.data  # type: ignore[attr-defined]
        if trace.name in {"Entry (+)", "Entry (-)", "Exit (+)", "Exit (-)"}
    ]
    assert len(step_traces) == 4
    assert all(trace.line.shape == "hv" for trace in step_traces)
    assert list(step_traces[0].y) == [2.0, 2.0, 1.5, 1.5]


def test_walk_forward_status_callback_uses_custom_n_folds() -> None:
    """Verify walk-forward status message interpolates custom n_folds."""
    messages: list[str] = []

    data = pl.DataFrame(
        {
            "Date": [
                datetime.date(2020, 1, 1) + datetime.timedelta(days=i)
                for i in range(60)
            ],
            "Close": [100.0 + i * 0.5 for i in range(60)],
        }
    )
    optimiser.walk_forward_optimise(
        data,
        "Moving Average Crossover",
        {"short_window": [3], "long_window": [10]},
        "AAPL",
        n_folds=3,
        status_callback=messages.append,
    )

    assert len(messages) == 1
    assert "3 expanding walk-forward folds" in messages[0]
    assert "stitched out-of-sample" in messages[0]


def test_main_persists_active_config_and_threads_trading_assumptions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify form submit gates reruns and threads trading assumptions."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(15)]
    data = pl.DataFrame({"Date": dates, "Close": [100.0 + i * 1.0 for i in range(15)]})
    fake_session_state: dict[str, Any] = {}
    sidebar_infos: list[str] = []
    equity_starts: list[float] = []

    initial_config = BacktestConfig(
        ticker="AAPL",
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Buy and Hold",
        auto_select_tickers=False,
        optimise=False,
        walk_forward=False,
        strategy_params={},
        initial_capital=100_000.0,
        transaction_cost_bps=5.0,
        slippage_bps=3.0,
    )
    unsubmitted_config = BacktestConfig(
        ticker="MSFT",
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Mean Reversion",
        auto_select_tickers=False,
        optimise=True,
        walk_forward=False,
        strategy_params={"window": [5, 10], "std_dev": [1.5, 2.0]},
        initial_capital=250_000.0,
        transaction_cost_bps=25.0,
        slippage_bps=15.0,
    )
    submitted_config = BacktestConfig(
        ticker="AAPL",
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Buy and Hold",
        auto_select_tickers=False,
        optimise=False,
        walk_forward=False,
        strategy_params={},
        initial_capital=250_000.0,
        transaction_cost_bps=25.0,
        slippage_bps=15.0,
    )
    sidebar_responses = iter(
        [
            (initial_config, False),
            (unsubmitted_config, False),
            (submitted_config, True),
        ]
    )

    monkeypatch.setattr(app.st, "session_state", fake_session_state)
    monkeypatch.setattr(app.st.sidebar, "info", sidebar_infos.append)
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: next(sidebar_responses))
    monkeypatch.setattr(
        app,
        "load_yfinance_data_one_ticker",
        lambda *_args, **_kwargs: data,
    )
    monkeypatch.setattr(app, "get_full_company_name", lambda t: f"{t} Inc.")
    monkeypatch.setattr(
        app,
        "_run_optimisation_with_ui",
        lambda *_args, **_kwargs: pytest.fail(
            "Unsubmitted layout toggle must not trigger optimisation"
        ),
    )
    monkeypatch.setattr(app, "display_performance_metrics", lambda *_a, **_k: None)
    monkeypatch.setattr(
        app, "_compute_benchmark_comparison", lambda *_a, **_k: (None, None)
    )
    monkeypatch.setattr(
        app,
        "plot_equity_curve",
        lambda results, *_a, **_k: equity_starts.append(
            float(results["equity_curve"][0])
        ),
    )
    monkeypatch.setattr(app, "plot_strategy_returns", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_returns_by_month", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_trade_ledger", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_historical_results", lambda *_a, **_k: None)
    saved_store = InMemoryStrategyStore()
    monkeypatch.setattr(app, "_get_strategy_store", lambda: saved_store)

    # First visit runs initial config automatically.
    app.main()
    assert fake_session_state["active_backtest_config"] == initial_config
    assert len(saved_store.list_recent()) == 1
    assert saved_store.list_recent()[0].parameters == {}

    # Toggling controls outside the form does not execute unsubmitted config.
    app.main()
    assert fake_session_state["active_backtest_config"] == initial_config
    assert len(sidebar_infos) == 1
    assert "Run Backtest" in sidebar_infos[0]
    assert len(saved_store.list_recent()) == 1

    # Clicking Run Backtest applies the updated trading assumptions and saves.
    app.main()
    assert fake_session_state["active_backtest_config"] == submitted_config
    saved_records = saved_store.list_recent()
    assert len(saved_records) == 2
    assert saved_records[0].parameters == {
        "initial_capital": 250_000.0,
        "transaction_cost_bps": 25.0,
        "slippage_bps": 15.0,
    }
    assert equity_starts[0] == pytest.approx(100_000.0 * (1 - 0.0008))
    assert equity_starts[2] == pytest.approx(250_000.0 * (1 - 0.004))


@pytest.mark.parametrize(
    "start_date,end_date",
    [
        (datetime.date(2020, 6, 1), datetime.date(2020, 6, 1)),
        (datetime.date(2020, 6, 2), datetime.date(2020, 6, 1)),
    ],
)
def test_main_shows_error_and_returns_early_on_invalid_date_range(
    monkeypatch: pytest.MonkeyPatch,
    start_date: datetime.date,
    end_date: datetime.date,
) -> None:
    """Verify app.main rejects start_date >= end_date before fetching data."""
    errors: list[str] = []
    config = BacktestConfig(
        ticker="AAPL",
        start_date=start_date,
        end_date=end_date,
        strategy_type="Buy and Hold",
        auto_select_tickers=False,
        optimise=False,
        walk_forward=False,
        strategy_params={},
    )
    monkeypatch.setattr(app.st, "session_state", {})
    monkeypatch.setattr(app.st, "error", errors.append)
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: (config, True))
    monkeypatch.setattr(
        app,
        "_cached_load_yfinance_data_one_ticker",
        lambda *_args, **_kwargs: pytest.fail("Should not load data on invalid dates"),
    )

    app.main()

    assert len(errors) == 1
    assert "Start date must be earlier than end date" in errors[0]


def test_main_shows_error_on_invalid_fixed_strategy_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify app.main validates fixed strategy params submitted via form."""
    errors: list[str] = []
    config = BacktestConfig(
        ticker="AAPL",
        start_date=datetime.date(2020, 1, 1),
        end_date=datetime.date(2020, 12, 31),
        strategy_type="Moving Average Crossover",
        auto_select_tickers=False,
        optimise=False,
        walk_forward=False,
        strategy_params={"short_window": 40, "long_window": 20},
    )
    monkeypatch.setattr(app.st, "session_state", {})
    monkeypatch.setattr(app.st, "error", errors.append)
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: (config, True))
    monkeypatch.setattr(
        app,
        "_cached_load_yfinance_data_one_ticker",
        lambda *_args, **_kwargs: pytest.fail("Should not load data on invalid params"),
    )

    app.main()

    assert len(errors) == 1
    assert "short_window must be less than long_window" in errors[0]


def test_prepare_single_ticker_strategy_buy_and_hold_ignores_optimise_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify pruned Buy and Hold branch does not run ticker optimisation."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(5)]
    data = pl.DataFrame({"Date": dates, "Close": [100.0 + i for i in range(5)]})
    monkeypatch.setattr(
        app,
        "load_yfinance_data_one_ticker",
        lambda *_args, **_kwargs: data,
    )
    monkeypatch.setattr(
        app,
        "optimise_buy_and_hold_ticker",
        lambda *_args, **_kwargs: pytest.fail(
            "Buy and Hold manual prep should not run S&P 500 ticker selection"
        ),
    )

    returned_data, ticker_display, params, wf_oos = prepare_single_ticker_strategy(
        "AAPL",
        dates[0],
        dates[-1],
        "Buy and Hold",
        {},
        optimise=True,
    )

    assert returned_data.equals(data)
    assert ticker_display == "AAPL"
    assert params == {}
    assert wf_oos is None


def test_cached_is_same_company_uses_ciks_after_data_cache_clear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Streamlit-cached CIKs avoid Yahoo fallback after data cache clear."""
    fetch_calls = 0
    cik_map = {
        "GOOG": "0001652044",
        "GOOGL": "0001652044",
        "AAPL": "0000320193",
        "MSFT": "0000789019",
    }

    def mock_get_ciks(*, force_refresh: bool = False) -> dict[str, str]:
        nonlocal fetch_calls
        assert force_refresh is True
        fetch_calls += 1
        return dict(cik_map)

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.get_sp500_company_ciks",
        mock_get_ciks,
    )
    monkeypatch.setattr(
        "yfinance.Ticker",
        lambda *_args, **_kwargs: pytest.fail(
            "Should not query yfinance.Ticker when CIK mapping is available"
        ),
    )

    # First check populates the Streamlit CIK cache.
    assert app._cached_is_same_company("GOOG", "GOOGL") is True
    assert fetch_calls == 1

    # Clearing data.py caches must not trigger Yahoo fallback or a refetch.
    data.clear_data_caches()
    assert app._cached_is_same_company("GOOG", "GOOGL") is True
    assert app._cached_is_same_company("AAPL", "MSFT") is False
    assert fetch_calls == 1

    # Clearing the same-company wrapper clears CIK cache and forces refresh.
    app._cached_is_same_company.clear()
    assert app._cached_is_same_company("GOOG", "GOOGL") is True
    assert fetch_calls == 2


def test_cached_cik_loader_does_not_stick_on_transient_empty_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify transient empty CIK lookups are not cached and recover later."""
    responses = iter([{}, {"GOOG": "0001652044", "GOOGL": "0001652044"}])
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.get_sp500_company_ciks",
        lambda *, force_refresh=False: next(responses),
    )

    assert app._get_sp500_company_ciks_cached() == {}
    assert app._get_sp500_company_ciks_cached() == {
        "GOOG": "0001652044",
        "GOOGL": "0001652044",
    }


def test_app_single_ticker_prep_injects_batch_loader_and_cutoff_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify single-ticker and Buy-and-Hold prep use batch loader and cutoff."""
    bh_captured: dict[str, object] = {}
    single_captured: dict[str, object] = {}
    expected_cutoff = datetime.date(2020, 3, 11)
    sample_data = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, 1), datetime.date(2020, 1, 2)],
            "Close": [100.0, 101.0],
        }
    )

    def fake_bh_opt(*_args: object, **kwargs: object):
        bh_captured.update(kwargs)
        cb = kwargs.get("cutoff_callback")
        if callable(cb):
            cb(expected_cutoff)
        return "AAPL", {}, {}

    def fake_single_opt(*_args: object, **kwargs: object):
        single_captured.update(kwargs)
        cb = kwargs.get("cutoff_callback")
        if callable(cb):
            cb(expected_cutoff)
        return "AAPL"

    monkeypatch.setattr(
        app,
        "_cached_get_top_sp500_companies",
        lambda _n: [("AAPL", 2.0), ("MSFT", 1.0)],
    )
    monkeypatch.setattr(app, "optimise_buy_and_hold_ticker", fake_bh_opt)
    monkeypatch.setattr(app, "optimise_single_ticker_strategy_ticker", fake_single_opt)
    monkeypatch.setattr(
        app, "_cached_load_yfinance_data_one_ticker", lambda *_a, **_k: sample_data
    )

    bh_cutoffs: list[datetime.date] = []
    app.prepare_buy_and_hold_strategy_with_optimisation(
        datetime.date(2020, 1, 1),
        datetime.date(2020, 4, 10),
        cutoff_callback=bh_cutoffs.append,
    )
    assert bh_captured.get("load_one_ticker") is None
    assert (
        bh_captured.get("load_many_tickers")
        is app._cached_load_yfinance_data_many_tickers
    )
    assert bh_cutoffs == [expected_cutoff]

    single_cutoffs: list[datetime.date] = []
    app.prepare_single_ticker_strategy_with_optimisation(
        datetime.date(2020, 1, 1),
        datetime.date(2020, 4, 10),
        "Mean Reversion",
        {"window": 5, "std_dev": 1.0},
        optimise=False,
        cutoff_callback=single_cutoffs.append,
    )
    assert single_captured.get("load_one_ticker") is None
    assert (
        single_captured.get("load_many_tickers")
        is app._cached_load_yfinance_data_many_tickers
    )
    assert single_cutoffs == [expected_cutoff]


def test_single_ticker_auto_selection_cutoff_eliminates_validation_leakage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 99-row winner on a 100-date calendar has zero train/val overlap."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(100)]
    expected_cutoff = dates[70]

    # FULL covers all 100 dates with a gentle decline; SHORT is missing the
    # final date (99 rows) and oscillates profitably on dates[0..69].
    full_prices = [100.0 - 0.1 * i + (0.2 if i % 2 else -0.2) for i in range(100)]
    base_short_prices: list[float | None] = [
        100.0 + 5.0 * (1 if (i // 3) % 2 == 0 else -1) for i in range(99)
    ] + [None]

    def make_batch(first_val_close: float) -> pl.DataFrame:
        short_prices = list(base_short_prices)
        short_prices[70] = first_val_close
        return pl.DataFrame(
            {
                "Date": dates,
                "FULL": full_prices,
                "SHORT": short_prices,
            }
        )

    def make_single(batch: pl.DataFrame, ticker: str) -> pl.DataFrame:
        return (
            batch.select(["Date", pl.col(ticker).alias("Close")])
            .drop_nulls(subset=["Close"])
            .sort("Date")
        )

    monkeypatch.setattr(
        app,
        "_cached_get_top_sp500_companies",
        lambda _n: [("FULL", 2.0), ("SHORT", 1.0)],
    )

    param_ranges = {
        "window": [3, 5],
        "std_dev": [0.5, 1.5],
    }

    def run_once(
        first_val_close: float,
    ) -> tuple[str, dict[str, Any], pl.DataFrame, datetime.date, list[datetime.date]]:
        batch = make_batch(first_val_close)
        monkeypatch.setattr(
            app,
            "_cached_load_yfinance_data_many_tickers",
            lambda *_a, **_k: batch,
        )
        monkeypatch.setattr(
            app,
            "_cached_load_yfinance_data_one_ticker",
            lambda ticker, *_a, **_k: make_single(batch, ticker),
        )
        cutoffs: list[datetime.date] = []
        opt_train_dates: list[datetime.date] = []
        orig_optimise_params = optimiser.optimise_strategy_params

        def spy_optimise_params(train_df: pl.DataFrame, *args: Any, **kwargs: Any):
            if kwargs.get("test_data") is not None:
                opt_train_dates.extend(train_df["Date"].to_list())
            return orig_optimise_params(train_df, *args, **kwargs)

        monkeypatch.setattr(optimiser, "optimise_strategy_params", spy_optimise_params)

        winner_data, winner_ticker, best_params = (
            app.prepare_single_ticker_strategy_with_optimisation(
                dates[0],
                dates[-1],
                "Mean Reversion",
                param_ranges,
                optimise=True,
                cutoff_callback=cutoffs.append,
            )
        )
        assert cutoffs == [expected_cutoff]
        val_data = _get_final_backtest_data(
            winner_data,
            use_validation_data=True,
            walk_forward=False,
            selection_cutoff_date=cutoffs[0],
        )
        return winner_ticker, best_params, val_data, cutoffs[0], opt_train_dates

    winner_a, params_a, val_a, cutoff_a, train_dates_a = run_once(105.0)
    assert winner_a == "SHORT"
    assert cutoff_a == expected_cutoff
    # 70 training rows (dates[0..69]) and 29 held-out rows (dates[70..98]).
    assert train_dates_a == dates[:70]
    assert val_a["Date"].to_list() == dates[70:99]
    assert set(train_dates_a).isdisjoint(set(val_a["Date"].to_list()))

    # Perturbing the first displayed validation close (dates[70]) must not
    # alter the winning ticker or the optimised parameters.
    winner_b, params_b, val_b, _, _ = run_once(1.0)
    assert winner_b == winner_a
    assert params_b == params_a
    assert val_b["Date"].to_list() == dates[70:99]


def test_pairs_auto_selection_cutoff_aligns_cointegration_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 99-row pair winner uses shared cutoff for cointegration and OOS."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(100)]
    expected_cutoff = dates[70]

    # AAA and BBB are strongly cointegrated on dates[0..98] and missing the
    # final date (99 rows). CCC and DDD form a 100-date candidate pair so the
    # shared pair calendar has 100 dates (cutoff = dates[70]).
    rng = random.Random(42)
    base_trend: list[float] = [100.0]
    ccc_prices: list[float] = [100.0]
    ddd_prices: list[float] = [80.0]
    for _ in range(99):
        base_trend.append(max(20.0, base_trend[-1] + rng.gauss(0.1, 1.5)))
        ccc_prices.append(max(20.0, ccc_prices[-1] + rng.gauss(0.2, 2.5)))
        ddd_prices.append(max(20.0, ddd_prices[-1] + rng.gauss(-0.1, 3.0)))
    aaa_base: list[float | None] = [
        base_trend[i] + rng.gauss(0.0, 0.8) for i in range(99)
    ] + [None]
    bbb_base: list[float | None] = [base_trend[i] for i in range(99)] + [None]

    def make_batch(first_val_aaa: float) -> pl.DataFrame:
        aaa = list(aaa_base)
        aaa[70] = first_val_aaa
        return pl.DataFrame(
            {
                "Date": dates,
                "AAA": aaa,
                "BBB": bbb_base,
                "CCC": ccc_prices,
                "DDD": ddd_prices,
            }
        )

    def make_pair(batch: pl.DataFrame, t1: str, t2: str) -> pl.DataFrame:
        return (
            batch.select(
                [
                    "Date",
                    pl.col(t1).alias("Close_1"),
                    pl.col(t2).alias("Close_2"),
                ]
            )
            .drop_nulls(subset=["Close_1", "Close_2"])
            .sort("Date")
        )

    monkeypatch.setattr(
        app,
        "_cached_get_top_sp500_companies",
        lambda _n: [("AAA", 4.0), ("BBB", 3.0), ("CCC", 2.0), ("DDD", 1.0)],
    )
    monkeypatch.setattr(app, "_cached_is_same_company", lambda *_a: False)

    def run_once(
        first_val_aaa: float,
    ) -> tuple[str, pl.DataFrame, pl.DataFrame, datetime.date]:
        batch = make_batch(first_val_aaa)
        coint_frames: list[pl.DataFrame] = []
        cutoffs: list[datetime.date] = []

        monkeypatch.setattr(
            app,
            "_cached_load_yfinance_data_many_tickers",
            lambda *_a, **_k: batch,
        )
        monkeypatch.setattr(
            app,
            "_cached_load_yfinance_data_two_tickers",
            lambda t1, t2, *_a, **_k: make_pair(batch, t1, t2),
        )
        monkeypatch.setattr(
            app,
            "_display_cointegration_result",
            lambda df, _ctx: coint_frames.append(df),
        )

        pair_data, ticker_display, _ = (
            app.prepare_pairs_trading_strategy_with_optimisation(
                dates[0],
                dates[-1],
                {"window": 5, "entry_z_score": 1.0, "exit_z_score": 0.2},
                optimise=False,
                cutoff_callback=cutoffs.append,
            )
        )
        assert cutoffs == [expected_cutoff]
        assert len(coint_frames) == 1
        val_data = _get_final_backtest_data(
            pair_data,
            use_validation_data=True,
            walk_forward=False,
            selection_cutoff_date=cutoffs[0],
        )
        return ticker_display, coint_frames[0], val_data, cutoffs[0]

    display_a, coint_a, val_a, cutoff_a = run_once(float(aaa_base[70] or 135.0))
    assert display_a == "AAA vs. BBB"
    assert cutoff_a == expected_cutoff
    # Cointegration diagnostic uses the exact 70-row selection training split
    # (dates[0..69]) and held-out validation starts at dates[70] (29 rows).
    assert coint_a["Date"].to_list() == dates[:70]
    assert val_a["Date"].to_list() == dates[70:99]
    assert set(coint_a["Date"].to_list()).isdisjoint(set(val_a["Date"].to_list()))

    # Perturbing the first displayed validation close (dates[70]) must not
    # change the selected pair or the training cointegration split.
    display_b, coint_b, val_b, _ = run_once(500.0)
    assert display_b == display_a
    assert coint_b.equals(coint_a)
    assert val_b["Date"].to_list() == dates[70:99]


def test_main_auto_select_threads_selection_cutoff_to_final_backtest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify app.main threads captured selection cutoff into final OOS run."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(100)]
    full_prices = [100.0 - 0.1 * i for i in range(100)]
    short_prices: list[float | None] = [
        100.0 + 5.0 * (1 if (i // 3) % 2 == 0 else -1) for i in range(99)
    ] + [None]
    batch = pl.DataFrame(
        {
            "Date": dates,
            "FULL": full_prices,
            "SHORT": short_prices,
        }
    )

    config = BacktestConfig(
        ticker="",
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Mean Reversion",
        auto_select_tickers=True,
        optimise=False,
        walk_forward=False,
        strategy_params={"window": 3, "std_dev": 0.5},
    )
    captured: dict[str, Any] = {}

    monkeypatch.setattr(app.st, "session_state", {})
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: (config, True))
    monkeypatch.setattr(
        app,
        "_cached_get_top_sp500_companies",
        lambda _n: [("FULL", 2.0), ("SHORT", 1.0)],
    )
    monkeypatch.setattr(
        app,
        "_cached_load_yfinance_data_many_tickers",
        lambda *_a, **_k: batch,
    )
    monkeypatch.setattr(
        app,
        "_cached_load_yfinance_data_one_ticker",
        lambda ticker, *_a, **_k: (
            batch.select(["Date", pl.col(ticker).alias("Close")])
            .drop_nulls(subset=["Close"])
            .sort("Date")
        ),
    )
    store = InMemoryStrategyStore()
    monkeypatch.setattr(app, "_get_strategy_store", lambda: store)
    monkeypatch.setattr(app, "_cached_get_full_company_name", lambda t: f"{t} Corp")
    monkeypatch.setattr(app, "display_performance_metrics", lambda *_a, **_k: None)
    monkeypatch.setattr(
        app, "_compute_benchmark_comparison", lambda *_a, **_k: (None, None)
    )
    monkeypatch.setattr(
        app,
        "plot_equity_curve",
        lambda results, *_a, **_k: captured.__setitem__(
            "plotted_dates", results["Date"].to_list()
        ),
    )
    monkeypatch.setattr(app, "plot_strategy_returns", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_returns_by_month", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_trade_ledger", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_historical_results", lambda *_a, **_k: None)

    app.main()

    assert captured["plotted_dates"] == dates[70:99]
    saved = store.list_recent()
    assert len(saved) == 1
    assert saved[0].start_date == dates[70]
    assert saved[0].end_date == dates[98]


def _clear_cloud_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    """Reset Streamlit Cloud markers to a clean local environment."""
    monkeypatch.delenv("STREAMLIT_SHARING_MODE", raising=False)
    monkeypatch.delenv("STREAMLIT_CLOUD", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(app, "_STREAMLIT_CLOUD_MOUNT_DIR", tmp_path / "no_mount")
    monkeypatch.setattr(app.Path, "cwd", lambda: tmp_path)
    monkeypatch.setattr(app.os, "access", lambda *_a, **_k: True)
    monkeypatch.setattr(
        app.st, "context", type("Ctx", (), {"url": None})(), raising=False
    )


def test_is_streamlit_cloud_detects_mount_path_home_and_remote_url(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Verify Streamlit Cloud detection covers container paths, HOME, and URL."""
    _clear_cloud_env(monkeypatch, tmp_path)
    assert app._is_streamlit_cloud() is False

    # Container mount cwd marker uses path containment, not string prefix.
    mount_prefix = tmp_path / "no_mount"
    monkeypatch.setattr(app.Path, "cwd", lambda: tmp_path / "no_mount_other")
    assert app._is_streamlit_cloud() is False
    monkeypatch.setattr(app.Path, "cwd", lambda: mount_prefix / "repo")
    assert app._is_streamlit_cloud() is True

    # /mount/src directory existence marker.
    _clear_cloud_env(monkeypatch, tmp_path)
    mount_dir = tmp_path / "mount_src"
    mount_dir.mkdir()
    monkeypatch.setattr(app, "_STREAMLIT_CLOUD_MOUNT_DIR", mount_dir)
    assert app._is_streamlit_cloud() is True

    # Streamlit Cloud container HOME markers.
    for home_dir in ("/home/appuser", "/home/adminuser"):
        _clear_cloud_env(monkeypatch, tmp_path)
        monkeypatch.setenv("HOME", home_dir)
        assert app._is_streamlit_cloud() is True

    # Remote st.context.url (hostname or non-loopback IP) triggers Cloud isolation.
    for remote_url in (
        "https://quant-trading-strategy-backtester.streamlit.app/",
        "http://192.168.1.50:8501/",
    ):
        _clear_cloud_env(monkeypatch, tmp_path)
        monkeypatch.setattr(
            app.st,
            "context",
            type("Ctx", (), {"url": remote_url})(),
            raising=False,
        )
        assert app._is_streamlit_cloud() is True


@pytest.mark.parametrize(
    "url",
    [
        None,
        "",
        "http://localhost:8501",
        "http://localhost.:8501/",
        "http://127.0.0.1:8501/",
        "http://127.0.0.2:8501/",
        "http://[::1]:8501/",
        "http://[0:0:0:0:0:0:0:1]:8501/",
        "http://[::1",
    ],
)
def test_is_streamlit_cloud_stays_false_for_local_urls_and_context_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    url: str | None,
) -> None:
    """Verify local URLs and unavailable st.context keep SQLite store active."""
    _clear_cloud_env(monkeypatch, tmp_path)
    monkeypatch.setattr(
        app.st,
        "context",
        type("Ctx", (), {"url": url})(),
        raising=False,
    )
    assert app._is_streamlit_cloud() is False
    assert isinstance(_get_strategy_store(), SQLiteStrategyStore)

    class _RaisingContext:
        @property
        def url(self) -> str:
            raise RuntimeError("no active Streamlit script context")

    monkeypatch.setattr(app.st, "context", _RaisingContext(), raising=False)
    assert app._is_streamlit_cloud() is False


def test_display_benchmark_comparison_warns_instead_of_crashing_on_bad_spy_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify empty, malformed, or failing SPY benchmark data shows warning."""
    dates = [datetime.date(2020, 1, 1), datetime.date(2020, 1, 2)]
    backtest_data = pl.DataFrame({"Date": dates, "Close": [100.0, 102.0]})
    results = pl.DataFrame({"Date": dates, "strategy_returns": [0.0, 0.02]})

    # Case 1: Empty benchmark frame (e.g. failed Yahoo download).
    warnings: list[str] = []
    monkeypatch.setattr(app.st, "warning", warnings.append)
    monkeypatch.setattr(
        app,
        "_cached_load_yfinance_data_one_ticker",
        lambda *_a, **_k: pl.DataFrame(),
    )
    _display_benchmark_comparison(results, backtest_data)
    assert len(warnings) == 1
    assert "Benchmark comparison unavailable" in warnings[0]

    # Case 2: Malformed frame missing Date column.
    warnings.clear()
    monkeypatch.setattr(
        app,
        "_cached_load_yfinance_data_one_ticker",
        lambda *_a, **_k: pl.DataFrame({"Close": [100.0, 101.0]}),
    )
    _display_benchmark_comparison(results, backtest_data)
    assert len(warnings) == 1
    assert "Benchmark comparison unavailable" in warnings[0]

    # Case 3: Exception inside calculate_benchmark_relative_metrics.
    warnings.clear()
    monkeypatch.setattr(
        app,
        "_cached_load_yfinance_data_one_ticker",
        lambda *_a, **_k: pl.DataFrame({"Date": dates, "Close": [100.0, 101.0]}),
    )
    monkeypatch.setattr(
        app,
        "calculate_benchmark_relative_metrics",
        lambda *_a, **_k: (_ for _ in ()).throw(ValueError("bad benchmark schema")),
    )
    _display_benchmark_comparison(results, backtest_data)
    assert len(warnings) == 1
    assert "bad benchmark schema" in warnings[0]


def test_main_routes_buy_and_hold_auto_select_and_avoids_false_no_trades_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Buy & Hold auto-select uses Total Return prep, cutoff, and entry."""
    n_rows = 20
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    price_data = pl.DataFrame(
        {"Date": dates, "Close": [100.0 + i * 2.0 for i in range(n_rows)]}
    )
    expected_cutoff = dates[12]
    config = BacktestConfig(
        ticker=None,
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Buy and Hold",
        auto_select_tickers=True,
        optimise=False,
        walk_forward=False,
        strategy_params={},
    )

    buy_and_hold_prep_calls: list[tuple[datetime.date, datetime.date]] = []
    warnings: list[str] = []
    displayed_metrics: list[dict[str, float]] = []
    benchmark_full_datas: list[pl.DataFrame | None] = []
    saved_store = InMemoryStrategyStore()
    fake_session_state: dict[str, Any] = {}

    def fake_prepare_bh(
        start_date: datetime.date,
        end_date: datetime.date,
        **kwargs: Any,
    ) -> tuple[pl.DataFrame, str, dict[str, Any]]:
        buy_and_hold_prep_calls.append((start_date, end_date))
        cb = kwargs.get("cutoff_callback")
        if callable(cb):
            cb(expected_cutoff)
        return price_data, "NVDA", {}

    monkeypatch.setattr(app.st, "session_state", fake_session_state)
    monkeypatch.setattr(app.st, "warning", warnings.append)
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: (config, True))
    monkeypatch.setattr(
        app, "prepare_buy_and_hold_strategy_with_optimisation", fake_prepare_bh
    )
    monkeypatch.setattr(
        app,
        "prepare_single_ticker_strategy_with_optimisation",
        lambda *_a, **_k: pytest.fail(
            "Buy and Hold auto-select must not route through single-ticker Sharpe prep"
        ),
    )
    monkeypatch.setattr(
        app,
        "_cached_evaluate_validation_period",
        lambda *_a, **_k: pytest.fail(
            "Buy and Hold validation should run directly on the validation slice"
        ),
    )
    monkeypatch.setattr(app, "get_full_company_name", lambda _t: "NVIDIA Corporation")
    monkeypatch.setattr(
        app,
        "display_performance_metrics",
        lambda metrics, _company: displayed_metrics.append(metrics),
    )
    monkeypatch.setattr(
        app,
        "_compute_benchmark_comparison",
        lambda _res, _bt, full_data=None: (
            benchmark_full_datas.append(full_data),
            (None, None),
        )[1],
    )
    monkeypatch.setattr(app, "plot_equity_curve", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "plot_strategy_returns", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_returns_by_month", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_trade_ledger", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_historical_results", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "_get_strategy_store", lambda: saved_store)

    app.main()

    assert buy_and_hold_prep_calls == [(dates[0], dates[-1])]
    assert len(displayed_metrics) == 1
    assert displayed_metrics[0]["Trade Events"] == 1.0
    assert displayed_metrics[0]["Total Costs"] > 0.0
    assert not any("produced no trades" in msg for msg in warnings)
    assert benchmark_full_datas == [None]

    saved = saved_store.list_recent()
    assert len(saved) == 1
    assert saved[0].tickers == "NVDA"
    assert saved[0].start_date == expected_cutoff
    assert saved[0].end_date == dates[-1]
    assert saved[0].parameters == {
        "evaluation_mode": "held_out_validation",
        "auto_selected": True,
        "training_start_date": dates[0].isoformat(),
    }
    assert saved[0].total_return == pytest.approx(displayed_metrics[0]["Total Return"])
    assert saved[0].sharpe_ratio == pytest.approx(displayed_metrics[0]["Sharpe Ratio"])
    assert saved[0].max_drawdown == pytest.approx(displayed_metrics[0]["Max Drawdown"])


def test_saved_record_matches_displayed_validation_metrics_exactly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify persisted Sharpe/return/drawdown match displayed validation metrics."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(10)]
    full_data = pl.DataFrame(
        {"Date": dates, "Close": [100.0 + i * 1.5 for i in range(10)]}
    )
    # Construct validation results where row 0 has a large positive return so
    # include_initial_period=True vs False produces distinctly different Sharpe.
    val_dates = dates[7:]
    val_results = pl.DataFrame(
        {
            "Date": val_dates,
            "signal": [1.0, 1.0, 1.0],
            "position_change": [0.0, 0.0, 0.0],
            "gross_strategy_returns": [0.20, 0.01, -0.01],
            "strategy_returns": [0.20, 0.01, -0.01],
            "transaction_costs": [0.0, 0.0, 0.0],
            "trade_turnover": [0.0, 0.0, 0.0],
            "gross_cumulative_returns": [1.20, 1.212, 1.19988],
            "cumulative_returns": [1.20, 1.212, 1.19988],
            "cumulative_transaction_costs": [0.0, 0.0, 0.0],
            "equity_curve": [120_000.0, 121_200.0, 119_988.0],
        }
    )
    exact_displayed_metrics = {
        "Total Return": 0.19988,
        "Sharpe Ratio": 9.8765,
        "Max Drawdown": -0.01,
        "Trade Events": 1.0,
    }
    config = BacktestConfig(
        ticker="AAPL",
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Moving Average Crossover",
        auto_select_tickers=False,
        optimise=True,
        walk_forward=False,
        strategy_params={"short_window": [3], "long_window": [5]},
    )

    saved_store = InMemoryStrategyStore()
    fake_session_state: dict[str, Any] = {}
    monkeypatch.setattr(app.st, "session_state", fake_session_state)
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: (config, True))
    monkeypatch.setattr(
        app,
        "prepare_single_ticker_strategy",
        lambda *_a, **_k: (
            full_data,
            "AAPL",
            {"short_window": 3, "long_window": 5},
            None,
        ),
    )
    monkeypatch.setattr(
        app,
        "_cached_evaluate_validation_period",
        lambda *_a, **_k: (val_results, exact_displayed_metrics),
    )
    monkeypatch.setattr(app, "get_full_company_name", lambda _t: "Apple Inc.")
    monkeypatch.setattr(app, "display_performance_metrics", lambda *_a, **_k: None)
    monkeypatch.setattr(
        app, "_compute_benchmark_comparison", lambda *_a, **_k: (None, None)
    )
    monkeypatch.setattr(app, "plot_equity_curve", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "plot_strategy_returns", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_returns_by_month", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_trade_ledger", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_historical_results", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "_get_strategy_store", lambda: saved_store)

    app.main()

    saved = saved_store.list_recent()
    assert len(saved) == 1
    assert saved[0].total_return == pytest.approx(0.19988)
    assert saved[0].sharpe_ratio == pytest.approx(9.8765)
    assert saved[0].max_drawdown == pytest.approx(-0.01)
    assert saved[0].parameters == {
        "short_window": 3,
        "long_window": 5,
        "evaluation_mode": "held_out_validation",
        "training_start_date": dates[0].isoformat(),
    }


def test_main_caches_optimisation_bundle_across_sidebar_toggles_and_refreshes_on_submit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify sidebar toggles replay cached bundle while Run Backtest refreshes."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(40)]
    data_aapl = pl.DataFrame(
        {"Date": dates, "Close": [100.0 + i * 0.5 for i in range(40)]}
    )
    data_msft = pl.DataFrame(
        {"Date": dates, "Close": [200.0 + i * 0.8 for i in range(40)]}
    )
    config_aapl = BacktestConfig(
        ticker="AAPL",
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Moving Average Crossover",
        auto_select_tickers=False,
        optimise=True,
        walk_forward=False,
        strategy_params={"short_window": [3, 5], "long_window": [10, 15]},
    )
    toggled_unsubmitted = BacktestConfig(
        ticker=None,
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Pairs Trading",
        auto_select_tickers=True,
        optimise=True,
        walk_forward=False,
        strategy_params={"window": [10], "entry_z_score": [2.0], "exit_z_score": [0.5]},
    )
    config_msft = BacktestConfig(
        ticker="MSFT",
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Moving Average Crossover",
        auto_select_tickers=False,
        optimise=True,
        walk_forward=False,
        strategy_params={"short_window": [3, 5], "long_window": [10, 15]},
    )

    sidebar_calls = iter(
        [
            (config_aapl, True),
            (toggled_unsubmitted, False),
            (config_msft, True),
        ]
    )
    optimisation_runs: list[str] = []
    displayed_companies: list[str | None] = []
    fake_session_state: dict[str, Any] = {}
    saved_store = InMemoryStrategyStore()

    def fake_prepare_single(
        ticker: str, *_args: Any, **_kwargs: Any
    ) -> tuple[pl.DataFrame, str, dict[str, Any], None]:
        optimisation_runs.append(ticker)
        frame = data_aapl if ticker == "AAPL" else data_msft
        return frame, ticker, {"short_window": 3, "long_window": 10}, None

    monkeypatch.setattr(app.st, "session_state", fake_session_state)
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: next(sidebar_calls))
    monkeypatch.setattr(app, "prepare_single_ticker_strategy", fake_prepare_single)
    monkeypatch.setattr(app, "get_full_company_name", lambda t: f"{t} Corp")
    monkeypatch.setattr(
        app,
        "display_performance_metrics",
        lambda _metrics, company: displayed_companies.append(company),
    )
    monkeypatch.setattr(
        app, "_compute_benchmark_comparison", lambda *_a, **_k: (None, None)
    )
    monkeypatch.setattr(app, "plot_equity_curve", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "plot_strategy_returns", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_returns_by_month", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_trade_ledger", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_historical_results", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "_get_strategy_store", lambda: saved_store)

    # First run executes optimisation for AAPL.
    app.main()
    assert optimisation_runs == ["AAPL"]
    assert displayed_companies == ["AAPL Corp"]

    # Toggling unrelated sidebar controls replays cached AAPL bundle without rerun.
    app.main()
    assert optimisation_runs == ["AAPL"]
    assert displayed_companies == ["AAPL Corp", "AAPL Corp"]

    # Submitting MSFT computes fresh results and updates the cached bundle.
    app.main()
    assert optimisation_runs == ["AAPL", "MSFT"]
    assert displayed_companies == ["AAPL Corp", "AAPL Corp", "MSFT Corp"]


@pytest.mark.parametrize(
    "strategy_type,ticker,expected_fragment",
    [
        ("Buy and Hold", "   ", "enter a ticker symbol"),
        ("Pairs Trading", ("AAPL", "   "), "enter both ticker symbols"),
        ("Pairs Trading", (" aapl ", "AAPL"), "must be different"),
    ],
)
def test_main_validates_empty_and_identical_manual_tickers(
    monkeypatch: pytest.MonkeyPatch,
    strategy_type: str,
    ticker: str | tuple[str, str],
    expected_fragment: str,
) -> None:
    """Verify blank or duplicate manual tickers show st.error without loading."""
    errors: list[str] = []
    params = (
        {"window": 20, "entry_z_score": 2.0, "exit_z_score": 0.5}
        if strategy_type == "Pairs Trading"
        else {}
    )
    config = BacktestConfig(
        ticker=ticker,
        start_date=datetime.date(2020, 1, 1),
        end_date=datetime.date(2020, 12, 31),
        strategy_type=strategy_type,
        auto_select_tickers=False,
        optimise=False,
        walk_forward=False,
        strategy_params=params,
    )
    monkeypatch.setattr(app.st, "session_state", {})
    monkeypatch.setattr(app.st, "error", errors.append)
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: (config, True))
    monkeypatch.setattr(
        app,
        "_cached_load_yfinance_data_one_ticker",
        lambda *_a, **_k: pytest.fail("Must not download data on invalid tickers"),
    )
    monkeypatch.setattr(
        app,
        "_cached_load_yfinance_data_two_tickers",
        lambda *_a, **_k: pytest.fail("Must not download data on invalid pair"),
    )

    app.main()

    assert len(errors) == 1
    assert expected_fragment in errors[0]


@pytest.mark.parametrize(
    "exc",
    [ValueError("Not enough observations"), RuntimeError("Yahoo 503 timeout")],
)
def test_main_displays_clean_error_when_strategy_preparation_raises(
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
) -> None:
    """Verify ValueError and download exceptions render st.error instead of crashing."""
    errors: list[str] = []
    config = BacktestConfig(
        ticker="AAPL",
        start_date=datetime.date(2020, 1, 1),
        end_date=datetime.date(2020, 12, 31),
        strategy_type="Buy and Hold",
        auto_select_tickers=False,
        optimise=False,
        walk_forward=False,
        strategy_params={},
    )
    monkeypatch.setattr(app.st, "session_state", {})
    monkeypatch.setattr(app.st, "error", errors.append)
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: (config, True))

    def _raise(*_a: Any, **_k: Any) -> Any:
        raise exc

    monkeypatch.setattr(app, "prepare_single_ticker_strategy", _raise)

    app.main()

    assert len(errors) == 1
    assert str(exc) in errors[0]


def test_main_falls_back_to_ticker_when_company_name_is_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify None company names fall back to ticker symbols and never 'None'."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(10)]
    pair_data = pl.DataFrame(
        {
            "Date": dates,
            "Close_1": [100.0 + i for i in range(10)],
            "Close_2": [200.0 + i for i in range(10)],
        }
    )
    displayed_names: list[str | None] = []
    config = BacktestConfig(
        ticker=("AAPL", "MSFT"),
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Pairs Trading",
        auto_select_tickers=False,
        optimise=False,
        walk_forward=False,
        strategy_params={"window": 3, "entry_z_score": 2.0, "exit_z_score": 0.5},
    )
    monkeypatch.setattr(app.st, "session_state", {})
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: (config, True))
    monkeypatch.setattr(app, "load_yfinance_data_two_tickers", lambda *_a: pair_data)
    monkeypatch.setattr(
        app,
        "get_full_company_name",
        lambda t: None if t == "AAPL" else "Microsoft Corporation",
    )
    monkeypatch.setattr(
        app,
        "display_performance_metrics",
        lambda _m, company: displayed_names.append(company),
    )
    monkeypatch.setattr(
        app, "_compute_benchmark_comparison", lambda *_a, **_k: (None, None)
    )
    monkeypatch.setattr(app, "plot_equity_curve", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "plot_pairs_spread", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "plot_strategy_returns", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_returns_by_month", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_trade_ledger", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_historical_results", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "_get_strategy_store", InMemoryStrategyStore)

    app.main()

    assert displayed_names == ["AAPL vs. Microsoft Corporation"]


def test_manual_pairs_cointegration_uses_training_split_when_optimising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify manual pairs cointegration runs on training split when optimise=True."""
    n_rows = 40
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    pair_data = pl.DataFrame(
        {
            "Date": dates,
            "Close_1": [100.0 + i * 0.2 for i in range(n_rows)],
            "Close_2": [200.0 + i * 0.4 for i in range(n_rows)],
        }
    )
    coint_calls: list[tuple[int, str]] = []

    monkeypatch.setattr(app, "load_yfinance_data_two_tickers", lambda *_a: pair_data)
    monkeypatch.setattr(
        app,
        "_display_cointegration_result",
        lambda df, context: coint_calls.append((len(df), context)),
    )
    monkeypatch.setattr(
        app,
        "_run_optimisation_with_ui",
        lambda *_a, **_k: (
            {"window": 10, "entry_z_score": 2.0, "exit_z_score": 0.5},
            {},
        ),
    )
    monkeypatch.setattr(
        app,
        "_run_walk_forward_optimisation_with_ui",
        lambda *_a, **_k: (
            {"window": 10, "entry_z_score": 2.0, "exit_z_score": 0.5},
            pair_data,
            {},
        ),
    )

    prepare_pairs_trading_strategy_without_optimisation(
        ("AAPL", "MSFT"),
        dates[0],
        dates[-1],
        {"window": [10], "entry_z_score": [2.0], "exit_z_score": [0.5]},
        optimise=True,
        walk_forward=True,
    )
    prepare_pairs_trading_strategy_without_optimisation(
        ("AAPL", "MSFT"),
        dates[0],
        dates[-1],
        {"window": [10], "entry_z_score": [2.0], "exit_z_score": [0.5]},
        optimise=True,
        walk_forward=False,
    )
    prepare_pairs_trading_strategy_without_optimisation(
        ("AAPL", "MSFT"),
        dates[0],
        dates[-1],
        {"window": 10, "entry_z_score": 2.0, "exit_z_score": 0.5},
        optimise=False,
        walk_forward=False,
    )

    # Walk-forward uses initial fold (40 // 6 = 6 rows), single split uses 70%
    # (28 rows), and fixed-parameter mode uses all 40 rows.
    segment_size = n_rows // (WALK_FORWARD_FOLDS + 1)
    assert coint_calls == [
        (segment_size, "initial walk-forward training window"),
        (28, "training split"),
        (40, "selected date range"),
    ]


def test_pairs_cointegration_success_diagnostic_survives_session_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify passing cointegration banner with p-value replays from session bundle."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(15)]
    pair_data = pl.DataFrame(
        {
            "Date": dates,
            "Close_1": [100.0 + i * 0.5 for i in range(15)],
            "Close_2": [200.0 + i * 1.0 for i in range(15)],
        }
    )
    active_cfg = BacktestConfig(
        ticker=("AAPL", "MSFT"),
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Pairs Trading",
        auto_select_tickers=False,
        optimise=False,
        walk_forward=False,
        strategy_params={"window": 5, "entry_z_score": 2.0, "exit_z_score": 0.5},
    )
    unsubmitted_cfg = BacktestConfig(
        ticker="NVDA",
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Buy and Hold",
        auto_select_tickers=False,
        optimise=False,
        walk_forward=False,
        strategy_params={},
    )
    sidebar_calls = iter([(active_cfg, True), (unsubmitted_cfg, False)])
    success_messages: list[str] = []
    coint_eval_calls = 0
    fake_session_state: dict[str, Any] = {}
    saved_store = InMemoryStrategyStore()

    def fake_eval_cointegration(_df: pl.DataFrame) -> cointegration.CointegrationResult:
        nonlocal coint_eval_calls
        coint_eval_calls += 1
        return cointegration.CointegrationResult(
            is_cointegrated=True,
            p_value=0.01234,
            test_statistic=-4.2,
            critical_value_1pct=-3.9,
            critical_value_5pct=-3.3,
            critical_value_10pct=-3.0,
        )

    monkeypatch.setattr(app.st, "session_state", fake_session_state)
    monkeypatch.setattr(app.st, "success", success_messages.append)
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: next(sidebar_calls))
    monkeypatch.setattr(app, "load_yfinance_data_two_tickers", lambda *_a: pair_data)
    monkeypatch.setattr(app, "evaluate_cointegration", fake_eval_cointegration)
    monkeypatch.setattr(app, "get_full_company_name", lambda t: f"{t} Inc.")
    monkeypatch.setattr(
        app, "_compute_benchmark_comparison", lambda *_a, **_k: (None, None)
    )
    monkeypatch.setattr(app, "display_performance_metrics", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "plot_equity_curve", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "plot_pairs_spread", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "plot_strategy_returns", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_returns_by_month", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_trade_ledger", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_historical_results", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "_get_strategy_store", lambda: saved_store)

    # First run evaluates cointegration and captures the success diagnostic.
    app.main()
    assert coint_eval_calls == 1
    assert len(success_messages) == 1
    assert "Cointegration filter passed" in success_messages[0]
    assert "0.0123" in success_messages[0]

    # Unsubmitted sidebar toggle replays the exact success banner without
    # re-running evaluate_cointegration.
    app.main()
    assert coint_eval_calls == 1
    assert len(success_messages) == 2
    assert success_messages[1] == success_messages[0]


def test_display_historical_results_passes_default_limit_to_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify display_historical_results caps rendered history using limit."""
    requested_limits: list[int | None] = []

    class _SpyStore:
        def save(self, record: Any) -> bool:
            return True

        def list_recent(self, limit: int | None = None) -> list[Any]:
            requested_limits.append(limit)
            return []

    monkeypatch.setattr(app.st, "info", lambda *_a, **_k: None)

    app.display_historical_results(store=_SpyStore())

    assert requested_limits == [app.HISTORICAL_RESULTS_LIMIT]


def test_apptest_from_file_reuses_cached_optimisation_bundle_on_sidebar_toggle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify AppTest.from_file replays bundle without rerunning opt or save."""
    monkeypatch.setenv("STREAMLIT_CLOUD", "1")
    n_rows = 60
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    price_frame = pl.DataFrame(
        {"Date": dates, "Close": [100.0 + i * 0.5 for i in range(n_rows)]}
    )

    spy_downloads: list[str] = []

    def spy_load_one(ticker: str, *_a: Any, **_k: Any) -> pl.DataFrame:
        if ticker == benchmark.BENCHMARK_TICKER:
            spy_downloads.append(ticker)
        return price_frame

    real_benchmark_calc = benchmark.calculate_benchmark_relative_metrics
    benchmark_calcs = 0

    def spy_benchmark_calc(*args: Any, **kwargs: Any) -> dict[str, float]:
        nonlocal benchmark_calcs
        benchmark_calcs += 1
        return real_benchmark_calc(*args, **kwargs)

    real_upsert = storage.InMemoryStrategyStore.upsert
    save_calls = 0

    def spy_upsert(self: storage.InMemoryStrategyStore, record: StrategyRecord) -> bool:
        nonlocal save_calls
        save_calls += 1
        return real_upsert(self, record)

    monkeypatch.setattr(data, "load_yfinance_data_one_ticker", spy_load_one)
    monkeypatch.setattr(
        benchmark, "calculate_benchmark_relative_metrics", spy_benchmark_calc
    )
    monkeypatch.setattr(storage.InMemoryStrategyStore, "upsert", spy_upsert)
    monkeypatch.setattr(
        data,
        "get_full_company_name",
        lambda ticker: f"{ticker} Inc.",
    )
    monkeypatch.setattr(
        streamlit_ui,
        "get_optimisation_ranges",
        lambda _strategy_type: {"short_window": [3, 5], "long_window": [10, 15]},
    )

    real_run_optimisation = optimiser.run_optimisation
    optimiser_calls: list[str] = []

    def spy_run_optimisation(*args: Any, **kwargs: Any) -> Any:
        optimiser_calls.append(str(args[1]))
        return real_run_optimisation(*args, **kwargs)

    monkeypatch.setattr(optimiser, "run_optimisation", spy_run_optimisation)

    app_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "quant_trading_strategy_backtester"
        / "app.py"
    )
    app_test = AppTest.from_file(str(app_path), default_timeout=30).run()
    assert not app_test.exception

    # Switch to Moving Average Crossover with optimisation enabled and submit.
    app_test.sidebar.selectbox[0].select("Moving Average Crossover").run()
    app_test.sidebar.checkbox[1].check().run()
    app_test.sidebar.button[0].click().run()

    assert not app_test.exception
    assert optimiser_calls == ["Moving Average Crossover"]
    assert isinstance(app_test.session_state["cached_backtest_bundle"], dict)
    spy_downloads_before_toggle = len(spy_downloads)
    benchmark_calcs_before_toggle = benchmark_calcs
    save_calls_before_toggle = save_calls

    # Toggle an unsubmitted sidebar control outside the form; optimiser,
    # benchmark comparison, and store.save() must not rerun.
    app_test.sidebar.selectbox[0].select("Mean Reversion").run()

    assert not app_test.exception
    assert optimiser_calls == ["Moving Average Crossover"]
    assert len(spy_downloads) == spy_downloads_before_toggle
    assert benchmark_calcs == benchmark_calcs_before_toggle
    assert save_calls == save_calls_before_toggle
    assert any("Optimal Parameters" in header.value for header in app_test.header)
    assert any(
        "Click 'Run Backtest' to apply your updated settings." in info.value
        for info in app_test.sidebar.info
    )


def test_apptest_from_file_preserves_submitted_dates_across_midnight_utc_rollover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify full app retains submitted dates when UTC date rolls past midnight."""
    monkeypatch.setenv("STREAMLIT_CLOUD", "1")
    current_day = [datetime.date(2024, 6, 1)]

    class _ControllableDateTime(datetime.datetime):
        @classmethod
        def now(cls, tz: datetime.tzinfo | None = None) -> "_ControllableDateTime":
            day = current_day[0]
            return cls(day.year, day.month, day.day, 23, 59, 0, tzinfo=tz)

    monkeypatch.setattr(
        streamlit_ui,
        "datetime",
        SimpleNamespace(
            date=datetime.date,
            datetime=_ControllableDateTime,
            UTC=datetime.UTC,
        ),
    )

    chosen_start = datetime.date(2021, 3, 15)
    chosen_end = datetime.date(2022, 6, 20)
    dates = [chosen_start + datetime.timedelta(days=i) for i in range(15)]
    price_frame = pl.DataFrame(
        {"Date": dates, "Close": [100.0 + i * 1.0 for i in range(15)]}
    )
    monkeypatch.setattr(
        data, "load_yfinance_data_one_ticker", lambda *_a, **_k: price_frame
    )
    monkeypatch.setattr(data, "get_full_company_name", lambda t: f"{t} Inc.")

    app_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "quant_trading_strategy_backtester"
        / "app.py"
    )
    app_test = AppTest.from_file(str(app_path), default_timeout=30).run()
    assert not app_test.exception

    app_test.sidebar.date_input(key="start_date").set_value(chosen_start)
    app_test.sidebar.date_input(key="end_date").set_value(chosen_end)
    app_test.sidebar.button[0].click().run()
    assert not app_test.exception
    assert app_test.session_state["active_backtest_config"].start_date == chosen_start
    assert app_test.session_state["active_backtest_config"].end_date == chosen_end

    # Roll past midnight UTC so date_input max_value advances on next rerun.
    current_day[0] = datetime.date(2024, 6, 2)
    app_test.sidebar.selectbox[0].select("Mean Reversion").run()
    assert not app_test.exception
    assert app_test.sidebar.date_input(key="start_date").value == chosen_start
    assert app_test.sidebar.date_input(key="end_date").value == chosen_end
    assert app_test.session_state["active_backtest_config"].start_date == chosen_start
    assert app_test.session_state["active_backtest_config"].end_date == chosen_end


def test_replay_ui_events_dispatches_all_kinds_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _replay_ui_events dispatches every supported event kind in order."""
    dispatched: list[tuple[str, Any]] = []
    monkeypatch.setattr(app.st, "info", lambda msg: dispatched.append(("info", msg)))
    monkeypatch.setattr(
        app.st, "warning", lambda msg: dispatched.append(("warning", msg))
    )
    monkeypatch.setattr(
        app.st, "success", lambda msg: dispatched.append(("success", msg))
    )
    monkeypatch.setattr(
        app.st, "header", lambda title: dispatched.append(("header", title))
    )
    monkeypatch.setattr(
        app.st, "write", lambda payload: dispatched.append(("write", payload))
    )
    monkeypatch.setattr(
        app,
        "display_walk_forward_results",
        lambda folds: dispatched.append(("walk_forward_folds", folds)),
    )

    folds = [{"fold": 1, "params": {"window": 10}}]
    events: list[tuple[str, Any]] = [
        ("warning", "Exploratory warning"),
        ("info", "Training split status"),
        ("success", "Optimisation complete"),
        ("header", "Optimised Parameters"),
        ("write", {"window": 10}),
        ("walk_forward_folds", folds),
    ]

    app._replay_ui_events(events)

    assert dispatched == events


def test_display_benchmark_comparison_warns_for_single_row_backtest_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 1-row backtest data emits warning without fetching SPY data."""
    single_date = [datetime.date(2020, 1, 2)]
    backtest_data = pl.DataFrame({"Date": single_date, "Close": [100.0]})
    results = pl.DataFrame({"Date": single_date, "strategy_returns": [0.0]})
    warnings: list[str] = []

    monkeypatch.setattr(app.st, "warning", warnings.append)
    monkeypatch.setattr(
        app,
        "_cached_load_yfinance_data_one_ticker",
        lambda *_a, **_k: pytest.fail(
            "Must not fetch benchmark data when fewer than two trading days exist"
        ),
    )

    _display_benchmark_comparison(results, backtest_data)

    assert len(warnings) == 1
    assert "at least two trading days" in warnings[0]


def test_display_historical_results_renders_rows_and_truncation_caption_at_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify historical results render capped rows and caption when limit hit."""
    store = InMemoryStrategyStore()
    for idx, ticker in enumerate(["AAPL", "MSFT", "NVDA"]):
        store.save(
            StrategyRecord(
                name="BuyAndHoldStrategy",
                parameters={},
                total_return=0.1 * (idx + 1),
                sharpe_ratio=1.0 + idx,
                max_drawdown=-0.05,
                tickers=ticker,
                start_date=datetime.date(2020, 1, 1),
                end_date=datetime.date(2020, 12, 31),
                date_created=datetime.datetime(
                    2024, 1, 1, 10 + idx, 0, 0, tzinfo=datetime.UTC
                ),
            )
        )

    captions: list[str] = []
    expander_labels: list[str] = []

    class _DummyContext:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_args: object) -> None:
            return None

    def fake_expander(label: str) -> _DummyContext:
        expander_labels.append(label)
        return _DummyContext()

    monkeypatch.setattr(app.st, "info", lambda *_a, **_k: None)
    monkeypatch.setattr(app.st, "header", lambda *_a, **_k: None)
    monkeypatch.setattr(app.st, "subheader", lambda *_a, **_k: None)
    monkeypatch.setattr(app.st, "write", lambda *_a, **_k: None)
    monkeypatch.setattr(app.st, "caption", captions.append)
    monkeypatch.setattr(app.st, "expander", fake_expander)
    monkeypatch.setattr(
        app.st, "columns", lambda _n: (_DummyContext(), _DummyContext())
    )

    app.display_historical_results(store=store, limit=2)

    assert len(expander_labels) == 2
    assert "NVDA" in expander_labels[0]
    assert "MSFT" in expander_labels[1]
    assert captions == ["Showing up to the 2 most recent saved runs."]

    captions.clear()
    expander_labels.clear()
    app.display_historical_results(store=store, limit=5)

    assert len(expander_labels) == 3
    assert captions == []


def test_main_warns_and_skips_last_saved_key_when_store_save_raises_value_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ValueError during persistence warns and leaves _last_saved_key unset."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(5)]
    price_data = pl.DataFrame({"Date": dates, "Close": [100.0 + i for i in range(5)]})
    results = pl.DataFrame(
        {
            "Date": dates,
            "strategy_returns": [0.0] * 5,
            "equity_curve": [100_000.0] * 5,
            "position_change": [0.0] * 5,
        }
    )
    non_finite_metrics = {
        "Total Return": float("nan"),
        "Sharpe Ratio": float("nan"),
        "Max Drawdown": -0.05,
        "Trade Events": 1.0,
    }
    config = BacktestConfig(
        ticker="AAPL",
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Buy and Hold",
        auto_select_tickers=False,
        optimise=False,
        walk_forward=False,
        strategy_params={},
    )
    fake_session_state: dict[str, Any] = {}
    warnings: list[str] = []
    displayed_metrics: list[dict[str, float]] = []
    store = InMemoryStrategyStore()

    monkeypatch.setattr(app.st, "session_state", fake_session_state)
    monkeypatch.setattr(app.st, "warning", warnings.append)
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: (config, True))
    monkeypatch.setattr(
        app,
        "prepare_single_ticker_strategy",
        lambda *_a, **_k: (price_data, "AAPL", {}, None),
    )
    monkeypatch.setattr(
        app,
        "_cached_run_backtest",
        lambda *_a, **_k: (results, non_finite_metrics),
    )
    monkeypatch.setattr(app, "get_full_company_name", lambda _t: "Apple Inc.")
    monkeypatch.setattr(app, "_get_strategy_store", lambda: store)
    monkeypatch.setattr(
        app,
        "display_performance_metrics",
        lambda metrics, _company: displayed_metrics.append(metrics),
    )
    monkeypatch.setattr(
        app, "_compute_benchmark_comparison", lambda *_a, **_k: (None, None)
    )
    monkeypatch.setattr(app, "plot_equity_curve", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "plot_strategy_returns", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_returns_by_month", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_trade_ledger", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_historical_results", lambda *_a, **_k: None)

    app.main()

    assert len(warnings) == 1
    assert "Unable to save strategy result:" in warnings[0]
    assert "total_return must be finite" in warnings[0]
    assert "_last_saved_key" not in fake_session_state
    assert store.list_recent() == []
    assert len(displayed_metrics) == 1


def test_walk_forward_runs_with_different_training_starts_do_not_collide_in_sqlite(
    sqlite_store: SQLiteStrategyStore,
) -> None:
    """Verify distinct walk-forward training starts both persist in SQLite."""
    oos_dates = [datetime.date(2022, 3, 1), datetime.date(2022, 4, 1)]
    oos_slice = pl.DataFrame({"Date": oos_dates, "Close": [100.0, 95.0]})

    full_run_1 = pl.DataFrame(
        {
            "Date": [datetime.date(2022, 1, 3), *oos_dates],
            "Close": [105.0, 100.0, 95.0],
        }
    )
    full_run_2 = pl.DataFrame(
        {
            "Date": [datetime.date(2022, 1, 4), *oos_dates],
            "Close": [104.0, 100.0, 95.0],
        }
    )

    final_params = {"short_window": 5, "long_window": 20}
    record_1 = app._build_app_strategy_record(
        "Moving Average Crossover",
        final_params,
        {
            "Total Return": -0.05,
            "Sharpe Ratio": -1.5767,
            "Max Drawdown": -0.08,
        },
        "AAPL",
        oos_slice,
        optimise=True,
        walk_forward=True,
        auto_select_tickers=False,
        full_data=full_run_1,
    )
    record_2 = app._build_app_strategy_record(
        "Moving Average Crossover",
        final_params,
        {
            "Total Return": -0.06,
            "Sharpe Ratio": -1.6593,
            "Max Drawdown": -0.09,
        },
        "AAPL",
        oos_slice,
        optimise=True,
        walk_forward=True,
        auto_select_tickers=False,
        full_data=full_run_2,
    )

    assert sqlite_store.save(record_1) is True
    assert sqlite_store.save(record_2) is True

    persisted = sqlite_store.list_recent()
    assert len(persisted) == 2
    by_train_start = {
        rec.parameters["training_start_date"]: rec.sharpe_ratio for rec in persisted
    }
    assert by_train_start == {
        "2022-01-03": pytest.approx(-1.5767),
        "2022-01-04": pytest.approx(-1.6593),
    }


@pytest.mark.parametrize("spy_mode", ["valid", "empty", "disjoint"])
def test_session_replay_skips_benchmark_downloads_and_recalculation(
    monkeypatch: pytest.MonkeyPatch,
    spy_mode: str,
) -> None:
    """Verify sidebar toggles skip SPY downloads and benchmark recalculation."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(10)]
    disjoint_dates = [
        datetime.date(2021, 1, 1) + datetime.timedelta(days=i) for i in range(10)
    ]
    price_frame = pl.DataFrame(
        {"Date": dates, "Close": [100.0 + i * 1.0 for i in range(10)]}
    )
    spy_frame = pl.DataFrame(
        {"Date": dates, "Close": [300.0 + i * 0.5 for i in range(10)]}
    )
    disjoint_spy_frame = pl.DataFrame(
        {"Date": disjoint_dates, "Close": [300.0 + i * 0.5 for i in range(10)]}
    )
    active_cfg = BacktestConfig(
        ticker="AAPL",
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Buy and Hold",
        auto_select_tickers=False,
        optimise=False,
        walk_forward=False,
        strategy_params={},
    )
    unsubmitted_cfg = BacktestConfig(
        ticker="MSFT",
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Mean Reversion",
        auto_select_tickers=False,
        optimise=False,
        walk_forward=False,
        strategy_params={"window": 5, "std_dev": 2.0},
    )

    real_calc = app.calculate_benchmark_relative_metrics
    spy_downloads = 0
    benchmark_calcs = 0
    displayed_benchmark: list[dict[str, float]] = []
    warnings: list[str] = []
    fake_session_state: dict[str, Any] = {}
    sidebar_iter = iter([(active_cfg, True), (unsubmitted_cfg, False)])

    def fake_load_one(ticker: str, *_args: Any, **_kwargs: Any) -> pl.DataFrame:
        nonlocal spy_downloads
        if ticker == app.BENCHMARK_TICKER:
            spy_downloads += 1
            if spy_mode == "empty":
                return pl.DataFrame()
            if spy_mode == "disjoint":
                return disjoint_spy_frame
            return spy_frame
        return price_frame

    def spy_calc(*args: Any, **kwargs: Any) -> dict[str, float]:
        nonlocal benchmark_calcs
        benchmark_calcs += 1
        return real_calc(*args, **kwargs)

    monkeypatch.setattr(app.st, "session_state", fake_session_state)
    monkeypatch.setattr(app.st, "warning", warnings.append)
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: next(sidebar_iter))
    monkeypatch.setattr(app, "load_yfinance_data_one_ticker", fake_load_one)
    monkeypatch.setattr(app, "calculate_benchmark_relative_metrics", spy_calc)
    monkeypatch.setattr(app, "get_full_company_name", lambda t: f"{t} Inc.")
    monkeypatch.setattr(app, "display_performance_metrics", lambda *_a, **_k: None)
    monkeypatch.setattr(
        app,
        "display_benchmark_metrics",
        lambda metrics, _ticker: displayed_benchmark.append(metrics),
    )
    monkeypatch.setattr(app, "plot_equity_curve", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "plot_strategy_returns", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_returns_by_month", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_trade_ledger", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_historical_results", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "_get_strategy_store", InMemoryStrategyStore)

    expected_calcs = 0 if spy_mode == "empty" else 1

    # First run fetches SPY once and stores the benchmark result in the bundle.
    app.main()
    assert spy_downloads == 1
    assert benchmark_calcs == expected_calcs

    # Clear the global cache before toggling an unsubmitted control to prove
    # replay neither redownloads SPY nor recalculates benchmark metrics.
    app._cached_load_yfinance_data_one_ticker.clear()
    app.main()
    assert spy_downloads == 1
    assert benchmark_calcs == expected_calcs
    if spy_mode == "empty":
        assert displayed_benchmark == []
        assert len(warnings) == 2
        assert all("Benchmark comparison unavailable" in msg for msg in warnings)
    elif spy_mode == "disjoint":
        assert displayed_benchmark == []
        assert len(warnings) == 2
        assert all("no overlapping benchmark data" in msg for msg in warnings)
    else:
        assert warnings == []
        assert len(displayed_benchmark) == 2


def test_main_executes_auto_select_pairs_trading_branch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify app.main routes automatic Pairs Trading selection end-to-end."""
    n_rows = 30
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    pair_data = pl.DataFrame(
        {
            "Date": dates,
            "Close_1": [100.0 + i * 0.5 for i in range(n_rows)],
            "Close_2": [200.0 + i * 1.0 + (i % 3) for i in range(n_rows)],
        }
    )
    config = BacktestConfig(
        ticker=None,
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Pairs Trading",
        auto_select_tickers=True,
        optimise=False,
        walk_forward=False,
        strategy_params={"window": 5, "entry_z_score": 1.5, "exit_z_score": 0.5},
    )
    fake_session_state: dict[str, Any] = {}
    saved_store = InMemoryStrategyStore()
    displayed_companies: list[str] = []
    spread_calls: list[str] = []

    monkeypatch.setattr(app.st, "session_state", fake_session_state)
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: (config, True))
    monkeypatch.setattr(
        app,
        "prepare_pairs_trading_strategy_with_optimisation",
        lambda *_a, **_k: (
            pair_data,
            "AAPL vs. MSFT",
            {"window": 5, "entry_z_score": 1.5, "exit_z_score": 0.5},
        ),
    )
    monkeypatch.setattr(app, "get_full_company_name", lambda t: f"{t} Corp")
    monkeypatch.setattr(
        app, "_compute_benchmark_comparison", lambda *_a, **_k: (None, None)
    )
    monkeypatch.setattr(
        app,
        "display_performance_metrics",
        lambda _m, company: displayed_companies.append(company),
    )
    monkeypatch.setattr(app, "plot_equity_curve", lambda *_a, **_k: None)
    monkeypatch.setattr(
        app,
        "plot_pairs_spread",
        lambda _res, ticker_display, *_a, **_k: spread_calls.append(ticker_display),
    )
    monkeypatch.setattr(app, "plot_strategy_returns", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_returns_by_month", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_trade_ledger", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_historical_results", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "_get_strategy_store", lambda: saved_store)

    app.main()

    assert displayed_companies == ["AAPL Corp vs. MSFT Corp"]
    assert spread_calls == ["AAPL vs. MSFT"]
    assert isinstance(fake_session_state.get("cached_backtest_bundle"), dict)
    saved = saved_store.list_recent()
    assert len(saved) == 1
    assert saved[0].tickers == ["AAPL", "MSFT"]
    assert saved[0].parameters == {
        "window": 5,
        "entry_z_score": 1.5,
        "exit_z_score": 0.5,
        "evaluation_mode": "held_out_validation",
        "auto_selected": True,
        "training_start_date": dates[0].isoformat(),
    }


def test_main_executes_auto_select_single_ticker_branch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify app.main routes automatic single-ticker selection end-to-end."""
    n_rows = 30
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    price_data = pl.DataFrame(
        {
            "Date": dates,
            "Close": [100.0 + (i % 5) * 3.0 for i in range(n_rows)],
        }
    )
    config = BacktestConfig(
        ticker=None,
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Mean Reversion",
        auto_select_tickers=True,
        optimise=False,
        walk_forward=False,
        strategy_params={"window": 5, "std_dev": 1.5},
    )
    fake_session_state: dict[str, Any] = {}
    saved_store = InMemoryStrategyStore()
    displayed_companies: list[str] = []

    monkeypatch.setattr(app.st, "session_state", fake_session_state)
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: (config, True))
    monkeypatch.setattr(
        app,
        "prepare_single_ticker_strategy_with_optimisation",
        lambda *_a, **_k: (
            price_data,
            "NVDA",
            {"window": 5, "std_dev": 1.5},
        ),
    )
    monkeypatch.setattr(app, "get_full_company_name", lambda _t: "NVIDIA Corporation")
    monkeypatch.setattr(
        app, "_compute_benchmark_comparison", lambda *_a, **_k: (None, None)
    )
    monkeypatch.setattr(
        app,
        "display_performance_metrics",
        lambda _m, company: displayed_companies.append(company),
    )
    monkeypatch.setattr(app, "plot_equity_curve", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "plot_strategy_returns", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_returns_by_month", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_trade_ledger", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_historical_results", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "_get_strategy_store", lambda: saved_store)

    app.main()

    assert displayed_companies == ["NVIDIA Corporation"]
    assert isinstance(fake_session_state.get("cached_backtest_bundle"), dict)
    saved = saved_store.list_recent()
    assert len(saved) == 1
    assert saved[0].tickers == "NVDA"
    assert saved[0].parameters == {
        "window": 5,
        "std_dev": 1.5,
        "evaluation_mode": "held_out_validation",
        "auto_selected": True,
        "training_start_date": dates[0].isoformat(),
    }


@pytest.mark.parametrize(
    "strategy_type,ticker,strategy_params",
    [
        ("Buy and Hold", "AAPL", {}),
        (
            "Pairs Trading",
            ("AAPL", "MSFT"),
            {"window": 5, "entry_z_score": 2.0, "exit_z_score": 0.5},
        ),
    ],
)
def test_main_empty_manual_downloads_skip_caching_and_persistence(
    monkeypatch: pytest.MonkeyPatch,
    strategy_type: str,
    ticker: str | tuple[str, str],
    strategy_params: dict[str, Any],
) -> None:
    """Verify empty manual downloads display message and skip cache and storage."""
    config = BacktestConfig(
        ticker=ticker,
        start_date=datetime.date(2020, 1, 1),
        end_date=datetime.date(2020, 1, 31),
        strategy_type=strategy_type,
        auto_select_tickers=False,
        optimise=False,
        walk_forward=False,
        strategy_params=strategy_params,
    )
    fake_session_state: dict[str, Any] = {}
    written_messages: list[Any] = []
    saved_store = InMemoryStrategyStore()

    monkeypatch.setattr(app.st, "session_state", fake_session_state)
    monkeypatch.setattr(app.st, "write", written_messages.append)
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: (config, True))
    monkeypatch.setattr(
        app, "load_yfinance_data_one_ticker", lambda *_a, **_k: pl.DataFrame()
    )
    monkeypatch.setattr(
        app,
        "load_yfinance_data_two_tickers",
        lambda *_a, **_k: pl.DataFrame(),
    )
    monkeypatch.setattr(
        app,
        "get_full_company_name",
        lambda *_a, **_k: pytest.fail(
            "Should not fetch company name when price data is empty"
        ),
    )
    monkeypatch.setattr(
        app,
        "display_performance_metrics",
        lambda *_a, **_k: pytest.fail("Should not display metrics for empty data"),
    )
    monkeypatch.setattr(app, "_get_strategy_store", lambda: saved_store)

    app.main()

    assert (
        "No data available for the selected ticker and date range" in written_messages
    )
    assert "cached_backtest_bundle" not in fake_session_state
    assert saved_store.list_recent() == []


def test_main_rejects_missing_final_date_without_type_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify a null final Date fails cleanly with st.error instead of TypeError."""
    dates = [datetime.date(2020, 1, 1), datetime.date(2020, 1, 2), None]
    bad_frame = pl.DataFrame({"Date": dates, "Close": [100.0, 110.0, 120.0]})

    config = BacktestConfig(
        ticker="AAPL",
        start_date=datetime.date(2020, 1, 1),
        end_date=datetime.date(2020, 1, 3),
        strategy_type="Buy and Hold",
        auto_select_tickers=False,
        optimise=False,
        walk_forward=False,
        strategy_params={},
    )
    fake_session_state: dict[str, Any] = {}
    errors: list[str] = []
    saved_store = InMemoryStrategyStore()

    monkeypatch.setattr(app.st, "session_state", fake_session_state)
    monkeypatch.setattr(app.st, "error", errors.append)
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: (config, True))
    monkeypatch.setattr(app, "load_yfinance_data_one_ticker", lambda *_a: bad_frame)
    monkeypatch.setattr(app, "_get_strategy_store", lambda: saved_store)

    app.main()

    assert len(errors) == 1
    assert "invalid dates or prices" in errors[0]
    assert saved_store.list_recent() == []
    assert "cached_backtest_bundle" not in fake_session_state


@pytest.mark.parametrize(
    "strategy_type,ticker,strategy_params",
    [
        ("Buy and Hold", "AAPL", {}),
        (
            "Pairs Trading",
            ("AAPL", "MSFT"),
            {"window": 5, "entry_z_score": 2.0, "exit_z_score": 0.5},
        ),
    ],
)
def test_main_rejects_integer_date_column_with_error_and_no_bundle(
    monkeypatch: pytest.MonkeyPatch,
    strategy_type: str,
    ticker: str | tuple[str, str],
    strategy_params: dict[str, Any],
) -> None:
    """Verify Int64 Date column shows st.error instead of raising TypeError."""
    bad_one = pl.DataFrame(
        {"Date": list(range(10)), "Close": [100.0 + i for i in range(10)]}
    )
    bad_two = pl.DataFrame(
        {
            "Date": list(range(10)),
            "Close_1": [100.0 + i for i in range(10)],
            "Close_2": [200.0 + i * 1.5 for i in range(10)],
        }
    )

    config = BacktestConfig(
        ticker=ticker,
        start_date=datetime.date(2020, 1, 1),
        end_date=datetime.date(2020, 1, 10),
        strategy_type=strategy_type,
        auto_select_tickers=False,
        optimise=False,
        walk_forward=False,
        strategy_params=strategy_params,
    )
    fake_session_state: dict[str, Any] = {}
    errors: list[str] = []
    saved_store = InMemoryStrategyStore()

    monkeypatch.setattr(app.st, "session_state", fake_session_state)
    monkeypatch.setattr(app.st, "error", errors.append)
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: (config, True))
    monkeypatch.setattr(app, "load_yfinance_data_one_ticker", lambda *_a: bad_one)
    monkeypatch.setattr(app, "load_yfinance_data_two_tickers", lambda *_a: bad_two)
    monkeypatch.setattr(app, "_get_strategy_store", lambda: saved_store)

    app.main()

    assert len(errors) == 1
    assert "invalid dates or prices" in errors[0]
    assert "cached_backtest_bundle" not in fake_session_state
    assert saved_store.list_recent() == []


@pytest.mark.parametrize(
    "bad_columns",
    [
        pytest.param({"Other": [100.0, 101.0, 102.0]}, id="missing_close"),
        pytest.param({"Close": ["100.0", "101.0", "102.0"]}, id="string_close"),
        pytest.param({"Close": [100.0, float("nan"), 102.0]}, id="nan_close"),
        pytest.param({"Close": [100.0, float("inf"), 102.0]}, id="inf_close"),
        pytest.param({"Close": [100.0, 0.0, 102.0]}, id="zero_close"),
        pytest.param({"Close": [100.0, -1.0, 102.0]}, id="negative_close"),
        pytest.param({"Close": [100, 0, 102]}, id="non_positive_int_close"),
    ],
)
def test_main_rejects_malformed_single_ticker_close_column(
    monkeypatch: pytest.MonkeyPatch,
    bad_columns: dict[str, list[Any]],
) -> None:
    """Verify malformed Close columns fail cleanly without caching or saving."""
    dates = [
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 2),
        datetime.date(2020, 1, 3),
    ]
    bad_frame = pl.DataFrame({"Date": dates, **bad_columns})

    config = BacktestConfig(
        ticker="AAPL",
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Buy and Hold",
        auto_select_tickers=False,
        optimise=False,
        walk_forward=False,
        strategy_params={},
    )
    fake_session_state: dict[str, Any] = {}
    errors: list[str] = []
    saved_store = InMemoryStrategyStore()

    monkeypatch.setattr(app.st, "session_state", fake_session_state)
    monkeypatch.setattr(app.st, "error", errors.append)
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: (config, True))
    monkeypatch.setattr(app, "load_yfinance_data_one_ticker", lambda *_a: bad_frame)
    monkeypatch.setattr(app, "_get_strategy_store", lambda: saved_store)

    app.main()

    assert len(errors) == 1
    assert "invalid dates or prices" in errors[0]
    assert "cached_backtest_bundle" not in fake_session_state
    assert saved_store.list_recent() == []


@pytest.mark.parametrize(
    "bad_columns",
    [
        pytest.param({"Close_2": [200.0, 201.0, 202.0]}, id="missing_close_1"),
        pytest.param({"Close_1": [100.0, 101.0, 102.0]}, id="missing_close_2"),
        pytest.param(
            {
                "Close_1": ["100.0", "101.0", "102.0"],
                "Close_2": [200.0, 201.0, 202.0],
            },
            id="string_close",
        ),
        pytest.param(
            {
                "Close_1": [100.0, float("nan"), 102.0],
                "Close_2": [200.0, 201.0, 202.0],
            },
            id="nan_close",
        ),
        pytest.param(
            {
                "Close_1": [100.0, 101.0, 102.0],
                "Close_2": [200.0, float("inf"), 202.0],
            },
            id="inf_close",
        ),
        pytest.param(
            {
                "Close_1": [100.0, 0.0, 102.0],
                "Close_2": [200.0, 201.0, 202.0],
            },
            id="zero_close",
        ),
        pytest.param(
            {
                "Close_1": [100.0, 101.0, 102.0],
                "Close_2": [200.0, -1.0, 202.0],
            },
            id="negative_close",
        ),
        pytest.param(
            {"Close_1": [100, 0, 102], "Close_2": [200, 201, 202]},
            id="non_positive_int_close",
        ),
    ],
)
def test_main_rejects_malformed_pairs_close_columns(
    monkeypatch: pytest.MonkeyPatch,
    bad_columns: dict[str, list[Any]],
) -> None:
    """Verify malformed pair close columns fail cleanly without saving."""
    dates = [
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 2),
        datetime.date(2020, 1, 3),
    ]
    bad_frame = pl.DataFrame({"Date": dates, **bad_columns})

    config = BacktestConfig(
        ticker=("AAPL", "MSFT"),
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Pairs Trading",
        auto_select_tickers=False,
        optimise=False,
        walk_forward=False,
        strategy_params={"window": 5, "entry_z_score": 2.0, "exit_z_score": 0.5},
    )
    fake_session_state: dict[str, Any] = {}
    errors: list[str] = []
    saved_store = InMemoryStrategyStore()

    monkeypatch.setattr(app.st, "session_state", fake_session_state)
    monkeypatch.setattr(app.st, "error", errors.append)
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: (config, True))
    monkeypatch.setattr(app, "load_yfinance_data_two_tickers", lambda *_a: bad_frame)
    monkeypatch.setattr(app, "_get_strategy_store", lambda: saved_store)

    app.main()

    assert len(errors) == 1
    assert "invalid dates or prices" in errors[0]
    assert "cached_backtest_bundle" not in fake_session_state
    assert saved_store.list_recent() == []


def test_main_persists_refreshed_trading_day_to_sqlite_despite_same_requested_end_date(
    monkeypatch: pytest.MonkeyPatch,
    sqlite_store: SQLiteStrategyStore,
) -> None:
    """Verify refreshing with a newly available trading day persists to SQLite."""
    requested_start = datetime.date(2024, 12, 16)
    requested_end = datetime.date(2024, 12, 23)
    dates_dec_22 = [
        datetime.date(2024, 12, 16),
        datetime.date(2024, 12, 17),
        datetime.date(2024, 12, 18),
        datetime.date(2024, 12, 19),
        datetime.date(2024, 12, 20),
        datetime.date(2024, 12, 22),
    ]
    dates_dec_23 = [*dates_dec_22, datetime.date(2024, 12, 23)]
    frame_dec_22 = pl.DataFrame(
        {"Date": dates_dec_22, "Close": [100.0, 102.0, 104.0, 106.0, 108.0, 110.0]}
    )
    frame_dec_23 = pl.DataFrame(
        {
            "Date": dates_dec_23,
            "Close": [100.0, 102.0, 104.0, 106.0, 108.0, 110.0, 130.0],
        }
    )
    active_frame = {"df": frame_dec_22}

    config = BacktestConfig(
        ticker="AAPL",
        start_date=requested_start,
        end_date=requested_end,
        strategy_type="Buy and Hold",
        auto_select_tickers=False,
        optimise=False,
        walk_forward=False,
        strategy_params={},
    )
    unsubmitted_config = BacktestConfig(
        ticker="MSFT",
        start_date=requested_start,
        end_date=requested_end,
        strategy_type="Buy and Hold",
        auto_select_tickers=False,
        optimise=False,
        walk_forward=False,
        strategy_params={},
    )
    sidebar_calls = iter(
        [
            (config, True),
            (unsubmitted_config, False),
            (config, True),
        ]
    )

    real_upsert = sqlite_store.upsert
    save_calls = 0

    def spy_upsert(record: StrategyRecord) -> bool:
        nonlocal save_calls
        save_calls += 1
        return real_upsert(record)

    monkeypatch.setattr(sqlite_store, "upsert", spy_upsert)

    fake_session_state: dict[str, Any] = {}
    monkeypatch.setattr(app.st, "session_state", fake_session_state)
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: next(sidebar_calls))
    monkeypatch.setattr(
        app, "load_yfinance_data_one_ticker", lambda *_a: active_frame["df"]
    )
    monkeypatch.setattr(app, "get_full_company_name", lambda _t: "Apple Inc.")
    monkeypatch.setattr(
        app, "_compute_benchmark_comparison", lambda *_a, **_k: (None, None)
    )
    monkeypatch.setattr(app, "display_performance_metrics", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "plot_equity_curve", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "plot_strategy_returns", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_returns_by_month", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_trade_ledger", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_historical_results", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "_get_strategy_store", lambda: sqlite_store)

    # Run 1 on 22 Dec saves the 22 Dec result.
    app.main()
    assert save_calls == 1
    first_saved = sqlite_store.list_recent()
    assert len(first_saved) == 1
    assert first_saved[0].end_date == datetime.date(2024, 12, 22)

    # Sidebar toggle replays cached bundle without calling save again.
    app.main()
    assert save_calls == 1

    # On 23 Dec, cache expires and new trading day arrives with same requested
    # end_date: submitting again must persist the updated 23 Dec result.
    active_frame["df"] = frame_dec_23
    app._cached_load_yfinance_data_one_ticker.clear()
    app.main()

    assert save_calls == 2
    persisted = sqlite_store.list_recent()
    assert len(persisted) == 2
    by_end_date = {rec.end_date: rec.total_return for rec in persisted}
    assert set(by_end_date) == {
        datetime.date(2024, 12, 22),
        datetime.date(2024, 12, 23),
    }
    assert (
        by_end_date[datetime.date(2024, 12, 23)]
        > by_end_date[datetime.date(2024, 12, 22)]
    )


@pytest.mark.parametrize(
    "bad_frame",
    [
        pytest.param(pl.DataFrame(), id="empty"),
        pytest.param(
            pl.DataFrame(
                {
                    "Date": [datetime.date(2020, 1, 1), datetime.date(2020, 1, 2)],
                    "Close": [100.0, float("nan")],
                }
            ),
            id="invalid_close",
        ),
    ],
)
def test_auto_select_single_helpers_skip_success_banners_on_bad_followup_data(
    monkeypatch: pytest.MonkeyPatch,
    bad_frame: pl.DataFrame,
) -> None:
    """Verify auto-select single helpers omit completion banners on bad data."""
    start_date = datetime.date(2020, 1, 1)
    end_date = datetime.date(2020, 1, 31)
    successes: list[str] = []
    headers: list[str] = []
    writes: list[Any] = []

    monkeypatch.setattr(app.st, "success", successes.append)
    monkeypatch.setattr(app.st, "header", headers.append)
    monkeypatch.setattr(app.st, "write", writes.append)
    monkeypatch.setattr(
        app,
        "_cached_get_top_sp500_companies",
        lambda _n: [("AAPL", 2.0), ("MSFT", 1.0)],
    )
    monkeypatch.setattr(
        app,
        "optimise_buy_and_hold_ticker",
        lambda *_a, **_k: ("AAPL", pl.DataFrame(), {}),
    )
    monkeypatch.setattr(
        app,
        "optimise_single_ticker_strategy_ticker",
        lambda *_a, **_k: "AAPL",
    )
    monkeypatch.setattr(
        app,
        "_cached_load_yfinance_data_one_ticker",
        lambda *_a, **_k: bad_frame,
    )

    bh_data, bh_ticker, bh_params = app.prepare_buy_and_hold_strategy_with_optimisation(
        start_date, end_date
    )
    assert bh_data.equals(bad_frame)
    assert bh_ticker == "AAPL"
    assert bh_params == {}
    assert successes == []
    assert headers == []
    assert writes == []

    single_data, single_ticker, single_params = (
        app.prepare_single_ticker_strategy_with_optimisation(
            start_date,
            end_date,
            "Mean Reversion",
            {"window": 5, "std_dev": 1.5},
            optimise=True,
        )
    )
    assert single_data.equals(bad_frame)
    assert single_ticker == "AAPL"
    assert single_params == {"window": 5, "std_dev": 1.5}
    assert successes == []
    assert headers == []
    assert writes == []


@pytest.mark.parametrize(
    "bad_frame",
    [
        pytest.param(pl.DataFrame(), id="empty"),
        pytest.param(
            pl.DataFrame(
                {
                    "Date": [datetime.date(2020, 1, 1), datetime.date(2020, 1, 2)],
                    "Close_1": [100.0, float("nan")],
                    "Close_2": [200.0, 201.0],
                }
            ),
            id="invalid_close",
        ),
    ],
)
def test_auto_select_pairs_helper_skips_success_banners_on_bad_followup_data(
    monkeypatch: pytest.MonkeyPatch,
    bad_frame: pl.DataFrame,
) -> None:
    """Verify auto-select pairs helper omits completion banners on bad data."""
    start_date = datetime.date(2020, 1, 1)
    end_date = datetime.date(2020, 1, 31)
    selected_params = {"window": 10, "entry_z_score": 2.0, "exit_z_score": 0.5}
    successes: list[str] = []
    headers: list[str] = []
    writes: list[Any] = []

    monkeypatch.setattr(app.st, "success", successes.append)
    monkeypatch.setattr(app.st, "header", headers.append)
    monkeypatch.setattr(app.st, "write", writes.append)
    monkeypatch.setattr(
        app,
        "_cached_get_top_sp500_companies",
        lambda _n: [("AAPL", 2.0), ("MSFT", 1.0)],
    )
    monkeypatch.setattr(
        app,
        "optimise_pairs_trading_tickers",
        lambda *_a, **_k: (("AAPL", "MSFT"), selected_params, pl.DataFrame()),
    )
    monkeypatch.setattr(
        app,
        "_cached_load_yfinance_data_two_tickers",
        lambda *_a, **_k: bad_frame,
    )

    pair_data, ticker_display, returned_params = (
        app.prepare_pairs_trading_strategy_with_optimisation(
            start_date,
            end_date,
            selected_params,
            optimise=True,
        )
    )
    assert pair_data.equals(bad_frame)
    assert ticker_display == "AAPL vs. MSFT"
    assert returned_params == selected_params
    assert successes == []
    assert headers == []
    assert writes == []


@pytest.mark.parametrize(
    "start_date,end_date",
    [
        pytest.param(None, datetime.date(2020, 1, 31), id="missing_start_date"),
        pytest.param(datetime.date(2020, 1, 1), None, id="missing_end_date"),
    ],
)
def test_main_rejects_missing_sidebar_dates_with_clean_error(
    monkeypatch: pytest.MonkeyPatch,
    start_date: datetime.date | None,
    end_date: datetime.date | None,
) -> None:
    """Verify None sidebar dates show st.error instead of raising TypeError."""
    config = BacktestConfig(
        ticker="AAPL",
        start_date=cast(Any, start_date),
        end_date=cast(Any, end_date),
        strategy_type="Buy and Hold",
        auto_select_tickers=False,
        optimise=False,
        walk_forward=False,
        strategy_params={},
    )
    fake_session_state: dict[str, Any] = {}
    errors: list[str] = []

    monkeypatch.setattr(app.st, "session_state", fake_session_state)
    monkeypatch.setattr(app.st, "error", errors.append)
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: (config, True))
    monkeypatch.setattr(
        app,
        "_execute_active_config",
        lambda *_a, **_k: pytest.fail("Should not execute backtest with missing dates"),
    )

    app.main()

    assert len(errors) == 1
    assert "start date" in errors[0].lower()
    assert "end date" in errors[0].lower()
    assert "cached_backtest_bundle" not in fake_session_state


def test_main_pairs_walk_forward_short_history_skips_cointegration_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify short-history walk-forward pairs fails before cointegration."""
    n_rows = 10
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    pair_data = pl.DataFrame(
        {
            "Date": dates,
            "Close_1": [100.0 + i for i in range(n_rows)],
            "Close_2": [200.0 + i * 1.5 for i in range(n_rows)],
        }
    )
    config = BacktestConfig(
        ticker=("AAPL", "MSFT"),
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Pairs Trading",
        auto_select_tickers=False,
        optimise=True,
        walk_forward=True,
        strategy_params={
            "window": [5],
            "entry_z_score": [2.0],
            "exit_z_score": [0.5],
        },
    )
    fake_session_state: dict[str, Any] = {}
    errors: list[str] = []
    warnings: list[str] = []
    successes: list[str] = []
    coint_calls = 0
    saved_store = InMemoryStrategyStore()

    def spy_cointegration(_df: pl.DataFrame) -> cointegration.CointegrationResult:
        nonlocal coint_calls
        coint_calls += 1
        return cointegration.evaluate_cointegration(_df)

    monkeypatch.setattr(app.st, "session_state", fake_session_state)
    monkeypatch.setattr(app.st, "error", errors.append)
    monkeypatch.setattr(app.st, "warning", warnings.append)
    monkeypatch.setattr(app.st, "success", successes.append)
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: (config, True))
    monkeypatch.setattr(app, "load_yfinance_data_two_tickers", lambda *_a: pair_data)
    monkeypatch.setattr(app, "evaluate_cointegration", spy_cointegration)
    monkeypatch.setattr(app, "_get_strategy_store", lambda: saved_store)

    app.main()

    assert coint_calls == 0
    assert warnings == []
    assert successes == []
    assert len(errors) == 1
    assert f"Not enough data for {WALK_FORWARD_FOLDS} folds" in errors[0]
    assert "cached_backtest_bundle" not in fake_session_state
    assert saved_store.list_recent() == []


@pytest.mark.parametrize(
    "strategy_type,ticker,strategy_params",
    [
        ("Buy and Hold", "AAPL", {}),
        (
            "Pairs Trading",
            ("AAPL", "MSFT"),
            {"window": 3, "entry_z_score": 2.0, "exit_z_score": 0.5},
        ),
    ],
)
def test_main_retry_after_invalid_download_clears_cache_and_refetches(
    monkeypatch: pytest.MonkeyPatch,
    strategy_type: str,
    ticker: str | tuple[str, str],
    strategy_params: dict[str, Any],
) -> None:
    """Verify retrying after an invalid download clears cache and refetches."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(6)]
    bad_one = pl.DataFrame(
        {"Date": dates, "Close": [100.0, 0.0, 102.0, 103.0, 104.0, 105.0]}
    )
    good_one = pl.DataFrame(
        {"Date": dates, "Close": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]}
    )
    bad_two = pl.DataFrame(
        {
            "Date": dates,
            "Close_1": [100.0, 0.0, 102.0, 103.0, 104.0, 105.0],
            "Close_2": [200.0, 201.0, 202.0, 203.0, 204.0, 205.0],
        }
    )
    good_two = pl.DataFrame(
        {
            "Date": dates,
            "Close_1": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
            "Close_2": [200.0, 201.0, 202.0, 203.0, 204.0, 205.0],
        }
    )

    one_calls = 0
    two_calls = 0

    def fake_load_one(*_args: Any) -> pl.DataFrame:
        nonlocal one_calls
        one_calls += 1
        return bad_one if one_calls == 1 else good_one

    def fake_load_two(*_args: Any) -> pl.DataFrame:
        nonlocal two_calls
        two_calls += 1
        return bad_two if two_calls == 1 else good_two

    config = BacktestConfig(
        ticker=ticker,
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type=strategy_type,
        auto_select_tickers=False,
        optimise=False,
        walk_forward=False,
        strategy_params=strategy_params,
    )
    fake_session_state: dict[str, Any] = {}
    errors: list[str] = []
    saved_store = InMemoryStrategyStore()

    monkeypatch.setattr(app.st, "session_state", fake_session_state)
    monkeypatch.setattr(app.st, "error", errors.append)
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: (config, True))
    monkeypatch.setattr(app, "load_yfinance_data_one_ticker", fake_load_one)
    monkeypatch.setattr(app, "load_yfinance_data_two_tickers", fake_load_two)
    monkeypatch.setattr(app, "get_full_company_name", lambda t: f"{t} Inc.")
    monkeypatch.setattr(
        app, "_compute_benchmark_comparison", lambda *_a, **_k: (None, None)
    )
    monkeypatch.setattr(app, "display_performance_metrics", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "plot_equity_curve", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "plot_pairs_spread", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "plot_strategy_returns", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_returns_by_month", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_trade_ledger", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_historical_results", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "_get_strategy_store", lambda: saved_store)

    # First submission fails validation and clears the cached loader.
    app.main()
    assert len(errors) == 1
    assert "invalid dates or prices" in errors[0]
    assert "cached_backtest_bundle" not in fake_session_state
    assert saved_store.list_recent() == []

    # Second identical submission refetches and succeeds.
    app.main()
    expected_calls = two_calls if strategy_type == "Pairs Trading" else one_calls
    assert expected_calls == 2
    assert len(errors) == 1
    assert isinstance(fake_session_state.get("cached_backtest_bundle"), dict)
    assert len(saved_store.list_recent()) == 1


def test_main_buy_and_hold_auto_select_truncated_followup_skips_completion_and_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify truncated Buy and Hold auto-select download errors without banner."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(20)]
    cutoff = dates[12]
    truncated_followup = pl.DataFrame(
        {"Date": dates[:12], "Close": [100.0 + i for i in range(12)]}
    )

    def fake_optimise_bh(*_args: Any, **kwargs: Any):
        cb = kwargs.get("cutoff_callback")
        if callable(cb):
            cb(cutoff)
        return "AAPL", pl.DataFrame(), {}

    config = BacktestConfig(
        ticker=None,
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Buy and Hold",
        auto_select_tickers=True,
        optimise=False,
        walk_forward=False,
        strategy_params={},
    )
    fake_session_state: dict[str, Any] = {}
    errors: list[str] = []
    infos: list[str] = []
    successes: list[str] = []
    headers: list[str] = []
    writes: list[Any] = []
    saved_store = InMemoryStrategyStore()

    monkeypatch.setattr(app.st, "session_state", fake_session_state)
    monkeypatch.setattr(app.st, "error", errors.append)
    monkeypatch.setattr(app.st, "info", infos.append)
    monkeypatch.setattr(app.st, "success", successes.append)
    monkeypatch.setattr(app.st, "header", headers.append)
    monkeypatch.setattr(app.st, "write", writes.append)
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: (config, True))
    monkeypatch.setattr(
        app,
        "_cached_get_top_sp500_companies",
        lambda _n: [("AAPL", 2.0), ("MSFT", 1.0)],
    )
    monkeypatch.setattr(app, "optimise_buy_and_hold_ticker", fake_optimise_bh)
    monkeypatch.setattr(
        app, "load_yfinance_data_one_ticker", lambda *_a: truncated_followup
    )
    monkeypatch.setattr(app, "_get_strategy_store", lambda: saved_store)

    app.main()

    assert successes == []
    assert headers == []
    assert writes == []
    assert not any("Displaying held-out test-period" in msg for msg in infos)
    assert len(errors) == 1
    assert "No validation data available" in errors[0]
    assert "cached_backtest_bundle" not in fake_session_state
    assert saved_store.list_recent() == []


def test_auto_select_helpers_skip_completion_banners_on_truncated_followup_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify all auto-select helpers skip banners when followup lacks OOS rows."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(20)]
    cutoff = dates[12]
    truncated_one = pl.DataFrame(
        {"Date": dates[:12], "Close": [100.0 + i for i in range(12)]}
    )
    truncated_two = pl.DataFrame(
        {
            "Date": dates[:12],
            "Close_1": [100.0 + i for i in range(12)],
            "Close_2": [200.0 + i * 1.5 for i in range(12)],
        }
    )
    pair_params = {"window": 5, "entry_z_score": 2.0, "exit_z_score": 0.5}
    successes: list[str] = []
    headers: list[str] = []
    writes: list[Any] = []

    def fake_bh_opt(*_args: Any, **kwargs: Any):
        cb = kwargs.get("cutoff_callback")
        if callable(cb):
            cb(cutoff)
        return "AAPL", pl.DataFrame(), {}

    def fake_single_opt(*_args: Any, **kwargs: Any):
        cb = kwargs.get("cutoff_callback")
        if callable(cb):
            cb(cutoff)
        return "AAPL"

    def fake_pairs_opt(*_args: Any, **kwargs: Any):
        cb = kwargs.get("cutoff_callback")
        if callable(cb):
            cb(cutoff)
        return ("AAPL", "MSFT"), pair_params, pl.DataFrame()

    monkeypatch.setattr(app.st, "success", successes.append)
    monkeypatch.setattr(app.st, "header", headers.append)
    monkeypatch.setattr(app.st, "write", writes.append)
    monkeypatch.setattr(
        app,
        "_cached_get_top_sp500_companies",
        lambda _n: [("AAPL", 2.0), ("MSFT", 1.0)],
    )
    monkeypatch.setattr(app, "optimise_buy_and_hold_ticker", fake_bh_opt)
    monkeypatch.setattr(app, "optimise_single_ticker_strategy_ticker", fake_single_opt)
    monkeypatch.setattr(app, "optimise_pairs_trading_tickers", fake_pairs_opt)
    monkeypatch.setattr(
        app, "_cached_load_yfinance_data_one_ticker", lambda *_a: truncated_one
    )
    monkeypatch.setattr(
        app, "_cached_load_yfinance_data_two_tickers", lambda *_a: truncated_two
    )
    monkeypatch.setattr(
        app,
        "_run_optimisation_with_ui",
        lambda *_a, **_k: pytest.fail("Should not optimise truncated followup data"),
    )
    monkeypatch.setattr(
        app,
        "_display_cointegration_result",
        lambda *_a, **_k: pytest.fail(
            "Should not display cointegration on truncated followup data"
        ),
    )

    bh_data, bh_ticker, bh_params = app.prepare_buy_and_hold_strategy_with_optimisation(
        dates[0], dates[-1]
    )
    assert bh_data.equals(truncated_one)
    assert bh_ticker == "AAPL"
    assert bh_params == {}

    single_data, single_ticker, single_params = (
        app.prepare_single_ticker_strategy_with_optimisation(
            dates[0],
            dates[-1],
            "Mean Reversion",
            {"window": 5, "std_dev": 1.5},
            optimise=True,
        )
    )
    assert single_data.equals(truncated_one)
    assert single_ticker == "AAPL"
    assert single_params == {"window": 5, "std_dev": 1.5}

    pair_data, pair_display, returned_pair_params = (
        app.prepare_pairs_trading_strategy_with_optimisation(
            dates[0],
            dates[-1],
            pair_params,
            optimise=True,
        )
    )
    assert pair_data.equals(truncated_two)
    assert pair_display == "AAPL vs. MSFT"
    assert returned_pair_params == pair_params
    assert successes == []
    assert headers == []
    assert writes == []


@pytest.mark.parametrize(
    "strategy_type,good_ticker,bad_ticker,strategy_params",
    [
        ("Buy and Hold", "AAPL", "BAD", {}),
        (
            "Pairs Trading",
            ("AAPL", "MSFT"),
            ("BAD1", "BAD2"),
            {"window": 5, "entry_z_score": 2.0, "exit_z_score": 0.5},
        ),
    ],
)
def test_main_rejected_download_evicts_only_rejected_cache_entry(
    monkeypatch: pytest.MonkeyPatch,
    strategy_type: str,
    good_ticker: str | tuple[str, str],
    bad_ticker: str | tuple[str, str],
    strategy_params: dict[str, Any],
) -> None:
    """Verify rejecting one download evicts only that entry from the cache."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(6)]
    good_one = pl.DataFrame(
        {"Date": dates, "Close": [100.0 + i for i in range(len(dates))]}
    )
    good_two = pl.DataFrame(
        {
            "Date": dates,
            "Close_1": [100.0 + i for i in range(len(dates))],
            "Close_2": [200.0 + i * 1.5 for i in range(len(dates))],
        }
    )

    download_counts: dict[str | tuple[str, str], int] = {}

    def fake_load_one(
        ticker: str, _start: datetime.date, _end: datetime.date
    ) -> pl.DataFrame:
        download_counts[ticker] = download_counts.get(ticker, 0) + 1
        if ticker == bad_ticker and download_counts[ticker] == 1:
            return pl.DataFrame()
        return good_one

    def fake_load_two(
        ticker1: str,
        ticker2: str,
        _start: datetime.date,
        _end: datetime.date,
    ) -> pl.DataFrame:
        pair = (ticker1, ticker2)
        download_counts[pair] = download_counts.get(pair, 0) + 1
        if pair == bad_ticker and download_counts[pair] == 1:
            return pl.DataFrame()
        return good_two

    good_config = BacktestConfig(
        ticker=good_ticker,
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type=strategy_type,
        auto_select_tickers=False,
        optimise=False,
        walk_forward=False,
        strategy_params=strategy_params,
    )
    bad_config = BacktestConfig(
        ticker=bad_ticker,
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type=strategy_type,
        auto_select_tickers=False,
        optimise=False,
        walk_forward=False,
        strategy_params=strategy_params,
    )

    sidebar_calls = iter(
        [
            (good_config, True),
            (bad_config, True),
            (good_config, True),
            (bad_config, True),
        ]
    )
    writes: list[Any] = []
    saved_store = InMemoryStrategyStore()

    monkeypatch.setattr(app.st, "session_state", {})
    monkeypatch.setattr(app.st, "write", writes.append)
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: next(sidebar_calls))
    monkeypatch.setattr(app, "load_yfinance_data_one_ticker", fake_load_one)
    monkeypatch.setattr(app, "load_yfinance_data_two_tickers", fake_load_two)
    monkeypatch.setattr(app, "get_full_company_name", lambda t: f"{t} Inc.")
    monkeypatch.setattr(
        app, "_compute_benchmark_comparison", lambda *_a, **_k: (None, None)
    )
    monkeypatch.setattr(app, "display_performance_metrics", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "plot_equity_curve", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "plot_pairs_spread", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "plot_strategy_returns", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_returns_by_month", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_trade_ledger", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_historical_results", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "_get_strategy_store", lambda: saved_store)

    # 1. Populate the cache with a valid download.
    app.main()
    assert download_counts[good_ticker] == 1

    # 2. A rejected download for another ticker evicts only its own entry.
    app.main()
    assert download_counts[bad_ticker] == 1
    assert "No data available for the selected ticker and date range" in writes

    # 3. Re-submitting the valid ticker stays a cache hit (still 1 download).
    app.main()
    assert download_counts[good_ticker] == 1

    # 4. Retrying the rejected ticker refetches because its entry was evicted.
    app.main()
    assert download_counts[bad_ticker] == 2
    assert download_counts[good_ticker] == 1


@pytest.mark.parametrize("store_kind", ["sqlite", "memory"])
def test_main_resubmitting_revised_closes_over_same_dates_upserts_metrics(
    monkeypatch: pytest.MonkeyPatch,
    sqlite_store: SQLiteStrategyStore,
    store_kind: str,
) -> None:
    """Verify revised AAPL closes over identical dates update stored metrics."""
    dates = [datetime.date(2024, 1, 2), datetime.date(2024, 1, 3)]
    first_frame = pl.DataFrame({"Date": dates, "Close": [100.0, 110.0]})
    revised_frame = pl.DataFrame({"Date": dates, "Close": [100.0, 130.0]})
    active_frame = {"df": first_frame}

    store: SQLiteStrategyStore | InMemoryStrategyStore = (
        sqlite_store if store_kind == "sqlite" else InMemoryStrategyStore()
    )
    real_upsert = store.upsert
    persist_calls = 0

    def spy_upsert(record: StrategyRecord) -> bool:
        nonlocal persist_calls
        persist_calls += 1
        return real_upsert(record)

    monkeypatch.setattr(store, "upsert", spy_upsert)

    config = BacktestConfig(
        ticker="AAPL",
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Buy and Hold",
        auto_select_tickers=False,
        optimise=False,
        walk_forward=False,
        strategy_params={},
    )
    unsubmitted_config = BacktestConfig(
        ticker="MSFT",
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Buy and Hold",
        auto_select_tickers=False,
        optimise=False,
        walk_forward=False,
        strategy_params={},
    )
    sidebar_calls = iter(
        [
            (config, True),
            (unsubmitted_config, False),
            (config, True),
        ]
    )

    monkeypatch.setattr(app.st, "session_state", {})
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: next(sidebar_calls))
    monkeypatch.setattr(
        app, "load_yfinance_data_one_ticker", lambda *_a: active_frame["df"]
    )
    monkeypatch.setattr(app, "get_full_company_name", lambda _t: "Apple Inc.")
    monkeypatch.setattr(
        app, "_compute_benchmark_comparison", lambda *_a, **_k: (None, None)
    )
    monkeypatch.setattr(app, "display_performance_metrics", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "plot_equity_curve", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "plot_strategy_returns", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_returns_by_month", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_trade_ledger", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_historical_results", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "_get_strategy_store", lambda: store)

    # First fresh submission saves the 100 -> 110 run.
    app.main()
    assert persist_calls == 1
    first_persisted = store.list_recent()
    assert len(first_persisted) == 1
    assert first_persisted[0].total_return == pytest.approx(0.09912)

    # Unsubmitted replay performs zero redundant writes.
    app.main()
    assert persist_calls == 1

    # Second fresh submission with revised 100 -> 130 closes updates metrics.
    active_frame["df"] = revised_frame
    app._cached_load_yfinance_data_one_ticker.clear()
    app.main()

    assert persist_calls == 2
    updated = store.list_recent()
    assert len(updated) == 1
    assert updated[0].total_return == pytest.approx(0.29896)


def test_persist_strategy_record_falls_back_to_save_for_minimal_store() -> None:
    """Verify minimal StrategyStore doubles without upsert still work via save."""
    saved: list[StrategyRecord] = []

    class _MinimalStore:
        def save(self, record: StrategyRecord) -> bool:
            saved.append(record)
            return True

        def list_recent(self, limit: int | None = None) -> list[StrategyRecord]:
            return list(saved) if limit is None else list(saved[:limit])

    record = StrategyRecord(
        name="BuyAndHoldStrategy",
        parameters={},
        total_return=0.10,
        sharpe_ratio=1.0,
        max_drawdown=-0.02,
        tickers="AAPL",
        start_date=datetime.date(2024, 1, 2),
        end_date=datetime.date(2024, 1, 3),
    )
    assert app._persist_strategy_record(_MinimalStore(), record) is True
    assert saved == [record]


def _get_streamlit_mem_cache(cached_func: Any) -> Any:
    """Return the underlying TTLCache for a Streamlit @st.cache_data function."""
    function_cache = cast(
        Any,
        cached_func._info.get_function_cache(cached_func._function_key),
    )
    return function_cache.storage._mem_cache


def test_cache_ttls_and_non_empty_recovery_for_market_and_benchmark_loaders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify TTLs and that empty/invalid market, SPY, and name loads retry."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(4)]
    valid_one = pl.DataFrame({"Date": dates, "Close": [100.0, 101.0, 102.0, 103.0]})
    valid_two = pl.DataFrame(
        {
            "Date": dates,
            "Close_1": [100.0, 101.0, 102.0, 103.0],
            "Close_2": [200.0, 202.0, 204.0, 206.0],
        }
    )
    valid_many_with_gap = pl.DataFrame(
        {
            "Date": dates,
            "AAPL": [100.0, None, 102.0, 103.0],
            "MSFT": [200.0, 201.0, 202.0, 203.0],
        }
    )
    missing_col_many = pl.DataFrame(
        {"Date": dates, "AAPL": [100.0, 101.0, 102.0, 103.0]}
    )

    # 1. Single-ticker empty & invalid frames are not cached and recover.
    one_responses = iter([pl.DataFrame(), valid_one])
    one_calls = 0

    def fake_one(_ticker: str, _s: datetime.date, _e: datetime.date) -> pl.DataFrame:
        nonlocal one_calls
        one_calls += 1
        return next(one_responses)

    monkeypatch.setattr(app, "load_yfinance_data_one_ticker", fake_one)
    assert app._cached_load_yfinance_data_one_ticker(
        "AAPL", dates[0], dates[-1]
    ).is_empty()
    assert app._cached_load_yfinance_data_one_ticker(
        "AAPL", dates[0], dates[-1]
    ).equals(valid_one)
    assert app._cached_load_yfinance_data_one_ticker(
        "AAPL", dates[0], dates[-1]
    ).equals(valid_one)
    assert one_calls == 2

    # 2. Two-ticker empty frames are not cached and recover.
    two_responses = iter([pl.DataFrame(), valid_two])
    two_calls = 0

    def fake_two(
        _t1: str, _t2: str, _s: datetime.date, _e: datetime.date
    ) -> pl.DataFrame:
        nonlocal two_calls
        two_calls += 1
        return next(two_responses)

    monkeypatch.setattr(app, "load_yfinance_data_two_tickers", fake_two)
    assert app._cached_load_yfinance_data_two_tickers(
        "AAPL", "MSFT", dates[0], dates[-1]
    ).is_empty()
    assert app._cached_load_yfinance_data_two_tickers(
        "AAPL", "MSFT", dates[0], dates[-1]
    ).equals(valid_two)
    assert app._cached_load_yfinance_data_two_tickers(
        "AAPL", "MSFT", dates[0], dates[-1]
    ).equals(valid_two)
    assert two_calls == 2

    # 3. Benchmark SPY transient empty download does not stick in cache.
    spy_responses = iter([pl.DataFrame(), valid_one])
    spy_calls = 0

    def fake_spy(_ticker: str, _s: datetime.date, _e: datetime.date) -> pl.DataFrame:
        nonlocal spy_calls
        spy_calls += 1
        return next(spy_responses)

    monkeypatch.setattr(app, "load_yfinance_data_one_ticker", fake_spy)
    results = pl.DataFrame({"Date": dates, "strategy_returns": [0.0, 0.01, 0.01, 0.01]})
    first_metrics, first_warning = app._compute_benchmark_comparison(results, valid_one)
    assert first_metrics is None
    assert first_warning is not None
    assert "no benchmark data" in first_warning
    second_metrics, second_warning = app._compute_benchmark_comparison(
        results, valid_one
    )
    assert second_warning is None
    assert second_metrics is not None
    assert second_metrics["Benchmark Observations"] == 3
    assert spy_calls == 2

    # 4. Multi-ticker empty or incomplete batch is not cached, while valid
    # batch with a legitimate null gap is cached.
    many_responses = iter([pl.DataFrame(), missing_col_many, valid_many_with_gap])
    many_calls = 0

    def fake_many(_tickers: Any, _s: datetime.date, _e: datetime.date) -> pl.DataFrame:
        nonlocal many_calls
        many_calls += 1
        return next(many_responses)

    monkeypatch.setattr(app, "load_yfinance_data_many_tickers", fake_many)
    assert app._cached_load_yfinance_data_many_tickers(
        ("AAPL", "MSFT"), dates[0], dates[-1]
    ).is_empty()
    partial = app._cached_load_yfinance_data_many_tickers(
        ("AAPL", "MSFT"), dates[0], dates[-1]
    )
    assert partial.columns == ["Date", "AAPL"]
    full_first = app._cached_load_yfinance_data_many_tickers(
        ("AAPL", "MSFT"), dates[0], dates[-1]
    )
    full_second = app._cached_load_yfinance_data_many_tickers(
        ("AAPL", "MSFT"), dates[0], dates[-1]
    )
    assert full_first.equals(valid_many_with_gap)
    assert full_second.equals(valid_many_with_gap)
    assert many_calls == 3

    # 5. Company name None, blank, and ticker fallback are not cached.
    name_responses: list[str | None] = [None, "   ", "NVDA", "NVIDIA Corporation"]
    name_calls = 0

    def fake_name(_ticker: str) -> str | None:
        nonlocal name_calls
        val = name_responses[name_calls]
        name_calls += 1
        return val

    monkeypatch.setattr(app, "get_full_company_name", fake_name)
    assert app._cached_get_full_company_name("   ") is None
    assert app._cached_get_full_company_name("NVDA") is None
    assert app._cached_get_full_company_name("NVDA") == "   "
    assert app._cached_get_full_company_name("NVDA") == "NVDA"
    assert app._cached_get_full_company_name("NVDA") == "NVIDIA Corporation"
    assert app._cached_get_full_company_name("NVDA") == "NVIDIA Corporation"
    assert name_calls == 4

    # 6. Verify configured TTL values on the underlying Streamlit caches.
    assert (
        _get_streamlit_mem_cache(app._load_yfinance_data_one_ticker_cached_impl).ttl
        == app.MARKET_DATA_CACHE_TTL_SECONDS
        == 3600
    )
    assert (
        _get_streamlit_mem_cache(app._load_yfinance_data_two_tickers_cached_impl).ttl
        == app.MARKET_DATA_CACHE_TTL_SECONDS
        == 3600
    )
    assert (
        _get_streamlit_mem_cache(app._load_yfinance_data_many_tickers_cached_impl).ttl
        == app.MARKET_DATA_CACHE_TTL_SECONDS
        == 3600
    )
    assert (
        _get_streamlit_mem_cache(app._get_full_company_name_cached_impl).ttl
        == app.STATIC_METADATA_CACHE_TTL_SECONDS
        == 86400
    )


def test_many_ticker_batch_corrupt_training_drops_ticker_and_recovers_on_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify corrupt training close drops AAPL, picks MSFT, then recovers."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(10)]
    # Training slice is dates[0..6] (7 rows). AAPL has 0.0 at index 3 on run 1.
    corrupt_train_batch = pl.DataFrame(
        {
            "Date": dates,
            "AAPL": [
                100.0,
                110.0,
                120.0,
                0.0,
                140.0,
                150.0,
                160.0,
                170.0,
                180.0,
                190.0,
            ],
            "MSFT": [
                100.0,
                101.0,
                102.0,
                103.0,
                104.0,
                105.0,
                106.0,
                107.0,
                108.0,
                109.0,
            ],
        }
    )
    clean_batch = pl.DataFrame(
        {
            "Date": dates,
            "AAPL": [
                100.0,
                110.0,
                120.0,
                130.0,
                140.0,
                150.0,
                160.0,
                170.0,
                180.0,
                190.0,
            ],
            "MSFT": [
                100.0,
                101.0,
                102.0,
                103.0,
                104.0,
                105.0,
                106.0,
                107.0,
                108.0,
                109.0,
            ],
        }
    )
    batches = iter([corrupt_train_batch, clean_batch])
    batch_calls = 0

    def fake_load_many(
        _tickers: Any, _s: datetime.date, _e: datetime.date
    ) -> pl.DataFrame:
        nonlocal batch_calls
        batch_calls += 1
        return next(batches)

    monkeypatch.setattr(app, "load_yfinance_data_many_tickers", fake_load_many)
    top_companies = [("AAPL", 3.0), ("MSFT", 2.0)]

    # Run 1 drops AAPL (corrupt in training) and selects MSFT without caching.
    winner_1, _, _ = optimiser.optimise_buy_and_hold_ticker(
        top_companies,
        dates[0],
        dates[-1],
        load_many_tickers=app._cached_load_yfinance_data_many_tickers,
    )
    assert winner_1 == "MSFT"
    assert batch_calls == 1

    # Run 2 refetches the clean batch and selects AAPL.
    winner_2, _, _ = optimiser.optimise_buy_and_hold_ticker(
        top_companies,
        dates[0],
        dates[-1],
        load_many_tickers=app._cached_load_yfinance_data_many_tickers,
    )
    assert winner_2 == "AAPL"
    assert batch_calls == 2


def test_many_ticker_batch_corrupt_validation_has_zero_lookahead_and_errors_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify corrupt validation close keeps AAPL as winner and errors cleanly."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(10)]
    # AAPL beats MSFT on dates[0..6] (training) but has 0.0 on dates[9] (val).
    corrupt_val_batch = pl.DataFrame(
        {
            "Date": dates,
            "AAPL": [
                100.0,
                110.0,
                120.0,
                130.0,
                140.0,
                150.0,
                160.0,
                170.0,
                180.0,
                0.0,
            ],
            "MSFT": [
                100.0,
                101.0,
                102.0,
                103.0,
                104.0,
                105.0,
                106.0,
                107.0,
                108.0,
                109.0,
            ],
        }
    )
    clean_batch = corrupt_val_batch.with_columns(
        pl.when(pl.col("AAPL") == 0.0)
        .then(190.0)
        .otherwise(pl.col("AAPL"))
        .alias("AAPL")
    )
    phase = {"clean": False}
    followup_tickers: list[str] = []

    def fake_load_many(
        _tickers: Any, _s: datetime.date, _e: datetime.date
    ) -> pl.DataFrame:
        return clean_batch if phase["clean"] else corrupt_val_batch

    def fake_load_one(
        ticker: str, _s: datetime.date, _e: datetime.date
    ) -> pl.DataFrame:
        followup_tickers.append(ticker)
        source = clean_batch if phase["clean"] else corrupt_val_batch
        return source.select(["Date", pl.col(ticker).alias("Close")])

    config = BacktestConfig(
        ticker=None,
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Buy and Hold",
        auto_select_tickers=True,
        optimise=False,
        walk_forward=False,
        strategy_params={},
    )
    fake_session_state: dict[str, Any] = {}
    errors: list[str] = []
    saved_store = InMemoryStrategyStore()

    monkeypatch.setattr(app.st, "session_state", fake_session_state)
    monkeypatch.setattr(app.st, "error", errors.append)
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: (config, True))
    monkeypatch.setattr(
        app,
        "_cached_get_top_sp500_companies",
        lambda _n: [("AAPL", 3.0), ("MSFT", 2.0)],
    )
    monkeypatch.setattr(app, "load_yfinance_data_many_tickers", fake_load_many)
    monkeypatch.setattr(app, "load_yfinance_data_one_ticker", fake_load_one)
    monkeypatch.setattr(app, "get_full_company_name", lambda t: f"{t} Inc.")
    monkeypatch.setattr(
        app, "_compute_benchmark_comparison", lambda *_a, **_k: (None, None)
    )
    monkeypatch.setattr(app, "display_performance_metrics", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "plot_equity_curve", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "plot_strategy_returns", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_returns_by_month", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_trade_ledger", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_historical_results", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "_get_strategy_store", lambda: saved_store)

    # Attempt 1: AAPL still wins training selection (zero look-ahead - never
    # switches to MSFT), and final validation errors cleanly without saving.
    app.main()
    assert followup_tickers == ["AAPL"]
    assert len(errors) == 1
    assert "invalid dates or prices" in errors[0]
    assert saved_store.list_recent() == []
    assert "cached_backtest_bundle" not in fake_session_state

    # Attempt 2: after Yahoo recovers, both batch and single loader refetch.
    phase["clean"] = True
    app.main()
    assert followup_tickers == ["AAPL", "AAPL"]
    assert len(errors) == 1
    assert len(saved_store.list_recent()) == 1
    assert saved_store.list_recent()[0].tickers == "AAPL"


def test_entirely_corrupt_many_ticker_batch_skips_pair_capture_and_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify entirely corrupt batch returns empty, skips capture, and retries."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(10)]
    all_corrupt_batch = pl.DataFrame(
        {
            "Date": dates,
            "AAPL": [0.0] * 10,
            "MSFT": [float("nan")] * 10,
        }
    )
    clean_batch = pl.DataFrame(
        {
            "Date": dates,
            "AAPL": [100.0 + i * 2.0 for i in range(10)],
            "MSFT": [200.0 + i * 1.0 for i in range(10)],
        }
    )

    # Direct check: invalid batch returns empty and never appends capture.
    captured: list[pl.DataFrame] = []
    token = app._ACTIVE_PAIR_BATCH_CAPTURE.set(captured)
    try:
        batches = iter([all_corrupt_batch, clean_batch])
        monkeypatch.setattr(
            app,
            "load_yfinance_data_many_tickers",
            lambda *_a: next(batches),
        )
        first = app._cached_load_yfinance_data_many_tickers(
            ("AAPL", "MSFT"), dates[0], dates[-1]
        )
        assert first.is_empty()
        assert captured == []

        second = app._cached_load_yfinance_data_many_tickers(
            ("AAPL", "MSFT"), dates[0], dates[-1]
        )
        assert second.equals(clean_batch)
        assert len(captured) == 1
    finally:
        app._ACTIVE_PAIR_BATCH_CAPTURE.reset(token)

    # Also test end-to-end in app.main(): corrupt batch errors cleanly then
    # recovers on retry.
    app._cached_load_yfinance_data_many_tickers.clear()
    phase = {"clean": False}
    monkeypatch.setattr(
        app,
        "load_yfinance_data_many_tickers",
        lambda *_a: clean_batch if phase["clean"] else all_corrupt_batch,
    )
    monkeypatch.setattr(
        app,
        "load_yfinance_data_one_ticker",
        lambda ticker, *_a: clean_batch.select(["Date", pl.col(ticker).alias("Close")]),
    )
    monkeypatch.setattr(
        app,
        "_cached_get_top_sp500_companies",
        lambda _n: [("AAPL", 3.0), ("MSFT", 2.0)],
    )
    monkeypatch.setattr(app, "get_full_company_name", lambda t: f"{t} Inc.")
    monkeypatch.setattr(
        app, "_compute_benchmark_comparison", lambda *_a, **_k: (None, None)
    )
    monkeypatch.setattr(app, "display_performance_metrics", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "plot_equity_curve", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "plot_strategy_returns", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_returns_by_month", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_trade_ledger", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_historical_results", lambda *_a, **_k: None)

    config = BacktestConfig(
        ticker=None,
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Buy and Hold",
        auto_select_tickers=True,
        optimise=False,
        walk_forward=False,
        strategy_params={},
    )
    saved_store = InMemoryStrategyStore()
    errors: list[str] = []
    monkeypatch.setattr(app.st, "session_state", {})
    monkeypatch.setattr(app.st, "error", errors.append)
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: (config, True))
    monkeypatch.setattr(app, "_get_strategy_store", lambda: saved_store)

    app.main()
    assert len(errors) == 1
    assert "Buy and Hold optimisation failed" in errors[0]
    assert saved_store.list_recent() == []

    phase["clean"] = True
    app.main()
    assert len(errors) == 1
    assert len(saved_store.list_recent()) == 1
    assert saved_store.list_recent()[0].tickers == "AAPL"


def test_sanitise_many_ticker_result_edge_cases() -> None:
    """Verify _sanitise_many_ticker_result handles bad dates, short frames, ints."""
    assert app._sanitise_many_ticker_result(pl.DataFrame(), ("AAPL",)).is_empty()
    bad_dates = pl.DataFrame({"Date": ["not-a-date"], "AAPL": [100.0]})
    assert app._sanitise_many_ticker_result(bad_dates, ("AAPL",)).is_empty()
    one_row = pl.DataFrame({"Date": [datetime.date(2020, 1, 1)], "AAPL": [100]})
    assert app._sanitise_many_ticker_result(one_row, ()).is_empty()
    # split_idx == 0 uses all rows; integer close > 0 is accepted.
    assert app._sanitise_many_ticker_result(one_row, ("AAPL",)).equals(one_row)
    bad_types = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, 1), datetime.date(2020, 1, 2)],
            "STR": ["a", "b"],
            "NONE": [None, None],
            "ALL_NULL_FLOAT": pl.Series([None, None], dtype=pl.Float64),
        }
    )
    assert app._sanitise_many_ticker_result(
        bad_types, ("STR", "NONE", "ALL_NULL_FLOAT")
    ).is_empty()


def test_sp500_ranking_missing_cik_and_market_cap_is_not_cached_until_complete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ranking missing a constituent without CIK or cap is not cached."""
    html = """
    <table>
      <thead><tr><th>Symbol</th><th>Security</th><th>CIK</th></tr></thead>
      <tbody>
        <tr><td>AAPL</td><td>Apple</td><td>0000320193</td></tr>
        <tr><td>MSFT</td><td>Microsoft</td><td>0000789019</td></tr>
        <tr><td>NVDA</td><td>NVIDIA</td><td>0001045810</td></tr>
        <tr><td>ORPHAN</td><td>Orphan Corp</td><td></td></tr>
      </tbody>
    </table>
    """
    wiki_calls = 0
    include_orphan_cap = {"ready": False}

    class FakeResponse:
        text = html

        def raise_for_status(self) -> None:
            return None

    def fake_get(*_args: Any, **_kwargs: Any) -> FakeResponse:
        nonlocal wiki_calls
        wiki_calls += 1
        return FakeResponse()

    caps = {"AAPL": 3000.0, "MSFT": 2800.0, "NVDA": 2500.0}

    class FakeTicker:
        def __init__(self, symbol: str) -> None:
            cap = (
                1500.0
                if symbol == "ORPHAN" and include_orphan_cap["ready"]
                else caps.get(symbol)
            )
            self.fast_info = {"marketCap": cap}
            self.info: dict[str, Any] = {}

    monkeypatch.setattr("requests.get", fake_get)
    monkeypatch.setattr("yfinance.Ticker", FakeTicker)

    with pytest.raises(ValueError, match="num_companies must be non-negative"):
        app._cached_get_top_sp500_companies(-1)

    # Attempt 1: ORPHAN lacks BOTH its CIK and its market cap (3/4 = 75%
    # coverage passes data.py's 50% threshold, yet ranking is incomplete).
    first = app._cached_get_top_sp500_companies(2)
    assert first == [("AAPL", 3000.0), ("MSFT", 2800.0)]
    assert wiki_calls == 1

    # Attempt 2: incomplete ranking must NOT have been cached, so Wikipedia is
    # re-fetched once ORPHAN's market cap recovers.
    include_orphan_cap["ready"] = True
    second = app._cached_get_top_sp500_companies(0)
    assert [ticker for ticker, _ in second] == ["AAPL", "MSFT", "NVDA", "ORPHAN"]
    assert wiki_calls == 2

    # Attempt 3: complete ranking is now cached (zero extra fetches).
    third = app._cached_get_top_sp500_companies(2)
    assert third == [("AAPL", 3000.0), ("MSFT", 2800.0)]
    assert wiki_calls == 2


def test_cik_clear_and_simulated_24h_ttl_expiry_refresh_candidate_pairs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CIK clear and 24h TTL expiry refresh data.py CIKs automatically."""
    html_initial = """
    <table>
      <thead><tr><th>Symbol</th><th>CIK</th></tr></thead>
      <tbody>
        <tr><td>GOOG</td><td>0001652044</td></tr>
        <tr><td>GOOGL</td><td>0009999999</td></tr>
        <tr><td>AAPL</td><td>0000320193</td></tr>
      </tbody>
    </table>
    """
    html_updated = """
    <table>
      <thead><tr><th>Symbol</th><th>CIK</th></tr></thead>
      <tbody>
        <tr><td>GOOG</td><td>0001652044</td></tr>
        <tr><td>GOOGL</td><td>0001652044</td></tr>
        <tr><td>AAPL</td><td>0000320193</td></tr>
      </tbody>
    </table>
    """
    active_html = {"text": html_initial}
    wiki_calls = 0

    class FakeResponse:
        def __init__(self, text: str) -> None:
            self.text = text

        def raise_for_status(self) -> None:
            return None

    def fake_get(*_args: Any, **_kwargs: Any) -> FakeResponse:
        nonlocal wiki_calls
        wiki_calls += 1
        return FakeResponse(active_html["text"])

    monkeypatch.setattr("requests.get", fake_get)
    monkeypatch.setattr(
        "yfinance.Ticker",
        lambda *_a, **_k: pytest.fail("CIK check must not call Yahoo Finance"),
    )

    top_companies = [("GOOG", 2000.0), ("GOOGL", 1900.0), ("AAPL", 3000.0)]

    # Initially GOOG and GOOGL have distinct CIKs -> pair is kept.
    pairs_initial = optimiser._candidate_pairs(
        top_companies, same_company_check=app._cached_is_same_company
    )
    assert ("GOOG", "GOOGL") in pairs_initial
    assert wiki_calls == 1

    # Case 1: explicit Streamlit CIK cache clear refreshes data.py without
    # calling data.clear_data_caches().
    active_html["text"] = html_updated
    app._cached_get_sp500_company_ciks.clear()
    pairs_after_clear = optimiser._candidate_pairs(
        top_companies, same_company_check=app._cached_is_same_company
    )
    assert ("GOOG", "GOOGL") not in pairs_after_clear
    assert wiki_calls == 2

    # Case 2: simulated 24h TTL expiry on the Streamlit CIK cache refreshes
    # data.py via force_refresh=True without any manual cache clear calls.
    active_html["text"] = html_initial
    mem_cache = _get_streamlit_mem_cache(app._get_sp500_company_ciks_cached_impl)
    assert mem_cache.ttl == app.STATIC_METADATA_CACHE_TTL_SECONDS == 86400
    mem_cache.expire(mem_cache.timer() + app.STATIC_METADATA_CACHE_TTL_SECONDS + 1)

    pairs_after_ttl = optimiser._candidate_pairs(
        top_companies, same_company_check=app._cached_is_same_company
    )
    assert ("GOOG", "GOOGL") in pairs_after_ttl
    assert wiki_calls == 3

    # Expire again after Wikipedia fixes GOOG/GOOGL back to matching CIKs.
    active_html["text"] = html_updated
    mem_cache.expire(mem_cache.timer() + app.STATIC_METADATA_CACHE_TTL_SECONDS + 1)
    pairs_after_second_ttl = optimiser._candidate_pairs(
        top_companies, same_company_check=app._cached_is_same_company
    )
    assert ("GOOG", "GOOGL") not in pairs_after_second_ttl
    assert wiki_calls == 4


def test_slow_name_lookup_race_never_poisons_refreshed_cik_identity_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify slow name lookup never restores stale False after CIK refresh."""
    ciks_state: dict[str, str] = {}
    entered_lookup = threading.Event()
    release_lookup = threading.Event()
    thread_results: list[bool] = []

    def fake_get_ciks(*, force_refresh: bool = False) -> dict[str, str]:
        return dict(ciks_state)

    def slow_full_name(ticker: str) -> str | None:
        if ticker == "GOOG":
            entered_lookup.set()
            release_lookup.wait(timeout=5.0)
            return "Alphabet Class C"
        return "Alphabet Class A"

    monkeypatch.setattr(app, "get_sp500_company_ciks", fake_get_ciks)
    monkeypatch.setattr(app, "get_full_company_name", slow_full_name)

    def worker() -> None:
        thread_results.append(app._cached_is_same_company("GOOG", "GOOGL"))

    worker_thread = threading.Thread(target=worker)
    worker_thread.start()
    assert entered_lookup.wait(timeout=5.0)

    # While worker is blocked on the slow Yahoo name lookup, CIKs refresh.
    ciks_state.update({"GOOG": "0001652044", "GOOGL": "0001652044"})
    app._cached_get_sp500_company_ciks.clear()

    # Release worker so its stale mismatched-name check finishes with False.
    release_lookup.set()
    worker_thread.join(timeout=5.0)
    assert thread_results == [False]

    # Subsequent checks read CIKs directly and must return True (not stale False).
    assert app._cached_is_same_company("GOOG", "GOOGL") is True
    assert app._cached_is_same_company("GOOG", "GOOG") is True
    assert app._cached_is_same_company("", "GOOG") is False


def test_missing_cik_failing_name_lookups_are_linear_per_run_and_retry_next_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 20 tickers across 190 pairs trigger 1 CIK and 20 name calls per run."""
    tickers = [f"T{i:02d}" for i in range(20)]
    top_companies = [(ticker, float(1000 - i)) for i, ticker in enumerate(tickers)]
    cik_calls = 0
    ciks_ready = {"flag": False}
    name_lookup_calls: list[str] = []
    should_fail = {"flag": True}

    def fake_get_sp500_company_ciks(*, force_refresh: bool = False) -> dict[str, str]:
        nonlocal cik_calls
        cik_calls += 1
        if not ciks_ready["flag"]:
            return {}
        return {
            ticker: "0000000001" if ticker in ("T00", "T01") else f"{i + 2:010d}"
            for i, ticker in enumerate(tickers)
        }

    def fake_get_full_company_name(ticker: str) -> str | None:
        name_lookup_calls.append(ticker)
        if should_fail["flag"]:
            return None
        if ticker in ("T00", "T01"):
            return "Shared Corp"
        return f"{ticker} Holdings"

    monkeypatch.setattr(app, "get_sp500_company_ciks", fake_get_sp500_company_ciks)
    monkeypatch.setattr(app, "get_full_company_name", fake_get_full_company_name)

    # Run 1 inside a selection scope: 190 candidate pairs trigger only 1 CIK
    # fetch and 20 name lookups (nested scope reuses the active scope).
    with app._failed_company_lookup_scope(), app._failed_company_lookup_scope():
        pairs_run_1 = optimiser._candidate_pairs(
            top_companies, same_company_check=app._cached_is_same_company
        )
    assert len(pairs_run_1) == 190
    assert cik_calls == 1
    assert len(name_lookup_calls) == 20
    assert set(name_lookup_calls) == set(tickers)

    # Run 2 starts a fresh scope and retries both CIK fetch (once) and all 20
    # tickers cleanly without caching the prior empty CIK response.
    should_fail["flag"] = False
    with app._failed_company_lookup_scope():
        pairs_run_2 = optimiser._candidate_pairs(
            top_companies, same_company_check=app._cached_is_same_company
        )
    assert cik_calls == 2
    assert len(name_lookup_calls) == 40
    assert ("T00", "T01") not in pairs_run_2
    assert len(pairs_run_2) == 189

    # Explicit clear inside an active scope resets failed-CIK memoisation so
    # subsequent lookups in the same scope refetch and recover.
    with app._failed_company_lookup_scope():
        assert app._cached_get_sp500_company_ciks() == {}
        assert app._cached_get_sp500_company_ciks() == {}
        assert cik_calls == 3

        ciks_ready["flag"] = True
        app._cached_get_sp500_company_ciks.clear()
        pairs_run_3 = optimiser._candidate_pairs(
            top_companies, same_company_check=app._cached_is_same_company
        )
    assert cik_calls == 4
    assert len(name_lookup_calls) == 40
    assert ("T00", "T01") not in pairs_run_3
    assert len(pairs_run_3) == 189

    # Outside a selection scope, blank or failing lookups return None / {} and
    # retry cleanly without global caching.
    ciks_ready["flag"] = False
    app._cached_get_sp500_company_ciks.clear()
    assert app._cached_get_sp500_company_ciks() == {}
    assert app._cached_get_sp500_company_ciks() == {}
    assert cik_calls == 6

    should_fail["flag"] = True
    assert app._lookup_company_name_for_identity("   ") is None
    assert app._lookup_company_name_for_identity("UNRESOLVED") is None


def test_prepare_pairs_auto_select_reuses_valid_batch_and_falls_back_on_corrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify valid pair batch avoids two-ticker refetch while corrupt refetches."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(20)]
    valid_batch = pl.DataFrame(
        {
            "Date": dates,
            "AAA": [100.0 + i * 0.5 for i in range(20)],
            "BBB": [200.0 + i * 1.0 for i in range(20)],
        }
    )
    corrupt_batch = valid_batch.with_columns(
        pl.when(pl.int_range(pl.len()) == 19)
        .then(0.0)
        .otherwise(pl.col("AAA"))
        .alias("AAA")
    )
    two_ticker_calls = 0

    def fake_load_two(
        t1: str, t2: str, _s: datetime.date, _e: datetime.date
    ) -> pl.DataFrame:
        nonlocal two_ticker_calls
        two_ticker_calls += 1
        return valid_batch.select(
            ["Date", pl.col(t1).alias("Close_1"), pl.col(t2).alias("Close_2")]
        )

    def fake_opt_pairs(*_args: Any, **kwargs: Any):
        load_many = kwargs["load_many_tickers"]
        load_many(("AAA", "BBB"), dates[0], dates[-1])
        return (
            ("AAA", "BBB"),
            {"window": 5, "entry_z_score": 1.5, "exit_z_score": 0.5},
            {},
        )

    monkeypatch.setattr(
        app,
        "_cached_get_top_sp500_companies",
        lambda _n: [("AAA", 2.0), ("BBB", 1.0)],
    )
    monkeypatch.setattr(app, "optimise_pairs_trading_tickers", fake_opt_pairs)
    monkeypatch.setattr(app, "load_yfinance_data_two_tickers", fake_load_two)
    monkeypatch.setattr(app, "_display_cointegration_result", lambda *_a, **_k: None)

    # 1. Valid batch is captured and reused without calling load_two_tickers.
    monkeypatch.setattr(app, "load_yfinance_data_many_tickers", lambda *_a: valid_batch)
    data_valid, display_valid, _ = app.prepare_pairs_trading_strategy_with_optimisation(
        dates[0],
        dates[-1],
        {"window": 5, "entry_z_score": 1.5, "exit_z_score": 0.5},
        optimise=False,
    )
    assert display_valid == "AAA vs. BBB"
    assert not data_valid.is_empty()
    assert two_ticker_calls == 0

    # 2. Corrupt batch is NOT captured, so pair prep downloads clean pair data.
    app._cached_load_yfinance_data_many_tickers.clear()
    monkeypatch.setattr(
        app, "load_yfinance_data_many_tickers", lambda *_a: corrupt_batch
    )
    data_fallback, display_fallback, _ = (
        app.prepare_pairs_trading_strategy_with_optimisation(
            dates[0],
            dates[-1],
            {"window": 5, "entry_z_score": 1.5, "exit_z_score": 0.5},
            optimise=False,
        )
    )
    assert display_fallback == "AAA vs. BBB"
    assert not data_fallback.is_empty()
    assert two_ticker_calls == 1


def test_failed_sp500_ranking_preserves_cik_cache_and_validates_num_companies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify failed ranking keeps 24h CIK cache and validates num_companies."""
    html_initial = """
    <table>
      <thead><tr><th>Symbol</th><th>CIK</th></tr></thead>
      <tbody>
        <tr><td>AAPL</td><td>0000320193</td></tr>
        <tr><td>MSFT</td><td>0000789019</td></tr>
        <tr><td>NVDA</td><td>0001045810</td></tr>
      </tbody>
    </table>
    """
    html_updated = """
    <table>
      <thead><tr><th>Symbol</th><th>CIK</th></tr></thead>
      <tbody>
        <tr><td>AAPL</td><td>0000320193</td></tr>
        <tr><td>MSFT</td><td>0000789019</td></tr>
        <tr><td>GOOG</td><td>0001652044</td></tr>
      </tbody>
    </table>
    """
    state: dict[str, Any] = {
        "html": html_initial,
        "fail_wiki": False,
        "caps": {"AAPL": 3000.0, "MSFT": 2800.0, "GOOG": 2500.0},
    }
    wiki_calls = 0

    class FakeResponse:
        def __init__(self, text: str) -> None:
            self.text = text

        def raise_for_status(self) -> None:
            return None

    def fake_get(*_args: Any, **_kwargs: Any) -> FakeResponse:
        nonlocal wiki_calls
        wiki_calls += 1
        if state["fail_wiki"]:
            raise RuntimeError("Wikipedia unavailable")
        return FakeResponse(state["html"])

    class FakeTicker:
        def __init__(self, symbol: str) -> None:
            self.fast_info = {"marketCap": state["caps"].get(symbol)}
            self.info: dict[str, Any] = {}

    monkeypatch.setattr("requests.get", fake_get)
    monkeypatch.setattr("yfinance.Ticker", FakeTicker)

    # 1. Populate the valid 24h CIK cache.
    initial_ciks = app._cached_get_sp500_company_ciks()
    assert initial_ciks == {
        "AAPL": "0000320193",
        "MSFT": "0000789019",
        "NVDA": "0001045810",
    }
    assert wiki_calls == 1

    # 2. A failed S&P 500 ranking fetch must NOT evict the valid 24h CIK cache.
    state["fail_wiki"] = True
    with pytest.raises(RuntimeError, match="Wikipedia unavailable"):
        app._cached_get_top_sp500_companies(2)
    assert wiki_calls == 2
    assert app._cached_get_sp500_company_ciks() == initial_ciks
    assert wiki_calls == 2

    # 3. Once ranking succeeds, the Streamlit CIK cache is cleared so updated
    # constituents are picked up on the next CIK read, and requesting more
    # companies than available raises RuntimeError.
    state["fail_wiki"] = False
    state["html"] = html_updated
    state["caps"] = {"AAPL": 3000.0, "MSFT": 2800.0}
    with pytest.raises(RuntimeError, match="fewer than requested 3"):
        app._cached_get_top_sp500_companies(3)
    assert wiki_calls == 3

    # Complete ranking caches all 3 companies, refreshes CIKs, and still
    # rejects requests exceeding the cached universe size.
    state["caps"] = {"AAPL": 3000.0, "MSFT": 2800.0, "GOOG": 2500.0}
    top_two = app._cached_get_top_sp500_companies(2)
    assert top_two == [("AAPL", 3000.0), ("MSFT", 2800.0)]
    assert wiki_calls == 4

    with pytest.raises(RuntimeError, match="fewer than requested 5"):
        app._cached_get_top_sp500_companies(5)
    assert wiki_calls == 4

    refreshed_ciks = app._cached_get_sp500_company_ciks()
    assert refreshed_ciks == {
        "AAPL": "0000320193",
        "MSFT": "0000789019",
        "GOOG": "0001652044",
    }
    assert wiki_calls == 5


def test_targeted_cache_clear_normalises_ticker_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify targeted .clear(...) normalises ticker arguments before eviction."""
    name_calls = 0

    def fake_full_name(ticker: str) -> str:
        nonlocal name_calls
        name_calls += 1
        return f"{ticker} Inc."

    monkeypatch.setattr(app, "get_full_company_name", fake_full_name)

    assert app._cached_get_full_company_name(" aapl ") == "AAPL Inc."
    assert app._cached_get_full_company_name("AAPL") == "AAPL Inc."
    assert name_calls == 1

    # Positional targeted clear with unnormalised ticker evicts the entry.
    app._cached_get_full_company_name.clear(" aapl ")
    assert app._cached_get_full_company_name(" aapl ") == "AAPL Inc."
    assert name_calls == 2

    # Keyword targeted clear with unnormalised ticker evicts the entry.
    app._cached_get_full_company_name.clear(ticker=" aapl ")
    assert app._cached_get_full_company_name("AAPL") == "AAPL Inc."
    assert name_calls == 3

    # Zero-arg clear still evicts all entries.
    app._cached_get_full_company_name.clear()
    assert app._cached_get_full_company_name("AAPL") == "AAPL Inc."
    assert name_calls == 4

    # Same normalisation checks for _cached_load_yfinance_data_many_tickers.
    dates = [datetime.date(2020, 1, 1), datetime.date(2020, 1, 2)]
    batch = pl.DataFrame(
        {"Date": dates, "AAPL": [100.0, 101.0], "MSFT": [200.0, 202.0]}
    )
    many_calls = 0

    def fake_load_many(
        _tickers: Any, _s: datetime.date, _e: datetime.date
    ) -> pl.DataFrame:
        nonlocal many_calls
        many_calls += 1
        return batch

    monkeypatch.setattr(app, "load_yfinance_data_many_tickers", fake_load_many)

    assert app._cached_load_yfinance_data_many_tickers(
        [" aapl ", "MSFT", "AAPL"], dates[0], dates[-1]
    ).equals(batch)
    assert app._cached_load_yfinance_data_many_tickers(
        ("AAPL", "MSFT"), dates[0], dates[-1]
    ).equals(batch)
    assert many_calls == 1

    app._cached_load_yfinance_data_many_tickers.clear(
        [" aapl ", "MSFT"], dates[0], dates[-1]
    )
    assert app._cached_load_yfinance_data_many_tickers(
        ("AAPL", "MSFT"), dates[0], dates[-1]
    ).equals(batch)
    assert many_calls == 2

    app._cached_load_yfinance_data_many_tickers.clear(
        tickers=[" aapl ", "msft"], start_date=dates[0], end_date=dates[-1]
    )
    assert app._cached_load_yfinance_data_many_tickers(
        ("AAPL", "MSFT"), dates[0], dates[-1]
    ).equals(batch)
    assert many_calls == 3

    app._cached_load_yfinance_data_many_tickers.clear()
    assert app._cached_load_yfinance_data_many_tickers(
        ("AAPL", "MSFT"), dates[0], dates[-1]
    ).equals(batch)
    assert many_calls == 4


def test_clear_full_company_name_cache_resets_scoped_failed_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify targeted and zero-arg clears reset scoped failed company names."""
    should_fail = True
    calls: list[str] = []

    def fake_full_name(ticker: str) -> str | None:
        calls.append(ticker)
        return None if should_fail else f"{ticker} Inc."

    monkeypatch.setattr(app, "get_full_company_name", fake_full_name)

    with app._failed_company_lookup_scope() as scope:
        assert app._lookup_company_name_for_identity("AAA") is None
        assert app._lookup_company_name_for_identity("BBB") is None
        assert app._lookup_company_name_for_identity("AAA") is None
        assert calls == ["AAA", "BBB"]
        assert scope.failed_names == {"AAA", "BBB"}

        should_fail = False
        app._cached_get_full_company_name.clear(" aaa ")
        assert scope.failed_names == {"BBB"}
        assert app._lookup_company_name_for_identity("AAA") == "AAA Inc."
        assert app._lookup_company_name_for_identity("BBB") is None
        assert calls == ["AAA", "BBB", "AAA"]

        app._cached_get_full_company_name.clear(ticker=" bbb ")
        assert scope.failed_names == set()
        assert app._lookup_company_name_for_identity("BBB") == "BBB Inc."
        assert calls == ["AAA", "BBB", "AAA", "BBB"]

        should_fail = True
        assert app._lookup_company_name_for_identity("CCC") is None
        assert app._lookup_company_name_for_identity("DDD") is None
        assert scope.failed_names == {"CCC", "DDD"}

        should_fail = False
        app._cached_get_full_company_name.clear()
        assert scope.failed_names == set()
        assert app._lookup_company_name_for_identity("CCC") == "CCC Inc."
        assert app._lookup_company_name_for_identity("DDD") == "DDD Inc."
        assert calls == ["AAA", "BBB", "AAA", "BBB", "CCC", "DDD", "CCC", "DDD"]


def test_configurable_benchmark_ticker_normalisation_and_cache_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify custom benchmark tickers normalise and cache independently."""
    dates = [datetime.date(2023, 1, 2) + datetime.timedelta(days=i) for i in range(6)]
    backtest_data = pl.DataFrame(
        {"Date": dates, "Close": [100.0, 102.0, 101.0, 104.0, 106.0, 108.0]}
    )
    results = pl.DataFrame(
        {
            "Date": dates,
            "strategy_returns": [0.0, 0.02, -0.01, 0.03, 0.02, 0.01],
        }
    )

    benchmark_frames = {
        "SPY": pl.DataFrame(
            {"Date": dates, "Close": [400.0, 404.0, 402.0, 408.0, 412.0, 416.0]}
        ),
        "QQQ": pl.DataFrame(
            {"Date": dates, "Close": [300.0, 309.0, 303.0, 315.0, 321.0, 330.0]}
        ),
    }
    download_calls: list[tuple[str, datetime.date, datetime.date]] = []

    def fake_load_one(
        ticker: str, start: datetime.date, end: datetime.date
    ) -> pl.DataFrame:
        download_calls.append((ticker, start, end))
        return benchmark_frames.get(ticker, pl.DataFrame())

    monkeypatch.setattr(app, "load_yfinance_data_one_ticker", fake_load_one)

    # Normalisation: " qqq " and "QQQ" hit the same cache entry and stay isolated
    # from "SPY".
    qqq_metrics_1, qqq_warn_1 = app._compute_benchmark_comparison(
        results, backtest_data, benchmark_ticker=" qqq "
    )
    qqq_metrics_2, qqq_warn_2 = app._compute_benchmark_comparison(
        results, backtest_data, benchmark_ticker="QQQ"
    )
    spy_metrics, spy_warn = app._compute_benchmark_comparison(
        results, backtest_data, benchmark_ticker="   "
    )

    assert qqq_warn_1 is None
    assert qqq_warn_2 is None
    assert spy_warn is None
    assert qqq_metrics_1 is not None
    assert qqq_metrics_2 is not None
    assert spy_metrics is not None
    assert qqq_metrics_1["Benchmark Total Return"] == pytest.approx(0.10)
    assert qqq_metrics_2["Benchmark Total Return"] == pytest.approx(0.10)
    assert spy_metrics["Benchmark Total Return"] == pytest.approx(0.04)
    assert download_calls == [
        ("QQQ", dates[0], dates[-1]),
        ("SPY", dates[0], dates[-1]),
    ]

    # Distinct benchmark tickers produce distinct config keys.
    cfg_spy = BacktestConfig(
        ticker="AAPL",
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Buy and Hold",
        auto_select_tickers=False,
        optimise=False,
        walk_forward=False,
        strategy_params={},
        benchmark_ticker="SPY",
    )
    cfg_qqq = BacktestConfig(
        ticker="AAPL",
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Buy and Hold",
        auto_select_tickers=False,
        optimise=False,
        walk_forward=False,
        strategy_params={},
        benchmark_ticker=" qqq ",
    )
    assert app._build_config_key(cfg_spy) != app._build_config_key(cfg_qqq)

    # Render passes the custom ticker label to display_benchmark_metrics.
    rendered_labels: list[str] = []
    monkeypatch.setattr(
        app,
        "display_benchmark_metrics",
        lambda _metrics, ticker: rendered_labels.append(ticker),
    )
    app._render_benchmark_comparison(qqq_metrics_1, None, benchmark_ticker="QQQ")
    assert rendered_labels == ["QQQ"]


def test_app_main_renders_analytics_overlay_drawdown_heatmap_dsr_csv_and_replays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify full analytics pipeline renders and replays cleanly from bundle."""
    n_rows = 90
    dates = [
        datetime.date(2023, 1, 2) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    # Oscillating upward price series so MA crossover generates closed trades.
    closes = [100.0 + 0.4 * i + 6.0 * math.sin(i / 4.0) for i in range(n_rows)]
    spy_closes = [400.0 + 0.5 * i for i in range(n_rows)]
    qqq_closes = [300.0 + 0.9 * i for i in range(n_rows)]
    asset_df = pl.DataFrame({"Date": dates, "Close": closes})
    bench_map = {
        "AAPL": asset_df,
        "SPY": pl.DataFrame({"Date": dates, "Close": spy_closes}),
        "QQQ": pl.DataFrame({"Date": dates, "Close": qqq_closes}),
    }

    load_calls: list[str] = []

    def fake_load_one(
        ticker: str, start: datetime.date, end: datetime.date
    ) -> pl.DataFrame:
        load_calls.append(ticker)
        frame = bench_map[ticker]
        return frame.filter((pl.col("Date") >= start) & (pl.col("Date") <= end))

    config = BacktestConfig(
        ticker="AAPL",
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Moving Average Crossover",
        auto_select_tickers=False,
        optimise=True,
        walk_forward=False,
        strategy_params={"short_window": [3, 5], "long_window": [10, 15]},
        initial_capital=50_000.0,
        transaction_cost_bps=5.0,
        slippage_bps=2.0,
        benchmark_ticker="QQQ",
    )
    # Second rerun is unsubmitted -> must replay entirely from cached bundle.
    sidebar_calls = iter([(config, True), (config, False)])

    fake_session_state: dict[str, Any] = {}
    saved_store = InMemoryStrategyStore()
    displayed_trade_analytics: list[dict[str, float]] = []
    displayed_benchmarks: list[tuple[dict[str, float], str]] = []
    equity_curve_calls: list[dict[str, Any]] = []
    plotly_figs: list[Any] = []
    download_calls: list[dict[str, Any]] = []
    metrics_recorded: dict[str, str] = {}

    class _FakeMetricCol:
        def metric(self, label: str, value: str) -> None:
            metrics_recorded[label] = value

        def download_button(self, **kwargs: Any) -> bool:
            download_calls.append(kwargs)
            return False

    monkeypatch.setattr(app.st, "session_state", fake_session_state)
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: next(sidebar_calls))
    monkeypatch.setattr(app, "load_yfinance_data_one_ticker", fake_load_one)
    monkeypatch.setattr(app, "get_full_company_name", lambda t: f"{t} Corp.")
    monkeypatch.setattr(app, "_get_strategy_store", lambda: saved_store)
    monkeypatch.setattr(app, "display_performance_metrics", lambda *_a, **_k: None)
    monkeypatch.setattr(
        app,
        "display_trade_analytics",
        lambda stats: displayed_trade_analytics.append(dict(stats)),
    )
    monkeypatch.setattr(
        app,
        "display_benchmark_metrics",
        lambda m, ticker: displayed_benchmarks.append((dict(m), ticker)),
    )
    monkeypatch.setattr(
        app,
        "plot_equity_curve",
        lambda results, ticker_display, company_display, **kwargs: (
            equity_curve_calls.append(
                {
                    "rows": results.height,
                    "ticker": ticker_display,
                    "company": company_display,
                    **kwargs,
                }
            )
        ),
    )
    monkeypatch.setattr(app, "plot_strategy_returns", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_returns_by_month", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_trade_ledger", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_historical_results", lambda *_a, **_k: None)
    monkeypatch.setattr(app.st, "plotly_chart", plotly_figs.append)
    monkeypatch.setattr(
        app.st, "columns", lambda n: [_FakeMetricCol() for _ in range(n)]
    )

    # Run 1: fresh submitted run.
    app.main()

    bundle = fake_session_state["cached_backtest_bundle"]
    assert bundle["benchmark_ticker"] == "QQQ"
    assert isinstance(bundle["benchmark_data"], pl.DataFrame)
    assert not bundle["benchmark_data"].is_empty()
    assert isinstance(bundle["trade_analytics"], dict)
    assert "Closed Trades" in bundle["trade_analytics"]
    assert isinstance(bundle["grid_results"], list)
    assert len(bundle["grid_results"]) == 4
    assert bundle["deflated_sharpe"] is not None

    assert len(displayed_trade_analytics) == 1
    assert displayed_benchmarks[0][1] == "QQQ"
    assert equity_curve_calls[0]["benchmark_ticker"] == "QQQ"
    assert equity_curve_calls[0]["benchmark_data"] is bundle["benchmark_data"]
    assert equity_curve_calls[0]["initial_capital"] == 50_000.0

    # Two plotly charts rendered directly by app.main: underwater drawdown + heatmap.
    assert len(plotly_figs) == 2
    fig_titles = [fig.to_dict()["layout"]["title"]["text"] for fig in plotly_figs]
    assert any("Underwater Drawdown (AAPL)" in title for title in fig_titles)
    assert any(
        "Parameter Sensitivity Heatmap (Sharpe Ratio)" in title for title in fig_titles
    )
    assert "Deflated Sharpe Ratio" in metrics_recorded
    assert metrics_recorded["Evaluated Parameter Trials"] == "4"

    # CSV exports produce valid UTF-8 CSV bytes for results and trade ledger.
    exports_by_name = {call["file_name"]: call for call in download_calls}
    assert set(exports_by_name.keys()) == {"backtest_results.csv", "trade_ledger.csv"}
    results_bytes = exports_by_name["backtest_results.csv"]["data"]
    ledger_bytes = exports_by_name["trade_ledger.csv"]["data"]
    assert isinstance(results_bytes, bytes)
    assert isinstance(ledger_bytes, bytes)
    parsed_results = pl.read_csv(results_bytes)
    assert parsed_results.height == bundle["results"].height
    assert "equity_curve" in parsed_results.columns
    parsed_ledger = pl.read_csv(ledger_bytes)
    assert "Action" in parsed_ledger.columns

    # Run 2: unsubmitted rerun must replay from cached bundle without re-running
    # optimisation or re-downloading market data.
    calls_after_run_1 = list(load_calls)
    monkeypatch.setattr(
        app,
        "_execute_active_config",
        lambda *_a, **_k: pytest.fail("Replay must not re-execute active config"),
    )
    app.main()

    assert load_calls == calls_after_run_1
    assert len(displayed_trade_analytics) == 2
    assert len(displayed_benchmarks) == 2
    assert displayed_benchmarks[1][1] == "QQQ"
    assert len(equity_curve_calls) == 2
    assert len(plotly_figs) == 4
    assert len(download_calls) == 4

    # Edge cases: empty results export is a no-op; missing ledger columns only
    # renders the backtest_results.csv button; NaN DSR renders as N/A.
    download_calls.clear()
    app._render_csv_exports(pl.DataFrame())
    assert download_calls == []

    app._render_csv_exports(
        pl.DataFrame({"Date": [dates[0]], "equity_curve": [10_000.0]})
    )
    assert [call["file_name"] for call in download_calls] == ["backtest_results.csv"]

    metrics_recorded.clear()
    app._render_parameter_sensitivity_diagnostics(
        [
            {"window": 10, "std_dev": 2.0, "Sharpe Ratio": 0.5, "Total Return": 0.1},
            {"window": 20, "std_dev": 2.0, "Sharpe Ratio": 0.8, "Total Return": 0.2},
        ],
        float("nan"),
        "Mean Reversion",
        {"window": 20, "std_dev": 2.0},
    )
    assert metrics_recorded["Deflated Sharpe Ratio"] == "N/A"
    assert metrics_recorded["Evaluated Parameter Trials"] == "2"


def test_compute_deflated_sharpe_invalidates_bankrupt_non_negative_mean() -> None:
    """Verify bankrupt runs with non-negative excess mean yield NaN DSR."""
    grid_results = [
        {
            "short_window": 3,
            "long_window": 10,
            "Sharpe Ratio": 0.5,
            "Total Return": 0.1,
        },
        {
            "short_window": 3,
            "long_window": 15,
            "Sharpe Ratio": 0.8,
            "Total Return": 0.2,
        },
        {
            "short_window": 5,
            "long_window": 10,
            "Sharpe Ratio": 1.1,
            "Total Return": 0.3,
        },
        {
            "short_window": 5,
            "long_window": 15,
            "Sharpe Ratio": 1.4,
            "Total Return": 0.4,
        },
    ]
    windfall_then_wipeout = pl.DataFrame(
        {
            "strategy_returns": [0.0, 5.0, -1.0, 0.0, 0.0, 0.0],
            "cumulative_returns": [1.0, 6.0, 0.0, 0.0, 0.0, 0.0],
        }
    )
    dsr = app._compute_deflated_sharpe_from_results(
        windfall_then_wipeout,
        grid_results,
        include_initial_period=False,
    )
    assert dsr is not None
    assert math.isnan(dsr)

    # A bankrupt run with a negative finite excess mean still produces a valid
    # low DSR probability rather than NaN.
    negative_bankrupt = pl.DataFrame(
        {
            "strategy_returns": [0.0, -0.5, -1.0, 0.0, 0.0, 0.0],
            "cumulative_returns": [1.0, 0.5, 0.0, 0.0, 0.0, 0.0],
        }
    )
    dsr_neg = app._compute_deflated_sharpe_from_results(
        negative_bankrupt,
        grid_results,
        include_initial_period=False,
    )
    assert dsr_neg is not None
    assert math.isfinite(dsr_neg)
    assert 0.0 <= dsr_neg < 0.5


def test_include_open_validation_and_cache_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify include_open frame validation and separate cache entries."""
    dates = [datetime.date(2023, 1, 2) + datetime.timedelta(days=i) for i in range(4)]
    close_only = pl.DataFrame({"Date": dates, "Close": [100.0, 101.0, 102.0, 103.0]})
    with_open = pl.DataFrame(
        {
            "Date": dates,
            "Open": [99.5, 100.5, 101.5, 102.5],
            "Close": [100.0, 101.0, 102.0, 103.0],
        }
    )
    bad_open = pl.DataFrame(
        {
            "Date": dates,
            "Open": [99.5, 0.0, 101.5, 102.5],
            "Close": [100.0, 101.0, 102.0, 103.0],
        }
    )
    assert app._has_valid_one_ticker_frame(close_only) is True
    assert app._has_valid_one_ticker_frame(close_only, include_open=True) is False
    assert app._has_valid_one_ticker_frame(bad_open, include_open=True) is False
    assert app._has_valid_one_ticker_frame(with_open, include_open=True) is True

    pair_close = pl.DataFrame(
        {
            "Date": dates,
            "Close_1": [100.0, 101.0, 102.0, 103.0],
            "Close_2": [200.0, 201.0, 202.0, 203.0],
        }
    )
    pair_open = pl.DataFrame(
        {
            "Date": dates,
            "Open_1": [99.0, 100.0, 101.0, 102.0],
            "Open_2": [199.0, 200.0, 201.0, 202.0],
            "Close_1": [100.0, 101.0, 102.0, 103.0],
            "Close_2": [200.0, 201.0, 202.0, 203.0],
        }
    )
    assert app._has_valid_two_ticker_frame(pair_close, include_open=True) is False
    assert app._has_valid_two_ticker_frame(pair_open, include_open=True) is True

    one_calls: list[bool] = []

    def fake_one(
        _ticker: str,
        _start: datetime.date,
        _end: datetime.date,
        *,
        include_open: bool = False,
    ) -> pl.DataFrame:
        one_calls.append(include_open)
        return with_open if include_open else close_only

    monkeypatch.setattr(app, "load_yfinance_data_one_ticker", fake_one)
    assert app._cached_load_yfinance_data_one_ticker(
        "AAPL", dates[0], dates[-1]
    ).equals(close_only)
    assert app._cached_load_yfinance_data_one_ticker(
        "AAPL", dates[0], dates[-1], include_open=True
    ).equals(with_open)
    assert one_calls == [False, True]

    # Targeted clear with include_open=True evicts only the open entry.
    app._cached_load_yfinance_data_one_ticker.clear(
        "AAPL", dates[0], dates[-1], include_open=True
    )
    app._cached_load_yfinance_data_one_ticker("AAPL", dates[0], dates[-1])
    app._cached_load_yfinance_data_one_ticker(
        "AAPL", dates[0], dates[-1], include_open=True
    )
    assert one_calls == [False, True, True]


def test_config_save_keys_and_strategy_record_persist_new_controls() -> None:
    """Verify config key, save key, and StrategyRecord distinguish new controls."""
    dates = [datetime.date(2023, 1, 2), datetime.date(2023, 1, 3)]
    frame = pl.DataFrame(
        {"Date": dates, "Open": [100.0, 101.0], "Close": [101.0, 102.0]}
    )
    base_cfg = BacktestConfig(
        ticker="AAPL",
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Mean Reversion",
        auto_select_tickers=False,
        optimise=True,
        walk_forward=False,
        strategy_params={"window": [5, 10], "std_dev": [1.0, 2.0]},
    )
    base_key = app._build_config_key(base_cfg)
    assert (
        app._build_config_key(
            dataclasses.replace(base_cfg, execution_price="next_open")
        )
        != base_key
    )
    assert (
        app._build_config_key(
            dataclasses.replace(base_cfg, optimisation_metric="Sortino Ratio")
        )
        != base_key
    )
    assert (
        app._build_config_key(dataclasses.replace(base_cfg, min_trades=3)) != base_key
    )

    metrics = {"Total Return": 0.1, "Sharpe Ratio": 1.2, "Max Drawdown": -0.05}
    default_record = app._build_app_strategy_record(
        "Mean Reversion",
        {"window": 10, "std_dev": 1.5},
        metrics,
        "AAPL",
        frame,
        optimise=True,
        walk_forward=False,
        auto_select_tickers=False,
    )
    assert "execution_price" not in default_record.parameters
    assert "optimisation_metric" not in default_record.parameters
    assert "min_trades" not in default_record.parameters

    custom_record = app._build_app_strategy_record(
        "Mean Reversion",
        {"window": 10, "std_dev": 1.5},
        metrics,
        "AAPL",
        frame,
        optimise=True,
        walk_forward=False,
        auto_select_tickers=False,
        execution_price="next_open",
        optimisation_metric="Calmar Ratio",
        min_trades=4,
    )
    assert custom_record.parameters["execution_price"] == "next_open"
    assert custom_record.parameters["optimisation_metric"] == "Calmar Ratio"
    assert custom_record.parameters["min_trades"] == 4


def test_app_main_wires_next_open_metric_min_trades_heatmap_and_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify app.main threads next_open, objective, min_trades, and heatmap."""
    n_rows = 90
    dates = [
        datetime.date(2023, 1, 2) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    closes = [100.0 + 0.35 * i + 7.0 * math.sin(i / 4.0) for i in range(n_rows)]
    opens = [closes[0]] + [
        closes[i - 1] * (1.0 + 0.005 * math.cos(i)) for i in range(1, n_rows)
    ]
    asset_ohlc = pl.DataFrame({"Date": dates, "Open": opens, "Close": closes})
    spy_df = pl.DataFrame(
        {"Date": dates, "Close": [400.0 + 0.5 * i for i in range(n_rows)]}
    )

    load_calls: list[tuple[str, bool]] = []

    def fake_load_one(
        ticker: str,
        start: datetime.date,
        end: datetime.date,
        *,
        include_open: bool = False,
    ) -> pl.DataFrame:
        load_calls.append((ticker, include_open))
        source = asset_ohlc if ticker == "AAPL" else spy_df
        return source.filter((pl.col("Date") >= start) & (pl.col("Date") <= end))

    config = BacktestConfig(
        ticker="AAPL",
        start_date=dates[0],
        end_date=dates[-1],
        strategy_type="Mean Reversion",
        auto_select_tickers=False,
        optimise=True,
        walk_forward=False,
        strategy_params={"window": [5, 10], "std_dev": [0.8, 1.2]},
        initial_capital=100_000.0,
        transaction_cost_bps=5.0,
        slippage_bps=2.0,
        execution_price="next_open",
        optimisation_metric="Sortino Ratio",
        min_trades=2,
    )
    sidebar_calls = iter([(config, True), (config, False)])
    fake_session_state: dict[str, Any] = {}
    saved_store = InMemoryStrategyStore()
    plotly_figs: list[Any] = []

    class _FakeCol:
        def metric(self, *_a: Any, **_k: Any) -> None:
            return None

        def download_button(self, *_a: Any, **_k: Any) -> bool:
            return False

    monkeypatch.setattr(app.st, "session_state", fake_session_state)
    monkeypatch.setattr(app, "get_sidebar_inputs", lambda: next(sidebar_calls))
    monkeypatch.setattr(app, "load_yfinance_data_one_ticker", fake_load_one)
    monkeypatch.setattr(app, "get_full_company_name", lambda t: f"{t} Corp.")
    monkeypatch.setattr(app, "_get_strategy_store", lambda: saved_store)
    monkeypatch.setattr(app, "display_performance_metrics", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_trade_analytics", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_benchmark_metrics", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "plot_equity_curve", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "plot_strategy_returns", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_returns_by_month", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_trade_ledger", lambda *_a, **_k: None)
    monkeypatch.setattr(app, "display_historical_results", lambda *_a, **_k: None)
    monkeypatch.setattr(app.st, "plotly_chart", plotly_figs.append)
    monkeypatch.setattr(app.st, "columns", lambda n: [_FakeCol() for _ in range(n)])

    app.main()

    assert ("AAPL", True) in load_calls
    assert ("SPY", False) in load_calls
    bundle = fake_session_state["cached_backtest_bundle"]
    assert bundle["optimisation_metric"] == "Sortino Ratio"
    assert "execution_fill_price" in bundle["results"].columns

    # Heatmap renders Sortino Ratio cleanly (without treating Trade Events as a param).
    fig_dicts = [fig.to_dict() for fig in plotly_figs]
    heatmap_figs = [
        d
        for d in fig_dicts
        if "Parameter Sensitivity Heatmap" in d["layout"]["title"]["text"]
    ]
    assert len(heatmap_figs) == 1
    assert "Sortino Ratio" in heatmap_figs[0]["layout"]["title"]["text"]
    assert heatmap_figs[0]["layout"]["xaxis"]["title"]["text"] == "Window"
    assert heatmap_figs[0]["layout"]["yaxis"]["title"]["text"] == "Standard Deviation"

    # Saved record persists non-default execution, metric, and min_trades.
    saved = saved_store.list_recent()
    assert len(saved) == 1
    assert saved[0].parameters["execution_price"] == "next_open"
    assert saved[0].parameters["optimisation_metric"] == "Sortino Ratio"
    assert saved[0].parameters["min_trades"] == 2

    # Replay preserves Sortino Ratio heatmap without re-executing.
    monkeypatch.setattr(
        app,
        "_execute_active_config",
        lambda *_a, **_k: pytest.fail("Replay must not re-execute active config"),
    )
    app.main()
    replayed_heatmaps = [
        fig.to_dict()["layout"]["title"]["text"]
        for fig in plotly_figs[len(fig_dicts) :]
        if "Parameter Sensitivity Heatmap (Sortino Ratio)"
        in fig.to_dict()["layout"]["title"]["text"]
    ]
    assert len(replayed_heatmaps) == 1


def test_prepare_pairs_auto_select_next_open_loads_open_prices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify auto-select pairs screens on close batch and loads Open for winner."""
    dates = [datetime.date(2023, 1, 2) + datetime.timedelta(days=i) for i in range(20)]
    cutoff = dates[12]
    pair_open_df = pl.DataFrame(
        {
            "Date": dates,
            "Open_1": [100.0 + i for i in range(20)],
            "Open_2": [200.0 + i for i in range(20)],
            "Close_1": [100.5 + i for i in range(20)],
            "Close_2": [200.5 + i for i in range(20)],
        }
    )
    opt_captured: dict[str, Any] = {}
    two_loader_calls: list[bool] = []

    def fake_opt_pairs(*_a: Any, **kwargs: Any):
        opt_captured.update(kwargs)
        cb = kwargs.get("cutoff_callback")
        if callable(cb):
            cb(cutoff)
        return (
            ("AAPL", "MSFT"),
            {"window": 10, "entry_z_score": 2.0, "exit_z_score": 0.5},
            {"Sharpe Ratio": 1.2},
        )

    def fake_load_two(
        _t1: str,
        _t2: str,
        _s: datetime.date,
        _e: datetime.date,
        *,
        include_open: bool = False,
    ) -> pl.DataFrame:
        two_loader_calls.append(include_open)
        return pair_open_df

    run_opt_captured: dict[str, Any] = {}

    def fake_run_opt_ui(*args: Any, **kwargs: Any):
        run_opt_captured["data"] = args[0]
        run_opt_captured.update(kwargs)
        return (
            {"window": 10, "entry_z_score": 2.0, "exit_z_score": 0.5},
            {"Calmar Ratio": 1.4},
        )

    monkeypatch.setattr(
        app,
        "_cached_get_top_sp500_companies",
        lambda _n: [("AAPL", 2.0), ("MSFT", 1.0)],
    )
    monkeypatch.setattr(app, "optimise_pairs_trading_tickers", fake_opt_pairs)
    monkeypatch.setattr(app, "load_yfinance_data_two_tickers", fake_load_two)
    monkeypatch.setattr(app, "_run_optimisation_with_ui", fake_run_opt_ui)
    monkeypatch.setattr(
        app,
        "_display_cointegration_result",
        lambda *_a, **_k: None,
    )

    loaded_df, display, _ = app.prepare_pairs_trading_strategy_with_optimisation(
        dates[0],
        dates[-1],
        {"window": [10], "entry_z_score": [2.0], "exit_z_score": [0.5]},
        optimise=True,
        optimisation_metric="Calmar Ratio",
        min_trades=3,
        execution_price="next_open",
    )

    assert opt_captured["optimisation_metric"] == "Calmar Ratio"
    assert opt_captured.get("grid_results_callback") is None
    assert "min_trades" not in opt_captured
    assert run_opt_captured["execution_price"] == "next_open"
    assert run_opt_captured["optimisation_metric"] == "Calmar Ratio"
    assert run_opt_captured["min_trades"] == 3
    assert run_opt_captured["cutoff_date"] == cutoff
    assert "Open_1" in run_opt_captured["data"].columns
    assert two_loader_calls == [True]
    assert "Open_1" in loaded_df.columns
    assert "Open_2" in loaded_df.columns
    assert display == "AAPL vs. MSFT"


def test_clear_ticker_download_cache_evicts_include_open_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify targeted cache eviction handles include_open=True for single and pairs."""
    start = datetime.date(2023, 1, 2)
    end = datetime.date(2023, 1, 10)
    one_calls: list[bool] = []
    two_calls: list[bool] = []
    one_df = pl.DataFrame(
        {
            "Date": [start, end],
            "Open": [100.0, 101.0],
            "Close": [100.5, 101.5],
        }
    )
    two_df = pl.DataFrame(
        {
            "Date": [start, end],
            "Open_1": [100.0, 101.0],
            "Open_2": [200.0, 201.0],
            "Close_1": [100.5, 101.5],
            "Close_2": [200.5, 201.5],
        }
    )

    def fake_one(_t: str, _s: Any, _e: Any, *, include_open: bool = False):
        one_calls.append(include_open)
        return one_df if include_open else one_df.select(["Date", "Close"])

    def fake_two(_t1: str, _t2: str, _s: Any, _e: Any, *, include_open: bool = False):
        two_calls.append(include_open)
        return two_df if include_open else two_df.select(["Date", "Close_1", "Close_2"])

    monkeypatch.setattr(app, "load_yfinance_data_one_ticker", fake_one)
    monkeypatch.setattr(app, "load_yfinance_data_two_tickers", fake_two)
    app._cached_load_yfinance_data_one_ticker.clear()
    app._cached_load_yfinance_data_two_tickers.clear()

    app._cached_load_yfinance_data_one_ticker("AAPL", start, end, include_open=True)
    app._clear_ticker_download_cache(
        "Mean Reversion", "AAPL", start, end, include_open=True
    )
    app._cached_load_yfinance_data_one_ticker("AAPL", start, end, include_open=True)
    assert one_calls == [True, True]

    app._cached_load_yfinance_data_two_tickers(
        "AAPL", "MSFT", start, end, include_open=True
    )
    app._clear_ticker_download_cache(
        "Pairs Trading", ["AAPL", "MSFT"], start, end, include_open=True
    )
    app._cached_load_yfinance_data_two_tickers(
        "AAPL", "MSFT", start, end, include_open=True
    )
    assert two_calls == [True, True]


def test_walk_forward_ui_and_cached_backtest_forward_new_controls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify walk-forward UI wrapper and cached backtest forward new controls."""
    dates = [datetime.date(2023, 1, 2) + datetime.timedelta(days=i) for i in range(10)]
    price_df = pl.DataFrame(
        {
            "Date": dates,
            "Open": [100.0 + i for i in range(10)],
            "Close": [100.5 + i for i in range(10)],
        }
    )
    wf_captured: dict[str, Any] = {}
    bt_captured: dict[str, Any] = {}

    def fake_wf(*_a: Any, **kwargs: Any):
        wf_captured.update(kwargs)
        return (
            {"short_window": 2, "long_window": 4},
            price_df,
            {"Total Return": 0.1, "Sharpe Ratio": 1.0},
        )

    def fake_bt(*_a: Any, **kwargs: Any):
        bt_captured.update(kwargs)
        return price_df, {"Total Return": 0.1, "Sharpe Ratio": 1.0}

    monkeypatch.setattr(app, "run_walk_forward_optimisation", fake_wf)
    monkeypatch.setattr(app, "run_backtest", fake_bt)
    app._cached_run_backtest.clear()

    app._run_walk_forward_optimisation_with_ui(
        price_df,
        "Moving Average Crossover",
        {"short_window": [2], "long_window": [4]},
        "AAPL",
        optimisation_metric="Sortino Ratio",
        min_trades=2,
        execution_price="next_open",
    )
    assert wf_captured["optimisation_metric"] == "Sortino Ratio"
    assert wf_captured["min_trades"] == 2
    assert wf_captured["execution_price"] == "next_open"

    app._cached_run_backtest(
        price_df,
        "Buy and Hold",
        {},
        "AAPL",
        execution_price="next_open",
    )
    assert bt_captured["execution_price"] == "next_open"


def test_prepare_helpers_forward_next_open_metric_and_min_trades(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify auto-select and manual pairs prep helpers forward new controls."""
    dates = [datetime.date(2023, 1, 2) + datetime.timedelta(days=i) for i in range(20)]
    cutoff = dates[12]
    one_open_df = pl.DataFrame(
        {
            "Date": dates,
            "Open": [100.0 + i for i in range(20)],
            "Close": [100.5 + i for i in range(20)],
        }
    )
    two_open_df = pl.DataFrame(
        {
            "Date": dates,
            "Open_1": [100.0 + i for i in range(20)],
            "Open_2": [200.0 + i for i in range(20)],
            "Close_1": [100.5 + i for i in range(20)],
            "Close_2": [200.5 + i for i in range(20)],
        }
    )
    bh_captured: dict[str, Any] = {}
    single_captured: dict[str, Any] = {}
    one_include_open_calls: list[bool] = []
    two_include_open_calls: list[bool] = []

    def fake_opt_bh(*_a: Any, **kwargs: Any):
        bh_captured.update(kwargs)
        cb = kwargs.get("cutoff_callback")
        if callable(cb):
            cb(cutoff)
        return "AAPL", 1.5, {"Sharpe Ratio": 1.5}

    def fake_opt_single(*_a: Any, **kwargs: Any):
        single_captured.update(kwargs)
        cb = kwargs.get("cutoff_callback")
        if callable(cb):
            cb(cutoff)
        return "AAPL"

    def fake_load_one(_t: str, _s: Any, _e: Any, *, include_open: bool = False):
        one_include_open_calls.append(include_open)
        return one_open_df

    def fake_load_two(
        _t1: str, _t2: str, _s: Any, _e: Any, *, include_open: bool = False
    ):
        two_include_open_calls.append(include_open)
        return two_open_df

    monkeypatch.setattr(
        app,
        "_cached_get_top_sp500_companies",
        lambda _n: [("AAPL", 2.0), ("MSFT", 1.0)],
    )
    monkeypatch.setattr(app, "optimise_buy_and_hold_ticker", fake_opt_bh)
    monkeypatch.setattr(app, "optimise_single_ticker_strategy_ticker", fake_opt_single)
    monkeypatch.setattr(app, "load_yfinance_data_one_ticker", fake_load_one)
    monkeypatch.setattr(app, "load_yfinance_data_two_tickers", fake_load_two)
    monkeypatch.setattr(app, "_display_cointegration_result", lambda *_a, **_k: None)
    app._cached_load_yfinance_data_one_ticker.clear()
    app._cached_load_yfinance_data_two_tickers.clear()

    bh_df, bh_ticker, _ = app.prepare_buy_and_hold_strategy_with_optimisation(
        dates[0],
        dates[-1],
        optimisation_metric="Sharpe Ratio",
        execution_price="next_open",
    )
    assert bh_captured["optimisation_metric"] == "Sharpe Ratio"
    assert bh_ticker == "AAPL"
    assert "Open" in bh_df.columns

    app._cached_load_yfinance_data_one_ticker.clear()
    single_df, single_ticker, _ = app.prepare_single_ticker_strategy_with_optimisation(
        dates[0],
        dates[-1],
        "Mean Reversion",
        {"window": 5, "std_dev": 1.5},
        optimise=False,
        optimisation_metric="Calmar Ratio",
        min_trades=2,
        execution_price="next_open",
    )
    assert single_captured["optimisation_metric"] == "Calmar Ratio"
    assert single_captured["min_trades"] == 2
    assert single_ticker == "AAPL"
    assert "Open" in single_df.columns
    assert one_include_open_calls == [True, True]

    pairs_df, pairs_display, _, _ = (
        app.prepare_pairs_trading_strategy_without_optimisation(
            ("AAPL", "MSFT"),
            dates[0],
            dates[-1],
            {"window": 5, "entry_z_score": 2.0, "exit_z_score": 0.5},
            optimise=False,
            execution_price="next_open",
        )
    )
    assert two_include_open_calls == [True]
    assert "Open_1" in pairs_df.columns
    assert "Open_2" in pairs_df.columns
    assert pairs_display == "AAPL vs. MSFT"


def test_prepare_pairs_auto_select_next_open_reoptimises_params_and_grid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify auto-select pairs + optimise + next_open uses next_open grid."""
    n_rows = 60
    dates = [
        datetime.date(2023, 1, 2) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    cutoff = dates[42]
    c2 = [100.0 + 0.1 * i + 2.0 * math.cos(i / 4.0) for i in range(n_rows)]
    c1 = [10.0 + 1.3 * c2[i] + 7.0 * math.sin(i / 2.5) for i in range(n_rows)]
    # Introduce deliberate overnight gaps so next_open metrics differ from close.
    o1 = [c1[0]] + [
        c1[i - 1] * (1.03 if i % 2 == 0 else 0.97) for i in range(1, n_rows)
    ]
    o2 = [c2[0]] + [
        c2[i - 1] * (0.98 if i % 2 == 0 else 1.02) for i in range(1, n_rows)
    ]
    pair_open_df = pl.DataFrame(
        {"Date": dates, "Open_1": o1, "Open_2": o2, "Close_1": c1, "Close_2": c2}
    )
    param_ranges: dict[str, range | list[int | float]] = {
        "window": [6, 10],
        "entry_z_score": [0.8, 1.4],
        "exit_z_score": [0.2],
    }

    # Compute ground-truth next_open params & grid on the exact training split.
    train_df = optimiser.get_training_data(
        pair_open_df, walk_forward=False, cutoff_date=cutoff
    )
    expected_grid: list[list[dict[str, Any]]] = []
    expected_params, _ = optimiser.optimise_strategy_params(
        train_df,
        "Pairs Trading",
        param_ranges,
        ["AAPL", "MSFT"],
        optimisation_metric="Sharpe Ratio",
        min_trades=2,
        execution_price="next_open",
        grid_results_callback=expected_grid.append,
    )
    close_grid: list[list[dict[str, Any]]] = []
    optimiser.optimise_strategy_params(
        train_df,
        "Pairs Trading",
        param_ranges,
        ["AAPL", "MSFT"],
        optimisation_metric="Sharpe Ratio",
        min_trades=2,
        execution_price="close",
        grid_results_callback=close_grid.append,
    )

    def fake_opt_pairs(*_a: Any, **kwargs: Any):
        cb = kwargs.get("cutoff_callback")
        if callable(cb):
            cb(cutoff)
        assert kwargs.get("grid_results_callback") is None
        assert "min_trades" not in kwargs
        # Deliberately return a different (close-screened) param choice.
        return (
            ("AAPL", "MSFT"),
            {"window": 999, "entry_z_score": 9.0, "exit_z_score": 0.1},
            {"Sharpe Ratio": 9.9},
        )

    monkeypatch.setattr(
        app,
        "_cached_get_top_sp500_companies",
        lambda _n: [("AAPL", 2.0), ("MSFT", 1.0)],
    )
    monkeypatch.setattr(app, "optimise_pairs_trading_tickers", fake_opt_pairs)
    monkeypatch.setattr(
        app,
        "load_yfinance_data_two_tickers",
        lambda *_a, **_k: pair_open_df,
    )
    monkeypatch.setattr(app, "_display_cointegration_result", lambda *_a, **_k: None)
    app._cached_load_yfinance_data_two_tickers.clear()

    captured_grids: list[list[dict[str, Any]]] = []
    token = app._ACTIVE_GRID_RESULTS_CAPTURE.set(captured_grids)
    try:
        loaded_df, display, final_params = (
            app.prepare_pairs_trading_strategy_with_optimisation(
                dates[0],
                dates[-1],
                param_ranges,
                optimise=True,
                optimisation_metric="Sharpe Ratio",
                min_trades=2,
                execution_price="next_open",
            )
        )
    finally:
        app._ACTIVE_GRID_RESULTS_CAPTURE.reset(token)

    assert display == "AAPL vs. MSFT"
    assert "Open_1" in loaded_df.columns
    assert final_params == expected_params
    assert len(captured_grids) == 1
    assert captured_grids[0] == expected_grid[0]
    assert captured_grids[0] != close_grid[0]


def test_prepare_auto_select_min_trades_alignment_single_and_close_pairs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify min_trades alignment for single-ticker and close-mode pairs."""
    dates = [datetime.date(2023, 1, 2) + datetime.timedelta(days=i) for i in range(20)]
    cutoff = dates[12]
    one_open_df = pl.DataFrame(
        {
            "Date": dates,
            "Open": [100.0 + i for i in range(20)],
            "Close": [100.5 + i for i in range(20)],
        }
    )
    two_close_df = pl.DataFrame(
        {
            "Date": dates,
            "Close_1": [100.5 + i for i in range(20)],
            "Close_2": [200.5 + i for i in range(20)],
        }
    )
    single_opt_captured: dict[str, Any] = {}
    run_opt_captured: dict[str, Any] = {}
    pairs_opt_captured: dict[str, Any] = {}

    def fake_opt_single(*_a: Any, **kwargs: Any):
        single_opt_captured.clear()
        single_opt_captured.update(kwargs)
        cb = kwargs.get("cutoff_callback")
        if callable(cb):
            cb(cutoff)
        return "AAPL"

    def fake_run_opt_ui(*_a: Any, **kwargs: Any):
        run_opt_captured.clear()
        run_opt_captured.update(kwargs)
        return {"window": 5, "std_dev": 1.5}, {"Calmar Ratio": 1.2}

    def fake_opt_pairs(*_a: Any, **kwargs: Any):
        pairs_opt_captured.clear()
        pairs_opt_captured.update(kwargs)
        cb = kwargs.get("cutoff_callback")
        if callable(cb):
            cb(cutoff)
        return (
            ("AAPL", "MSFT"),
            {"window": 10, "entry_z_score": 2.0, "exit_z_score": 0.5},
            {"Sharpe Ratio": 1.3},
        )

    monkeypatch.setattr(
        app,
        "_cached_get_top_sp500_companies",
        lambda _n: [("AAPL", 2.0), ("MSFT", 1.0)],
    )
    monkeypatch.setattr(app, "optimise_single_ticker_strategy_ticker", fake_opt_single)
    monkeypatch.setattr(app, "optimise_pairs_trading_tickers", fake_opt_pairs)
    monkeypatch.setattr(app, "_run_optimisation_with_ui", fake_run_opt_ui)
    monkeypatch.setattr(
        app,
        "load_yfinance_data_one_ticker",
        lambda _t, _s, _e, *, include_open=False: (
            one_open_df if include_open else one_open_df.select(["Date", "Close"])
        ),
    )
    monkeypatch.setattr(
        app,
        "load_yfinance_data_two_tickers",
        lambda *_a, **_k: two_close_df,
    )
    monkeypatch.setattr(app, "_display_cointegration_result", lambda *_a, **_k: None)
    app._cached_load_yfinance_data_one_ticker.clear()
    app._cached_load_yfinance_data_two_tickers.clear()

    # 1. Single-ticker auto-select + optimise + next_open omits min_trades
    # during close-price screening and enforces it during next_open re-opt.
    app.prepare_single_ticker_strategy_with_optimisation(
        dates[0],
        dates[-1],
        "Mean Reversion",
        {"window": [5, 10], "std_dev": [1.5]},
        optimise=True,
        optimisation_metric="Calmar Ratio",
        min_trades=3,
        execution_price="next_open",
    )
    assert "min_trades" not in single_opt_captured
    assert run_opt_captured["min_trades"] == 3
    assert run_opt_captured["execution_price"] == "next_open"

    # 2. Single-ticker auto-select + optimise + close forwards min_trades.
    app._cached_load_yfinance_data_one_ticker.clear()
    app.prepare_single_ticker_strategy_with_optimisation(
        dates[0],
        dates[-1],
        "Mean Reversion",
        {"window": [5, 10], "std_dev": [1.5]},
        optimise=True,
        min_trades=3,
        execution_price="close",
    )
    assert single_opt_captured["min_trades"] == 3

    # 3. Pairs auto-select + close forwards min_trades to pair optimisation.
    app.prepare_pairs_trading_strategy_with_optimisation(
        dates[0],
        dates[-1],
        {"window": [10], "entry_z_score": [2.0], "exit_z_score": [0.5]},
        optimise=True,
        min_trades=3,
        execution_price="close",
    )
    assert pairs_opt_captured["min_trades"] == 3
