"""
Contains tests for optimisation functions.
"""

import datetime
import math
import random
import subprocess
import sys
from typing import Any

import pandas as pd
import polars as pl
import pytest

from quant_trading_strategy_backtester.app import (
    _get_final_backtest_data,
    prepare_buy_and_hold_strategy_with_optimisation,
    prepare_pairs_trading_strategy_with_optimisation,
    prepare_single_ticker_strategy_with_optimisation,
)
from quant_trading_strategy_backtester.backtester import (
    TRADING_DAYS_PER_YEAR,
    Backtester,
    build_trade_ledger,
    calculate_round_trip_trade_analytics,
)
from quant_trading_strategy_backtester.cointegration import CointegrationResult
from quant_trading_strategy_backtester.data import (
    extract_pair_close_data,
)
from quant_trading_strategy_backtester.data import (
    load_yfinance_data_many_tickers as _REAL_LOAD_YFINANCE_DATA_MANY_TICKERS,
)
from quant_trading_strategy_backtester.optimiser import (
    PortfolioPosition,
    _batch_pair_calendar_frame,
    _extract_closing_position,
    _gather_non_contiguous_validation_results,
    _optimisation_rank_key,
    _resolve_validation_row_indices,
    _split_data,
    count_candidate_pairs,
    count_valid_parameter_combinations,
    evaluate_validation_period,
    get_training_data,
    get_validation_data,
    get_walk_forward_oos_data,
    optimise_buy_and_hold_ticker,
    optimise_pairs_trading_tickers,
    optimise_single_ticker_strategy_ticker,
    optimise_strategy_params,
    run_backtest,
    run_optimisation,
    run_walk_forward_optimisation,
    split_data_by_cutoff_date,
    stitch_walk_forward_oos_results,
    walk_forward_optimise,
)
from quant_trading_strategy_backtester.strategies.buy_and_hold import (
    BuyAndHoldStrategy,
)
from quant_trading_strategy_backtester.strategies.pairs_trading import (
    PairsTradingStrategy,
)
from quant_trading_strategy_backtester.visualisation import (
    plot_parameter_sensitivity_heatmap,
)


def _cointegration_result(is_cointegrated: bool) -> CointegrationResult:
    """Return a deterministic cointegration result for optimiser tests."""
    return CointegrationResult(
        is_cointegrated=is_cointegrated,
        p_value=0.01 if is_cointegrated else 0.5,
        test_statistic=-4.0 if is_cointegrated else -1.0,
        critical_value_1pct=-3.9,
        critical_value_5pct=-3.3,
        critical_value_10pct=-3.0,
        reason=None if is_cointegrated else "Pair is not cointegrated",
    )


def test_count_valid_parameter_combinations_filters_invalid_combinations() -> None:
    """Verify optimisation reporting counts valid grid candidates only."""
    assert (
        count_valid_parameter_combinations(
            "Moving Average Crossover",
            {"short_window": [10, 30], "long_window": [20]},
        )
        == 1
    )
    assert (
        count_valid_parameter_combinations(
            "Moving Average Crossover",
            {"short_window": 10, "long_window": 20},
        )
        == 1
    )


def test_count_candidate_pairs_excludes_same_company_pairs(monkeypatch) -> None:
    """Verify pair reporting counts candidates after same-company filtering."""
    top_companies = [("GOOG", 1.0), ("GOOGL", 0.9), ("MSFT", 0.8)]

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.is_same_company",
        lambda ticker1, ticker2: {ticker1, ticker2} == {"GOOG", "GOOGL"},
    )

    assert count_candidate_pairs(top_companies) == 2


def test_optimise_buy_and_hold_ticker(monkeypatch):
    # Mock data and functions
    mock_top_companies = [("AAPL", 1000000.0), ("GOOGL", 900000.0), ("MSFT", 800000.0)]
    mock_polars_data = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, i) for i in range(1, 32)],
            "Close": [100 + i for i in range(31)],
        }
    )

    def mock_load_data(*args, **kwargs):
        return mock_polars_data

    def mock_run_backtest(*args, **kwargs):
        return None, {"Total Return": 0.3, "Sharpe Ratio": 1.5, "Max Drawdown": -0.1}

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.data.load_yfinance_data_one_ticker",
        mock_load_data,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest", mock_run_backtest
    )

    start_date = datetime.date(2020, 1, 1)
    end_date = datetime.date(2020, 12, 31)

    best_ticker, params, metrics = optimise_buy_and_hold_ticker(
        mock_top_companies, start_date, end_date
    )

    assert isinstance(best_ticker, str)
    assert best_ticker in [company[0] for company in mock_top_companies]
    assert isinstance(params, dict)
    assert len(params) == 0  # Buy and Hold has no parameters
    assert isinstance(metrics, dict)
    assert "Total Return" in metrics
    assert "Sharpe Ratio" in metrics
    assert "Max Drawdown" in metrics


def test_run_optimisation_buy_and_hold(monkeypatch):
    # Mock data and functions
    mock_polars_data = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, i) for i in range(1, 32)],
            "Close": [100 + i for i in range(31)],
        }
    )
    mock_top_companies = [("AAPL", 1000000.0), ("GOOGL", 900000.0), ("MSFT", 800000.0)]

    def mock_get_top_companies(*args, **kwargs):
        return mock_top_companies

    def mock_optimise_buy_and_hold(*args, **kwargs):
        return (
            "AAPL",
            {},
            {"Total Return": 0.3, "Sharpe Ratio": 1.5, "Max Drawdown": -0.1},
        )

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.get_top_sp500_companies",
        mock_get_top_companies,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.optimise_buy_and_hold_ticker",
        mock_optimise_buy_and_hold,
    )

    strategy_type = "Buy and Hold"
    initial_params = {}  # Buy and Hold has no parameters
    start_date = datetime.date(2020, 1, 1)
    end_date = datetime.date(2020, 12, 31)

    optimised_params, metrics = run_optimisation(
        mock_polars_data, strategy_type, initial_params, start_date, end_date, "AAPL"
    )

    assert isinstance(optimised_params, dict)
    assert len(optimised_params) == 0  # Buy and Hold has no parameters
    assert isinstance(metrics, dict)
    assert "Total Return" in metrics
    assert "Sharpe Ratio" in metrics
    assert "Max Drawdown" in metrics


def test_prepare_buy_and_hold_strategy_with_optimisation(monkeypatch):
    # Mock data and functions
    mock_polars_data = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, i) for i in range(1, 32)],
            "Close": [100 + i for i in range(31)],
        }
    )
    mock_top_companies = [("AAPL", 1000000.0), ("GOOGL", 900000.0), ("MSFT", 800000.0)]

    def mock_get_top_companies(*args, **kwargs):
        return mock_top_companies

    def mock_optimise_buy_and_hold(*args, **kwargs):
        return (
            "AAPL",
            {},
            {"Total Return": 0.3, "Sharpe Ratio": 1.5, "Max Drawdown": -0.1},
        )

    def mock_load_data(*args, **kwargs):
        return mock_polars_data

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.get_top_sp500_companies",
        mock_get_top_companies,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.optimise_buy_and_hold_ticker",
        mock_optimise_buy_and_hold,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.load_yfinance_data_one_ticker",
        mock_load_data,
    )

    start_date = datetime.date(2020, 1, 1)
    end_date = datetime.date(2020, 12, 31)
    data, ticker_display, strategy_params = (
        prepare_buy_and_hold_strategy_with_optimisation(start_date, end_date)
    )

    assert isinstance(data, pl.DataFrame)
    assert isinstance(ticker_display, str)
    assert ticker_display == "AAPL"
    assert isinstance(strategy_params, dict)
    assert len(strategy_params) == 0  # Buy and Hold has no parameters


def test_optimise_pairs_trading_tickers(monkeypatch):
    # Mock data and functions.
    mock_top_companies = [("AAPL", 1000000.0), ("GOOGL", 900000.0), ("MSFT", 800000.0)]
    mock_batch_data = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, day) for day in range(1, 4)],
            "AAPL": [100.0, 101.0, 102.0],
            "GOOGL": [200.0, 202.0, 204.0],
            "MSFT": [300.0, 303.0, 306.0],
        }
    )

    def mock_load_many_data(*args, **kwargs):
        return mock_batch_data

    def mock_run_backtest(*args, **kwargs):
        return None, {"Sharpe Ratio": 1.5}

    def mock_optimise_strategy_params(*args, **kwargs):
        return {"window": 25, "entry_z_score": 2.5, "exit_z_score": 0.6}, {
            "Sharpe Ratio": 1.8
        }

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.load_yfinance_data_many_tickers",
        mock_load_many_data,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.is_same_company",
        lambda *_args: False,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest", mock_run_backtest
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.optimise_strategy_params",
        mock_optimise_strategy_params,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_cointegration",
        lambda *_args, **_kwargs: _cointegration_result(True),
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_validation_period",
        lambda *_args, **_kwargs: (pl.DataFrame(), {"Sharpe Ratio": 1.5}),
    )

    start_date = datetime.date(2020, 1, 1)
    end_date = datetime.date(2020, 12, 31)
    strategy_params = {"window": 20, "entry_z_score": 2.0, "exit_z_score": 0.5}
    # Test with optimisation
    best_pair, best_params, _ = optimise_pairs_trading_tickers(
        mock_top_companies, start_date, end_date, strategy_params, True
    )

    assert isinstance(best_pair, tuple)
    assert len(best_pair) == 2
    assert all(
        ticker in [company[0] for company in mock_top_companies] for ticker in best_pair
    )
    assert isinstance(best_params, dict)
    assert set(best_params.keys()) == set(strategy_params.keys())
    assert best_params["window"] == 25  # Optimised value

    # Test without optimisation
    best_pair, best_params, _ = optimise_pairs_trading_tickers(
        mock_top_companies, start_date, end_date, strategy_params, False
    )

    assert isinstance(best_pair, tuple)
    assert len(best_pair) == 2
    assert all(
        ticker in [company[0] for company in mock_top_companies] for ticker in best_pair
    )
    assert isinstance(best_params, dict)
    # Should be the same as input when not optimising
    assert best_params == strategy_params


def test_optimise_pairs_trading_tickers_ranks_fixed_pairs_on_train(monkeypatch):
    """Verify fixed-parameter pair selection ignores held-out test metrics."""
    mock_top_companies = [("AAPL", 1000000.0), ("GOOGL", 900000.0), ("MSFT", 800000.0)]
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(10)]
    mock_batch_data = pl.DataFrame(
        {
            "Date": dates,
            "AAPL": [100.0 + i for i in range(10)],
            "GOOGL": [200.0 + i for i in range(10)],
            "MSFT": [300.0 + i for i in range(10)],
        }
    )
    strategy_params = {"window": 20, "entry_z_score": 2.0, "exit_z_score": 0.5}
    train_scores = {
        ("AAPL", "GOOGL"): 1.0,
        ("AAPL", "MSFT"): 2.0,
        ("GOOGL", "MSFT"): 0.5,
    }
    test_scores = {
        ("AAPL", "GOOGL"): 99.0,
        ("AAPL", "MSFT"): -1.0,
        ("GOOGL", "MSFT"): 0.0,
    }

    def mock_load_many_data(*args, **kwargs):
        return mock_batch_data

    def mock_run_backtest(data, strategy_type, params, tickers, **_kwargs):
        pair = tuple(tickers)
        return None, {
            "Sharpe Ratio": train_scores[pair],
            "Total Return": 0.1,
            "Max Drawdown": -0.05,
        }

    def mock_evaluate_validation_period(
        context_data,
        validation_data,
        strategy_type,
        params,
        tickers,
        **_kwargs,
    ):
        assert len(context_data) == 10
        assert len(validation_data) == 3
        return pl.DataFrame(), {
            "Sharpe Ratio": test_scores[tuple(tickers)],
            "Total Return": 0.01,
            "Max Drawdown": -0.02,
        }

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.load_yfinance_data_many_tickers",
        mock_load_many_data,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.is_same_company",
        lambda *_args: False,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest", mock_run_backtest
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_cointegration",
        lambda *_args, **_kwargs: _cointegration_result(True),
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_validation_period",
        mock_evaluate_validation_period,
    )

    best_pair, best_params, metrics = optimise_pairs_trading_tickers(
        mock_top_companies,
        datetime.date(2020, 1, 1),
        datetime.date(2020, 12, 31),
        strategy_params,
        optimise=False,
    )

    assert best_pair == ("AAPL", "MSFT")
    assert best_params == strategy_params
    assert metrics["Sharpe Ratio"] == -1.0


def test_optimise_pairs_trading_tickers_ranks_optimised_pairs_on_train(
    monkeypatch,
):
    """Verify optimised pair selection does not pass test data into grid search."""
    mock_top_companies = [("AAPL", 1000000.0), ("GOOGL", 900000.0), ("MSFT", 800000.0)]
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(10)]
    mock_batch_data = pl.DataFrame(
        {
            "Date": dates,
            "AAPL": [100.0 + i for i in range(10)],
            "GOOGL": [200.0 + i for i in range(10)],
            "MSFT": [300.0 + i for i in range(10)],
        }
    )
    strategy_params = {
        "window": [20, 30],
        "entry_z_score": [2.0],
        "exit_z_score": [0.5],
    }
    train_scores = {
        ("AAPL", "GOOGL"): 1.0,
        ("AAPL", "MSFT"): 2.0,
        ("GOOGL", "MSFT"): 0.5,
    }

    def mock_load_many_data(*args, **kwargs):
        return mock_batch_data

    def mock_optimise_strategy_params(
        data,
        strategy_type,
        parameter_ranges,
        tickers,
        test_data=None,
        **_kwargs,
    ):
        assert test_data is None
        assert len(data) == 7
        pair = tuple(tickers)
        return {
            "window": 20,
            "entry_z_score": 2.0,
            "exit_z_score": 0.5,
        }, {
            "Sharpe Ratio": train_scores[pair],
            "Total Return": 0.1,
            "Max Drawdown": -0.05,
        }

    def mock_evaluate_validation_period(
        context_data,
        validation_data,
        strategy_type,
        params,
        tickers,
        **_kwargs,
    ):
        assert len(context_data) == 10
        assert len(validation_data) == 3
        return pl.DataFrame(), {
            "Sharpe Ratio": -1.0,
            "Total Return": 0.01,
            "Max Drawdown": -0.02,
        }

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.load_yfinance_data_many_tickers",
        mock_load_many_data,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.is_same_company",
        lambda *_args: False,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.optimise_strategy_params",
        mock_optimise_strategy_params,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_validation_period",
        mock_evaluate_validation_period,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_cointegration",
        lambda *_args, **_kwargs: _cointegration_result(True),
    )

    best_pair, best_params, metrics = optimise_pairs_trading_tickers(
        mock_top_companies,
        datetime.date(2020, 1, 1),
        datetime.date(2020, 12, 31),
        strategy_params,
        optimise=True,
    )

    assert best_pair == ("AAPL", "MSFT")
    assert best_params == {
        "window": 20,
        "entry_z_score": 2.0,
        "exit_z_score": 0.5,
    }
    assert metrics["Sharpe Ratio"] == -1.0


def test_optimise_pairs_trading_tickers_filters_non_cointegrated_pairs(
    monkeypatch,
) -> None:
    """Verify automatic pair selection rejects non-cointegrated candidates."""
    mock_top_companies = [("AAPL", 1000000.0), ("GOOGL", 900000.0), ("MSFT", 800000.0)]
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(100)]
    mock_batch_data = pl.DataFrame(
        {
            "Date": dates,
            "AAPL": [100.0 + i * 0.1 for i in range(100)],
            "GOOGL": [200.0 + i * 0.2 for i in range(100)],
            "MSFT": [300.0 + i * 0.3 for i in range(100)],
        }
    )
    strategy_params = {"window": 20, "entry_z_score": 2.0, "exit_z_score": 0.5}
    train_scores = {
        ("AAPL", "GOOGL"): 99.0,
        ("AAPL", "MSFT"): 2.0,
        ("GOOGL", "MSFT"): 1.0,
    }

    def mock_evaluate_cointegration(data, **_kwargs):
        is_aapl_googl = data["Close_1"][0] == 100.0 and data["Close_2"][0] == 200.0
        return _cointegration_result(not is_aapl_googl)

    def mock_run_backtest(data, strategy_type, params, tickers, **_kwargs):
        pair = tuple(tickers)
        return None, {
            "Sharpe Ratio": train_scores[pair],
            "Total Return": 0.1,
            "Max Drawdown": -0.05,
        }

    def mock_evaluate_validation_period(
        context_data,
        validation_data,
        strategy_type,
        params,
        tickers,
        **_kwargs,
    ):
        pair = tuple(tickers)
        return pl.DataFrame(), {
            "Sharpe Ratio": train_scores[pair],
            "Total Return": 0.1,
            "Max Drawdown": -0.05,
        }

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.load_yfinance_data_many_tickers",
        lambda *_args, **_kwargs: mock_batch_data,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.is_same_company",
        lambda *_args: False,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_cointegration",
        mock_evaluate_cointegration,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest", mock_run_backtest
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_validation_period",
        mock_evaluate_validation_period,
    )

    best_pair, _, metrics = optimise_pairs_trading_tickers(
        mock_top_companies,
        datetime.date(2020, 1, 1),
        datetime.date(2020, 12, 31),
        strategy_params,
        optimise=False,
    )

    assert best_pair == ("AAPL", "MSFT")
    assert metrics["Sharpe Ratio"] == 2.0


def test_optimise_pairs_trading_tickers_raises_when_all_pairs_fail_filter(
    monkeypatch,
) -> None:
    """Verify pair selection fails clearly when no candidate is cointegrated."""
    mock_top_companies = [("AAPL", 1000000.0), ("GOOGL", 900000.0)]
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(100)]
    mock_batch_data = pl.DataFrame(
        {
            "Date": dates,
            "AAPL": [100.0 + i * 0.1 for i in range(100)],
            "GOOGL": [200.0 + i * 0.2 for i in range(100)],
        }
    )
    strategy_params = {"window": 20, "entry_z_score": 2.0, "exit_z_score": 0.5}

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.load_yfinance_data_many_tickers",
        lambda *_args, **_kwargs: mock_batch_data,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.is_same_company",
        lambda *_args: False,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_cointegration",
        lambda *_args, **_kwargs: _cointegration_result(False),
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest",
        lambda *_args, **_kwargs: pytest.fail("Backtest should not run"),
    )

    with pytest.raises(ValueError, match="no cointegrated pair"):
        optimise_pairs_trading_tickers(
            mock_top_companies,
            datetime.date(2020, 1, 1),
            datetime.date(2020, 12, 31),
            strategy_params,
            optimise=False,
        )


def test_handle_pairs_trading_optimisation(monkeypatch):
    # Mock data and functions
    mock_polars_data = pl.DataFrame(
        {"Close_1": [100, 101, 102], "Close_2": [200, 202, 204]}
    )
    mock_top_companies = [("AAPL", 1000000), ("GOOGL", 900000), ("MSFT", 800000)]

    def mock_get_top_companies(*args, **kwargs):
        return mock_top_companies

    def mock_optimise_pairs(*args, **kwargs):
        return (
            ("AAPL", "GOOGL"),
            {"window": 20, "entry_z_score": 2.0, "exit_z_score": 0.5},
            None,
        )

    def mock_load_data(*args, **kwargs):
        return mock_polars_data

    def mock_run_optimisation(*args, **kwargs):
        raise AssertionError("Pair optimisation should not run a second grid search")

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.get_top_sp500_companies",
        mock_get_top_companies,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.optimise_pairs_trading_tickers",
        mock_optimise_pairs,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.load_yfinance_data_two_tickers",
        mock_load_data,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.run_optimisation",
        mock_run_optimisation,
    )

    start_date = datetime.date(2020, 1, 1)
    end_date = datetime.date(2020, 12, 31)
    strategy_params = {
        "window": range(10, 31),
        "entry_z_score": [1.5, 2.0, 2.5],
        "exit_z_score": [0.3, 0.5, 0.7],
    }

    data, ticker_display, optimised_params = (
        prepare_pairs_trading_strategy_with_optimisation(
            start_date, end_date, strategy_params, True
        )
    )

    assert isinstance(data, pl.DataFrame)
    assert ticker_display == "AAPL vs. GOOGL"
    assert isinstance(optimised_params, dict)
    assert set(optimised_params.keys()) == set(strategy_params.keys())
    assert optimised_params["window"] == 20
    assert optimised_params["entry_z_score"] == 2.0
    assert optimised_params["exit_z_score"] == 0.5


def test_automatic_ticker_selection_rejects_walk_forward():
    start_date = datetime.date(2020, 1, 1)
    end_date = datetime.date(2020, 12, 31)
    single_ticker_params = {
        "window": range(5, 21, 5),
        "std_dev": [1.0, 2.0],
    }
    pairs_params = {
        "window": range(10, 31),
        "entry_z_score": [1.5, 2.0, 2.5],
        "exit_z_score": [0.3, 0.5, 0.7],
    }

    with pytest.raises(ValueError, match="cannot be combined"):
        prepare_single_ticker_strategy_with_optimisation(
            start_date,
            end_date,
            "Mean Reversion",
            single_ticker_params,
            True,
            walk_forward=True,
        )

    with pytest.raises(ValueError, match="cannot be combined"):
        prepare_pairs_trading_strategy_with_optimisation(
            start_date,
            end_date,
            pairs_params,
            True,
            walk_forward=True,
        )


def test_run_optimisation(monkeypatch):
    # Mock data and functions
    mock_polars_data = pl.DataFrame({"Close": [100, 101, 102]})

    def mock_optimise_strategy_params(*args, **kwargs):
        return {"window": 25, "std_dev": 2.5}, {"Sharpe Ratio": 1.8}

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.optimise_strategy_params",
        mock_optimise_strategy_params,
    )

    strategy_type = "Mean Reversion"
    initial_params = {"window": 20, "std_dev": 2.0}
    start_date = datetime.date(2020, 1, 1)
    end_date = datetime.date(2020, 12, 31)
    ticker = "AAPL"

    optimised_params, metrics = run_optimisation(
        mock_polars_data,
        strategy_type,
        initial_params,
        start_date,
        end_date,
        ticker,
    )

    assert isinstance(optimised_params, dict)
    assert set(optimised_params.keys()) == set(initial_params.keys())
    assert isinstance(metrics, dict)
    assert "Sharpe Ratio" in metrics


@pytest.mark.parametrize(
    "strategy_type,params,tickers",
    [
        ("Moving Average Crossover", {"short_window": 5, "long_window": 20}, "AAPL"),
        ("Mean Reversion", {"window": 5, "std_dev": 2.0}, "AAPL"),
        (
            "Pairs Trading",
            {"window": 20, "entry_z_score": 2.0, "exit_z_score": 0.5},
            ["AAPL", "GOOGL"],
        ),
    ],
)
def test_run_backtest(
    mock_polars_data: pl.DataFrame,
    strategy_type: str,
    params: dict[str, Any],
    tickers: str | list[str],
) -> None:
    # Ensure mock_polars_data has a Date column
    if "Date" not in mock_polars_data.columns:
        mock_polars_data = mock_polars_data.with_columns(
            pl.date_range(
                start=datetime.date(2020, 1, 1),
                end=datetime.date(2020, 1, 31),
                interval="1d",
            ).alias("Date")
        )

    if strategy_type == "Pairs Trading":
        # Create mock data for two assets
        mock_polars_data = pl.DataFrame(
            {
                "Date": mock_polars_data["Date"],
                "Close_1": mock_polars_data["Close"],
                "Close_2": mock_polars_data["Close"] * 1.1,  # Slightly different prices
            }
        )
    elif "Close" not in mock_polars_data.columns:
        mock_polars_data = mock_polars_data.with_columns(pl.col("Open").alias("Close"))

    results, metrics = run_backtest(mock_polars_data, strategy_type, params, tickers)
    assert isinstance(results, pl.DataFrame)
    assert isinstance(metrics, dict)
    EXPECTED_METRICS = {"Total Return", "Sharpe Ratio", "Max Drawdown"}
    for metric in EXPECTED_METRICS:
        assert metric in metrics


def test_run_backtest_invalid_strategy() -> None:
    with pytest.raises(ValueError, match="Invalid strategy type"):
        run_backtest(pl.DataFrame(), "Invalid Strategy", {}, "AAPL")


def test_optimise_single_ticker_strategy_ticker(monkeypatch):
    # Mock data and functions
    mock_top_companies = [("AAPL", 1000000.0), ("GOOGL", 900000.0), ("MSFT", 800000.0)]
    mock_polars_data = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, i) for i in range(1, 32)],
            "Close": [100 + i for i in range(31)],
        }
    )

    def mock_load_data(*args, **kwargs):
        return mock_polars_data

    def mock_run_backtest(*args, **kwargs):
        strategy_type = args[1]
        if strategy_type == "Moving Average Crossover":
            return None, {"Sharpe Ratio": 1.5}
        elif strategy_type == "Mean Reversion":
            return None, {"Sharpe Ratio": 1.2}
        else:
            return None, {"Sharpe Ratio": 1.0}

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest",
        mock_run_backtest,
    )

    start_date = datetime.date(2020, 1, 1)
    end_date = datetime.date(2020, 12, 31)
    strategy_type = "Moving Average Crossover"
    strategy_params = {"short_window": 10, "long_window": 50}

    best_ticker = optimise_single_ticker_strategy_ticker(
        mock_top_companies,
        start_date,
        end_date,
        strategy_type,
        strategy_params,
        load_one_ticker=mock_load_data,
    )

    assert isinstance(best_ticker, str)
    assert best_ticker in [company[0] for company in mock_top_companies]


def test_prepare_single_ticker_strategy_with_optimisation(monkeypatch):
    # Mock data and functions
    mock_polars_data = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, i) for i in range(1, 32)],
            "Close": [100 + i for i in range(31)],
        }
    )
    mock_top_companies = [("AAPL", 1000000.0), ("GOOGL", 900000.0), ("MSFT", 800000.0)]

    def mock_get_top_companies(*args, **kwargs):
        return mock_top_companies

    def mock_optimise_single_ticker(*args, **kwargs):
        return "AAPL"

    def mock_load_data(*args, **kwargs):
        return mock_polars_data

    def mock_run_optimisation(*args, **kwargs):
        return {"short_window": 15, "long_window": 60}, {"Sharpe Ratio": 1.8}

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.get_top_sp500_companies",
        mock_get_top_companies,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.optimise_single_ticker_strategy_ticker",
        mock_optimise_single_ticker,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.load_yfinance_data_one_ticker",
        mock_load_data,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.run_optimisation",
        mock_run_optimisation,
    )

    start_date = datetime.date(2020, 1, 1)
    end_date = datetime.date(2020, 12, 31)
    strategy_type = "Moving Average Crossover"
    strategy_params = {
        "short_window": range(5, 30, 5),
        "long_window": range(20, 100, 10),
    }
    optimise = True

    data, ticker_display, optimised_params = (
        prepare_single_ticker_strategy_with_optimisation(
            start_date, end_date, strategy_type, strategy_params, optimise
        )
    )

    assert isinstance(data, pl.DataFrame)
    assert isinstance(ticker_display, str)
    assert ticker_display == "AAPL"
    assert isinstance(optimised_params, dict)
    assert set(optimised_params.keys()) == {"short_window", "long_window"}
    assert optimised_params["short_window"] == 15
    assert optimised_params["long_window"] == 60


def test_prepare_single_ticker_strategy_with_optimisation_no_param_optimisation(
    monkeypatch,
):
    # Mock data and functions
    mock_polars_data = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, i) for i in range(1, 32)],
            "Close": [100 + i for i in range(31)],
        }
    )
    mock_top_companies = [("AAPL", 1000000.0), ("GOOGL", 900000.0), ("MSFT", 800000.0)]

    def mock_get_top_companies(*args, **kwargs):
        return mock_top_companies

    def mock_optimise_single_ticker(*args, **kwargs):
        return "AAPL"

    def mock_load_data(*args, **kwargs):
        return mock_polars_data

    def mock_optimise_strategy_params(*args, **kwargs):
        return {"short_window": 15, "long_window": 60}, {"Sharpe Ratio": 1.8}

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.get_top_sp500_companies",
        mock_get_top_companies,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.optimise_single_ticker_strategy_ticker",
        mock_optimise_single_ticker,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.app.load_yfinance_data_one_ticker",
        mock_load_data,
    )

    start_date = datetime.date(2020, 1, 1)
    end_date = datetime.date(2020, 12, 31)
    strategy_type = "Moving Average Crossover"
    strategy_params = {"short_window": 10, "long_window": 50}
    optimise = False

    data, ticker_display, final_params = (
        prepare_single_ticker_strategy_with_optimisation(
            start_date, end_date, strategy_type, strategy_params, optimise
        )
    )

    assert isinstance(data, pl.DataFrame)
    assert isinstance(ticker_display, str)
    assert ticker_display == "AAPL"
    assert isinstance(final_params, dict)
    assert final_params == strategy_params  # Parameters should remain unchanged


def test_walk_forward_optimise():
    """
    Verify that walk-forward optimisation returns per-fold results with
    out-of-sample metrics and stable structure.
    """
    # 60 rows gives 10 rows per segment with n_folds=5.
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(60)]
    closes = [100.0 + i * 0.5 for i in range(60)]
    data = pl.DataFrame({"Date": dates, "Close": closes})

    parameter_ranges: dict[str, range | list[int | float]] = {
        "short_window": [3, 5],
        "long_window": [10, 15],
    }

    best_params, agg_metrics, fold_results = walk_forward_optimise(
        data,
        "Moving Average Crossover",
        parameter_ranges,
        tickers="TEST",
        n_folds=3,
    )

    # Check structure.
    assert isinstance(best_params, dict)
    assert set(best_params.keys()) == {"short_window", "long_window"}
    assert isinstance(agg_metrics, dict)
    assert "Total Return" in agg_metrics
    assert "Sharpe Ratio" in agg_metrics
    assert "Max Drawdown" in agg_metrics
    assert len(fold_results) == 3

    # Each fold should have the expected keys.
    for fold in fold_results:
        assert "fold" in fold
        assert "train_rows" in fold
        assert "test_rows" in fold
        assert "params" in fold
        assert "in_sample_sharpe" in fold
        assert "oos_metrics" in fold
        assert "oos_results" in fold
        assert isinstance(fold["oos_results"], pl.DataFrame)
        assert len(fold["oos_results"]) == fold["test_rows"]

    # Training window should expand across folds.
    assert fold_results[0]["train_rows"] < fold_results[1]["train_rows"]
    assert fold_results[1]["train_rows"] < fold_results[2]["train_rows"]

    # Best params should come from the final fold.
    assert best_params == fold_results[-1]["params"]

    # Returned metrics should match stitching the per-fold OOS results.
    stitched_results, stitched_metrics = stitch_walk_forward_oos_results(fold_results)
    assert len(stitched_results) == sum(fold["test_rows"] for fold in fold_results)
    assert agg_metrics == pytest.approx(stitched_metrics, nan_ok=True)


def _make_fold_oos_results(
    start_date: datetime.date,
    strategy_returns: list[float],
    trade_turnovers: list[float],
    cost_rate: float = 0.0008,
    initial_capital: float = 100000.0,
) -> pl.DataFrame:
    """Build synthetic per-fold OOS results for stitching tests."""
    dates = [
        start_date + datetime.timedelta(days=i) for i in range(len(strategy_returns))
    ]
    transaction_costs = [turnover * cost_rate for turnover in trade_turnovers]
    gross_returns = [
        net_return + cost
        for net_return, cost in zip(strategy_returns, transaction_costs, strict=True)
    ]
    frame = pl.DataFrame(
        {
            "Date": dates,
            "gross_strategy_returns": gross_returns,
            "strategy_returns": strategy_returns,
            "transaction_costs": transaction_costs,
            "trade_turnover": trade_turnovers,
        }
    )
    return frame.with_columns(
        [
            (1 + pl.col("gross_strategy_returns"))
            .cum_prod()
            .alias("gross_cumulative_returns"),
            (1 + pl.col("strategy_returns")).cum_prod().alias("cumulative_returns"),
            (initial_capital * (1 + pl.col("strategy_returns")).cum_prod()).alias(
                "equity_curve"
            ),
            pl.col("transaction_costs").cum_sum().alias("cumulative_transaction_costs"),
        ]
    )


def test_stitch_walk_forward_oos_results_compounds_total_return() -> None:
    """Verify stitched total return compounds returns instead of averaging."""
    fold1_returns = [0.10, 0.10]
    fold2_returns = [-0.10, 0.05]
    fold1 = _make_fold_oos_results(datetime.date(2020, 1, 1), fold1_returns, [1.0, 0.0])
    fold2 = _make_fold_oos_results(datetime.date(2020, 1, 3), fold2_returns, [1.0, 0.0])

    fold_results = [
        {"fold": 1, "oos_results": fold1},
        {"fold": 2, "oos_results": fold2},
    ]

    stitched_results, stitched_metrics = stitch_walk_forward_oos_results(fold_results)

    expected_total_return = math.prod(1 + r for r in fold1_returns + fold2_returns) - 1
    fold1_return = math.prod(1 + r for r in fold1_returns) - 1
    fold2_return = math.prod(1 + r for r in fold2_returns) - 1
    mean_fold_return = (fold1_return + fold2_return) / 2

    assert len(stitched_results) == 4
    assert stitched_metrics["Total Return"] == pytest.approx(expected_total_return)
    assert stitched_metrics["Total Return"] != pytest.approx(mean_fold_return)


def test_stitch_walk_forward_oos_results_captures_cross_fold_drawdown() -> None:
    """Verify stitched max drawdown captures cross-fold losses."""
    fold1 = _make_fold_oos_results(
        datetime.date(2020, 1, 1), [0.20, -0.05], [1.0, 0.0], cost_rate=0.0
    )
    fold2 = _make_fold_oos_results(
        datetime.date(2020, 1, 3), [-0.10, -0.10], [0.0, 0.0], cost_rate=0.0
    )

    _, fold1_metrics = stitch_walk_forward_oos_results(
        [{"fold": 1, "oos_results": fold1}]
    )
    _, fold2_metrics = stitch_walk_forward_oos_results(
        [{"fold": 2, "oos_results": fold2}]
    )
    _, stitched_metrics = stitch_walk_forward_oos_results(
        [{"fold": 1, "oos_results": fold1}, {"fold": 2, "oos_results": fold2}]
    )

    # Peak on day 1 is 1.20; trough on day 4 is 1.20 * 0.95 * 0.90 * 0.90.
    expected_cross_fold_dd = (0.95 * 0.90 * 0.90) - 1.0
    assert stitched_metrics["Max Drawdown"] == pytest.approx(expected_cross_fold_dd)
    assert abs(stitched_metrics["Max Drawdown"]) > abs(fold1_metrics["Max Drawdown"])
    assert abs(stitched_metrics["Max Drawdown"]) > abs(fold2_metrics["Max Drawdown"])


def test_stitch_walk_forward_oos_results_sums_trade_activity_and_costs() -> None:
    """Verify trade events, turnover, and costs sum across folds."""
    fold1 = _make_fold_oos_results(
        datetime.date(2020, 1, 1), [0.01, -0.005, 0.02], [1.0, 0.0, 2.0]
    )
    fold2 = _make_fold_oos_results(
        datetime.date(2020, 1, 4), [0.005, 0.01, -0.01], [1.5, 0.5, 1.0]
    )

    _, fold1_metrics = stitch_walk_forward_oos_results(
        [{"fold": 1, "oos_results": fold1}]
    )
    _, fold2_metrics = stitch_walk_forward_oos_results(
        [{"fold": 2, "oos_results": fold2}]
    )
    stitched_results, stitched_metrics = stitch_walk_forward_oos_results(
        [{"fold": 1, "oos_results": fold1}, {"fold": 2, "oos_results": fold2}]
    )

    assert stitched_metrics["Trade Events"] == pytest.approx(
        fold1_metrics["Trade Events"] + fold2_metrics["Trade Events"]
    )
    assert stitched_metrics["Trade Events"] == 5.0
    assert stitched_metrics["Total Turnover"] == pytest.approx(
        fold1_metrics["Total Turnover"] + fold2_metrics["Total Turnover"]
    )
    assert stitched_metrics["Total Costs"] == pytest.approx(
        fold1_metrics["Total Costs"] + fold2_metrics["Total Costs"]
    )
    assert stitched_results["cumulative_transaction_costs"][-1] == pytest.approx(
        stitched_metrics["Total Costs"]
    )


def test_stitch_walk_forward_oos_results_ignores_zero_trade_fold_nan_sharpe() -> None:
    """Verify a zero-trade fold NaN Sharpe does not poison stitched Sharpe."""
    active_fold = _make_fold_oos_results(
        datetime.date(2020, 1, 1), [0.01, 0.02, -0.005, 0.015], [1.0, 0.0, 0.0, 1.0]
    )
    flat_fold = _make_fold_oos_results(
        datetime.date(2020, 1, 5), [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]
    )

    _, flat_metrics = stitch_walk_forward_oos_results(
        [{"fold": 2, "oos_results": flat_fold}]
    )
    assert math.isnan(flat_metrics["Sharpe Ratio"])

    _, stitched_metrics = stitch_walk_forward_oos_results(
        [
            {"fold": 1, "oos_results": active_fold},
            {"fold": 2, "oos_results": flat_fold},
        ]
    )
    assert math.isfinite(stitched_metrics["Sharpe Ratio"])
    assert stitched_metrics["Sharpe Ratio"] > 0.0


def test_walk_forward_optimise_includes_trailing_remainder_rows() -> None:
    """Verify trailing remainder rows are assigned to the final fold."""
    n_rows = 63
    n_folds = 3
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    closes = [100.0 + i * 0.5 for i in range(n_rows)]
    data = pl.DataFrame({"Date": dates, "Close": closes})

    _, _, fold_results = walk_forward_optimise(
        data,
        "Moving Average Crossover",
        {"short_window": [3, 5], "long_window": [10, 15]},
        tickers="TEST",
        n_folds=n_folds,
    )

    assert [fold["test_rows"] for fold in fold_results] == [15, 15, 18]
    assert sum(fold["test_rows"] for fold in fold_results) + fold_results[0][
        "train_rows"
    ] == len(data)
    assert fold_results[-1]["oos_results"]["Date"][-1] == dates[-1]

    final_fold = get_validation_data(data, walk_forward=True, n_folds=n_folds)
    assert len(final_fold) == 18
    assert final_fold["Date"][0] == dates[45]
    assert final_fold["Date"][-1] == dates[-1]

    oos_data = get_walk_forward_oos_data(data, n_folds=n_folds)
    assert len(oos_data) == 48
    assert oos_data["Date"][0] == dates[15]
    assert oos_data["Date"][-1] == dates[-1]


def test_stitch_walk_forward_oos_results_rejects_empty_inputs() -> None:
    """Verify stitching rejects empty fold lists or empty fold frames."""
    with pytest.raises(ValueError, match="must not be empty"):
        stitch_walk_forward_oos_results([])

    with pytest.raises(ValueError, match="non-empty oos_results"):
        stitch_walk_forward_oos_results([{"fold": 1, "oos_results": pl.DataFrame()}])


def test_walk_forward_optimise_insufficient_data():
    """
    Verify that walk-forward raises ValueError when data is too small
    for the requested number of folds.
    """
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(5)]
    data = pl.DataFrame({"Date": dates, "Close": [100.0 + i for i in range(5)]})

    with pytest.raises(ValueError, match="Not enough data"):
        walk_forward_optimise(
            data,
            "Moving Average Crossover",
            {"short_window": [3], "long_window": [10]},
            tickers="TEST",
            n_folds=5,
        )


def test_split_data():
    """Verify _split_data splits at the correct ratio."""
    data = pl.DataFrame({"Close": list(range(100))})
    train, test = _split_data(data, train_ratio=0.7)
    assert len(train) == 70
    assert len(test) == 30
    assert train["Close"][0] == 0
    assert train["Close"][-1] == 69
    assert test["Close"][0] == 70
    assert test["Close"][-1] == 99


def test_split_data_small_dataset():
    """Verify _split_data handles small datasets."""
    data = pl.DataFrame({"Close": [1, 2, 3]})
    train, test = _split_data(data, train_ratio=0.7)
    assert len(train) == 2
    assert len(test) == 1


def test_get_validation_data_standard_split():
    """Verify standard optimisation validation uses the 30% test split."""
    data = pl.DataFrame({"Close": list(range(100))})
    validation_data = get_validation_data(data)
    assert len(validation_data) == 30
    assert validation_data["Close"][0] == 70
    assert validation_data["Close"][-1] == 99


def test_get_validation_data_walk_forward():
    """Verify walk-forward validation uses the final test fold."""
    data = pl.DataFrame({"Close": list(range(60))})
    validation_data = get_validation_data(data, walk_forward=True, n_folds=5)
    assert len(validation_data) == 10
    assert validation_data["Close"][0] == 50
    assert validation_data["Close"][-1] == 59


def test_get_training_data_standard_split():
    """Verify standard optimisation training uses the 70% train split."""
    data = pl.DataFrame({"Close": list(range(100))})
    training_data = get_training_data(data)
    assert len(training_data) == 70
    assert training_data["Close"][0] == 0
    assert training_data["Close"][-1] == 69


def test_get_training_data_walk_forward():
    """Verify walk-forward training uses the expanding context before final fold."""
    data = pl.DataFrame({"Close": list(range(60))})
    training_data = get_training_data(data, walk_forward=True, n_folds=5)
    assert len(training_data) == 50
    assert training_data["Close"][0] == 0
    assert training_data["Close"][-1] == 49


def test_get_final_backtest_data_uses_validation_split():
    """Verify optimised app results use validation-period data."""
    data = pl.DataFrame({"Close": list(range(100))})
    validation_data = _get_final_backtest_data(
        data, use_validation_data=True, walk_forward=False
    )
    full_data = _get_final_backtest_data(
        data, use_validation_data=False, walk_forward=False
    )

    assert len(validation_data) == 30
    assert validation_data["Close"][0] == 70
    assert len(full_data) == 100


def test_evaluate_validation_period_preserves_rolling_context() -> None:
    """Verify validation evaluation carries rolling state across its boundary."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(12)]
    data = pl.DataFrame(
        {
            "Date": dates,
            "Close": [100.0 + i for i in range(12)],
        }
    )
    validation_data = data[8:]
    params = {"short_window": 2, "long_window": 3}

    contextual_results, contextual_metrics = evaluate_validation_period(
        data,
        validation_data,
        "Moving Average Crossover",
        params,
        "TEST",
    )
    isolated_results, isolated_metrics = run_backtest(
        validation_data,
        "Moving Average Crossover",
        params,
        "TEST",
    )

    assert contextual_results["Date"].to_list() == dates[8:]
    assert contextual_results["signal"].to_list() == [1.0] * 4
    assert contextual_results["position_change"].to_list() == [0.0] * 4
    assert contextual_results["cumulative_returns"][0] == pytest.approx(1.0 + 1 / 107)
    expected_cumulative_returns = (
        1 + contextual_results["strategy_returns"]
    ).cum_prod()
    assert contextual_results["cumulative_returns"].to_list() == pytest.approx(
        expected_cumulative_returns.to_list()
    )
    assert contextual_results["equity_curve"].to_list() == pytest.approx(
        (100_000 * expected_cumulative_returns).to_list()
    )
    assert contextual_results["cumulative_transaction_costs"].to_list() == (
        contextual_results["transaction_costs"].cum_sum().to_list()
    )
    assert contextual_metrics["Total Return"] > isolated_metrics["Total Return"]
    assert isolated_results["signal"].to_list()[:2] == [0.0, 0.0]


def test_evaluate_validation_period_uses_full_row_count_for_calmar() -> None:
    """Verify validation Calmar counts day 0 when prior context exists."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(10)]
    closes = [100.0, 102.0, 104.0, 106.0, 108.0, 110.0, 115.0, 105.0, 112.0, 120.0]
    data = pl.DataFrame({"Date": dates, "Close": closes})
    validation_data = data[6:]

    results, metrics = evaluate_validation_period(
        data,
        validation_data,
        "Buy and Hold",
        {},
        "TEST",
    )

    total_return = metrics["Total Return"]
    max_drawdown = abs(metrics["Max Drawdown"])
    assert len(results) == 4
    expected_calmar = (
        (1 + total_return) ** (TRADING_DAYS_PER_YEAR / len(results)) - 1
    ) / max_drawdown
    assert metrics["Calmar Ratio"] == pytest.approx(expected_calmar)


def test_evaluate_validation_period_cold_start_uses_n_minus_one_for_calmar() -> None:
    """Verify same-start validation falls back to n - 1 Calmar periods."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(5)]
    closes = [100.0, 105.0, 95.0, 102.0, 110.0]
    data = pl.DataFrame({"Date": dates, "Close": closes})

    results, metrics = evaluate_validation_period(
        data,
        data,
        "Buy and Hold",
        {},
        "TEST",
    )

    total_return = metrics["Total Return"]
    max_drawdown = abs(metrics["Max Drawdown"])
    assert len(results) == 5
    expected_calmar = (
        (1 + total_return) ** (TRADING_DAYS_PER_YEAR / (len(results) - 1)) - 1
    ) / max_drawdown
    assert metrics["Calmar Ratio"] == pytest.approx(expected_calmar)


def test_optimise_strategy_params_returns_test_metrics(monkeypatch):
    """Verify optimise_strategy_params evaluates best params on test data."""
    train_data = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, i) for i in range(1, 22)],
            "Close": [100 + i for i in range(21)],
        }
    )
    test_data = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 2, i) for i in range(1, 11)],
            "Close": [120 + i for i in range(10)],
        }
    )

    call_log: list[tuple[str, int] | tuple[str, int, int]] = []

    def mock_run_backtest(data, strategy_type, params, tickers, **_kwargs):
        call_log.append(("backtest", len(data)))
        return None, {
            "Sharpe Ratio": 1.0,
            "Total Return": 0.1,
            "Max Drawdown": -0.05,
        }

    def mock_evaluate_validation_period(
        context_data,
        validation_data,
        strategy_type,
        params,
        tickers,
        **_kwargs,
    ):
        call_log.append(("validation", len(context_data), len(validation_data)))
        return pl.DataFrame(), {
            "Sharpe Ratio": 0.5,
            "Total Return": 0.05,
            "Max Drawdown": -0.03,
        }

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest", mock_run_backtest
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_validation_period",
        mock_evaluate_validation_period,
    )

    _params, metrics = optimise_strategy_params(
        train_data,
        "Moving Average Crossover",
        {"short_window": [5], "long_window": [20]},
        "AAPL",
        test_data=test_data,
    )

    # Should have run backtests for each param combo on train + once on test
    assert call_log == [
        ("backtest", 21),
        ("validation", 31, 10),
    ]
    assert metrics["Sharpe Ratio"] == 0.5
    assert metrics["Total Return"] == 0.05


def test_optimise_strategy_params_skips_nan_sharpe(monkeypatch):
    """Verify optimisation ignores parameter sets with undefined Sharpe."""
    data = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, i) for i in range(1, 22)],
            "Close": [100 + i for i in range(21)],
        }
    )

    def mock_run_backtest(data, strategy_type, params, tickers, **_kwargs):
        sharpe = math.nan if params["short_window"] == 5 else 1.0
        return None, {
            "Sharpe Ratio": sharpe,
            "Total Return": 0.1,
            "Max Drawdown": -0.05,
        }

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest", mock_run_backtest
    )

    params, metrics = optimise_strategy_params(
        data,
        "Moving Average Crossover",
        {"short_window": [5, 10], "long_window": [20]},
        "AAPL",
    )

    assert params == {"short_window": 10, "long_window": 20}
    assert metrics["Sharpe Ratio"] == 1.0


def test_optimise_strategy_params_raises_when_all_sharpes_are_nan(monkeypatch):
    """Verify optimisation fails clearly when every candidate is untradeable."""
    data = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, i) for i in range(1, 22)],
            "Close": [100 + i for i in range(21)],
        }
    )

    def mock_run_backtest(data, strategy_type, params, tickers, **_kwargs):
        return None, {
            "Sharpe Ratio": math.nan,
            "Total Return": 0.0,
            "Max Drawdown": 0.0,
            "Trade Events": 0.0,
        }

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest", mock_run_backtest
    )

    with pytest.raises(ValueError, match="Parameter optimisation failed"):
        optimise_strategy_params(
            data,
            "Moving Average Crossover",
            {"short_window": [5, 10], "long_window": [20]},
            "AAPL",
        )


def test_optimise_strategy_params_skips_invalid_parameter_combinations(
    monkeypatch,
) -> None:
    """Verify optimisation does not run backtests for invalid grid values."""
    data = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, i) for i in range(1, 22)],
            "Close": [100 + i for i in range(21)],
        }
    )
    evaluated_params = []

    def mock_run_backtest(data, strategy_type, params, tickers, **_kwargs):
        evaluated_params.append(params)
        return None, {
            "Sharpe Ratio": 1.0,
            "Total Return": 0.1,
            "Max Drawdown": -0.05,
        }

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest", mock_run_backtest
    )

    params, _ = optimise_strategy_params(
        data,
        "Moving Average Crossover",
        {"short_window": [10, 30], "long_window": [20]},
        "AAPL",
    )

    assert evaluated_params == [{"short_window": 10, "long_window": 20}]
    assert params == {"short_window": 10, "long_window": 20}


def test_optimise_strategy_params_raises_when_all_combinations_are_invalid() -> None:
    """Verify optimisation reports invalid grids before running backtests."""
    data = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, i) for i in range(1, 22)],
            "Close": [100 + i for i in range(21)],
        }
    )

    with pytest.raises(ValueError, match="No valid parameter combinations"):
        optimise_strategy_params(
            data,
            "Pairs Trading",
            {"window": [20], "entry_z_score": [1.0], "exit_z_score": [1.0]},
            ["AAPL", "MSFT"],
        )


def test_optimise_buy_and_hold_ticker_uses_train_test_split(monkeypatch):
    """Verify buy-and-hold ticker selection uses train for ranking, test for eval."""
    mock_top_companies = [("AAPL", 1000000.0), ("GOOGL", 900000.0)]

    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(100)]
    mock_batch_data = pl.DataFrame(
        {
            "Date": dates,
            "AAPL": [100.0 + i for i in range(100)],
            "GOOGL": [200.0 + i for i in range(100)],
        }
    )

    backtest_calls = []

    class MockBacktester:
        def __init__(self, data, strategy, tickers):
            self.tickers = tickers
            backtest_calls.append(len(data))

        def run(self):
            return None

        def get_performance_metrics(self):
            returns = {"AAPL": 0.3, "GOOGL": 0.2}
            return {
                "Total Return": returns.get(self.tickers, 0.1),
                "Sharpe Ratio": 1.5,
                "Max Drawdown": -0.1,
            }

    def mock_backtest_init(data, strategy, tickers=None, **_kwargs):
        returns = {"AAPL": 0.3, "GOOGL": 0.2}
        assert tickers in returns
        return MockBacktester(data, strategy, tickers)

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.load_yfinance_data_many_tickers",
        lambda *_args, **_kwargs: mock_batch_data,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.Backtester", mock_backtest_init
    )

    best_ticker, params, metrics = optimise_buy_and_hold_ticker(
        mock_top_companies, datetime.date(2020, 1, 1), datetime.date(2020, 12, 31)
    )

    assert best_ticker == "AAPL"
    assert params == {}
    assert metrics["Total Return"] == 0.3
    assert backtest_calls == [70, 70, 30]


def test_importing_optimiser_does_not_import_streamlit_or_warn() -> None:
    """Verify importing optimiser does not load streamlit or emit warnings."""
    isolated_script = (
        "import logging, sys, types, warnings\n"
        "log_records = []\n"
        "class CaptureHandler(logging.Handler):\n"
        "    def emit(self, record):\n"
        "        if record.levelno >= logging.WARNING:\n"
        "            log_records.append(record.getMessage())\n"
        "logging.getLogger().addHandler(CaptureHandler())\n"
        "stub = types.ModuleType('quant_trading_strategy_backtester.backtester')\n"
        "stub.Backtester = object\n"
        "stub.DEFAULT_EXECUTION_PRICE = 'close'\n"
        "stub.DEFAULT_OPTIMISATION_METRIC = 'Sharpe Ratio'\n"
        "stub.EXECUTION_PRICE_MODES = ('close', 'next_open')\n"
        "stub.OPTIMISATION_METRICS = (\n"
        "    'Sharpe Ratio', 'Sortino Ratio', 'Calmar Ratio', 'Total Return'\n"
        ")\n"
        "stub.freeze_post_bankruptcy_results = object\n"
        "stub.simulate_pairs_positions = object\n"
        "stub.simulate_single_asset_positions = object\n"
        "stub.validate_execution_price = object\n"
        "stub.validate_optimisation_options = object\n"
        "sys.modules['quant_trading_strategy_backtester.backtester'] = stub\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    import quant_trading_strategy_backtester.optimiser\n"
        "assert 'streamlit' not in sys.modules, 'streamlit was imported'\n"
        "assert not caught, f'Unexpected warnings: {caught}'\n"
        "assert not log_records, f'Unexpected log warnings: {log_records}'\n"
    )
    isolated_result = subprocess.run(
        [sys.executable, "-c", isolated_script],
        capture_output=True,
        text=True,
        check=False,
    )

    assert isolated_result.returncode == 0, isolated_result.stderr
    assert "No runtime found" not in isolated_result.stderr
    assert "streamlit" not in isolated_result.stderr.lower()

    direct_script = (
        "import logging, warnings\n"
        "log_records = []\n"
        "class CaptureHandler(logging.Handler):\n"
        "    def emit(self, record):\n"
        "        if record.levelno >= logging.WARNING:\n"
        "            log_records.append(record.getMessage())\n"
        "logging.getLogger().addHandler(CaptureHandler())\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    import quant_trading_strategy_backtester.optimiser\n"
        "assert not caught, f'Unexpected warnings: {caught}'\n"
        "assert not log_records, f'Unexpected log warnings: {log_records}'\n"
    )
    direct_result = subprocess.run(
        [sys.executable, "-c", direct_script],
        capture_output=True,
        text=True,
        check=False,
    )

    assert direct_result.returncode == 0, direct_result.stderr
    assert "No runtime found" not in direct_result.stderr


def test_optimise_strategy_params_invokes_callbacks(monkeypatch) -> None:
    """Verify parameter optimisation invokes progress and status callbacks."""
    data = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, i) for i in range(1, 22)],
            "Close": [100.0 + i for i in range(21)],
        }
    )

    def mock_run_backtest(data, strategy_type, params, tickers, **_kwargs):
        return None, {
            "Sharpe Ratio": float(params["short_window"]),
            "Total Return": 0.1,
            "Max Drawdown": -0.05,
        }

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest", mock_run_backtest
    )

    progress_events: list[tuple[int, int, str]] = []
    status_messages: list[str] = []

    optimise_strategy_params(
        data,
        "Moving Average Crossover",
        {"short_window": [5, 10, 15], "long_window": [20]},
        "AAPL",
        progress_callback=lambda current, total, msg: progress_events.append(
            (current, total, msg)
        ),
        status_callback=status_messages.append,
    )

    assert progress_events == [
        (1, 3, "Evaluating parameter combination 1 / 3"),
        (2, 3, "Evaluating parameter combination 2 / 3"),
        (3, 3, "Evaluating parameter combination 3 / 3"),
    ]
    assert len(status_messages) == 1
    assert "3 valid combinations" in status_messages[0]
    assert "21 training rows" in status_messages[0]


def test_optimise_buy_and_hold_ticker_invokes_callbacks() -> None:
    """Verify buy-and-hold ticker selection reports progress and status."""
    top_companies = [("AAPL", 2.0), ("MSFT", 1.0)]
    mock_batch_data = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, i) for i in range(1, 32)],
            "AAPL": [100.0 + i for i in range(31)],
            "MSFT": [100.0 + i for i in range(31)],
        }
    )

    progress_events: list[tuple[int, int, str]] = []
    status_messages: list[str] = []

    optimise_buy_and_hold_ticker(
        top_companies,
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 31),
        progress_callback=lambda current, total, msg: progress_events.append(
            (current, total, msg)
        ),
        status_callback=status_messages.append,
        load_many_tickers=lambda *_args, **_kwargs: mock_batch_data,
    )

    assert progress_events == [
        (1, 2, "Evaluating ticker 1 / 2: AAPL"),
        (2, 2, "Evaluating ticker 2 / 2: MSFT"),
    ]
    assert len(status_messages) == 1
    assert "evaluated 2 of 2 candidates" in status_messages[0]


def test_optimise_single_ticker_strategy_ticker_invokes_callbacks(
    monkeypatch,
) -> None:
    """Verify single-ticker selection reports progress and status."""
    top_companies = [("AAPL", 2.0), ("GOOGL", 1.5), ("MSFT", 1.0)]
    mock_batch_data = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, i) for i in range(1, 32)],
            "AAPL": [100.0 + i for i in range(31)],
            "GOOGL": [100.0 + i for i in range(31)],
            "MSFT": [100.0 + i for i in range(31)],
        }
    )

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest",
        lambda *_args, **_kwargs: (None, {"Sharpe Ratio": 1.2}),
    )

    progress_events: list[tuple[int, int, str]] = []
    status_messages: list[str] = []

    optimise_single_ticker_strategy_ticker(
        top_companies,
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 31),
        "Mean Reversion",
        {"window": 10, "std_dev": 2.0},
        progress_callback=lambda current, total, msg: progress_events.append(
            (current, total, msg)
        ),
        status_callback=status_messages.append,
        load_many_tickers=lambda *_args, **_kwargs: mock_batch_data,
    )

    assert progress_events == [
        (1, 3, "Evaluating ticker 1 / 3: AAPL"),
        (2, 3, "Evaluating ticker 2 / 3: GOOGL"),
        (3, 3, "Evaluating ticker 3 / 3: MSFT"),
    ]
    assert len(status_messages) == 1
    assert "evaluated 3 of 3 candidates" in status_messages[0]


def test_optimise_pairs_trading_tickers_invokes_callbacks(monkeypatch) -> None:
    """Verify pairs ticker selection reports progress and status messages."""
    top_companies = [("AAPL", 3.0), ("GOOGL", 2.0), ("MSFT", 1.0)]
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(20)]
    mock_batch_data = pl.DataFrame(
        {
            "Date": dates,
            "AAPL": [100.0 + i * 0.1 for i in range(20)],
            "GOOGL": [200.0 + i * 0.2 for i in range(20)],
            "MSFT": [300.0 + i * 0.3 for i in range(20)],
        }
    )

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.load_yfinance_data_many_tickers",
        lambda *_args, **_kwargs: mock_batch_data,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.is_same_company",
        lambda *_args: False,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_cointegration",
        lambda *_args, **_kwargs: _cointegration_result(True),
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest",
        lambda *_args, **_kwargs: (None, {"Sharpe Ratio": 1.5}),
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_validation_period",
        lambda *_args, **_kwargs: (pl.DataFrame(), {"Sharpe Ratio": 1.1}),
    )

    progress_events: list[tuple[int, int, str]] = []
    status_messages: list[str] = []

    optimise_pairs_trading_tickers(
        top_companies,
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 20),
        {"window": [10], "entry_z_score": [2.0], "exit_z_score": [0.5]},
        optimise=True,
        progress_callback=lambda current, total, msg: progress_events.append(
            (current, total, msg)
        ),
        status_callback=status_messages.append,
    )

    assert [(c, t) for c, t, _ in progress_events] == [(1, 3), (2, 3), (3, 3)]
    assert "AAPL vs. GOOGL" in progress_events[0][2]
    assert "AAPL vs. MSFT" in progress_events[1][2]
    assert "GOOGL vs. MSFT" in progress_events[2][2]
    assert len(status_messages) == 2
    assert "evaluated 3 of 3 candidate pairs" in status_messages[0]
    assert "rejected 0" in status_messages[0]
    assert "1 valid combinations per cointegrated pair" in status_messages[1]


def test_run_optimisation_walk_forward_invokes_callbacks() -> None:
    """Verify run_optimisation forwards progress, status, and fold hooks."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(60)]
    data = pl.DataFrame({"Date": dates, "Close": [100.0 + i * 0.5 for i in range(60)]})

    progress_events: list[tuple[int, int, str]] = []
    status_messages: list[str] = []
    received_folds: list[list[dict[str, Any]]] = []

    run_optimisation(
        data,
        "Moving Average Crossover",
        {"short_window": [3, 5], "long_window": [10]},
        datetime.date(2020, 1, 1),
        datetime.date(2020, 3, 1),
        "TEST",
        walk_forward=True,
        progress_callback=lambda current, total, msg: progress_events.append(
            (current, total, msg)
        ),
        status_callback=status_messages.append,
        fold_results_callback=received_folds.append,
    )

    assert len(progress_events) == 10
    assert progress_events[0][:2] == (1, 10)
    assert progress_events[-1][:2] == (10, 10)
    assert len(status_messages) == 1
    assert (
        "2 valid combinations across 5 expanding walk-forward folds"
        in (status_messages[0])
    )
    assert len(received_folds) == 1
    assert len(received_folds[0]) == 5


def test_optimise_single_ticker_picks_first_valid_parameter_combination(
    monkeypatch,
) -> None:
    """Verify ticker selection skips invalid leading parameter combinations."""
    top_companies = [("AAPL", 2.0), ("MSFT", 1.0)]
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(40)]
    mock_data = pl.DataFrame(
        {"Date": dates, "Close": [100.0 + i * 0.5 for i in range(40)]}
    )
    used_params: list[dict[str, Any]] = []

    def tracking_run_backtest(
        data,
        strategy_type,
        params,
        tickers,
        initial_capital=100_000.0,
        transaction_cost_bps=5.0,
        slippage_bps=3.0,
    ):
        used_params.append(
            {
                "params": params,
                "initial_capital": initial_capital,
                "transaction_cost_bps": transaction_cost_bps,
                "slippage_bps": slippage_bps,
            }
        )
        return None, {"Sharpe Ratio": 1.0 if tickers == "AAPL" else 2.0}

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest",
        tracking_run_backtest,
    )

    best_ticker = optimise_single_ticker_strategy_ticker(
        top_companies,
        dates[0],
        dates[-1],
        "Moving Average Crossover",
        {"short_window": [25, 10], "long_window": [20, 50]},
        load_one_ticker=lambda *_args, **_kwargs: mock_data,
        initial_capital=250_000.0,
        transaction_cost_bps=12.0,
        slippage_bps=6.0,
        optimise=False,
    )

    assert best_ticker == "MSFT"
    # (25, 20) fails short_window < long_window; (25, 50) is first valid.
    assert used_params == [
        {
            "params": {"short_window": 25, "long_window": 50},
            "initial_capital": 250_000.0,
            "transaction_cost_bps": 12.0,
            "slippage_bps": 6.0,
        },
        {
            "params": {"short_window": 25, "long_window": 50},
            "initial_capital": 250_000.0,
            "transaction_cost_bps": 12.0,
            "slippage_bps": 6.0,
        },
    ]


def test_optimise_single_ticker_raises_when_no_valid_parameter_combination() -> None:
    """Verify ticker selection fails when no parameter combo is valid."""
    with pytest.raises(ValueError, match="No valid parameter combinations"):
        optimise_single_ticker_strategy_ticker(
            [("AAPL", 2.0)],
            datetime.date(2020, 1, 1),
            datetime.date(2020, 3, 1),
            "Moving Average Crossover",
            {"short_window": [30, 40], "long_window": [20]},
        )


def test_trading_assumptions_propagate_through_optimiser() -> None:
    """Verify custom capital and cost assumptions flow through optimiser."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(72)]
    closes = [100.0 + (i % 10) * 1.5 + i * 0.2 for i in range(72)]
    data = pl.DataFrame({"Date": dates, "Close": closes})

    low_cost_results, low_cost_metrics = run_backtest(
        data,
        "Moving Average Crossover",
        {"short_window": 3, "long_window": 8},
        "AAPL",
        initial_capital=50_000.0,
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    high_cost_results, high_cost_metrics = run_backtest(
        data,
        "Moving Average Crossover",
        {"short_window": 3, "long_window": 8},
        "AAPL",
        initial_capital=250_000.0,
        transaction_cost_bps=50.0,
        slippage_bps=25.0,
    )

    assert low_cost_results["equity_curve"][0] == pytest.approx(50_000.0)
    assert high_cost_results["equity_curve"][0] == pytest.approx(250_000.0)
    assert high_cost_metrics["Total Costs"] > low_cost_metrics["Total Costs"]
    assert high_cost_metrics["Total Return"] < low_cost_metrics["Total Return"]

    val_results, val_metrics = evaluate_validation_period(
        data,
        data[50:],
        "Moving Average Crossover",
        {"short_window": 3, "long_window": 8},
        "AAPL",
        initial_capital=200_000.0,
        transaction_cost_bps=50.0,
        slippage_bps=25.0,
    )
    val_zero_results, val_zero_metrics = evaluate_validation_period(
        data,
        data[50:],
        "Moving Average Crossover",
        {"short_window": 3, "long_window": 8},
        "AAPL",
        initial_capital=200_000.0,
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    assert val_zero_results["equity_curve"][0] == pytest.approx(
        200_000.0 * (1 + val_zero_results["strategy_returns"][0])
    )
    assert val_metrics["Total Costs"] > val_zero_metrics["Total Costs"]
    assert val_results["equity_curve"][-1] < val_zero_results["equity_curve"][-1]

    _, wf_high_metrics, wf_high_folds = walk_forward_optimise(
        data,
        "Moving Average Crossover",
        {"short_window": [3], "long_window": [8]},
        "AAPL",
        n_folds=3,
        initial_capital=300_000.0,
        transaction_cost_bps=50.0,
        slippage_bps=25.0,
    )
    _, wf_zero_metrics, wf_zero_folds = walk_forward_optimise(
        data,
        "Moving Average Crossover",
        {"short_window": [3], "long_window": [8]},
        "AAPL",
        n_folds=3,
        initial_capital=300_000.0,
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    wf_stitched, _ = stitch_walk_forward_oos_results(
        wf_high_folds,
        initial_capital=300_000.0,
        transaction_cost_bps=50.0,
        slippage_bps=25.0,
    )
    assert wf_stitched["equity_curve"][0] == pytest.approx(
        300_000.0 * (1 + wf_stitched["strategy_returns"][0])
    )
    assert wf_high_metrics["Total Costs"] > wf_zero_metrics["Total Costs"]
    assert len(wf_high_folds) == len(wf_zero_folds) == 3


def test_optimise_buy_and_hold_and_pairs_forward_trading_assumptions(
    monkeypatch,
) -> None:
    """Verify buy-and-hold and pairs ticker selection forward assumptions."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(30)]
    single_data = pl.DataFrame(
        {"Date": dates, "Close": [100.0 + i * 0.5 for i in range(30)]}
    )
    pair_data = pl.DataFrame(
        {
            "Date": dates,
            "Close_1": [100.0 + i * 0.5 for i in range(30)],
            "Close_2": [200.0 + i * 1.0 for i in range(30)],
        }
    )

    _, _, bh_zero = optimise_buy_and_hold_ticker(
        [("AAPL", 1.0)],
        dates[0],
        dates[-1],
        load_one_ticker=lambda *_a: single_data,
        initial_capital=150_000.0,
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    _, _, bh_high = optimise_buy_and_hold_ticker(
        [("AAPL", 1.0)],
        dates[0],
        dates[-1],
        load_one_ticker=lambda *_a: single_data,
        initial_capital=150_000.0,
        transaction_cost_bps=40.0,
        slippage_bps=20.0,
    )
    assert bh_high["Total Costs"] > bh_zero["Total Costs"]
    assert bh_high["Total Return"] < bh_zero["Total Return"]

    captured_pair_kwargs: list[dict[str, float]] = []

    def tracking_run_backtest(
        data,
        strategy_type,
        params,
        tickers,
        initial_capital=100_000.0,
        transaction_cost_bps=5.0,
        slippage_bps=3.0,
    ):
        captured_pair_kwargs.append(
            {
                "initial_capital": initial_capital,
                "transaction_cost_bps": transaction_cost_bps,
                "slippage_bps": slippage_bps,
            }
        )
        return None, {"Sharpe Ratio": 1.5}

    def tracking_eval(
        context_data,
        validation_data,
        strategy_type,
        params,
        tickers,
        initial_capital=100_000.0,
        transaction_cost_bps=5.0,
        slippage_bps=3.0,
    ):
        captured_pair_kwargs.append(
            {
                "initial_capital": initial_capital,
                "transaction_cost_bps": transaction_cost_bps,
                "slippage_bps": slippage_bps,
            }
        )
        return pl.DataFrame(), {"Sharpe Ratio": 1.2}

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_cointegration",
        lambda *_a, **_k: _cointegration_result(True),
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest",
        tracking_run_backtest,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_validation_period",
        tracking_eval,
    )

    optimise_pairs_trading_tickers(
        [("AAPL", 2.0), ("MSFT", 1.0)],
        dates[0],
        dates[-1],
        {"window": 10, "entry_z_score": 2.0, "exit_z_score": 0.5},
        optimise=False,
        load_two_tickers=lambda *_a: pair_data,
        same_company_check=lambda *_a: False,
        initial_capital=175_000.0,
        transaction_cost_bps=15.0,
        slippage_bps=7.5,
    )

    assert captured_pair_kwargs == [
        {
            "initial_capital": 175_000.0,
            "transaction_cost_bps": 15.0,
            "slippage_bps": 7.5,
        },
        {
            "initial_capital": 175_000.0,
            "transaction_cost_bps": 15.0,
            "slippage_bps": 7.5,
        },
    ]


def test_count_candidate_pairs_uses_company_ciks_without_yfinance_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CIK filtering excludes dual-class pairs with zero Yahoo calls."""
    monkeypatch.setattr(
        "yfinance.Ticker",
        lambda *_args, **_kwargs: pytest.fail("Yahoo Finance should not be called"),
    )
    top_companies = [
        ("GOOG", 5.0),
        ("GOOGL", 4.5),
        ("FOX", 3.0),
        ("FOXA", 2.5),
        ("MSFT", 1.0),
    ]
    ciks = {
        "GOOG": "0001652044",
        "GOOGL": "0001652044",
        "FOX": "0001754301",
        "FOXA": "0001754301",
        "MSFT": "0000789019",
    }

    # C(5, 2) = 10 total pairs minus (GOOG, GOOGL) and (FOX, FOXA) = 8.
    assert count_candidate_pairs(top_companies, company_ciks=ciks) == 8


def test_count_candidate_pairs_fallback_bounds_yfinance_calls_to_n(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify fallback filtering makes at most N Yahoo .info lookups."""
    names = {
        "GOOG": "Alphabet Inc.",
        "GOOGL": "Alphabet Inc.",
        "AAPL": "Apple Inc.",
        "MSFT": "Microsoft Corporation",
        "NVDA": "NVIDIA Corporation",
    }
    info_calls: list[str] = []

    def mock_ticker(symbol: str):
        class MockTicker:
            @property
            def info(self) -> dict[str, str]:
                info_calls.append(symbol)
                return {"longName": names[symbol]}

        return MockTicker()

    monkeypatch.setattr("yfinance.Ticker", mock_ticker)
    top_companies = [(ticker, float(idx + 1)) for idx, ticker in enumerate(names)]

    # C(5, 2) = 10 pairs minus (GOOG, GOOGL) = 9, with <= 5 Yahoo calls.
    assert count_candidate_pairs(top_companies) == 9
    assert len(info_calls) == 5


def test_optimise_pairs_trading_tickers_batch_downloads_once_and_joins_pairs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify pair selection batch-downloads once and drops nulls per pair."""
    monkeypatch.setattr(
        "yfinance.Ticker",
        lambda *_args, **_kwargs: pytest.fail("Yahoo Finance should not be called"),
    )
    top_companies = [
        ("AAPL", 4.0),
        ("MSFT", 3.0),
        ("GOOG", 2.0),
        ("GOOGL", 1.5),
    ]
    ciks = {
        "AAPL": "0000320193",
        "MSFT": "0000789019",
        "GOOG": "0001652044",
        "GOOGL": "0001652044",
    }
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(10)]
    batch_data = pl.DataFrame(
        {
            "Date": dates,
            "AAPL": [100.0 + i for i in range(10)],
            "MSFT": [None if i == 0 else 200.0 + i for i in range(10)],
            "GOOG": [300.0 + i for i in range(10)],
            "GOOGL": [310.0 + i for i in range(10)],
        }
    )

    batch_calls: list[tuple[str, ...]] = []
    seen_train_lengths: dict[tuple[str, str], int] = {}

    def mock_load_many(tickers, start_date, end_date):
        batch_calls.append(tuple(tickers))
        return batch_data

    def mock_run_backtest(data, strategy_type, params, tickers, **_kwargs):
        pair = tuple(tickers)
        seen_train_lengths[pair] = len(data)
        sharpe = 2.5 if pair == ("AAPL", "GOOG") else 1.0
        return None, {
            "Sharpe Ratio": sharpe,
            "Total Return": 0.1,
            "Max Drawdown": -0.05,
        }

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_cointegration",
        lambda *_args, **_kwargs: _cointegration_result(True),
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest",
        mock_run_backtest,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_validation_period",
        lambda *_args, **_kwargs: (pl.DataFrame(), {"Sharpe Ratio": 2.0}),
    )

    best_pair, _, metrics = optimise_pairs_trading_tickers(
        top_companies,
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 11),
        {"window": 5, "entry_z_score": 2.0, "exit_z_score": 0.5},
        optimise=False,
        load_many_tickers=mock_load_many,
        company_ciks=ciks,
    )

    # Single batch call for unique tickers, and (GOOG, GOOGL) excluded by CIK.
    assert batch_calls == [("AAPL", "MSFT", "GOOG", "GOOGL")]
    assert ("GOOG", "GOOGL") not in seen_train_lengths
    # AAPL/GOOG retains all 10 rows (7 train); AAPL/MSFT drops day 0 (6 train).
    assert seen_train_lengths[("AAPL", "GOOG")] == 7
    assert seen_train_lengths[("AAPL", "MSFT")] == 6
    assert best_pair == ("AAPL", "GOOG")
    assert metrics["Sharpe Ratio"] == 2.0


def test_optimise_pairs_trading_tickers_honours_load_two_tickers_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify explicit load_two_tickers override bypasses batch downloads."""
    top_companies = [("AAPL", 3.0), ("MSFT", 2.0), ("GOOGL", 1.0)]
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(10)]
    pair_frame = pl.DataFrame(
        {
            "Date": dates,
            "Close_1": [100.0 + i for i in range(10)],
            "Close_2": [200.0 + i for i in range(10)],
        }
    )
    pair_calls: list[tuple[str, str]] = []

    def custom_pair_loader(ticker1, ticker2, start_date, end_date):
        pair_calls.append((ticker1, ticker2))
        return pair_frame

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.load_yfinance_data_many_tickers",
        lambda *_args, **_kwargs: pytest.fail("Batch loader must not be called"),
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.is_same_company",
        lambda *_args: False,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_cointegration",
        lambda *_args, **_kwargs: _cointegration_result(True),
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest",
        lambda *_args, **_kwargs: (None, {"Sharpe Ratio": 1.2}),
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_validation_period",
        lambda *_args, **_kwargs: (pl.DataFrame(), {"Sharpe Ratio": 1.0}),
    )

    optimise_pairs_trading_tickers(
        top_companies,
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 11),
        {"window": 5, "entry_z_score": 2.0, "exit_z_score": 0.5},
        optimise=False,
        load_two_tickers=custom_pair_loader,
    )

    assert pair_calls == [("AAPL", "MSFT"), ("AAPL", "GOOGL"), ("MSFT", "GOOGL")]


def _make_pairs_transition_data(n_rows: int = 36) -> pl.DataFrame:
    """Build deterministic cointegrated pair prices with spread excursions."""
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    # Use oscillating Close_2 so rolling variance is always strictly positive
    # and rolling OLS beta remains positive and well-conditioned.
    close_2 = [100.0 + 2.0 * (i % 4) + 0.4 * i for i in range(n_rows)]
    # Add spread deviations that trigger long and short entries across windows.
    spread_offsets = [
        0.2,
        -0.2,
        0.1,
        -0.1,
        0.2,
        -0.1,
        0.1,
        -0.2,
        0.15,
        -0.15,
        0.1,
        -0.1,
        0.05,
        -0.05,
        -4.0,
        -6.0,
        -8.0,
        -10.0,
        -0.5,
        0.5,
        5.0,
        7.0,
        9.0,
        0.0,
    ]
    close_1 = [
        1.5 * close_2[i] + spread_offsets[i % len(spread_offsets)]
        for i in range(n_rows)
    ]
    return pl.DataFrame({"Date": dates, "Close_1": close_1, "Close_2": close_2})


def test_evaluate_validation_period_reconciles_single_asset_fold_transition() -> None:
    """Verify single-asset fold transitions earn prior return and pay costs."""
    closes = [
        100.0,
        100.0,
        100.0,
        100.0,
        100.0,
        110.0,
        120.0,
        130.0,
        120.0,
        115.0,
        117.0,
        110.0,
    ]
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i)
        for i in range(len(closes))
    ]
    data = pl.DataFrame({"Date": dates, "Close": closes})
    tx_bps = 20.0
    slip_bps = 10.0
    cost_rate = (tx_bps + slip_bps) / 10_000

    # Fold 1 (bars 6..9) uses window=3, which enters LONG (+1.0) on bar 9.
    fold_1_params = {"window": 3, "std_dev": 0.5}
    fold_1_results, _ = evaluate_validation_period(
        data[:10],
        data[6:10],
        "Mean Reversion",
        fold_1_params,
        "TEST",
        transaction_cost_bps=tx_bps,
        slippage_bps=slip_bps,
    )
    assert fold_1_results["signal"][-1] == pytest.approx(1.0)

    # Fold 2 (bars 10..11) uses window=8, which was already SHORT (-1.0) on
    # bar 9 and remains SHORT (-1.0) on bar 10.
    fold_2_params = {"window": 8, "std_dev": 0.5}
    unreconciled_results, _ = evaluate_validation_period(
        data,
        data[10:],
        "Mean Reversion",
        fold_2_params,
        "TEST",
        transaction_cost_bps=tx_bps,
        slippage_bps=slip_bps,
    )
    assert unreconciled_results["signal"][0] == pytest.approx(-1.0)
    assert unreconciled_results["position_change"][0] == pytest.approx(0.0)
    assert unreconciled_results["trade_turnover"][0] == pytest.approx(0.0)

    prior_position = PortfolioPosition(signal=float(fold_1_results["signal"][-1]))
    fold_2_results, fold_2_metrics = evaluate_validation_period(
        data,
        data[10:],
        "Mean Reversion",
        fold_2_params,
        "TEST",
        transaction_cost_bps=tx_bps,
        slippage_bps=slip_bps,
        prior_position=prior_position,
    )

    # On bar 10 (Close=117.0), window=8 has mean=114.0 and upper_band=119.16.
    # Seeded from Fold 1's LONG (+1.0), price >= mean exits cleanly to FLAT
    # (0.0) instead of carrying Fold 2's phantom training-window SHORT (-1.0).
    expected_asset_ret = (117.0 - 115.0) / 115.0
    expected_gross_ret = 1.0 * expected_asset_ret
    expected_cost = max(1.0 + expected_gross_ret, 0.0) * 1.0 * cost_rate
    expected_net_ret = expected_gross_ret - expected_cost

    assert fold_2_results["signal"][0] == pytest.approx(0.0)
    assert fold_2_results["gross_strategy_returns"][0] == pytest.approx(
        expected_gross_ret
    )
    assert fold_2_results["position_change"][0] == pytest.approx(-1.0)
    assert fold_2_results["trade_turnover"][0] == pytest.approx(1.0)
    assert fold_2_results["transaction_costs"][0] == pytest.approx(expected_cost)
    assert fold_2_results["strategy_returns"][0] == pytest.approx(expected_net_ret)
    assert fold_2_results["cumulative_returns"][0] == pytest.approx(
        1.0 + expected_net_ret
    )
    assert fold_2_results["equity_curve"][0] == pytest.approx(
        100_000.0 * (1.0 + expected_net_ret)
    )
    assert fold_2_metrics["Total Costs"] == pytest.approx(
        float(fold_2_results["transaction_costs"].sum())
    )
    assert fold_2_metrics["Total Return"] == pytest.approx(
        float(fold_2_results["cumulative_returns"][-1]) - 1.0
    )

    # Stitching and trade ledger must capture the boundary exit accurately.
    stitched_results, _ = stitch_walk_forward_oos_results(
        [
            {"fold": 1, "oos_results": fold_1_results},
            {"fold": 2, "oos_results": fold_2_results},
        ],
        transaction_cost_bps=tx_bps,
        slippage_bps=slip_bps,
    )
    ledger = build_trade_ledger(stitched_results)
    boundary_rows = ledger.filter(pl.col("Date") == dates[10])
    assert boundary_rows.height == 1
    assert boundary_rows["Action"][0] == "Exit Long"
    assert boundary_rows["Previous Signal"][0] == pytest.approx(1.0)
    assert boundary_rows["Signal"][0] == pytest.approx(0.0)
    assert boundary_rows["Position Change"][0] == pytest.approx(-1.0)
    assert boundary_rows["Turnover"][0] == pytest.approx(1.0)
    assert boundary_rows["Gross Return"][0] == pytest.approx(expected_gross_ret)
    assert boundary_rows["Transaction Costs"][0] == pytest.approx(expected_cost)
    assert boundary_rows["Net Return"][0] == pytest.approx(expected_net_ret)

    # Verify a boundary flip when bar 10 gaps above Fold 2's upper band.
    gap_closes = list(closes)
    gap_closes[10] = 135.0
    gap_data = pl.DataFrame({"Date": dates, "Close": gap_closes})
    flip_results, _ = evaluate_validation_period(
        gap_data,
        gap_data[10:],
        "Mean Reversion",
        fold_2_params,
        "TEST",
        transaction_cost_bps=tx_bps,
        slippage_bps=slip_bps,
        prior_position=prior_position,
    )
    gap_asset_ret = (135.0 - 115.0) / 115.0
    assert flip_results["signal"][0] == pytest.approx(-1.0)
    assert flip_results["position_change"][0] == pytest.approx(-2.0)
    assert flip_results["trade_turnover"][0] == pytest.approx(2.0)
    assert flip_results["gross_strategy_returns"][0] == pytest.approx(gap_asset_ret)
    assert flip_results["transaction_costs"][0] == pytest.approx(
        max(1.0 + gap_asset_ret, 0.0) * 2.0 * cost_rate
    )


def test_evaluate_validation_period_reconciles_pairs_fold_transition() -> None:
    """Verify pairs fold transitions seed locked weights and price flips."""
    data = _make_pairs_transition_data(24)
    tx_bps = 15.0
    slip_bps = 5.0
    cost_rate = (tx_bps + slip_bps) / 10_000

    # Fold 1 (bars 12..19) ends SHORT (-1.0) with window=5 entry-locked weights.
    fold_1_params = {"window": 5, "entry_z_score": 1.0, "exit_z_score": 0.2}
    fold_1_results, _ = evaluate_validation_period(
        data[:20],
        data[12:20],
        "Pairs Trading",
        fold_1_params,
        ["A", "B"],
        transaction_cost_bps=tx_bps,
        slippage_bps=slip_bps,
    )
    assert fold_1_results["signal"][-1] == pytest.approx(-1.0)
    prior_w1 = float(fold_1_results["leg_1_weight"][-1])
    prior_w2 = float(fold_1_results["leg_2_weight"][-1])
    assert prior_w1 < 0.0
    assert prior_w2 > 0.0

    # Without seeding, Fold 2 (window=7) carries hypothetical bar-18 weights.
    fold_2_params = {"window": 7, "entry_z_score": 1.0, "exit_z_score": 0.2}
    unreconciled_results, _ = evaluate_validation_period(
        data,
        data[20:],
        "Pairs Trading",
        fold_2_params,
        ["A", "B"],
        transaction_cost_bps=tx_bps,
        slippage_bps=slip_bps,
    )
    assert unreconciled_results["trade_turnover"][0] == pytest.approx(0.0)
    stale_w1 = float(unreconciled_results["leg_1_weight"][0])
    assert not math.isclose(stale_w1, prior_w1, rel_tol=1e-9, abs_tol=1e-9)

    prior_pos = PortfolioPosition(
        signal=float(fold_1_results["signal"][-1]),
        leg_1_weight=prior_w1,
        leg_2_weight=prior_w2,
    )
    fold_2_results, fold_2_metrics = evaluate_validation_period(
        data,
        data[20:],
        "Pairs Trading",
        fold_2_params,
        ["A", "B"],
        transaction_cost_bps=tx_bps,
        slippage_bps=slip_bps,
        prior_position=prior_pos,
    )

    # Seeded from Fold 1's SHORT, bar 20 stays SHORT with Fold 1's locked
    # weights rather than adopting stale training-window weights.
    assert fold_2_results["signal"][0] == pytest.approx(-1.0)
    assert fold_2_results["leg_1_weight"][0] == pytest.approx(prior_w1)
    assert fold_2_results["leg_2_weight"][0] == pytest.approx(prior_w2)

    a1_ret = (data["Close_1"][20] - data["Close_1"][19]) / data["Close_1"][19]
    a2_ret = (data["Close_2"][20] - data["Close_2"][19]) / data["Close_2"][19]
    expected_gross = prior_w1 * a1_ret + prior_w2 * a2_ret

    assert fold_2_results["gross_strategy_returns"][0] == pytest.approx(expected_gross)
    assert fold_2_results["position_change"][0] == pytest.approx(0.0)
    assert fold_2_results["leg_1_weight_change"][0] == pytest.approx(0.0)
    assert fold_2_results["leg_2_weight_change"][0] == pytest.approx(0.0)
    assert fold_2_results["trade_turnover"][0] == pytest.approx(0.0)
    assert fold_2_results["pair_turnover"][0] == pytest.approx(0.0)
    assert fold_2_results["transaction_costs"][0] == pytest.approx(0.0)
    assert fold_2_results["strategy_returns"][0] == pytest.approx(expected_gross)
    assert fold_2_metrics["Total Costs"] == pytest.approx(
        float(fold_2_results["transaction_costs"].sum())
    )

    # Verify a signal flip across the boundary (LONG prior -> SHORT target)
    # computes fresh bar-20 entry weights and charges full flip turnover.
    flip_prior = PortfolioPosition(signal=1.0, leg_1_weight=0.6, leg_2_weight=-0.4)
    flip_results, _ = evaluate_validation_period(
        data,
        data[20:],
        "Pairs Trading",
        fold_2_params,
        ["A", "B"],
        transaction_cost_bps=tx_bps,
        slippage_bps=slip_bps,
        prior_position=flip_prior,
    )
    bar_20_hr = float(flip_results["hedge_ratio"][0])
    l1_notional = abs(float(data["Close_1"][20]))
    l2_notional = abs(bar_20_hr * float(data["Close_2"][20]))
    gross_notional = l1_notional + l2_notional
    fresh_w1 = -l1_notional / gross_notional
    fresh_w2 = l2_notional / gross_notional

    flip_gross = 0.6 * a1_ret - 0.4 * a2_ret
    flip_l1_change = fresh_w1 - 0.6
    flip_l2_change = fresh_w2 - (-0.4)
    drifted_w1 = 0.6 * (1.0 + a1_ret) / (1.0 + flip_gross)
    drifted_w2 = -0.4 * (1.0 + a2_ret) / (1.0 + flip_gross)
    flip_turnover = abs(fresh_w1 - drifted_w1) + abs(fresh_w2 - drifted_w2)
    flip_cost = max(1.0 + flip_gross, 0.0) * flip_turnover * cost_rate

    assert flip_results["signal"][0] == pytest.approx(-1.0)
    assert flip_results["leg_1_weight"][0] == pytest.approx(fresh_w1)
    assert flip_results["leg_2_weight"][0] == pytest.approx(fresh_w2)
    assert flip_results["gross_strategy_returns"][0] == pytest.approx(flip_gross)
    assert flip_results["position_change"][0] == pytest.approx(-2.0)
    assert flip_results["leg_1_weight_change"][0] == pytest.approx(flip_l1_change)
    assert flip_results["leg_2_weight_change"][0] == pytest.approx(flip_l2_change)
    assert flip_results["trade_turnover"][0] == pytest.approx(flip_turnover)
    assert flip_results["pair_turnover"][0] == pytest.approx(flip_turnover)
    assert flip_results["transaction_costs"][0] == pytest.approx(flip_cost)
    assert flip_results["strategy_returns"][0] == pytest.approx(flip_gross - flip_cost)


def test_walk_forward_identical_params_matches_continuous_backtest() -> None:
    """Verify identical fold params produce zero spurious transition costs."""
    tx_bps = 25.0
    slip_bps = 10.0

    # Single-asset continuity check with oscillating prices and active trades.
    n_rows = 48
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    closes = [100.0 + 8.0 * math.sin(i * 0.7) + 0.1 * i for i in range(n_rows)]
    single_data = pl.DataFrame({"Date": dates, "Close": closes})
    single_params = {"window": 4, "std_dev": 0.8}

    _, wf_single_metrics, wf_single_folds = walk_forward_optimise(
        single_data,
        "Mean Reversion",
        {"window": [4], "std_dev": [0.8]},
        "TEST",
        n_folds=3,
        transaction_cost_bps=tx_bps,
        slippage_bps=slip_bps,
    )
    stitched_single, _ = stitch_walk_forward_oos_results(
        wf_single_folds,
        transaction_cost_bps=tx_bps,
        slippage_bps=slip_bps,
    )
    single_oos_data = get_walk_forward_oos_data(single_data, n_folds=3)
    continuous_single, continuous_single_metrics = evaluate_validation_period(
        single_data,
        single_oos_data,
        "Mean Reversion",
        single_params,
        "TEST",
        transaction_cost_bps=tx_bps,
        slippage_bps=slip_bps,
    )

    for col in (
        "signal",
        "position_change",
        "gross_strategy_returns",
        "trade_turnover",
        "transaction_costs",
        "strategy_returns",
        "equity_curve",
    ):
        assert stitched_single[col].to_list() == pytest.approx(
            continuous_single[col].to_list()
        )
    assert wf_single_metrics == pytest.approx(continuous_single_metrics, nan_ok=True)

    # Pairs-trading continuity check with identical params across folds.
    pairs_data = _make_pairs_transition_data(36)
    pairs_params = {"window": 5, "entry_z_score": 1.0, "exit_z_score": 0.2}

    _, wf_pairs_metrics, wf_pairs_folds = walk_forward_optimise(
        pairs_data,
        "Pairs Trading",
        {"window": [5], "entry_z_score": [1.0], "exit_z_score": [0.2]},
        ["A", "B"],
        n_folds=3,
        transaction_cost_bps=tx_bps,
        slippage_bps=slip_bps,
    )
    stitched_pairs, _ = stitch_walk_forward_oos_results(
        wf_pairs_folds,
        transaction_cost_bps=tx_bps,
        slippage_bps=slip_bps,
    )
    pairs_oos_data = get_walk_forward_oos_data(pairs_data, n_folds=3)
    continuous_pairs, continuous_pairs_metrics = evaluate_validation_period(
        pairs_data,
        pairs_oos_data,
        "Pairs Trading",
        pairs_params,
        ["A", "B"],
        transaction_cost_bps=tx_bps,
        slippage_bps=slip_bps,
    )

    for col in (
        "signal",
        "position_change",
        "leg_1_weight",
        "leg_2_weight",
        "leg_1_weight_change",
        "leg_2_weight_change",
        "gross_strategy_returns",
        "trade_turnover",
        "pair_turnover",
        "transaction_costs",
        "strategy_returns",
        "equity_curve",
    ):
        assert stitched_pairs[col].to_list() == pytest.approx(
            continuous_pairs[col].to_list()
        )
    assert wf_pairs_metrics == pytest.approx(continuous_pairs_metrics, nan_ok=True)


def test_walk_forward_optimise_threads_prior_position_across_folds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify walk_forward_optimise carries closing positions end-to-end."""
    # 15 bars with n_folds=2 -> segment_size=5:
    # train1=[0..5), test1=[5..10); train2=[0..10), test2=[10..15).
    closes = [
        100.0,
        100.0,
        100.0,
        100.0,
        100.0,
        110.0,
        120.0,
        130.0,
        120.0,
        115.0,
        117.0,
        110.0,
        108.0,
        106.0,
        105.0,
    ]
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i)
        for i in range(len(closes))
    ]
    data = pl.DataFrame({"Date": dates, "Close": closes})
    tx_bps = 20.0
    slip_bps = 10.0
    cost_rate = (tx_bps + slip_bps) / 10_000

    original_run_backtest = run_backtest
    original_eval = evaluate_validation_period
    received_prior_positions: list[PortfolioPosition | None] = []

    def guided_run_backtest(
        frame: pl.DataFrame,
        strategy_type: str,
        params: dict[str, Any],
        tickers: str | list[str],
        **kwargs: Any,
    ) -> tuple[pl.DataFrame, dict[str, float]]:
        results, metrics = original_run_backtest(
            frame, strategy_type, params, tickers, **kwargs
        )
        # Steer fold 1 training (len 5) to pick window=3 (ends LONG on bar 9)
        # and fold 2 training (len 10) to pick window=8 (SHORT on bars 9 & 10).
        if len(frame) == 5:
            metrics = dict(metrics)
            metrics["Sharpe Ratio"] = 2.0 if params["window"] == 3 else 1.0
        elif len(frame) == 10:
            metrics = dict(metrics)
            metrics["Sharpe Ratio"] = 2.0 if params["window"] == 8 else 1.0
        return results, metrics

    def spying_eval(*args: Any, **kwargs: Any) -> tuple[pl.DataFrame, dict[str, float]]:
        received_prior_positions.append(kwargs.get("prior_position"))
        return original_eval(*args, **kwargs)

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest",
        guided_run_backtest,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_validation_period",
        spying_eval,
    )

    best_params, stitched_metrics, fold_results = walk_forward_optimise(
        data,
        "Mean Reversion",
        {"window": [3, 8], "std_dev": [0.5]},
        "TEST",
        n_folds=2,
        transaction_cost_bps=tx_bps,
        slippage_bps=slip_bps,
    )

    assert best_params == {"window": 8, "std_dev": 0.5}
    assert fold_results[0]["params"] == {"window": 3, "std_dev": 0.5}
    assert fold_results[1]["params"] == {"window": 8, "std_dev": 0.5}
    assert fold_results[0]["oos_results"]["signal"][-1] == pytest.approx(1.0)
    assert fold_results[1]["oos_results"]["signal"][0] == pytest.approx(0.0)
    assert received_prior_positions == [None, PortfolioPosition(signal=1.0)]

    expected_asset_ret = (117.0 - 115.0) / 115.0
    expected_cost = max(1.0 + expected_asset_ret, 0.0) * 1.0 * cost_rate
    fold_2_oos = fold_results[1]["oos_results"]
    assert fold_2_oos["gross_strategy_returns"][0] == pytest.approx(expected_asset_ret)
    assert fold_2_oos["position_change"][0] == pytest.approx(-1.0)
    assert fold_2_oos["trade_turnover"][0] == pytest.approx(1.0)
    assert fold_2_oos["transaction_costs"][0] == pytest.approx(expected_cost)
    assert fold_2_oos["strategy_returns"][0] == pytest.approx(
        expected_asset_ret - expected_cost
    )

    stitched_results, recomputed_metrics = stitch_walk_forward_oos_results(
        fold_results,
        transaction_cost_bps=tx_bps,
        slippage_bps=slip_bps,
    )
    assert stitched_metrics == pytest.approx(recomputed_metrics, nan_ok=True)
    ledger = build_trade_ledger(stitched_results)
    boundary_rows = ledger.filter(pl.col("Date") == dates[10])
    assert boundary_rows.height == 1
    assert boundary_rows["Action"][0] == "Exit Long"
    assert boundary_rows["Turnover"][0] == pytest.approx(1.0)


def test_walk_forward_optimise_threads_pairs_leg_weights_across_folds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify walk_forward_optimise threads pairs leg weights between folds."""
    pairs_data = _make_pairs_transition_data(24)
    original_run_backtest = run_backtest
    original_eval = evaluate_validation_period
    received_prior_positions: list[PortfolioPosition | None] = []

    def guided_run_backtest(
        frame: pl.DataFrame,
        strategy_type: str,
        params: dict[str, Any],
        tickers: str | list[str],
        **kwargs: Any,
    ) -> tuple[pl.DataFrame, dict[str, float]]:
        results, metrics = original_run_backtest(
            frame, strategy_type, params, tickers, **kwargs
        )
        # n_folds=2 on 24 rows -> train1=8 rows, train2=16 rows.
        if len(frame) == 8:
            metrics = dict(metrics)
            metrics["Sharpe Ratio"] = 2.0 if params["window"] == 5 else 1.0
        elif len(frame) == 16:
            metrics = dict(metrics)
            metrics["Sharpe Ratio"] = 2.0 if params["window"] == 8 else 1.0
        return results, metrics

    def spying_eval(*args: Any, **kwargs: Any) -> tuple[pl.DataFrame, dict[str, float]]:
        received_prior_positions.append(kwargs.get("prior_position"))
        return original_eval(*args, **kwargs)

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest",
        guided_run_backtest,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_validation_period",
        spying_eval,
    )

    _, _, fold_results = walk_forward_optimise(
        pairs_data,
        "Pairs Trading",
        {"window": [5, 8], "entry_z_score": [1.0], "exit_z_score": [0.2]},
        ["A", "B"],
        n_folds=2,
        transaction_cost_bps=15.0,
        slippage_bps=5.0,
    )

    fold_1_oos = fold_results[0]["oos_results"]
    fold_2_oos = fold_results[1]["oos_results"]
    expected_prior = PortfolioPosition(
        signal=float(fold_1_oos["signal"][-1]),
        leg_1_weight=float(fold_1_oos["leg_1_weight"][-1]),
        leg_2_weight=float(fold_1_oos["leg_2_weight"][-1]),
        effective_leg_1_weight=float(fold_1_oos["effective_leg_1_weight"][-1]),
        effective_leg_2_weight=float(fold_1_oos["effective_leg_2_weight"][-1]),
    )
    assert received_prior_positions == [None, expected_prior]
    # Fold 2 stays LONG at bar 0 using Fold 1's locked leg weights and drifted
    # effective weights (no spurious rebalance at the fold boundary).
    assert fold_2_oos["signal"][0] == pytest.approx(1.0)
    assert fold_2_oos["leg_1_weight"][0] == pytest.approx(
        float(fold_1_oos["leg_1_weight"][-1])
    )
    assert fold_2_oos["leg_2_weight"][0] == pytest.approx(
        float(fold_1_oos["leg_2_weight"][-1])
    )
    assert fold_2_oos["trade_turnover"][0] == pytest.approx(0.0)
    assert fold_2_oos["pair_turnover"][0] == pytest.approx(0.0)
    # When Fold 2 later exits LONG to FLAT on bar 2, turnover unwinds the
    # drifted pre-trade leg weights entering bar 2.
    w1_bar1 = float(fold_2_oos["effective_leg_1_weight"][1])
    w2_bar1 = float(fold_2_oos["effective_leg_2_weight"][1])
    r1_bar2 = float(fold_2_oos["asset_1_returns"][2])
    r2_bar2 = float(fold_2_oos["asset_2_returns"][2])
    g_bar2 = w1_bar1 * r1_bar2 + w2_bar1 * r2_bar2
    w1_pre2 = w1_bar1 * (1.0 + r1_bar2) / (1.0 + g_bar2)
    w2_pre2 = w2_bar1 * (1.0 + r2_bar2) / (1.0 + g_bar2)
    exit_turnover = abs(w1_pre2) + abs(w2_pre2)
    assert fold_2_oos["signal"][2] == pytest.approx(0.0)
    assert fold_2_oos["trade_turnover"][2] == pytest.approx(exit_turnover)


def test_fold_transition_reconciliation_validates_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify invalid prior positions or missing columns raise ValueError."""
    with pytest.raises(ValueError, match="signal must be finite"):
        PortfolioPosition(signal=float("nan"))

    with pytest.raises(ValueError, match="must both be set or both be None"):
        PortfolioPosition(signal=1.0, leg_1_weight=0.5, leg_2_weight=None)

    with pytest.raises(ValueError, match="leg_1_weight must be finite"):
        PortfolioPosition(signal=1.0, leg_1_weight=float("inf"), leg_2_weight=-0.5)

    pairs_data = _make_pairs_transition_data(20)
    with pytest.raises(ValueError, match="leg_1_weight and leg_2_weight"):
        evaluate_validation_period(
            pairs_data,
            pairs_data[14:],
            "Pairs Trading",
            {"window": 5, "entry_z_score": 1.0, "exit_z_score": 0.2},
            ["A", "B"],
            prior_position=PortfolioPosition(signal=1.0),
        )

    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(6)]
    single_data = pl.DataFrame({"Date": dates, "Close": [100.0 + i for i in range(6)]})
    incomplete_results = pl.DataFrame(
        {
            "Date": dates,
            "signal": [1.0] * 6,
            "position_change": [0.0] * 6,
            "gross_strategy_returns": [0.0] * 6,
            "trade_turnover": [0.0] * 6,
            "transaction_costs": [0.0] * 6,
            "strategy_returns": [0.0] * 6,
        }
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest",
        lambda *_args, **_kwargs: (incomplete_results, {"Sharpe Ratio": 1.0}),
    )
    with pytest.raises(ValueError, match="asset_returns"):
        evaluate_validation_period(
            single_data,
            single_data[3:],
            "Buy and Hold",
            {},
            "TEST",
            prior_position=PortfolioPosition(signal=0.0),
        )

    with pytest.raises(ValueError, match="cannot accept leg_1_weight"):
        evaluate_validation_period(
            single_data,
            single_data[3:],
            "Buy and Hold",
            {},
            "TEST",
            prior_position=PortfolioPosition(
                signal=1.0, leg_1_weight=0.5, leg_2_weight=-0.5
            ),
        )


def test_fold_transitions_handle_int64_signals_unsorted_dates_and_nulls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Int64 signals stitch cleanly and edge cases stay safe."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(9)]
    closes = [100.0 + i * 2.0 for i in range(9)]
    data = pl.DataFrame({"Date": dates, "Close": closes})

    def int64_run_backtest(
        frame: pl.DataFrame,
        strategy_type: str,
        params: dict[str, Any],
        tickers: str | list[str],
        **kwargs: Any,
    ) -> tuple[pl.DataFrame, dict[str, float]]:
        n_rows = len(frame)
        signal_val = 1 if params.get("short_window", 1) == 1 else -1
        signals = [signal_val] * n_rows
        pos_changes = [signal_val] + [0] * (n_rows - 1)
        asset_rets = [0.0] + [
            (frame["Close"][i] - frame["Close"][i - 1]) / frame["Close"][i - 1]
            for i in range(1, n_rows)
        ]
        gross = [0.0] + [signal_val * r for r in asset_rets[1:]]
        turnover = [abs(c) for c in pos_changes]
        cost_rate = (
            kwargs.get("transaction_cost_bps", 5.0) + kwargs.get("slippage_bps", 3.0)
        ) / 10_000
        tx_costs = [t * cost_rate for t in turnover]
        net = [g - c for g, c in zip(gross, tx_costs, strict=True)]
        results = pl.DataFrame(
            {
                "Date": frame["Date"],
                "Close": frame["Close"],
                "signal": pl.Series(signals, dtype=pl.Int64),
                "position_change": pl.Series(pos_changes, dtype=pl.Int64),
                "asset_returns": pl.Series(asset_rets, dtype=pl.Float64),
                "gross_strategy_returns": pl.Series(gross, dtype=pl.Float64),
                "trade_turnover": pl.Series(turnover, dtype=pl.Int64),
                "transaction_costs": pl.Series(tx_costs, dtype=pl.Float64),
                "strategy_returns": pl.Series(net, dtype=pl.Float64),
                "gross_cumulative_returns": pl.Series([1.0] * n_rows, dtype=pl.Float64),
                "cumulative_returns": pl.Series([1.0] * n_rows, dtype=pl.Float64),
                "equity_curve": pl.Series([100_000.0] * n_rows, dtype=pl.Float64),
                "cumulative_transaction_costs": pl.Series(
                    [0.0] * n_rows, dtype=pl.Float64
                ),
            }
        )
        return results, {"Sharpe Ratio": 1.0}

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest",
        int64_run_backtest,
    )

    fold_1_res, _ = evaluate_validation_period(
        data[:6],
        data[3:6],
        "Moving Average Crossover",
        {"short_window": 1, "long_window": 2},
        "TEST",
    )
    # Pass unsorted validation_data to verify maintain_order keeps row 0 first.
    unsorted_fold_2 = data[6:9].reverse()
    fold_2_res, _ = evaluate_validation_period(
        data[:9],
        unsorted_fold_2,
        "Moving Average Crossover",
        {"short_window": 2, "long_window": 3},
        "TEST",
        prior_position=_extract_closing_position(fold_1_res),
    )

    assert fold_1_res.schema == fold_2_res.schema
    assert fold_2_res["Date"][0] == dates[6]
    assert fold_2_res["position_change"][0] == pytest.approx(-2.0)
    assert fold_2_res["trade_turnover"][0] == pytest.approx(2.0)

    # Both direct vertical concat and stitch_walk_forward_oos_results succeed.
    assert len(pl.concat([fold_1_res, fold_2_res], how="vertical")) == 6
    stitched, _ = stitch_walk_forward_oos_results(
        [
            {"fold": 1, "oos_results": fold_1_res},
            {"fold": 2, "oos_results": fold_2_res},
        ]
    )
    assert len(stitched) == 6

    # Direct stitch with mixed Int64/Float64 fold frames also succeeds.
    int64_fold = fold_1_res.with_columns(
        pl.col("position_change").cast(pl.Int64),
        pl.col("trade_turnover").cast(pl.Int64),
    )
    mixed_stitched, _ = stitch_walk_forward_oos_results(
        [
            {"fold": 1, "oos_results": int64_fold},
            {"fold": 2, "oos_results": fold_2_res},
        ]
    )
    assert len(mixed_stitched) == 6

    # None / NaN closing signals and weights fall back cleanly to 0.0.
    null_closing = pl.DataFrame(
        {
            "signal": pl.Series([1.0, None], dtype=pl.Float64),
            "leg_1_weight": pl.Series([0.5, float("nan")], dtype=pl.Float64),
            "leg_2_weight": pl.Series([-0.5, None], dtype=pl.Float64),
        }
    )
    assert _extract_closing_position(null_closing) == PortfolioPosition(
        signal=0.0,
        leg_1_weight=0.0,
        leg_2_weight=0.0,
    )


def test_stitch_walk_forward_oos_results_clamps_bankruptcy_at_zero() -> None:
    """Verify stitched OOS equity absorbs at zero after a >100% loss."""
    fold1 = _make_fold_oos_results(
        datetime.date(2020, 1, 1),
        [0.10, -1.25, 0.50],
        [1.0, 0.0, 0.0],
        cost_rate=0.0,
    )
    fold2 = _make_fold_oos_results(
        datetime.date(2020, 1, 4),
        [-0.30, 0.40],
        [0.0, 0.0],
        cost_rate=0.0,
    )

    stitched_results, stitched_metrics = stitch_walk_forward_oos_results(
        [
            {"fold": 1, "oos_results": fold1},
            {"fold": 2, "oos_results": fold2},
        ],
        initial_capital=100_000.0,
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )

    assert stitched_results["gross_cumulative_returns"].to_list() == pytest.approx(
        [1.1, 0.0, 0.0, 0.0, 0.0]
    )
    assert stitched_results["cumulative_returns"].to_list() == pytest.approx(
        [1.1, 0.0, 0.0, 0.0, 0.0]
    )
    assert stitched_results["equity_curve"].to_list() == pytest.approx(
        [110_000.0, 0.0, 0.0, 0.0, 0.0]
    )
    assert (stitched_results["equity_curve"] >= 0.0).all()
    assert stitched_metrics["Total Return"] == pytest.approx(-1.0)
    assert stitched_metrics["Gross Total Return"] == pytest.approx(-1.0)
    assert stitched_metrics["Max Drawdown"] == pytest.approx(-1.0)
    assert math.isnan(stitched_metrics["Calmar Ratio"])


def test_training_prefix_wipeout_preserves_oos_validation_and_walk_forward() -> None:
    """Verify training-prefix bankruptcy does not zero out OOS validation."""
    # Bars 0..5: Mean Reversion (window=3, std_dev=0.5) enters short on bar 2
    # (110 > upper band) and gets wiped out on bar 3 (+172.7% jump).
    # Bars 6..17: tradable oscillating prices across two OOS folds.
    closes = [
        100.0,
        100.0,
        110.0,
        300.0,
        260.0,
        240.0,
        200.0,
        230.0,
        210.0,
        240.0,
        215.0,
        245.0,
        210.0,
        240.0,
        205.0,
        235.0,
        200.0,
        230.0,
    ]
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i)
        for i in range(len(closes))
    ]
    data = pl.DataFrame({"Date": dates, "Close": closes})
    params = {"window": 3, "std_dev": 0.5}

    # Confirm the training prefix itself genuinely goes bankrupt.
    train_results, train_metrics = run_backtest(
        data[:6],
        "Mean Reversion",
        params,
        "TEST",
        transaction_cost_bps=10.0,
        slippage_bps=5.0,
    )
    assert train_metrics["Total Return"] == pytest.approx(-1.0)
    assert train_results["equity_curve"][-1] == pytest.approx(0.0)

    # Held-out validation with training warmup must stay tradable and non-zero.
    val_results, val_metrics = evaluate_validation_period(
        data[:12],
        data[6:12],
        "Mean Reversion",
        params,
        "TEST",
        transaction_cost_bps=10.0,
        slippage_bps=5.0,
    )
    assert val_metrics["Trade Events"] > 0.0
    assert val_metrics["Total Turnover"] > 0.0
    assert val_metrics["Total Return"] != pytest.approx(0.0)
    assert any(abs(ret) > 0.0 for ret in val_results["strategy_returns"].to_list())
    assert val_results["equity_curve"][-1] > 0.0

    # Walk-forward optimisation must also produce active OOS folds and metrics.
    best_params, stitched_metrics, fold_results = walk_forward_optimise(
        data,
        "Mean Reversion",
        {"window": [3], "std_dev": [0.5]},
        "TEST",
        n_folds=2,
        transaction_cost_bps=10.0,
        slippage_bps=5.0,
    )
    assert best_params == params
    assert len(fold_results) == 2
    for fold in fold_results:
        assert fold["oos_metrics"]["Trade Events"] > 0.0
        assert fold["oos_metrics"]["Total Return"] != pytest.approx(0.0)
    assert stitched_metrics["Trade Events"] > 0.0
    assert stitched_metrics["Total Return"] != pytest.approx(0.0)


def test_stitch_walk_forward_oos_results_freezes_fold_2_after_fold_1_wipeout() -> None:
    """Verify fold-1 wipeout freezes fold-2 trades, returns, and costs."""
    cost_rate = 0.001
    fold1_dates = [datetime.date(2020, 1, 1), datetime.date(2020, 1, 2)]
    fold1 = pl.DataFrame(
        {
            "Date": fold1_dates,
            "signal": [-1.0, -1.0],
            "position_change": [-1.0, 0.0],
            "gross_strategy_returns": [0.0, -1.5],
            "trade_turnover": [1.0, 0.0],
            "transaction_costs": [cost_rate, 0.0],
            "strategy_returns": [-cost_rate, -1.5],
            "gross_cumulative_returns": [1.0, 0.0],
            "cumulative_returns": [1.0 - cost_rate, 0.0],
            "cumulative_transaction_costs": [cost_rate, cost_rate],
            "equity_curve": [100_000.0 * (1.0 - cost_rate), 0.0],
        }
    )
    fold2_dates = [datetime.date(2020, 1, 3), datetime.date(2020, 1, 4)]
    fold2 = pl.DataFrame(
        {
            "Date": fold2_dates,
            "signal": [1.0, 0.0],
            "position_change": [2.0, -1.0],
            "gross_strategy_returns": [0.20, 0.15],
            "trade_turnover": [2.0, 1.0],
            "transaction_costs": [2.0 * cost_rate, cost_rate],
            "strategy_returns": [0.20 - 2.0 * cost_rate, 0.15 - cost_rate],
            "gross_cumulative_returns": [1.20, 1.38],
            "cumulative_returns": [1.198, 1.3765],
            "cumulative_transaction_costs": [2.0 * cost_rate, 3.0 * cost_rate],
            "equity_curve": [119_800.0, 137_650.0],
        }
    )

    stitched_results, stitched_metrics = stitch_walk_forward_oos_results(
        [
            {"fold": 1, "oos_results": fold1},
            {"fold": 2, "oos_results": fold2},
        ],
        initial_capital=100_000.0,
        transaction_cost_bps=10.0,
        slippage_bps=0.0,
    )

    assert stitched_results["signal"].to_list() == [-1.0, -1.0, 0.0, 0.0]
    assert stitched_results["position_change"].to_list() == [-1.0, 0.0, 0.0, 0.0]
    assert stitched_results["trade_turnover"].to_list() == pytest.approx(
        [1.0, 0.0, 0.0, 0.0]
    )
    assert stitched_results["transaction_costs"].to_list() == pytest.approx(
        [cost_rate, 0.0, 0.0, 0.0]
    )
    assert stitched_results["cumulative_transaction_costs"].to_list() == pytest.approx(
        [cost_rate, cost_rate, cost_rate, cost_rate]
    )
    assert stitched_results["gross_strategy_returns"].to_list() == pytest.approx(
        [0.0, -1.5, 0.0, 0.0]
    )
    assert stitched_results["strategy_returns"].to_list() == pytest.approx(
        [-cost_rate, -1.5, 0.0, 0.0]
    )
    assert stitched_results["equity_curve"].to_list() == pytest.approx(
        [100_000.0 * (1.0 - cost_rate), 0.0, 0.0, 0.0]
    )
    assert stitched_metrics["Total Return"] == pytest.approx(-1.0)
    assert stitched_metrics["Trade Events"] == 1.0
    assert stitched_metrics["Total Turnover"] == pytest.approx(1.0)
    assert stitched_metrics["Total Costs"] == pytest.approx(cost_rate)

    ledger = build_trade_ledger(stitched_results)
    assert ledger.height == 1
    assert ledger["Date"].to_list() == [datetime.date(2020, 1, 1)]


def test_evaluate_validation_period_duplicate_boundary_date_does_not_freeze() -> None:
    """Verify duplicate train/validation boundary date preserves fresh OOS rows."""
    # Indices 3 and 4 share 2020-01-04; index 3 is a training wipeout bar
    # (short from 110 into 300), while indices 4..7 are the 4 validation bars.
    dates = [
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 2),
        datetime.date(2020, 1, 3),
        datetime.date(2020, 1, 4),
        datetime.date(2020, 1, 4),
        datetime.date(2020, 1, 5),
        datetime.date(2020, 1, 6),
        datetime.date(2020, 1, 7),
    ]
    closes = [100.0, 100.0, 110.0, 300.0, 260.0, 240.0, 200.0, 230.0]
    data = pl.DataFrame({"Date": dates, "Close": closes})
    validation_data = data[4:]
    params = {"window": 3, "std_dev": 0.5}

    val_results, val_metrics = evaluate_validation_period(
        data,
        validation_data,
        "Mean Reversion",
        params,
        "TEST",
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )

    # Fixed-share short held from bar 3 (300) -> bar 4 (260) -> bar 5 (240)
    # earns exact 1 + (300 - 240)/300 = 1.20 before flipping long on bar 5
    # (240 -> 200 -> 230, multiplying by 230/240 for exact +15% total return).
    expected_return = (1.0 + 40.0 / 300.0) * (1.0 + 20.0 / 340.0) * (
        1.0 - 40.0 / 240.0
    ) * (1.0 + 30.0 / 200.0) - 1.0
    assert val_results.height == 4
    assert val_results["Date"].equals(validation_data["Date"])
    assert val_metrics["Total Return"] == pytest.approx(expected_return)
    assert val_metrics["Trade Events"] > 0.0
    assert val_results["equity_curve"][-1] > 0.0


def test_optimise_pairs_trading_tickers_skips_untradable_pair_when_optimising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ValueError in optimise_strategy_params skips only that pair."""
    top_companies = [("AAPL", 3.0), ("GOOGL", 2.0), ("MSFT", 1.0)]
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(20)]
    batch_data = pl.DataFrame(
        {
            "Date": dates,
            "AAPL": [100.0 + i for i in range(20)],
            "GOOGL": [200.0 + i for i in range(20)],
            "MSFT": [300.0 + i for i in range(20)],
        }
    )
    optimised_pairs: list[tuple[str, str]] = []

    def flaky_optimise_params(data, strategy_type, param_ranges, tickers, **_kwargs):
        pair = (tickers[0], tickers[1])
        optimised_pairs.append(pair)
        if pair == ("AAPL", "GOOGL"):
            raise ValueError("Parameter optimisation failed")
        return {"window": 5, "entry_z_score": 2.0, "exit_z_score": 0.5}, {
            "Sharpe Ratio": 1.8 if pair == ("AAPL", "MSFT") else 0.9,
        }

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_cointegration",
        lambda *_a, **_k: _cointegration_result(True),
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.optimise_strategy_params",
        flaky_optimise_params,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_validation_period",
        lambda *_a, **_k: (pl.DataFrame(), {"Sharpe Ratio": 1.4}),
    )

    best_pair, best_params, metrics = optimise_pairs_trading_tickers(
        top_companies,
        dates[0],
        dates[-1],
        {"window": [5, 10], "entry_z_score": [2.0], "exit_z_score": [0.5]},
        optimise=True,
        load_many_tickers=lambda *_a, **_k: batch_data,
        same_company_check=lambda *_a: False,
    )

    assert optimised_pairs == [
        ("AAPL", "GOOGL"),
        ("AAPL", "MSFT"),
        ("GOOGL", "MSFT"),
    ]
    assert best_pair == ("AAPL", "MSFT")
    assert best_params == {"window": 5, "entry_z_score": 2.0, "exit_z_score": 0.5}
    assert metrics["Sharpe Ratio"] == 1.4


def test_shared_calendar_cutoff_skips_late_ipo_and_prevents_lookahead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify multi-candidate selection uses one shared calendar cutoff."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(100)]
    cutoff = dates[70]

    # FULL spans all 100 dates; MID starts on day 30 (40/70 training rows,
    # above the 50% minimum history requirement); LATE_IPO starts on day 70
    # (entirely inside the validation window) and explodes upward.
    batch_data = pl.DataFrame(
        {
            "Date": dates,
            "FULL": [100.0 + i * 0.5 for i in range(100)],
            "MID": [None if i < 30 else 100.0 + (i - 30) * 0.2 for i in range(100)],
            "LATE_IPO": [
                None if i < 70 else 100.0 * (1.1 ** (i - 70)) for i in range(100)
            ],
        }
    )
    top_companies = [("FULL", 3.0), ("MID", 2.0), ("LATE_IPO", 1.0)]

    # Buy and Hold must skip LATE_IPO (0 training rows) and pick FULL.
    best_bh, _, _ = optimise_buy_and_hold_ticker(
        top_companies,
        dates[0],
        dates[-1],
        load_many_tickers=lambda *_a, **_k: batch_data,
    )
    assert best_bh == "FULL"

    # Single-ticker selection must split candidates strictly before cutoff.
    seen_max_train_dates: dict[str, datetime.date] = {}

    def spy_run_backtest(frame, strategy_type, params, tickers, **_kwargs):
        seen_max_train_dates[str(tickers)] = frame["Date"].max()
        return None, {"Sharpe Ratio": 1.5 if tickers == "FULL" else 1.0}

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest",
        spy_run_backtest,
    )

    best_single = optimise_single_ticker_strategy_ticker(
        top_companies,
        dates[0],
        dates[-1],
        "Moving Average Crossover",
        {"short_window": 5, "long_window": 15},
        load_many_tickers=lambda *_a, **_k: batch_data,
    )
    assert best_single == "FULL"
    assert "LATE_IPO" not in seen_max_train_dates
    assert set(seen_max_train_dates.keys()) == {"FULL", "MID"}
    for max_date in seen_max_train_dates.values():
        assert max_date < cutoff

    # Pairs selection must also split all pairs at the shared cutoff date.
    # Include a second full-history ticker so a candidate pair spans all 100
    # dates and defines the same shared cutoff as the single-ticker checks.
    pairs_batch_data = batch_data.with_columns(
        pl.Series("FULL_2", [150.0 + i * 0.4 for i in range(100)])
    )
    pairs_top_companies = [
        ("FULL", 4.0),
        ("FULL_2", 3.0),
        ("MID", 2.0),
        ("LATE_IPO", 1.0),
    ]
    pair_train_bounds: dict[tuple[str, str], datetime.date] = {}

    def spy_pair_backtest(frame, strategy_type, params, tickers, **_kwargs):
        pair = (tickers[0], tickers[1])
        pair_train_bounds[pair] = frame["Date"].max()
        return None, {"Sharpe Ratio": 1.5 if pair == ("FULL", "MID") else 1.2}

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_cointegration",
        lambda *_a, **_k: _cointegration_result(True),
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest",
        spy_pair_backtest,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_validation_period",
        lambda *_a, **_k: (pl.DataFrame(), {"Sharpe Ratio": 1.1}),
    )

    best_pair, _, _ = optimise_pairs_trading_tickers(
        pairs_top_companies,
        dates[0],
        dates[-1],
        {"window": 10, "entry_z_score": 2.0, "exit_z_score": 0.5},
        optimise=False,
        load_many_tickers=lambda *_a, **_k: pairs_batch_data,
        same_company_check=lambda *_a: False,
    )
    assert best_pair == ("FULL", "MID")
    assert set(pair_train_bounds.keys()) == {
        ("FULL", "FULL_2"),
        ("FULL", "MID"),
        ("FULL_2", "MID"),
    }
    for max_date in pair_train_bounds.values():
        assert max_date < cutoff


def test_optimise_single_ticker_optimises_per_candidate_and_skips_untradable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify parameter grids optimise per ticker and skip failures."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(40)]
    batch_data = pl.DataFrame(
        {
            "Date": dates,
            "DEAD": [100.0] * 40,
            "AAPL": [100.0 + i for i in range(40)],
            "MSFT": [200.0 + i for i in range(40)],
        }
    )
    evaluated: list[tuple[str, int, int]] = []

    def mock_run_backtest(frame, strategy_type, params, tickers, **_kwargs):
        evaluated.append((str(tickers), params["short_window"], params["long_window"]))
        if tickers == "DEAD":
            return None, {"Sharpe Ratio": float("nan")}
        # First combo (5, 20) favours AAPL; second combo (10, 20) favours MSFT.
        if tickers == "AAPL":
            sharpe = 1.2 if params["short_window"] == 5 else 0.8
        else:
            sharpe = 0.5 if params["short_window"] == 5 else 2.5
        return None, {"Sharpe Ratio": sharpe}

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest",
        mock_run_backtest,
    )

    # Default optimise=None auto-detects multi-combination parameter ranges.
    best_ticker = optimise_single_ticker_strategy_ticker(
        [("DEAD", 3.0), ("AAPL", 2.0), ("MSFT", 1.0)],
        dates[0],
        dates[-1],
        "Moving Average Crossover",
        {"short_window": [5, 10], "long_window": [20]},
        load_many_tickers=lambda *_a, **_k: batch_data,
    )

    assert best_ticker == "MSFT"
    assert ("MSFT", 10, 20) in evaluated
    assert ("DEAD", 5, 20) in evaluated


def test_single_ticker_selection_batch_downloads_and_honours_load_one_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify single-ticker selection batches by default and honours hooks."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(20)]
    batch_data = pl.DataFrame(
        {
            "Date": dates,
            "AAPL": [100.0 + i for i in range(20)],
            "MSFT": [100.0 + i * 2.0 for i in range(20)],
        }
    )
    batch_calls: list[tuple[str, ...]] = []
    one_calls: list[str] = []

    def tracking_batch(tickers, *_args):
        batch_calls.append(tuple(tickers))
        return batch_data

    def tracking_one(ticker, *_args):
        one_calls.append(ticker)
        return pl.DataFrame({"Date": dates, "Close": [100.0 + i for i in range(20)]})

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.load_yfinance_data_many_tickers",
        tracking_batch,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest",
        lambda *_a, **_k: (None, {"Sharpe Ratio": 1.0}),
    )

    optimise_buy_and_hold_ticker([("AAPL", 2.0), ("MSFT", 1.0)], dates[0], dates[-1])
    optimise_single_ticker_strategy_ticker(
        [("AAPL", 2.0), ("MSFT", 1.0)],
        dates[0],
        dates[-1],
        "Mean Reversion",
        {"window": 5, "std_dev": 2.0},
    )
    assert batch_calls == [("AAPL", "MSFT"), ("AAPL", "MSFT")]
    assert one_calls == []

    # Injecting load_one_ticker bypasses batch loading.
    batch_calls.clear()
    optimise_buy_and_hold_ticker(
        [("AAPL", 2.0), ("MSFT", 1.0)],
        dates[0],
        dates[-1],
        load_one_ticker=tracking_one,
    )
    optimise_single_ticker_strategy_ticker(
        [("AAPL", 2.0), ("MSFT", 1.0)],
        dates[0],
        dates[-1],
        "Mean Reversion",
        {"window": 5, "std_dev": 2.0},
        load_one_ticker=tracking_one,
    )
    assert batch_calls == []
    assert one_calls == ["AAPL", "MSFT", "AAPL", "MSFT"]


def test_evaluate_validation_period_seeds_flat_and_open_hold_band_states() -> None:
    """Verify stateful strategies do not carry phantom training positions."""
    # Mean Reversion: bar 5 enters LONG (80 < lower_band), bars 6-7 are inside
    # the LONG hold band (lower_band < close < mean).
    mr_dates = [
        datetime.date(2023, 1, 1) + datetime.timedelta(days=i) for i in range(9)
    ]
    mr_data = pl.DataFrame(
        {
            "Date": mr_dates,
            "Close": [100.0, 100.0, 100.0, 100.0, 100.0, 80.0, 85.0, 90.0, 95.0],
        }
    )
    unseeded_mr, _ = evaluate_validation_period(
        mr_data, mr_data[6:], "Mean Reversion", {"window": 5, "std_dev": 1.0}, "TEST"
    )
    assert unseeded_mr["signal"].to_list() == [1.0, 1.0, 0.0]

    # Seeded with FLAT prior_position, bars 6-7 must stay FLAT.
    seeded_mr, _ = evaluate_validation_period(
        mr_data,
        mr_data[6:],
        "Mean Reversion",
        {"window": 5, "std_dev": 1.0},
        "TEST",
        prior_position=PortfolioPosition(signal=0.0),
    )
    assert seeded_mr["signal"].to_list() == [0.0, 0.0, 0.0]
    assert seeded_mr["trade_turnover"].to_list() == [0.0, 0.0, 0.0]

    # Pairs Trading: bar 14 enters LONG and bar 15 is inside the LONG hold band
    # (-entry_z_score < z_score < -exit_z_score for window=5).
    pairs_data = _make_pairs_transition_data(20)
    unseeded_pairs, _ = evaluate_validation_period(
        pairs_data[:17],
        pairs_data[15:17],
        "Pairs Trading",
        {"window": 5, "entry_z_score": 1.0, "exit_z_score": 0.2},
        ["A", "B"],
    )
    assert unseeded_pairs["signal"][0] == pytest.approx(1.0)

    # Seeded with FLAT prior_position, bar 15 (hold band, z=-0.87) stays FLAT.
    seeded_flat_pairs, _ = evaluate_validation_period(
        pairs_data[:17],
        pairs_data[15:17],
        "Pairs Trading",
        {"window": 5, "entry_z_score": 1.0, "exit_z_score": 0.2},
        ["A", "B"],
        prior_position=PortfolioPosition(
            signal=0.0, leg_1_weight=0.0, leg_2_weight=0.0
        ),
    )
    assert seeded_flat_pairs["signal"][0] == pytest.approx(0.0)
    assert seeded_flat_pairs["leg_1_weight"][0] == pytest.approx(0.0)
    assert seeded_flat_pairs["leg_2_weight"][0] == pytest.approx(0.0)
    assert seeded_flat_pairs["trade_turnover"][0] == pytest.approx(0.0)

    # Seeded with custom locked LONG weights, bar 15 holds those exact weights.
    seeded_open_pairs, _ = evaluate_validation_period(
        pairs_data[:17],
        pairs_data[15:17],
        "Pairs Trading",
        {"window": 5, "entry_z_score": 1.0, "exit_z_score": 0.2},
        ["A", "B"],
        prior_position=PortfolioPosition(
            signal=1.0, leg_1_weight=0.62, leg_2_weight=-0.38
        ),
    )
    assert seeded_open_pairs["signal"][0] == pytest.approx(1.0)
    assert seeded_open_pairs["leg_1_weight"][0] == pytest.approx(0.62)
    assert seeded_open_pairs["leg_2_weight"][0] == pytest.approx(-0.38)
    assert seeded_open_pairs["trade_turnover"][0] == pytest.approx(0.0)


def test_optimise_strategy_params_accepts_empty_params_and_run_backtest_raises() -> (
    None
):
    """Verify empty {} params succeed and empty backtest raises ValueError."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(10)]
    data = pl.DataFrame(
        {"Date": dates, "Close": [100.0 + i + (i % 2) * 0.5 for i in range(10)]}
    )

    best_params, metrics = optimise_strategy_params(data, "Buy and Hold", {}, "AAPL")
    assert best_params == {}
    assert math.isfinite(metrics["Sharpe Ratio"])

    empty_data = pl.DataFrame(schema={"Date": pl.Date, "Close": pl.Float64})
    with pytest.raises(ValueError, match="No results available"):
        run_backtest(empty_data, "Buy and Hold", {}, "AAPL")


def test_shared_calendar_minimum_history_skips_short_history_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify short-history high-Sharpe candidates cannot beat full-history ones."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(100)]
    # Shared calendar has 70 training dates (requires >= 35) and 30 validation
    # dates (requires >= 15). RECENT_IPO has only 9 pre-cutoff rows;
    # EARLY_DELIST has only 5 post-cutoff rows.
    batch_data = pl.DataFrame(
        {
            "Date": dates,
            "FULL": [100.0 + i * 0.5 for i in range(100)],
            "FULL_2": [200.0 + i * 0.6 for i in range(100)],
            "RECENT_IPO": [
                None if i < 61 else 100.0 * (1.15 ** (i - 61)) for i in range(100)
            ],
            "EARLY_DELIST": [
                None if i >= 75 else 100.0 * (1.05**i) for i in range(100)
            ],
        }
    )
    top_companies = [
        ("RECENT_IPO", 4.0),
        ("EARLY_DELIST", 3.0),
        ("FULL", 2.0),
        ("FULL_2", 1.0),
    ]

    # Buy and Hold skips RECENT_IPO and EARLY_DELIST despite higher returns.
    best_bh, _, _ = optimise_buy_and_hold_ticker(
        top_companies,
        dates[0],
        dates[-1],
        load_many_tickers=lambda *_a, **_k: batch_data,
    )
    assert best_bh == "FULL"

    # Single-ticker strategy skips RECENT_IPO and EARLY_DELIST despite higher
    # noisy Sharpe ratios.
    evaluated_single: list[str] = []

    def spy_single_backtest(frame, strategy_type, params, tickers, **_kwargs):
        ticker = str(tickers)
        evaluated_single.append(ticker)
        sharpe = (
            12.0
            if ticker in {"RECENT_IPO", "EARLY_DELIST"}
            else (1.8 if ticker == "FULL" else 1.2)
        )
        return None, {"Sharpe Ratio": sharpe}

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest",
        spy_single_backtest,
    )
    best_single = optimise_single_ticker_strategy_ticker(
        top_companies,
        dates[0],
        dates[-1],
        "Moving Average Crossover",
        {"short_window": 5, "long_window": 15},
        load_many_tickers=lambda *_a, **_k: batch_data,
    )
    assert best_single == "FULL"
    assert evaluated_single == ["FULL", "FULL_2"]

    # Pairs trading skips any pair involving RECENT_IPO or EARLY_DELIST.
    evaluated_pairs: list[tuple[str, str]] = []

    def spy_pair_backtest(frame, strategy_type, params, tickers, **_kwargs):
        pair = (tickers[0], tickers[1])
        evaluated_pairs.append(pair)
        return None, {"Sharpe Ratio": 1.5}

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_cointegration",
        lambda *_a, **_k: _cointegration_result(True),
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest",
        spy_pair_backtest,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_validation_period",
        lambda *_a, **_k: (pl.DataFrame(), {"Sharpe Ratio": 1.2}),
    )
    best_pair, _, _ = optimise_pairs_trading_tickers(
        top_companies,
        dates[0],
        dates[-1],
        {"window": 10, "entry_z_score": 2.0, "exit_z_score": 0.5},
        optimise=False,
        load_many_tickers=lambda *_a, **_k: batch_data,
        same_company_check=lambda *_a: False,
    )
    assert best_pair == ("FULL", "FULL_2")
    assert evaluated_pairs == [("FULL", "FULL_2")]


@pytest.mark.parametrize(
    "invalid_params,match",
    [
        (
            {"window": 0, "entry_z_score": 2.0, "exit_z_score": 0.5},
            "window must be positive",
        ),
        (
            {"window": 20, "entry_z_score": 1.5, "exit_z_score": 1.5},
            "exit_z_score must be less than entry_z_score",
        ),
        (
            {"window": 20, "entry_z_score": 2.0},
            "Missing required parameter: exit_z_score",
        ),
    ],
)
def test_optimise_pairs_trading_tickers_validates_fixed_params_before_loading(
    invalid_params: dict[str, Any],
    match: str,
) -> None:
    """Verify optimise=False rejects invalid scalar params before data loading."""
    top_companies = [("AAPL", 2.0), ("MSFT", 1.0)]
    start = datetime.date(2020, 1, 1)
    end = datetime.date(2020, 1, 31)

    with pytest.raises(ValueError, match=match):
        optimise_pairs_trading_tickers(
            top_companies,
            start,
            end,
            invalid_params,
            optimise=False,
            load_many_tickers=lambda *_a, **_k: pytest.fail(
                "Data loader must not be called for invalid params"
            ),
            same_company_check=lambda *_a: pytest.fail(
                "same_company_check must not be called for invalid params"
            ),
        )


def test_optimise_pairs_trading_tickers_skips_untradable_pair_when_fixed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify optimise=False skips only a pair whose backtest raises ValueError."""
    top_companies = [("AAPL", 3.0), ("GOOGL", 2.0), ("MSFT", 1.0)]
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(20)]
    batch_data = pl.DataFrame(
        {
            "Date": dates,
            "AAPL": [100.0 + i for i in range(20)],
            "GOOGL": [200.0 + i for i in range(20)],
            "MSFT": [300.0 + i for i in range(20)],
        }
    )
    attempted_pairs: list[tuple[str, str]] = []

    def flaky_run_backtest(frame, strategy_type, params, tickers, **_kwargs):
        pair = (tickers[0], tickers[1])
        attempted_pairs.append(pair)
        if pair == ("AAPL", "GOOGL"):
            raise ValueError("No results available")
        return None, {
            "Sharpe Ratio": 2.1 if pair == ("AAPL", "MSFT") else 0.7,
        }

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_cointegration",
        lambda *_a, **_k: _cointegration_result(True),
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest",
        flaky_run_backtest,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_validation_period",
        lambda *_a, **_k: (pl.DataFrame(), {"Sharpe Ratio": 1.6}),
    )

    fixed_params = {"window": 5, "entry_z_score": 2.0, "exit_z_score": 0.5}
    best_pair, best_params, metrics = optimise_pairs_trading_tickers(
        top_companies,
        dates[0],
        dates[-1],
        fixed_params,
        optimise=False,
        load_many_tickers=lambda *_a, **_k: batch_data,
        same_company_check=lambda *_a: False,
    )

    assert attempted_pairs == [
        ("AAPL", "GOOGL"),
        ("AAPL", "MSFT"),
        ("GOOGL", "MSFT"),
    ]
    assert best_pair == ("AAPL", "MSFT")
    assert best_params == fixed_params
    assert metrics["Sharpe Ratio"] == 1.6


def test_sequential_loaders_invoke_progress_callback_while_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify sequential single-ticker and pair loaders emit progress updates."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(20)]
    single_frame = pl.DataFrame(
        {"Date": dates, "Close": [100.0 + i for i in range(20)]}
    )
    pair_frame = pl.DataFrame(
        {
            "Date": dates,
            "Close_1": [100.0 + i for i in range(20)],
            "Close_2": [200.0 + i for i in range(20)],
        }
    )
    top_companies = [("AAPL", 3.0), ("MSFT", 2.0), ("GOOGL", 1.0)]

    # Buy and Hold sequential loading emits progress interleaved with loads.
    bh_trace: list[str] = []

    def bh_load_one(ticker: str, *_args: Any) -> pl.DataFrame:
        bh_trace.append(f"load:{ticker}")
        return single_frame

    optimise_buy_and_hold_ticker(
        top_companies,
        dates[0],
        dates[-1],
        load_one_ticker=bh_load_one,
        progress_callback=lambda c, t, msg: bh_trace.append(f"{c}/{t}:{msg}"),
    )
    assert bh_trace[:6] == [
        "1/3:Loading ticker 1 / 3: AAPL",
        "load:AAPL",
        "2/3:Loading ticker 2 / 3: MSFT",
        "load:MSFT",
        "3/3:Loading ticker 3 / 3: GOOGL",
        "load:GOOGL",
    ]
    assert bh_trace[6:] == [
        "1/3:Evaluating ticker 1 / 3: AAPL",
        "2/3:Evaluating ticker 2 / 3: MSFT",
        "3/3:Evaluating ticker 3 / 3: GOOGL",
    ]

    # Single-ticker strategy sequential loading emits loading then evaluation.
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest",
        lambda *_a, **_k: (None, {"Sharpe Ratio": 1.2}),
    )
    single_trace: list[str] = []

    def single_load_one(ticker: str, *_args: Any) -> pl.DataFrame:
        single_trace.append(f"load:{ticker}")
        return single_frame

    optimise_single_ticker_strategy_ticker(
        top_companies,
        dates[0],
        dates[-1],
        "Mean Reversion",
        {"window": 5, "std_dev": 2.0},
        load_one_ticker=single_load_one,
        progress_callback=lambda c, t, msg: single_trace.append(f"{c}/{t}:{msg}"),
    )
    assert single_trace[:6] == [
        "1/3:Loading ticker 1 / 3: AAPL",
        "load:AAPL",
        "2/3:Loading ticker 2 / 3: MSFT",
        "load:MSFT",
        "3/3:Loading ticker 3 / 3: GOOGL",
        "load:GOOGL",
    ]
    assert single_trace[6:] == [
        "1/3:Evaluating ticker 1 / 3: AAPL",
        "2/3:Evaluating ticker 2 / 3: MSFT",
        "3/3:Evaluating ticker 3 / 3: GOOGL",
    ]

    # Pairs sequential loading emits progress interleaved with pair downloads.
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_cointegration",
        lambda *_a, **_k: _cointegration_result(True),
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_validation_period",
        lambda *_a, **_k: (pl.DataFrame(), {"Sharpe Ratio": 1.1}),
    )
    pair_trace: list[str] = []

    def pair_load_two(t1: str, t2: str, *_args: Any) -> pl.DataFrame:
        pair_trace.append(f"load:{t1}-{t2}")
        return pair_frame

    optimise_pairs_trading_tickers(
        top_companies,
        dates[0],
        dates[-1],
        {"window": 5, "entry_z_score": 2.0, "exit_z_score": 0.5},
        optimise=False,
        load_two_tickers=pair_load_two,
        same_company_check=lambda *_a: False,
        progress_callback=lambda c, t, msg: pair_trace.append(f"{c}/{t}:{msg}"),
    )
    assert pair_trace[:6] == [
        "1/3:Loading pair 1 / 3: AAPL vs. MSFT",
        "load:AAPL-MSFT",
        "2/3:Loading pair 2 / 3: AAPL vs. GOOGL",
        "load:AAPL-GOOGL",
        "3/3:Loading pair 3 / 3: MSFT vs. GOOGL",
        "load:MSFT-GOOGL",
    ]
    assert len(pair_trace) == 9
    assert pair_trace[6].startswith("1/3:Evaluating pair 1 / 3: AAPL vs. MSFT")


def test_pairs_trading_generate_signals_validates_seed_arguments() -> None:
    """Verify PairsTradingStrategy validates state_start_index and initial_state."""
    strategy = PairsTradingStrategy(
        {"window": 5, "entry_z_score": 2.0, "exit_z_score": 0.5}
    )
    data = _make_pairs_transition_data(12)

    with pytest.raises(ValueError, match="state_start_index must be non-negative"):
        strategy.generate_signals(data, state_start_index=-1)

    for bad_state in (
        (float("nan"), 0.5, -0.5),
        (1.0, float("inf"), -0.5),
        (1.0, 0.5, float("-inf")),
    ):
        with pytest.raises(ValueError, match="initial_state values must be finite"):
            strategy.generate_signals(data, initial_state=bad_state)


def test_split_data_by_cutoff_date_handles_date_datetime_and_edge_cases() -> None:
    """Verify split_data_by_cutoff_date handles Date, Datetime, empty, errors."""
    cutoff = datetime.date(2020, 1, 4)
    date_frame = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, d) for d in range(1, 7)],
            "Close": [100.0 + d for d in range(1, 7)],
        }
    )
    train_d, val_d = split_data_by_cutoff_date(date_frame, cutoff)
    assert train_d["Date"].to_list() == [
        datetime.date(2020, 1, 1),
        datetime.date(2020, 1, 2),
        datetime.date(2020, 1, 3),
    ]
    assert val_d["Date"].to_list() == [
        datetime.date(2020, 1, 4),
        datetime.date(2020, 1, 5),
        datetime.date(2020, 1, 6),
    ]
    assert get_training_data(date_frame, cutoff_date=cutoff).equals(train_d)
    assert get_validation_data(date_frame, cutoff_date=cutoff).equals(val_d)

    datetime_frame = pl.DataFrame(
        {
            "Date": [
                datetime.datetime(2020, 1, 3, 16, 0, tzinfo=datetime.UTC),
                datetime.datetime(2020, 1, 4, 9, 30, tzinfo=datetime.UTC),
                datetime.datetime(2020, 1, 5, 16, 0, tzinfo=datetime.UTC),
            ],
            "Close": [101.0, 102.0, 103.0],
        }
    )
    train_dt, val_dt = split_data_by_cutoff_date(
        datetime_frame, datetime.datetime(2020, 1, 4, 12, 0, tzinfo=datetime.UTC)
    )
    assert train_dt["Date"].dt.date().to_list() == [datetime.date(2020, 1, 3)]
    assert val_dt["Date"].dt.date().to_list() == [
        datetime.date(2020, 1, 4),
        datetime.date(2020, 1, 5),
    ]

    empty_frame = pl.DataFrame(schema={"Date": pl.Date, "Close": pl.Float64})
    empty_train, empty_val = split_data_by_cutoff_date(empty_frame, cutoff)
    assert empty_train.is_empty() and empty_val.is_empty()

    with pytest.raises(ValueError, match="must contain a 'Date' column"):
        split_data_by_cutoff_date(pl.DataFrame({"Close": [100.0]}), cutoff)


def test_selection_cutoff_callback_prevents_validation_leakage_for_missing_final_date(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify cutoff_callback aligns held-out validation when winner lacks last day."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(100)]
    expected_cutoff = dates[70]
    batch_data = pl.DataFrame(
        {
            "Date": dates,
            "OTHER": [100.0 + i * 0.2 for i in range(100)],
            "OTHER_2": [150.0 + i * 0.3 for i in range(100)],
            "WINNER": [None if i == 99 else 100.0 + i * 1.5 for i in range(100)],
            "PAIR_MATE": [None if i == 99 else 200.0 + i * 3.0 for i in range(100)],
        }
    )
    winner_data = pl.DataFrame(
        {
            "Date": dates[:99],
            "Close": [100.0 + i * 1.5 for i in range(99)],
        }
    )
    winner_pair_data = pl.DataFrame(
        {
            "Date": dates[:99],
            "Close_1": [100.0 + i * 1.5 for i in range(99)],
            "Close_2": [200.0 + i * 3.0 for i in range(99)],
        }
    )

    # Confirm the row-count split would leak training date[69] into validation.
    row_count_val = get_validation_data(winner_data, walk_forward=False)
    assert row_count_val["Date"][0] == dates[69]

    # 1. Buy and Hold exposes the shared calendar cutoff via cutoff_callback.
    bh_cutoffs: list[datetime.date] = []
    best_bh, _, _ = optimise_buy_and_hold_ticker(
        [("OTHER", 2.0), ("WINNER", 1.0)],
        dates[0],
        dates[-1],
        load_many_tickers=lambda *_a, **_k: batch_data,
        cutoff_callback=bh_cutoffs.append,
    )
    assert best_bh == "WINNER"
    assert bh_cutoffs == [expected_cutoff]

    bh_train = get_training_data(winner_data, cutoff_date=bh_cutoffs[0])
    bh_val = get_validation_data(winner_data, cutoff_date=bh_cutoffs[0])
    assert bh_train["Date"].to_list() == dates[:70]
    assert bh_val["Date"].to_list() == dates[70:99]
    assert set(bh_train["Date"].to_list()).isdisjoint(bh_val["Date"].to_list())

    # 2. Single-ticker selection exposes the exact same cutoff and zero overlap.
    single_train_dates: dict[str, set[datetime.date]] = {}

    def spy_single_backtest(frame, strategy_type, params, tickers, **_kwargs):
        ticker = str(tickers)
        single_train_dates[ticker] = set(frame["Date"].dt.date().to_list())
        return None, {"Sharpe Ratio": 2.5 if ticker == "WINNER" else 1.0}

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest",
        spy_single_backtest,
    )
    single_cutoffs: list[datetime.date] = []
    best_single = optimise_single_ticker_strategy_ticker(
        [("OTHER", 2.0), ("WINNER", 1.0)],
        dates[0],
        dates[-1],
        "Moving Average Crossover",
        {"short_window": 5, "long_window": 15},
        load_many_tickers=lambda *_a, **_k: batch_data,
        cutoff_callback=single_cutoffs.append,
    )
    assert best_single == "WINNER"
    assert single_cutoffs == [expected_cutoff]

    single_train = get_training_data(winner_data, cutoff_date=single_cutoffs[0])
    single_val = get_validation_data(winner_data, cutoff_date=single_cutoffs[0])
    assert set(single_train["Date"].to_list()) == single_train_dates["WINNER"]
    assert single_train_dates["WINNER"].isdisjoint(single_val["Date"].to_list())
    assert single_val["Date"][0] == expected_cutoff

    # 3. Pairs selection exposes the shared cutoff with zero overlap on winner.
    pair_train_dates: dict[tuple[str, str], set[datetime.date]] = {}

    def spy_pair_backtest(frame, strategy_type, params, tickers, **_kwargs):
        pair = (tickers[0], tickers[1])
        pair_train_dates[pair] = set(frame["Date"].dt.date().to_list())
        return None, {"Sharpe Ratio": 3.0 if pair == ("WINNER", "PAIR_MATE") else 1.0}

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_cointegration",
        lambda *_a, **_k: _cointegration_result(True),
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest",
        spy_pair_backtest,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_validation_period",
        lambda *_a, **_k: (pl.DataFrame(), {"Sharpe Ratio": 1.8}),
    )
    pair_cutoffs: list[datetime.date] = []
    best_pair, _, _ = optimise_pairs_trading_tickers(
        [("OTHER", 4.0), ("OTHER_2", 3.0), ("WINNER", 2.0), ("PAIR_MATE", 1.0)],
        dates[0],
        dates[-1],
        {"window": 10, "entry_z_score": 2.0, "exit_z_score": 0.5},
        optimise=False,
        load_many_tickers=lambda *_a, **_k: batch_data,
        same_company_check=lambda *_a: False,
        cutoff_callback=pair_cutoffs.append,
    )
    assert best_pair == ("WINNER", "PAIR_MATE")
    assert pair_cutoffs == [expected_cutoff]

    pair_train = get_training_data(winner_pair_data, cutoff_date=pair_cutoffs[0])
    pair_val = get_validation_data(winner_pair_data, cutoff_date=pair_cutoffs[0])
    assert set(pair_train["Date"].to_list()) == pair_train_dates[best_pair]
    assert pair_train_dates[best_pair].isdisjoint(pair_val["Date"].to_list())
    assert pair_val["Date"][0] == expected_cutoff


def test_optimise_buy_and_hold_ticker_skips_candidate_value_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Buy and Hold skips candidates whose backtest raises ValueError."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(20)]
    batch_data = pl.DataFrame(
        {
            "Date": dates,
            "BAD": [100.0 + i * 2.0 for i in range(20)],
            "GOOD": [100.0 + i * 0.5 for i in range(20)],
        }
    )
    attempted_tickers: list[str] = []

    class FlakyBacktester(Backtester):
        def run(self, *, freeze_post_bankruptcy: bool = True) -> pl.DataFrame:
            ticker = str(self.tickers)
            attempted_tickers.append(ticker)
            if ticker == "BAD":
                raise ValueError("Untradable candidate")
            return super().run(freeze_post_bankruptcy=freeze_post_bankruptcy)

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.Backtester",
        FlakyBacktester,
    )

    best_ticker, params, metrics = optimise_buy_and_hold_ticker(
        [("BAD", 2.0), ("GOOD", 1.0)],
        dates[0],
        dates[-1],
        load_many_tickers=lambda *_a, **_k: batch_data,
    )

    assert attempted_tickers == ["BAD", "GOOD", "GOOD"]
    assert best_ticker == "GOOD"
    assert params == {}
    assert math.isfinite(metrics["Total Return"])


def test_optimise_pairs_trading_tickers_rejects_invalid_grid_before_loading() -> None:
    """Verify optimise=True rejects invalid grids before enumeration or loading."""
    top_companies = [("AAPL", 2.0), ("MSFT", 1.0)]
    start = datetime.date(2020, 1, 1)
    end = datetime.date(2020, 1, 31)

    with pytest.raises(
        ValueError, match="No valid parameter combinations for Pairs Trading"
    ):
        optimise_pairs_trading_tickers(
            top_companies,
            start,
            end,
            {"window": [20], "entry_z_score": [1.0], "exit_z_score": [2.0]},
            optimise=True,
            load_many_tickers=lambda *_a, **_k: pytest.fail(
                "Data loader must not be called for invalid parameter grids"
            ),
            same_company_check=lambda *_a: pytest.fail(
                "same_company_check must not be called for invalid parameter grids"
            ),
        )


def test_run_optimisation_respects_cutoff_date_and_cutoff_callback() -> None:
    """Verify run_optimisation honours cutoff_date and forwards cutoff_callback."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(40)]
    prices = [100.0 + 4.0 * (1 if (i // 3) % 2 == 0 else -1) for i in range(40)]
    data = pl.DataFrame({"Date": dates, "Close": prices})
    cutoff = dates[30]

    # Standard parameter optimisation splits on cutoff_date rather than 70/30.
    params_a, _ = run_optimisation(
        data,
        "Mean Reversion",
        {"window": [3, 5], "std_dev": [0.5, 1.5]},
        dates[0],
        dates[-1],
        "AAPL",
        walk_forward=False,
        cutoff_date=cutoff,
    )
    perturbed = data.with_columns(
        pl.when(pl.col("Date") >= cutoff)
        .then(pl.lit(1.0))
        .otherwise(pl.col("Close"))
        .alias("Close")
    )
    params_b, _ = run_optimisation(
        perturbed,
        "Mean Reversion",
        {"window": [3, 5], "std_dev": [0.5, 1.5]},
        dates[0],
        dates[-1],
        "AAPL",
        walk_forward=False,
        cutoff_date=cutoff,
    )
    assert params_a == params_b

    # Buy and Hold branch forwards cutoff_callback.
    captured_cutoffs: list[datetime.date] = []
    batch = pl.DataFrame(
        {
            "Date": dates,
            "AAPL": [100.0 + i for i in range(40)],
            "MSFT": [100.0 + i * 0.5 for i in range(40)],
        }
    )
    run_optimisation(
        data,
        "Buy and Hold",
        {},
        dates[0],
        dates[-1],
        "AAPL",
        get_top_companies=lambda _n: [("AAPL", 2.0), ("MSFT", 1.0)],
        load_many_tickers=lambda *_a, **_k: batch,
        cutoff_callback=captured_cutoffs.append,
    )
    assert captured_cutoffs == [dates[int(40 * 0.7)]]


def test_optimise_pairs_batch_matches_sequential_for_staggered_history() -> None:
    """Verify batch and sequential pair calendars match on staggered history."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(200)]
    cointegrated = _make_pairs_transition_data(80)
    close_1 = cointegrated["Close_1"].to_list()
    close_2 = cointegrated["Close_2"].to_list()
    batch_data = pl.DataFrame(
        {
            "Date": dates,
            "AAPL": [100.0 + 0.3 * i for i in range(120)] + close_1,
            "META": [None] * 120 + close_2,
        }
    )
    top_companies = [("AAPL", 2.0), ("META", 1.0)]
    params = {"window": 10, "entry_z_score": 1.5, "exit_z_score": 0.2}
    expected_cutoff = dates[120 + int(80 * 0.7)]

    batch_cutoffs: list[datetime.date] = []
    batch_pair, batch_params, batch_metrics = optimise_pairs_trading_tickers(
        top_companies,
        dates[0],
        dates[-1],
        params,
        optimise=False,
        load_many_tickers=lambda *_a, **_k: batch_data,
        same_company_check=lambda *_a: False,
        cutoff_callback=batch_cutoffs.append,
    )

    seq_cutoffs: list[datetime.date] = []
    seq_pair, seq_params, seq_metrics = optimise_pairs_trading_tickers(
        top_companies,
        dates[0],
        dates[-1],
        params,
        optimise=False,
        load_two_tickers=lambda t1, t2, *_a: extract_pair_close_data(
            batch_data, t1, t2
        ),
        same_company_check=lambda *_a: False,
        cutoff_callback=seq_cutoffs.append,
    )

    assert batch_pair == seq_pair == ("AAPL", "META")
    assert batch_cutoffs == seq_cutoffs == [expected_cutoff]
    assert batch_params == seq_params == params
    assert batch_metrics == pytest.approx(seq_metrics)


def test_optimise_pairs_batch_matches_sequential_with_same_company_filter() -> None:
    """Verify excluded same-company pairs do not stretch the batch pair calendar."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(200)]
    cointegrated = _make_pairs_transition_data(80)
    close_1 = cointegrated["Close_1"].to_list()
    close_2 = cointegrated["Close_2"].to_list()
    # Both GOOG and GOOGL span all 200 dates, but (GOOG, GOOGL) is excluded by
    # same_company_check so only pairs with META (80 dates) are candidates.
    batch_data = pl.DataFrame(
        {
            "Date": dates,
            "GOOG": [120.0 + 0.25 * i for i in range(120)] + close_1,
            "GOOGL": [122.0 + 0.26 * i for i in range(120)]
            + [price * 1.01 + 0.5 for price in close_1],
            "META": [None] * 120 + close_2,
        }
    )
    top_companies = [("GOOG", 3.0), ("GOOGL", 2.5), ("META", 1.0)]
    params = {"window": 10, "entry_z_score": 1.5, "exit_z_score": 0.2}
    expected_cutoff = dates[120 + int(80 * 0.7)]

    def same_company(ticker1: str, ticker2: str) -> bool:
        return {ticker1, ticker2} == {"GOOG", "GOOGL"}

    batch_cutoffs: list[datetime.date] = []
    batch_pair, batch_params, batch_metrics = optimise_pairs_trading_tickers(
        top_companies,
        dates[0],
        dates[-1],
        params,
        optimise=False,
        load_many_tickers=lambda *_a, **_k: batch_data,
        same_company_check=same_company,
        cutoff_callback=batch_cutoffs.append,
    )

    seq_cutoffs: list[datetime.date] = []
    seq_pair, seq_params, seq_metrics = optimise_pairs_trading_tickers(
        top_companies,
        dates[0],
        dates[-1],
        params,
        optimise=False,
        load_two_tickers=lambda t1, t2, *_a: extract_pair_close_data(
            batch_data, t1, t2
        ),
        same_company_check=same_company,
        cutoff_callback=seq_cutoffs.append,
    )

    assert batch_pair == seq_pair
    assert batch_pair in {("GOOG", "META"), ("GOOGL", "META")}
    assert batch_cutoffs == seq_cutoffs == [expected_cutoff]
    assert batch_params == seq_params == params
    assert batch_metrics == pytest.approx(seq_metrics)


def test_optimise_pairs_batch_matches_sequential_on_split_duplicate_dates() -> None:
    """Verify duplicate dates with legs valid on separate rows are excluded."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(140)]
    cointegrated = _make_pairs_transition_data(80)
    close_1 = cointegrated["Close_1"].to_list()
    close_2 = cointegrated["Close_2"].to_list()

    # On the first 60 dates, leg 1 and leg 2 appear on separate duplicate rows
    # (mixing None and NaN) so no single row has both closes valid.
    dup_dates: list[datetime.date] = []
    dup_aapl: list[float | None] = []
    dup_msft: list[float | None] = []
    for i in range(60):
        dup_dates.append(dates[i])
        dup_aapl.append(100.0 + 0.2 * i)
        dup_msft.append(float("nan") if i % 2 == 0 else None)

        dup_dates.append(dates[i])
        dup_aapl.append(None if i % 2 == 0 else float("nan"))
        dup_msft.append(200.0 + 0.2 * i)

    batch_data = pl.DataFrame(
        {
            "Date": dup_dates + dates[60:],
            "AAPL": dup_aapl + close_1,
            "MSFT": dup_msft + close_2,
        }
    )

    pair_calendar = _batch_pair_calendar_frame(batch_data, [("aapl", " msft ")])
    assert pair_calendar is not None
    assert pair_calendar.columns == ["Date"]
    assert pair_calendar["Date"].to_list() == dates[60:]

    top_companies = [("AAPL", 2.0), ("MSFT", 1.0)]
    params = {"window": 10, "entry_z_score": 1.5, "exit_z_score": 0.2}
    expected_cutoff = dates[60 + int(80 * 0.7)]

    batch_cutoffs: list[datetime.date] = []
    batch_pair, batch_params, batch_metrics = optimise_pairs_trading_tickers(
        top_companies,
        dates[0],
        dates[-1],
        params,
        optimise=False,
        load_many_tickers=lambda *_a, **_k: batch_data,
        same_company_check=lambda *_a: False,
        cutoff_callback=batch_cutoffs.append,
    )

    seq_cutoffs: list[datetime.date] = []
    seq_pair, seq_params, seq_metrics = optimise_pairs_trading_tickers(
        top_companies,
        dates[0],
        dates[-1],
        params,
        optimise=False,
        load_two_tickers=lambda t1, t2, *_a: extract_pair_close_data(
            batch_data, t1, t2
        ),
        same_company_check=lambda *_a: False,
        cutoff_callback=seq_cutoffs.append,
    )

    assert batch_pair == seq_pair == ("AAPL", "MSFT")
    assert batch_cutoffs == seq_cutoffs == [expected_cutoff]
    assert batch_params == seq_params == params
    assert batch_metrics == pytest.approx(seq_metrics)


def test_portfolio_position_validates_effective_weights() -> None:
    """Verify PortfolioPosition defaults and validates drifted effective weights."""
    single_default = PortfolioPosition(signal=-1.0)
    assert single_default.effective_weight == -1.0
    assert single_default == PortfolioPosition(signal=-1.0, effective_weight=-1.0)

    pairs_default = PortfolioPosition(signal=1.0, leg_1_weight=0.6, leg_2_weight=-0.4)
    assert pairs_default.effective_leg_1_weight == 0.6
    assert pairs_default.effective_leg_2_weight == -0.4
    assert pairs_default == PortfolioPosition(
        signal=1.0,
        leg_1_weight=0.6,
        leg_2_weight=-0.4,
        effective_leg_1_weight=0.6,
        effective_leg_2_weight=-0.4,
    )

    with pytest.raises(ValueError, match="effective_weight must be finite"):
        PortfolioPosition(signal=-1.0, effective_weight=float("nan"))

    with pytest.raises(ValueError, match="effective_leg_1_weight and"):
        PortfolioPosition(
            signal=1.0,
            leg_1_weight=0.6,
            leg_2_weight=-0.4,
            effective_leg_1_weight=0.65,
        )

    with pytest.raises(ValueError, match="cannot set single-asset effective_weight"):
        PortfolioPosition(
            signal=1.0,
            leg_1_weight=0.6,
            leg_2_weight=-0.4,
            effective_weight=1.0,
        )

    with pytest.raises(ValueError, match="cannot set effective_leg_1_weight"):
        PortfolioPosition(
            signal=1.0,
            effective_leg_1_weight=0.6,
            effective_leg_2_weight=-0.4,
        )


@pytest.mark.parametrize(
    ("effective_leg_1_weight", "effective_leg_2_weight", "expected_match"),
    [
        (float("nan"), -0.35, "effective_leg_1_weight must be finite"),
        (float("inf"), -0.35, "effective_leg_1_weight must be finite"),
        (0.65, float("nan"), "effective_leg_2_weight must be finite"),
        (0.65, float("inf"), "effective_leg_2_weight must be finite"),
    ],
)
def test_portfolio_position_rejects_non_finite_effective_leg_weights(
    effective_leg_1_weight: float,
    effective_leg_2_weight: float,
    expected_match: str,
) -> None:
    """Verify PortfolioPosition rejects non-finite effective leg weights."""
    with pytest.raises(ValueError, match=expected_match):
        PortfolioPosition(
            signal=1.0,
            leg_1_weight=0.6,
            leg_2_weight=-0.4,
            effective_leg_1_weight=effective_leg_1_weight,
            effective_leg_2_weight=effective_leg_2_weight,
        )


def test_fold_transition_preserves_drifted_single_asset_short_across_folds() -> None:
    """Verify a drifted short continues across fold boundaries without rebalance."""
    # Bars 0..3 warmup at 100, bar 4 enters SHORT at 100 (using spike 90->100),
    # bar 5 moves to 120 (w_eff=-1.5), bar 6 moves to 150 (w_eff=-3.0).
    # Fold 2 starts at bar 7 (120, stays short -> w_eff=-1.5) and exits on bar 8
    # (100, price <= mean -> flat, exact 0% round-trip return!).
    closes = [100.0, 100.0, 90.0, 100.0, 120.0, 150.0, 120.0, 100.0]
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i)
        for i in range(len(closes))
    ]
    data = pl.DataFrame({"Date": dates, "Close": closes})

    # Fold 1: bars 3..5, seeded flat entering bar 3 (enters short at Close=100,
    # then drifts 100 -> 120 -> 150).
    fold_1_results, _ = evaluate_validation_period(
        data[:6],
        data[3:6],
        "Mean Reversion",
        {"window": 3, "std_dev": 0.5},
        "TEST",
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        prior_position=PortfolioPosition(signal=0.0),
    )
    assert fold_1_results["signal"].to_list() == [-1.0, -1.0, -1.0]
    assert fold_1_results["effective_weight"].to_list() == pytest.approx(
        [-1.0, -1.5, -3.0]
    )

    closing_pos = _extract_closing_position(fold_1_results)
    assert closing_pos == PortfolioPosition(signal=-1.0, effective_weight=-3.0)

    # Fold 2 uses a different window (window=5, std_dev=1.5) where bar 6
    # (Close=120 > mean 116) stays short and bar 7 (lower_band < 100 <= mean
    # 118) exits cleanly to flat.
    fold_2_results, _ = evaluate_validation_period(
        data,
        data[6:],
        "Mean Reversion",
        {"window": 5, "std_dev": 1.5},
        "TEST",
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        prior_position=closing_pos,
    )
    assert fold_2_results["signal"].to_list() == [-1.0, 0.0]
    assert fold_2_results["trade_turnover"].to_list() == pytest.approx([0.0, 1.0])
    assert fold_2_results["effective_weight"].to_list() == pytest.approx([-1.5, 0.0])

    # Stitched round-trip (100 -> 120 -> 150 -> 120 -> 100) breaks even at 0%.
    stitched, stitched_metrics = stitch_walk_forward_oos_results(
        [
            {"fold": 1, "oos_results": fold_1_results},
            {"fold": 2, "oos_results": fold_2_results},
        ],
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    assert stitched_metrics["Total Return"] == pytest.approx(0.0)
    assert stitched["effective_weight"].to_list() == pytest.approx(
        [-1.0, -1.5, -3.0, -1.5, 0.0]
    )

    # If Fold 2 exits immediately on bar 6 (150 -> 115), verify drifted exit
    # turnover equals |w_pre| instead of constant-weight 1.0.
    tx_bps = 20.0
    cost_rate = tx_bps / 10_000
    exit_data = data.with_columns(
        pl.when(pl.int_range(pl.len()) == 6)
        .then(115.0)
        .otherwise(pl.col("Close"))
        .alias("Close")
    )
    exit_fold_2, _ = evaluate_validation_period(
        exit_data,
        exit_data[6:],
        "Mean Reversion",
        {"window": 5, "std_dev": 1.5},
        "TEST",
        transaction_cost_bps=tx_bps,
        slippage_bps=0.0,
        prior_position=closing_pos,
    )
    ret_6 = (115.0 - 150.0) / 150.0
    gross_6 = -3.0 * ret_6
    expected_w_pre_6 = -3.0 * (1.0 + ret_6) / (1.0 + gross_6)
    assert exit_fold_2["signal"][0] == pytest.approx(0.0)
    assert exit_fold_2["gross_strategy_returns"][0] == pytest.approx(gross_6)
    assert exit_fold_2["trade_turnover"][0] == pytest.approx(abs(expected_w_pre_6))
    assert exit_fold_2["transaction_costs"][0] == pytest.approx(
        max(1.0 + gross_6, 0.0) * abs(expected_w_pre_6) * cost_rate
    )
    assert exit_fold_2["strategy_returns"][0] == pytest.approx(
        gross_6 - max(1.0 + gross_6, 0.0) * abs(expected_w_pre_6) * cost_rate
    )


def test_fold_transition_preserves_drifted_pairs_weights_across_folds() -> None:
    """Verify carried pairs keep exact drifted weights and path-independent PnL."""
    data = _make_pairs_transition_data(24)

    # Fold 1 (window=5, bars 12..15) enters LONG on bar 14 and holds on bar 15
    # so effective weights drift away from entry-locked weights before Fold 2.
    fold_1_res, _ = evaluate_validation_period(
        data[:16],
        data[12:16],
        "Pairs Trading",
        {"window": 5, "entry_z_score": 1.0, "exit_z_score": 0.2},
        ["A", "B"],
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    assert fold_1_res["signal"][2] == pytest.approx(1.0)
    assert fold_1_res["signal"][3] == pytest.approx(1.0)
    w1_entry = float(fold_1_res["leg_1_weight"][2])
    w2_entry = float(fold_1_res["leg_2_weight"][2])
    eff_w1_end = float(fold_1_res["effective_leg_1_weight"][-1])
    eff_w2_end = float(fold_1_res["effective_leg_2_weight"][-1])
    assert not math.isclose(eff_w1_end, w1_entry, rel_tol=1e-9, abs_tol=1e-9)

    prior_pos = _extract_closing_position(fold_1_res)
    assert prior_pos == PortfolioPosition(
        signal=1.0,
        leg_1_weight=w1_entry,
        leg_2_weight=w2_entry,
        effective_leg_1_weight=eff_w1_end,
        effective_leg_2_weight=eff_w2_end,
    )

    # Fold 2 uses window=8 (bars 16..20), continues holding LONG across bar 16
    # with zero boundary turnover, and exits to FLAT on bar 18.
    fold_2_res, _ = evaluate_validation_period(
        data[:21],
        data[16:21],
        "Pairs Trading",
        {"window": 8, "entry_z_score": 1.0, "exit_z_score": 0.2},
        ["A", "B"],
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        prior_position=prior_pos,
    )
    assert fold_2_res["signal"][0] == pytest.approx(1.0)
    assert fold_2_res["trade_turnover"][0] == pytest.approx(0.0)
    assert fold_2_res["signal"][2] == pytest.approx(0.0)

    # Cumulative return from entry bar 14 to exit bar 18 equals exact
    # path-independent fixed-share PnL across both folds.
    stitched, _ = stitch_walk_forward_oos_results(
        [
            {"fold": 1, "oos_results": fold_1_res},
            {"fold": 2, "oos_results": fold_2_res},
        ],
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    # Index 2 in stitched is bar 14 (entry); index 6 in stitched is bar 18 (exit).
    cum_entry = float(stitched["cumulative_returns"][2])
    cum_exit = float(stitched["cumulative_returns"][6])
    observed_trade_return = cum_exit / cum_entry - 1.0
    expected_trade_return = w1_entry * (
        float(data["Close_1"][18]) / float(data["Close_1"][14]) - 1.0
    ) + w2_entry * (float(data["Close_2"][18]) / float(data["Close_2"][14]) - 1.0)
    assert observed_trade_return == pytest.approx(expected_trade_return)


def test_evaluate_validation_period_non_contiguous_preserves_trades() -> None:
    """Verify non-contiguous validation replay preserves intervening flips."""
    # Single-asset Mean Reversion: bar 2 enters short (-1), omitted bar 3 flips
    # long (+1), bars 4 and 5 hold long (+1).
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(6)]
    single_data = pl.DataFrame(
        {"Date": dates, "Close": [90.0, 90.0, 100.0, 80.0, 70.0, 60.0]}
    )
    selected_indices = [2, 4, 5]
    validation_subset = single_data.filter(
        pl.int_range(pl.len()).is_in(selected_indices)
    )
    params = {"window": 3, "std_dev": 0.5}

    contiguous_res, _ = evaluate_validation_period(
        single_data,
        single_data[2:],
        "Mean Reversion",
        params,
        "TEST",
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        prior_position=PortfolioPosition(signal=0.0),
    )
    subset_res, _ = evaluate_validation_period(
        single_data,
        validation_subset,
        "Mean Reversion",
        params,
        "TEST",
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        prior_position=PortfolioPosition(signal=0.0),
    )

    # Row 1 (Close=70) must hold the long opened on omitted bar 3 (Close=80),
    # yielding effective_weight=+1.0 and gross return (70 - 80) / 80 = -12.5%.
    assert subset_res["signal"].to_list() == pytest.approx([-1.0, 1.0, 1.0])
    assert subset_res["effective_weight"].to_list() == pytest.approx([-1.0, 1.0, 1.0])
    assert subset_res["gross_strategy_returns"][1] == pytest.approx(-0.125)
    expected_from_contiguous = contiguous_res.filter(
        pl.col("Date").is_in(validation_subset["Date"].to_list())
    )
    for col in (
        "signal",
        "effective_weight",
        "gross_strategy_returns",
        "strategy_returns",
        "trade_turnover",
        "transaction_costs",
    ):
        assert subset_res[col].to_list() == pytest.approx(
            expected_from_contiguous[col].to_list()
        )

    # Pairs Trading non-contiguous validation: omit an intervening trade bar
    # between seeded boundary and later validation rows.
    pairs_data = _make_pairs_transition_data(24)
    pairs_params = {"window": 5, "entry_z_score": 1.0, "exit_z_score": 0.2}
    pairs_prior = PortfolioPosition(
        signal=0.0,
        leg_1_weight=0.0,
        leg_2_weight=0.0,
        effective_leg_1_weight=0.0,
        effective_leg_2_weight=0.0,
    )
    full_pairs_res, _ = evaluate_validation_period(
        pairs_data,
        pairs_data[12:20],
        "Pairs Trading",
        pairs_params,
        ["A", "B"],
        transaction_cost_bps=10.0,
        slippage_bps=5.0,
        prior_position=pairs_prior,
    )
    # Identify a trade bar strictly inside bars 13..18 and omit it from the
    # validation subset so replay must cross the omitted trade bar.
    trade_offsets = [
        idx
        for idx, chg in enumerate(full_pairs_res["position_change"].to_list())
        if idx > 0 and idx < full_pairs_res.height - 1 and chg != 0.0
    ]
    assert trade_offsets, "Expected at least one intervening pairs trade bar"
    omitted_offset = trade_offsets[0]
    kept_offsets = [
        idx for idx in range(full_pairs_res.height) if idx != omitted_offset
    ]
    pairs_val_subset = pairs_data[12:20].filter(
        pl.int_range(pl.len()).is_in(kept_offsets)
    )
    subset_pairs_res, _ = evaluate_validation_period(
        pairs_data,
        pairs_val_subset,
        "Pairs Trading",
        pairs_params,
        ["A", "B"],
        transaction_cost_bps=10.0,
        slippage_bps=5.0,
        prior_position=pairs_prior,
    )
    expected_pairs = full_pairs_res.filter(
        pl.col("Date").is_in(pairs_val_subset["Date"].to_list())
    )
    for col in (
        "signal",
        "effective_leg_1_weight",
        "effective_leg_2_weight",
        "gross_strategy_returns",
        "strategy_returns",
        "trade_turnover",
        "transaction_costs",
    ):
        assert subset_pairs_res[col].to_list() == pytest.approx(
            expected_pairs[col].to_list()
        )


@pytest.mark.parametrize("cost_bps", [0.0, 10.0])
def test_evaluate_validation_period_handles_calmar_overflow_on_drifted_short(
    cost_bps: float,
) -> None:
    """Verify drifted short windfall returns NaN Calmar instead of crashing."""
    closes = [90.0, 90.0, 100.0, 170.0, 199.99, 199.991, 190.0]
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i)
        for i in range(len(closes))
    ]
    data = pl.DataFrame({"Date": dates, "Close": closes})

    val_results, val_metrics = evaluate_validation_period(
        data,
        data[-2:],
        "Mean Reversion",
        {"window": 3, "std_dev": 0.5},
        "TEST",
        transaction_cost_bps=cost_bps,
        slippage_bps=0.0,
    )

    assert val_results.height == 2
    assert math.isnan(val_metrics["Calmar Ratio"])
    assert math.isfinite(val_metrics["Total Return"])
    assert val_metrics["Total Return"] > 100.0
    assert math.isfinite(val_metrics["Max Drawdown"])
    assert val_metrics["Max Drawdown"] < 0.0
    assert math.isfinite(val_metrics["Sharpe Ratio"])
    assert math.isfinite(val_metrics["Sortino Ratio"])


def test_optimise_strategy_params_prefers_solvent_over_bankrupt_windfall() -> None:
    """Verify a bankrupt windfall candidate loses to a solvent candidate."""
    closes = [90.0, 90.0, 90.0, 100.0, 199.0, 180.0, 200.0, 190.0, 180.0, 160.0]
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i)
        for i in range(len(closes))
    ]
    data = pl.DataFrame({"Date": dates, "Close": closes})

    _, bankrupt_metrics = run_backtest(
        data,
        "Mean Reversion",
        {"window": 4, "std_dev": 0.5},
        "TEST",
    )
    assert bankrupt_metrics["Total Return"] == pytest.approx(-1.0)
    assert math.isnan(bankrupt_metrics["Sharpe Ratio"])
    assert math.isnan(bankrupt_metrics["Sortino Ratio"])

    _, solvent_metrics = run_backtest(
        data,
        "Mean Reversion",
        {"window": 6, "std_dev": 0.5},
        "TEST",
    )
    assert solvent_metrics["Total Return"] > 0.0
    assert solvent_metrics["Sharpe Ratio"] > 0.0

    best_params, best_metrics = optimise_strategy_params(
        data,
        "Mean Reversion",
        {"window": [4, 6], "std_dev": [0.5]},
        "TEST",
    )
    assert best_params == {"window": 6, "std_dev": 0.5}
    assert best_metrics["Total Return"] == pytest.approx(
        solvent_metrics["Total Return"]
    )
    assert best_metrics["Sharpe Ratio"] == pytest.approx(
        solvent_metrics["Sharpe Ratio"]
    )


def test_optimisation_solvency_ranking_negative_sharpe_and_all_bankrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify solvency ranking for negative-Sharpe and all-bankrupt grids."""
    assert _optimisation_rank_key({"Total Return": -0.2, "Sharpe Ratio": -5.0}) == (
        1,
        -5.0,
    )
    assert _optimisation_rank_key({"Total Return": -1.0, "Sharpe Ratio": -0.5}) == (
        0,
        -0.5,
    )
    assert _optimisation_rank_key(
        {"Total Return": -1.0, "Sharpe Ratio": float("nan")}
    ) == (0, float("-inf"))
    assert (
        _optimisation_rank_key({"Total Return": 0.0, "Sharpe Ratio": float("nan")})
        is None
    )

    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(12)]
    data = pl.DataFrame({"Date": dates, "Close": [100.0 + i for i in range(12)]})

    # Solvent negative-Sharpe candidate must beat a bankrupt candidate.
    def mock_solvent_vs_bankrupt(_frame, _strategy, params, _tickers, **_kwargs):
        if params["window"] == 3:
            return None, {"Total Return": -1.0, "Sharpe Ratio": -0.2}
        return None, {"Total Return": -0.1, "Sharpe Ratio": -4.0}

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest",
        mock_solvent_vs_bankrupt,
    )
    best_params, _ = optimise_strategy_params(
        data,
        "Mean Reversion",
        {"window": [3, 5], "std_dev": [1.0]},
        "TEST",
    )
    assert best_params == {"window": 5, "std_dev": 1.0}

    # When every candidate is bankrupt with finite Sharpe, pick the highest.
    def mock_all_bankrupt_finite(_frame, _strategy, params, _tickers, **_kwargs):
        sharpe = -3.0 if params["window"] == 3 else -0.8
        return None, {"Total Return": -1.0, "Sharpe Ratio": sharpe}

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest",
        mock_all_bankrupt_finite,
    )
    best_params, _ = optimise_strategy_params(
        data,
        "Mean Reversion",
        {"window": [3, 5], "std_dev": [1.0]},
        "TEST",
    )
    assert best_params == {"window": 5, "std_dev": 1.0}

    # When every candidate is bankrupt with NaN Sharpe, select the first and
    # keep walk-forward in_sample_sharpe as float NaN (never a tuple key).
    def mock_all_bankrupt_nan(_frame, _strategy, _params, _tickers, **_kwargs):
        return None, {"Total Return": -1.0, "Sharpe Ratio": float("nan")}

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest",
        mock_all_bankrupt_nan,
    )
    best_params, best_metrics = optimise_strategy_params(
        data,
        "Mean Reversion",
        {"window": [3, 5], "std_dev": [1.0]},
        "TEST",
    )
    assert best_params == {"window": 3, "std_dev": 1.0}
    assert math.isnan(best_metrics["Sharpe Ratio"])

    def mock_eval_val(
        _context, validation_data, _strategy, _params, _tickers, **_kwargs
    ):
        n = validation_data.height
        oos = pl.DataFrame(
            {
                "Date": validation_data["Date"],
                "signal": [0.0] * n,
                "position_change": [0.0] * n,
                "gross_strategy_returns": [0.0] * n,
                "trade_turnover": [0.0] * n,
                "transaction_costs": [0.0] * n,
                "strategy_returns": [0.0] * n,
                "effective_weight": [0.0] * n,
                "net_exposure": [0.0] * n,
                "gross_exposure": [0.0] * n,
            }
        )
        return oos, {"Total Return": 0.0, "Sharpe Ratio": float("nan")}

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_validation_period",
        mock_eval_val,
    )
    wf_params, _, fold_results = walk_forward_optimise(
        data,
        "Mean Reversion",
        {"window": [3, 5], "std_dev": [1.0]},
        "TEST",
        n_folds=2,
    )
    assert wf_params == {"window": 3, "std_dev": 1.0}
    for fold in fold_results:
        assert isinstance(fold["in_sample_sharpe"], float)
        assert math.isnan(fold["in_sample_sharpe"])

    # Single-ticker and pairs selectors also rank solvent negative-Sharpe
    # candidates strictly above bankrupt candidates.
    def mock_ticker_backtest(_frame, _strategy, _params, tickers, **_kwargs):
        if tickers == "BANKRUPT" or tickers == ["A", "B"]:
            return None, {"Total Return": -1.0, "Sharpe Ratio": -0.2}
        return None, {"Total Return": -0.1, "Sharpe Ratio": -4.0}

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest",
        mock_ticker_backtest,
    )
    best_single = optimise_single_ticker_strategy_ticker(
        [("BANKRUPT", 2.0), ("SOLVENT", 1.0)],
        dates[0],
        dates[-1],
        "Mean Reversion",
        {"window": 3, "std_dev": 1.0},
        load_one_ticker=lambda *_a: data,
        optimise=False,
    )
    assert best_single == "SOLVENT"

    pairs_frame = pl.DataFrame(
        {
            "Date": dates,
            "Close_1": [100.0 + i for i in range(len(dates))],
            "Close_2": [50.0 + i for i in range(len(dates))],
        }
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_cointegration",
        lambda *_a, **_k: _cointegration_result(True),
    )
    best_pair, _, _ = optimise_pairs_trading_tickers(
        [("A", 3.0), ("B", 2.0), ("C", 1.0)],
        dates[0],
        dates[-1],
        {"window": 3, "entry_z_score": 1.5, "exit_z_score": 0.5},
        optimise=False,
        load_two_tickers=lambda *_a: pairs_frame,
        same_company_check=lambda *_a: False,
    )
    assert best_pair == ("A", "C")


@pytest.mark.parametrize(
    ("prior_position", "expected_total_return"),
    [
        (PortfolioPosition(signal=0.0), -1.0 / 7.0),
        (None, 1.0 / 35.0),
    ],
)
def test_evaluate_validation_period_non_contiguous_duplicate_boundary_date(
    prior_position: PortfolioPosition | None,
    expected_total_return: float,
) -> None:
    """Verify non-contiguous duplicate-date validation keeps exact rows."""
    dates = [datetime.date(2020, 1, day) for day in (1, 2, 3, 3, 4, 5)]
    data = pl.DataFrame(
        {
            "Date": dates,
            "Close": [90.0, 90.0, 100.0, 80.0, 70.0, 60.0],
        }
    )
    validation_subset = data[[3, 5]]

    val_results, val_metrics = evaluate_validation_period(
        data,
        validation_subset,
        "Mean Reversion",
        {"window": 3, "std_dev": 0.5},
        "TEST",
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        prior_position=prior_position,
    )

    assert val_results.height == 2
    assert val_results["Date"].to_list() == [
        datetime.date(2020, 1, 3),
        datetime.date(2020, 1, 5),
    ]
    assert val_results["Close"].to_list() == pytest.approx([80.0, 60.0])
    assert val_metrics["Total Return"] == pytest.approx(expected_total_return)


def test_resolve_validation_row_indices_handles_duplicates_partial_and_errors() -> None:
    """Verify row-index resolution on duplicates, partial overlap, and NaNs."""
    dates = [datetime.date(2020, 1, day) for day in (1, 2, 3, 3, 4, 5)]
    context = pl.DataFrame(
        {
            "Date": dates,
            "Close": [90.0, float("nan"), 80.0, 80.0, 70.0, 60.0],
        }
    )

    # Identical duplicate rows at the boundary prefer the later occurrence.
    assert _resolve_validation_row_indices(context, context[[3, 5]]) == [3, 5]
    # NaN values match cleanly across shared columns and int/float dtypes.
    val_with_nan = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, 2), datetime.date(2020, 1, 5)],
            "Close": [float("nan"), 60.0],
        }
    )
    assert _resolve_validation_row_indices(context, val_with_nan) == [1, 5]

    int_suffix = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, 4), datetime.date(2020, 1, 5)],
            "Close": [70, 60],
        }
    )
    assert _resolve_validation_row_indices(context, int_suffix) == [4, 5]

    # Partial overlap matches existing rows once, preferring later duplicates,
    # even when validation_data has more rows than context_frame.
    partial_val = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, 3), datetime.date(2020, 1, 9)],
            "Close": [80.0, 50.0],
        }
    )
    assert _resolve_validation_row_indices(context, partial_val) == [3]

    taller_partial_val = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, day) for day in (3, 7, 8, 9, 10, 11, 12)],
            "Close": [80.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0],
        }
    )
    assert _resolve_validation_row_indices(context, taller_partial_val) == [3]

    # Disjoint, empty, or schema-disjoint inputs raise ValueError.
    disjoint = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, 9)],
            "Close": [50.0],
        }
    )
    with pytest.raises(
        ValueError, match="Validation dates produced no backtest results"
    ):
        _resolve_validation_row_indices(context, disjoint)
    with pytest.raises(
        ValueError, match="Validation dates produced no backtest results"
    ):
        _resolve_validation_row_indices(context, context.head(0))


def test_evaluate_validation_period_uses_extra_context_columns_for_duplicates() -> None:
    """Verify extra context columns like Volume disambiguate duplicate rows."""
    dates = [datetime.date(2020, 1, day) for day in (1, 2, 3, 3, 4, 5)]
    context_data = pl.DataFrame(
        {
            "Date": dates,
            "Close": [90.0, 90.0, 100.0, 100.0, 110.0, 121.0],
            "Volume": [10, 11, 12, 13, 14, 15],
        }
    )
    validation_data = context_data[[2, 5]]

    val_results, val_metrics = evaluate_validation_period(
        context_data,
        validation_data,
        "Buy and Hold",
        {},
        "TEST",
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )

    assert val_results.height == 2
    assert val_results["Date"].to_list() == [
        datetime.date(2020, 1, 3),
        datetime.date(2020, 1, 5),
    ]
    assert val_results["Close"].to_list() == pytest.approx([100.0, 121.0])
    # Index 2 earns 100/90 - 1 (+1/9) and index 5 earns 121/110 - 1 (+1/10),
    # compounding to (10/9) * 1.1 - 1 = 2/9 (~22.22%), not 10% from index 3.
    assert val_metrics["Total Return"] == pytest.approx(2.0 / 9.0)


@pytest.mark.parametrize(
    "prior_position",
    [
        None,
        PortfolioPosition(signal=0.0),
    ],
)
def test_evaluate_validation_period_non_contiguous_omitted_bankruptcy_stays_dead(
    prior_position: PortfolioPosition | None,
) -> None:
    """Verify non-contiguous validation omitting a wipeout bar stays dead."""
    dates = [datetime.date(2020, 1, day) for day in (1, 2, 3, 4, 5, 6, 7)]
    data = pl.DataFrame(
        {
            "Date": dates,
            "Close": [90.0, 90.0, 100.0, 150.0, 200.0, 150.0, 120.0],
        }
    )
    # Bar 2 enters short at 100, bar 3 loses -50% at 150, bar 4 (omitted) hits
    # exact -100% bankruptcy at 200, and bar 5 (150) would otherwise bounce.
    val_results, val_metrics = evaluate_validation_period(
        data[:6],
        data[[2, 3, 5]],
        "Mean Reversion",
        {"window": 3, "std_dev": 0.5},
        "TEST",
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        prior_position=prior_position,
    )

    assert val_results.height == 3
    assert val_metrics["Total Return"] == pytest.approx(-1.0)
    assert val_metrics["Gross Total Return"] == pytest.approx(-1.0)
    assert val_metrics["Max Drawdown"] == pytest.approx(-1.0)
    assert val_results["equity_curve"].to_list() == pytest.approx(
        [100_000.0, 50_000.0, 0.0]
    )
    assert val_results["signal"][2] == pytest.approx(0.0)
    assert val_results["effective_weight"][2] == pytest.approx(0.0)
    assert val_results["trade_turnover"][2] == pytest.approx(0.0)
    assert val_results["transaction_costs"][2] == pytest.approx(0.0)
    assert val_metrics["Sharpe Ratio"] < 0.0
    assert val_metrics["Sortino Ratio"] < 0.0

    # Additional selected bars strictly after the omitted wipeout stay zero.
    extended_results, extended_metrics = evaluate_validation_period(
        data,
        data[[2, 3, 5, 6]],
        "Mean Reversion",
        {"window": 3, "std_dev": 0.5},
        "TEST",
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        prior_position=prior_position,
    )
    assert extended_metrics["Total Return"] == pytest.approx(-1.0)
    assert extended_results["equity_curve"].to_list() == pytest.approx(
        [100_000.0, 50_000.0, 0.0, 0.0]
    )
    assert extended_results["strategy_returns"][3] == pytest.approx(0.0)
    assert extended_results["effective_weight"][3] == pytest.approx(0.0)

    # Selecting the wipeout bar itself keeps the bankruptcy bar untouched.
    included_results, included_metrics = evaluate_validation_period(
        data[:6],
        data[[2, 4, 5]],
        "Mean Reversion",
        {"window": 3, "std_dev": 0.5},
        "TEST",
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        prior_position=prior_position,
    )
    assert included_metrics["Total Return"] == pytest.approx(-1.0)
    assert included_results["equity_curve"].to_list() == pytest.approx(
        [100_000.0, 0.0, 0.0]
    )
    assert included_results["effective_weight"][2] == pytest.approx(0.0)


def test_evaluate_validation_period_non_contiguous_excludes_training_bankruptcy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify training wipeouts stay excluded and height fallback works."""
    dates = [datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(10)]
    # Training bars 0..3 enter short at bar 2 (110) and wipe out at bar 3
    # (300); validation selects non-contiguous bars [5, 7, 9] strictly after.
    data = pl.DataFrame(
        {
            "Date": dates,
            "Close": [
                100.0,
                100.0,
                110.0,
                300.0,
                260.0,
                240.0,
                200.0,
                230.0,
                210.0,
                240.0,
            ],
        }
    )

    val_results, val_metrics = evaluate_validation_period(
        data,
        data[[5, 7, 9]],
        "Mean Reversion",
        {"window": 3, "std_dev": 0.5},
        "TEST",
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )

    assert val_results.height == 3
    assert val_results["equity_curve"][-1] > 0.0
    assert val_metrics["Total Return"] > -1.0

    # If a custom run_backtest returns fewer rows than context_data, row
    # resolution falls back cleanly to context_results.
    trimmed_results, _ = run_backtest(
        data[7:],
        "Buy and Hold",
        {},
        "TEST",
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.run_backtest",
        lambda *_args, **_kwargs: (trimmed_results, {"Sharpe Ratio": 1.0}),
    )
    fallback_results, fallback_metrics = evaluate_validation_period(
        data,
        data[7:],
        "Buy and Hold",
        {},
        "TEST",
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    assert fallback_results.height == 3
    assert fallback_metrics["Total Return"] == pytest.approx(240.0 / 230.0 - 1.0)


def test_evaluate_validation_period_preserves_dst_fold_timestamps() -> None:
    """Verify DST fold repetitions remain distinct during validation matching."""
    utc_start = datetime.datetime(2024, 10, 26, 23, 30, tzinfo=datetime.UTC)
    london_timestamps = pl.Series(
        "Date",
        [utc_start + datetime.timedelta(hours=hour) for hour in range(5)],
        dtype=pl.Datetime("us", "UTC"),
    ).dt.convert_time_zone("Europe/London")
    context_data = pl.DataFrame(
        {
            "Date": london_timestamps,
            "Close": [90.0, 100.0, 100.0, 110.0, 121.0],
        }
    )
    validation_data = context_data[[1, 4]]

    assert _resolve_validation_row_indices(context_data, validation_data) == [1, 4]

    val_results, val_metrics = evaluate_validation_period(
        context_data,
        validation_data,
        "Buy and Hold",
        {},
        "TEST",
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )

    assert val_results.height == 2
    assert val_results["Date"].equals(validation_data["Date"])
    # Index 1 (01:30 BST) earns 100/90 - 1 (+1/9) and index 4 earns
    # 121/110 - 1 (+1/10), compounding to 2/9 (about 22.22%), not 10% from
    # 01:30 GMT.
    assert val_metrics["Total Return"] == pytest.approx(2.0 / 9.0)


def test_resolve_validation_row_indices_preserves_temporal_precision_and_units() -> (
    None
):
    """Verify nanosecond precision, compatible units, and timezone awareness."""
    base_ns = 1_700_000_000_000_000_000
    ns_context = pl.DataFrame(
        {
            "Date": pl.Series(
                [base_ns, base_ns + 1, base_ns + 2, base_ns + 1_000, base_ns + 2_000],
                dtype=pl.Int64,
            ).cast(pl.Datetime("ns")),
            "Close": [90.0, 100.0, 100.0, 110.0, 121.0],
        }
    )
    # Distinct nanosecond timestamps differing only by 1 ns never collapse.
    assert _resolve_validation_row_indices(ns_context, ns_context[[1, 4]]) == [1, 4]
    val_results, val_metrics = evaluate_validation_period(
        ns_context,
        ns_context[[1, 4]],
        "Buy and Hold",
        {},
        "TEST",
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    assert val_results["Date"].equals(ns_context[[1, 4]]["Date"])
    assert val_metrics["Total Return"] == pytest.approx(2.0 / 9.0)

    # Compatible time units (us vs ns, ms vs ms) match on both suffix and
    # non-contiguous paths, and null temporal values stay None.
    us_context = pl.DataFrame(
        {
            "Date": pl.Series(
                [None, 1_700_000_000_000_000, 1_700_000_001_000_000],
                dtype=pl.Int64,
            ).cast(pl.Datetime("us")),
            "Close": [90.0, 100.0, 110.0],
        }
    )
    ns_suffix = us_context.tail(2).with_columns(pl.col("Date").dt.cast_time_unit("ns"))
    assert _resolve_validation_row_indices(us_context, ns_suffix) == [1, 2]
    ns_null_pick = us_context[[0, 2]].with_columns(
        pl.col("Date").dt.cast_time_unit("ns")
    )
    assert _resolve_validation_row_indices(us_context, ns_null_pick) == [0, 2]

    ms_context = us_context.with_columns(pl.col("Date").dt.cast_time_unit("ms"))
    assert _resolve_validation_row_indices(ms_context, ms_context[[0, 2]]) == [0, 2]

    # Timezone-aware timestamps match across UTC-equivalent time zones, while
    # naive and timezone-aware timestamps with the same epoch do not match.
    utc_frame = pl.DataFrame(
        {
            "Date": pl.Series(
                [
                    datetime.datetime(2024, 10, 27, 0, 30, tzinfo=datetime.UTC),
                    datetime.datetime(2024, 10, 27, 1, 30, tzinfo=datetime.UTC),
                ],
                dtype=pl.Datetime("us", "UTC"),
            ),
            "Close": [100.0, 110.0],
        }
    )
    london_frame = utc_frame.with_columns(
        pl.col("Date").dt.convert_time_zone("Europe/London")
    )
    assert _resolve_validation_row_indices(london_frame, utc_frame.tail(1)) == [1]

    naive_same_epoch = utc_frame.head(1).with_columns(
        pl.col("Date").dt.replace_time_zone(None)
    )
    with pytest.raises(
        ValueError, match="Validation dates produced no backtest results"
    ):
        _resolve_validation_row_indices(utc_frame, naive_same_epoch)
    with pytest.raises(
        ValueError, match="Validation dates produced no backtest results"
    ):
        _resolve_validation_row_indices(naive_same_epoch, utc_frame)

    # Time (nanosecond precision) and Duration (cross-unit) compare physically.
    time_and_duration = pl.DataFrame(
        {
            "Time": pl.Series([1, 2, 1_000], dtype=pl.Int64).cast(pl.Time),
            "Elapsed": pl.Series([1_000, 2_000, 3_000], dtype=pl.Int64).cast(
                pl.Duration("us")
            ),
            "Close": [100.0, 100.0, 110.0],
        }
    )
    ns_duration_val = time_and_duration[[0, 2]].with_columns(
        pl.col("Elapsed").cast(pl.Duration("ns"))
    )
    assert _resolve_validation_row_indices(time_and_duration, ns_duration_val) == [
        0,
        2,
    ]


@pytest.mark.parametrize("use_prior_position", [False, True])
def test_evaluate_validation_period_non_contiguous_omitted_cost_bankruptcy(
    use_prior_position: bool,
) -> None:
    """Verify omitted cost-induced bankruptcy preserves return attribution."""
    dates = [datetime.date(2020, 1, day) for day in range(1, 9)]
    closes = [90.0, 90.0, 100.0, 150.0, 199.95, 199.95, 199.94, 180.0]
    data = pl.DataFrame({"Date": dates, "Close": closes})
    params = {"window": 3, "std_dev": 0.5}

    prior_position: PortfolioPosition | None = None
    if use_prior_position:
        train_results, _ = run_backtest(
            data[:5],
            "Mean Reversion",
            params,
            "TEST",
            transaction_cost_bps=10.0,
            slippage_bps=0.0,
        )
        prior_position = _extract_closing_position(train_results)

    contiguous_results, _ = evaluate_validation_period(
        data,
        data[5:8],
        "Mean Reversion",
        params,
        "TEST",
        transaction_cost_bps=10.0,
        slippage_bps=0.0,
        prior_position=prior_position,
    )
    omitted_bar_gross = float(contiguous_results["gross_strategy_returns"][1])
    omitted_bar_costs = float(contiguous_results["transaction_costs"][1])
    omitted_bar_turnover = float(contiguous_results["trade_turnover"][1])

    val_results, val_metrics = evaluate_validation_period(
        data,
        data[[5, 7]],
        "Mean Reversion",
        params,
        "TEST",
        transaction_cost_bps=10.0,
        slippage_bps=0.0,
        prior_position=prior_position,
    )

    assert val_results.height == 2
    assert val_metrics["Total Return"] == pytest.approx(-1.0)
    assert val_results["equity_curve"][-1] == pytest.approx(0.0)
    assert val_metrics["Gross Total Return"] == pytest.approx(omitted_bar_gross)
    assert val_metrics["Total Costs"] == pytest.approx(omitted_bar_costs)
    assert val_metrics["Total Costs"] > 0.0
    assert val_metrics["Total Turnover"] == pytest.approx(omitted_bar_turnover)
    assert val_metrics["Total Turnover"] > 0.0
    assert val_metrics["Trade Events"] >= 1.0
    assert val_metrics["Cost Drag"] == pytest.approx(
        val_metrics["Gross Total Return"] - val_metrics["Total Return"]
    )
    assert val_metrics["Sharpe Ratio"] < 0.0
    assert val_metrics["Sortino Ratio"] < 0.0

    # Gross minus costs equals net strategy returns on every gathered row.
    for gross_ret, tx_cost, net_ret in zip(
        val_results["gross_strategy_returns"].to_list(),
        val_results["transaction_costs"].to_list(),
        val_results["strategy_returns"].to_list(),
        strict=True,
    ):
        assert gross_ret - tx_cost == pytest.approx(net_ret)

    # Keep exposure and position columns frozen at zero after bankruptcy.
    for col in ("signal", "effective_weight", "net_exposure", "gross_exposure"):
        assert val_results[col][1] == pytest.approx(0.0)

    # Direct helper checks: gathering only rows before a wipeout leaves them
    # intact, and optional pair_turnover is carried when present.
    before_wipeout = _gather_non_contiguous_validation_results(
        contiguous_results,
        [0],
        initial_capital=100_000.0,
    )
    assert before_wipeout["equity_curve"].to_list() == pytest.approx([100_000.0])

    with_pair_turnover = contiguous_results.with_columns(
        pl.Series("pair_turnover", [0.0, 2.5, 0.0], dtype=pl.Float64)
    )
    gathered_pair = _gather_non_contiguous_validation_results(
        with_pair_turnover,
        [0, 2],
        initial_capital=100_000.0,
    )
    assert gathered_pair["pair_turnover"].to_list() == pytest.approx([0.0, 2.5])


def test_validation_matching_handles_nested_struct_list_and_array_columns() -> None:
    """Verify nested Struct, List, and Array columns hash and preserve time."""
    dates = [datetime.date(2020, 1, day) for day in (1, 2, 2, 3, 4)]
    closes = [90.0, 100.0, 100.0, 110.0, 121.0]
    base_ns = 1_700_000_000_000_000_000

    # Duplicate-date Struct with distinct nanosecond timestamps must keep exact
    # indices [1, 4] (2/9 ~= 22.22% return), not collapse onto index 2 (10%).
    ns_struct_context = pl.DataFrame(
        {
            "Date": dates,
            "Close": closes,
            "Meta": pl.Series(
                [
                    None,
                    {"ts": base_ns + 1, "tag": "a"},
                    {"ts": base_ns + 2, "tag": "a"},
                    {"ts": None, "tag": None},
                    {"ts": base_ns + 4_000, "tag": "b"},
                ],
                dtype=pl.Struct({"ts": pl.Int64, "tag": pl.String}),
            ).cast(pl.Struct({"ts": pl.Datetime("ns"), "tag": pl.String})),
        }
    )
    ns_struct_val = ns_struct_context[[1, 4]]
    assert _resolve_validation_row_indices(ns_struct_context, ns_struct_val) == [1, 4]
    val_results, val_metrics = evaluate_validation_period(
        ns_struct_context,
        ns_struct_val,
        "Buy and Hold",
        {},
        "TEST",
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    assert val_results.height == 2
    assert val_metrics["Total Return"] == pytest.approx(2.0 / 9.0)
    # Null struct row (index 0) and struct-of-nulls row (index 3) stay distinct.
    assert _resolve_validation_row_indices(
        ns_struct_context, ns_struct_context[[0, 3]]
    ) == [0, 3]

    # Ordinary OHLC Struct with reversed validation rows hashes cleanly without
    # TypeError and matches NaN / -0.0 values inside structs.
    ohlc_context = pl.DataFrame(
        {
            "Date": dates,
            "Close": closes,
            "OHLC": [
                {"Open": -0.0, "High": 95.0, "Low": 85.0, "Close": float("nan")},
                {"Open": 95.0, "High": 105.0, "Low": 92.0, "Close": 100.0},
                {"Open": 99.0, "High": 102.0, "Low": 98.0, "Close": 100.0},
                {"Open": 101.0, "High": 112.0, "Low": 100.0, "Close": 110.0},
                {"Open": 111.0, "High": 125.0, "Low": 109.0, "Close": 121.0},
            ],
        }
    )
    reversed_ohlc_val = ohlc_context[[4, 1]]
    assert _resolve_validation_row_indices(ohlc_context, reversed_ohlc_val) == [1, 4]
    ohlc_results, ohlc_metrics = evaluate_validation_period(
        ohlc_context,
        reversed_ohlc_val,
        "Buy and Hold",
        {},
        "TEST",
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    assert ohlc_results.height == 2
    assert ohlc_metrics["Total Return"] == pytest.approx(2.0 / 9.0)

    nan_zero_val = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, 1)],
            "Close": [90.0],
            "OHLC": [{"Open": 0.0, "High": 95.0, "Low": 85.0, "Close": float("nan")}],
        }
    )
    assert _resolve_validation_row_indices(ohlc_context, nan_zero_val) == [0]

    # Struct columns with mismatched field sets fail cleanly without crashing.
    mismatched_struct_val = pl.DataFrame(
        {
            "Date": [datetime.date(2020, 1, 2)],
            "Close": [100.0],
            "OHLC": [{"Other": 100.0}],
        }
    )
    with pytest.raises(
        ValueError, match="Validation dates produced no backtest results"
    ):
        _resolve_validation_row_indices(ohlc_context, mismatched_struct_val)

    # List column with partial-overlap and reversed validation rows matches.
    list_context = pl.DataFrame(
        {
            "Date": dates,
            "Close": closes,
            "Tags": [
                [1.0, 2.0],
                [3.0, 4.0],
                [5.0, 6.0],
                [7.0, 8.0],
                [9.0, 10.0],
            ],
        }
    )
    partial_reversed_list_val = pl.DataFrame(
        {
            "Date": [
                datetime.date(2020, 1, 4),
                datetime.date(2020, 1, 9),
                datetime.date(2020, 1, 2),
            ],
            "Close": [121.0, 999.0, 100.0],
            "Tags": [[9.0, 10.0], [99.0], [3.0, 4.0]],
        }
    )
    assert _resolve_validation_row_indices(list_context, partial_reversed_list_val) == [
        1,
        4,
    ]

    # List and Array columns with nanosecond Datetime elements preserve 1 ns.
    ns_list_context = pl.DataFrame(
        {
            "Date": dates,
            "Close": closes,
            "Ticks": pl.Series(
                [
                    [base_ns],
                    [base_ns + 1],
                    [base_ns + 2],
                    [base_ns + 1_000],
                    [base_ns + 2_000],
                ],
                dtype=pl.List(pl.Int64),
            ).cast(pl.List(pl.Datetime("ns"))),
            "PairTicks": pl.Series(
                [
                    [base_ns, base_ns],
                    [base_ns, base_ns + 1],
                    [base_ns, base_ns + 2],
                    [base_ns, base_ns + 1_000],
                    [base_ns, base_ns + 2_000],
                ],
                dtype=pl.Array(pl.Int64, 2),
            ).cast(pl.Array(pl.Datetime("ns"), 2)),
        }
    )
    assert _resolve_validation_row_indices(
        ns_list_context, ns_list_context[[1, 4]]
    ) == [1, 4]


def _make_parity_single_frame(n_rows: int = 180) -> pl.DataFrame:
    """Create deterministic oscillating single-asset data for cache parity tests."""
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    closes = [
        100.0 + 12.0 * math.sin(i / 5.0) + 4.0 * math.cos(i / 11.0) + 0.15 * i
        for i in range(n_rows)
    ]
    return pl.DataFrame({"Date": dates, "Close": closes})


def _make_parity_pair_frame(n_rows: int = 180) -> pl.DataFrame:
    """Create deterministic cointegrated pair data for cache parity tests."""
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    close_2 = [80.0 + 0.35 * i + 3.0 * math.sin(i / 9.0) for i in range(n_rows)]
    close_1 = [12.0 + 1.6 * close_2[i] + 9.0 * math.sin(i / 4.0) for i in range(n_rows)]
    return pl.DataFrame({"Date": dates, "Close_1": close_1, "Close_2": close_2})


def test_cached_grid_search_matches_uncached_across_all_strategies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify cached optimise_strategy_params matches uncached run_backtest."""
    single_data = _make_parity_single_frame(180)
    single_train, single_test = single_data[:126], single_data[126:]
    pair_data = _make_parity_pair_frame(180)
    pair_train, pair_test = pair_data[:126], pair_data[126:]

    cases: list[
        tuple[
            str,
            pl.DataFrame,
            pl.DataFrame,
            dict[str, range | list[int | float]],
            str | list[str],
        ]
    ] = [
        (
            "Moving Average Crossover",
            single_train,
            single_test,
            {"short_window": [3, 5, 8], "long_window": [12, 18, 25]},
            "SYN",
        ),
        (
            "Mean Reversion",
            single_train,
            single_test,
            {"window": [6, 10, 15], "std_dev": [0.75, 1.25, 1.75]},
            "SYN",
        ),
        (
            "Pairs Trading",
            pair_train,
            pair_test,
            {
                "window": [10, 18],
                "entry_z_score": [1.25, 1.75],
                "exit_z_score": [0.25, 0.5],
            },
            ["P1", "P2"],
        ),
        (
            "Pairs Trading",
            pair_train,
            pair_test,
            {
                "window": [10, 18],
                "entry_z_score": [1.25, 1.75],
                "exit_z_score": [0.25, 0.5],
                "max_net_exposure": [0.0, 0.25, 1.0],
            },
            ["P1", "P2"],
        ),
    ]

    real_run_backtest = run_backtest

    def uncached_wrapper(*args: Any, **kwargs: Any) -> tuple[pl.DataFrame, dict]:
        return real_run_backtest(*args, **kwargs)

    for strategy_type, train_df, test_df, param_ranges, tickers in cases:
        cached_is_params, cached_is_metrics = optimise_strategy_params(
            train_df,
            strategy_type,
            param_ranges,
            tickers,
            transaction_cost_bps=8.0,
            slippage_bps=3.0,
        )
        cached_oos_params, cached_oos_metrics = optimise_strategy_params(
            train_df,
            strategy_type,
            param_ranges,
            tickers,
            test_data=test_df,
            transaction_cost_bps=8.0,
            slippage_bps=3.0,
        )

        # Monkeypatching run_backtest forces the uncached baseline path.
        with monkeypatch.context() as mp:
            mp.setattr(
                "quant_trading_strategy_backtester.optimiser.run_backtest",
                uncached_wrapper,
            )
            uncached_is_params, uncached_is_metrics = optimise_strategy_params(
                train_df,
                strategy_type,
                param_ranges,
                tickers,
                transaction_cost_bps=8.0,
                slippage_bps=3.0,
            )
            uncached_oos_params, uncached_oos_metrics = optimise_strategy_params(
                train_df,
                strategy_type,
                param_ranges,
                tickers,
                test_data=test_df,
                transaction_cost_bps=8.0,
                slippage_bps=3.0,
            )

        assert cached_is_params == uncached_is_params
        assert cached_oos_params == uncached_oos_params
        assert cached_is_metrics == pytest.approx(uncached_is_metrics, nan_ok=True)
        assert cached_oos_metrics == pytest.approx(uncached_oos_metrics, nan_ok=True)


def test_cached_walk_forward_matches_uncached_across_all_strategies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify cached expanding walk-forward matches uncached run_backtest."""
    single_data = _make_parity_single_frame(180)
    pair_data = _make_parity_pair_frame(180)
    real_run_backtest = run_backtest

    def uncached_wrapper(*args: Any, **kwargs: Any) -> tuple[pl.DataFrame, dict]:
        return real_run_backtest(*args, **kwargs)

    cases: list[
        tuple[
            str,
            pl.DataFrame,
            dict[str, range | list[int | float]],
            str | list[str],
        ]
    ] = [
        (
            "Moving Average Crossover",
            single_data,
            {"short_window": [3, 5], "long_window": [10, 16]},
            "SYN",
        ),
        (
            "Mean Reversion",
            single_data,
            {"window": [6, 12], "std_dev": [0.75, 1.25]},
            "SYN",
        ),
        (
            "Pairs Trading",
            pair_data,
            {
                "window": [8, 14],
                "entry_z_score": [1.25, 1.75],
                "exit_z_score": [0.25, 0.5],
                "max_net_exposure": [0.0, 0.25],
            },
            ["P1", "P2"],
        ),
    ]

    for strategy_type, frame, param_ranges, tickers in cases:
        cached_params, cached_metrics, cached_folds = walk_forward_optimise(
            frame,
            strategy_type,
            param_ranges,
            tickers,
            n_folds=4,
            transaction_cost_bps=7.0,
            slippage_bps=2.0,
        )
        with monkeypatch.context() as mp:
            mp.setattr(
                "quant_trading_strategy_backtester.optimiser.run_backtest",
                uncached_wrapper,
            )
            uncached_params, uncached_metrics, uncached_folds = walk_forward_optimise(
                frame,
                strategy_type,
                param_ranges,
                tickers,
                n_folds=4,
                transaction_cost_bps=7.0,
                slippage_bps=2.0,
            )

        assert cached_params == uncached_params
        assert cached_metrics == pytest.approx(uncached_metrics, nan_ok=True)
        assert len(cached_folds) == len(uncached_folds)
        for cached_fold, uncached_fold in zip(
            cached_folds, uncached_folds, strict=True
        ):
            assert cached_fold["params"] == uncached_fold["params"]
            assert cached_fold["in_sample_sharpe"] == pytest.approx(
                uncached_fold["in_sample_sharpe"], nan_ok=True
            )
            assert cached_fold["oos_metrics"] == pytest.approx(
                uncached_fold["oos_metrics"], nan_ok=True
            )


def test_cached_grid_search_precomputes_once_and_preserves_validation_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify cache builds once per grid/walk-forward and preserves ValueErrors."""
    pair_data = _make_parity_pair_frame(120)
    precompute_calls: list[tuple[int, ...]] = []
    real_precompute = PairsTradingStrategy.precompute_indicators

    def spy_precompute(data: pl.DataFrame, windows: list[int]) -> Any:
        precompute_calls.append(tuple(dict.fromkeys(windows)))
        return real_precompute(data, windows)

    monkeypatch.setattr(
        PairsTradingStrategy,
        "precompute_indicators",
        classmethod(lambda cls, data, windows: spy_precompute(data, windows)),
    )

    walk_forward_optimise(
        pair_data,
        "Pairs Trading",
        {
            "window": [8, 12],
            "entry_z_score": [1.25, 1.75],
            "exit_z_score": [0.25, 0.5],
        },
        ["P1", "P2"],
        n_folds=3,
    )
    # Expanding 3-fold walk-forward precomputes indicators ONCE for unique windows.
    assert precompute_calls == [(8, 12)]

    # Unsorted Date raises ValueError identically to uncached execution.
    unsorted_data = pair_data.reverse()
    with pytest.raises(ValueError, match="ascending chronological order"):
        optimise_strategy_params(
            unsorted_data,
            "Pairs Trading",
            {"window": [8], "entry_z_score": [1.5], "exit_z_score": [0.5]},
            ["P1", "P2"],
        )

    # Missing required pair columns raises ValueError identically to uncached.
    with pytest.raises(
        ValueError, match="Data must contain 'Close_1' and 'Close_2' columns"
    ):
        optimise_strategy_params(
            pair_data.select(["Date", "Close_1"]),
            "Pairs Trading",
            {"window": [8], "entry_z_score": [1.5], "exit_z_score": [0.5]},
            ["P1", "P2"],
        )

    # All-non-positive prices produce no valid trades and raise identically.
    bad_single = pl.DataFrame(
        {
            "Date": [
                datetime.date(2020, 1, 1) + datetime.timedelta(days=i)
                for i in range(30)
            ],
            "Close": [0.0 if i % 2 == 0 else -5.0 for i in range(30)],
        }
    )
    with pytest.raises(ValueError, match="Parameter optimisation failed"):
        optimise_strategy_params(
            bad_single,
            "Mean Reversion",
            {"window": [5, 10], "std_dev": [1.0, 2.0]},
            "BAD",
        )


def test_cached_grid_search_float32_parity_across_all_strategies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Float32 inputs produce identical winners on cached and uncached paths."""
    rng = random.Random(42)
    n_rows = 120
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    single_prices = [1_000_000.0 + rng.gauss(0.0, 0.5) for _ in range(n_rows)]
    single_f32 = pl.DataFrame(
        {"Date": dates, "Close": pl.Series(single_prices, dtype=pl.Float32)}
    )

    pair_c2 = [1_000_000.0 + 0.08 * i + rng.gauss(0.0, 0.5) for i in range(n_rows)]
    pair_c1 = [
        1_000_000.0 + 1.4 * (pair_c2[i] - 1_000_000.0) + rng.gauss(0.0, 0.5)
        for i in range(n_rows)
    ]
    pair_f32 = pl.DataFrame(
        {
            "Date": dates,
            "Close_1": pl.Series(pair_c1, dtype=pl.Float32),
            "Close_2": pl.Series(pair_c2, dtype=pl.Float32),
        }
    )

    cases: list[
        tuple[
            str,
            pl.DataFrame,
            dict[str, range | list[int | float]],
            str | list[str],
        ]
    ] = [
        (
            "Moving Average Crossover",
            single_f32,
            {"short_window": [3, 5, 8], "long_window": [12, 18, 25]},
            "F32",
        ),
        (
            "Mean Reversion",
            single_f32,
            {"window": [6, 10, 15], "std_dev": [0.75, 1.25, 1.75]},
            "F32",
        ),
        (
            "Pairs Trading",
            pair_f32,
            {
                "window": [10, 18],
                "entry_z_score": [1.0, 1.5],
                "exit_z_score": [0.25, 0.5],
            },
            ["P1", "P2"],
        ),
    ]

    real_run_backtest = run_backtest

    def uncached_wrapper(*args: Any, **kwargs: Any) -> tuple[pl.DataFrame, dict]:
        return real_run_backtest(*args, **kwargs)

    for strategy_type, frame, param_ranges, tickers in cases:
        cached_params, cached_metrics = optimise_strategy_params(
            frame,
            strategy_type,
            param_ranges,
            tickers,
            transaction_cost_bps=5.0,
            slippage_bps=2.0,
        )
        with monkeypatch.context() as mp:
            mp.setattr(
                "quant_trading_strategy_backtester.optimiser.run_backtest",
                uncached_wrapper,
            )
            uncached_params, uncached_metrics = optimise_strategy_params(
                frame,
                strategy_type,
                param_ranges,
                tickers,
                transaction_cost_bps=5.0,
                slippage_bps=2.0,
            )

        assert cached_params == uncached_params
        assert cached_metrics == pytest.approx(uncached_metrics, nan_ok=True)


def test_ranking_grid_search_cached_matches_uncached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ticker and pair ranking cached grid search matches uncached."""
    n_rows = 120
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    start_date, end_date = dates[0], dates[-1]

    single_frames: dict[str, pl.DataFrame] = {
        "AAA": pl.DataFrame(
            {
                "Date": dates,
                "Close": [
                    100.0 + 10.0 * math.sin(i / 4.0) + 0.25 * i for i in range(n_rows)
                ],
            }
        ),
        "BBB": pl.DataFrame(
            {
                "Date": dates,
                "Close": [
                    100.0 + 14.0 * math.cos(i / 5.0) + 0.05 * i for i in range(n_rows)
                ],
            }
        ),
        # Flat series triggers ValueError in _optimise_strategy_params_for_ranking
        # so the failure branch is covered and skipped cleanly.
        "FLAT": pl.DataFrame({"Date": dates, "Close": [100.0] * n_rows}),
    }

    def load_single(
        ticker: str, _start: datetime.date, _end: datetime.date
    ) -> pl.DataFrame | None:
        return single_frames.get(ticker)

    real_run_backtest = run_backtest

    def uncached_wrapper(*args: Any, **kwargs: Any) -> tuple[pl.DataFrame, dict]:
        return real_run_backtest(*args, **kwargs)

    top_single = [("AAA", 3.0), ("BBB", 2.0), ("FLAT", 1.0)]
    for strategy_type, param_ranges in (
        (
            "Moving Average Crossover",
            {"short_window": [3, 5], "long_window": [10, 15]},
        ),
        ("Mean Reversion", {"window": [5, 10], "std_dev": [0.75, 1.25]}),
    ):
        cached_ticker = optimise_single_ticker_strategy_ticker(
            top_single,
            start_date,
            end_date,
            strategy_type,
            param_ranges,
            load_one_ticker=load_single,
            optimise=True,
            transaction_cost_bps=6.0,
            slippage_bps=2.0,
        )
        with monkeypatch.context() as mp:
            mp.setattr(
                "quant_trading_strategy_backtester.optimiser.run_backtest",
                uncached_wrapper,
            )
            uncached_ticker = optimise_single_ticker_strategy_ticker(
                top_single,
                start_date,
                end_date,
                strategy_type,
                param_ranges,
                load_one_ticker=load_single,
                optimise=True,
                transaction_cost_bps=6.0,
                slippage_bps=2.0,
            )
        assert cached_ticker == uncached_ticker

    # Pairs ranking cached vs uncached without monkeypatching
    # optimise_strategy_params or run_backtest on the cached run.
    rng = random.Random(7)
    base_walk = [100.0]
    for _ in range(1, n_rows):
        base_walk.append(base_walk[-1] + rng.gauss(0.1, 2.0))
    spread_12 = [rng.gauss(0.0, 2.0) for _ in range(n_rows)]
    spread_13 = [rng.gauss(0.0, 3.0) for _ in range(n_rows)]

    pair_frames: dict[tuple[str, str], pl.DataFrame] = {
        ("P1", "P2"): pl.DataFrame(
            {
                "Date": dates,
                "Close_1": [
                    10.0 + 1.5 * base_walk[i] + spread_12[i] for i in range(n_rows)
                ],
                "Close_2": base_walk,
            }
        ),
        ("P1", "P3"): pl.DataFrame(
            {
                "Date": dates,
                "Close_1": [
                    15.0 + 1.2 * base_walk[i] + spread_13[i] for i in range(n_rows)
                ],
                "Close_2": base_walk,
            }
        ),
        ("P2", "P3"): pl.DataFrame(
            {
                "Date": dates,
                "Close_1": [100.0] * n_rows,
                "Close_2": [100.0] * n_rows,
            }
        ),
    }

    def load_pair(
        ticker_1: str, ticker_2: str, _start: datetime.date, _end: datetime.date
    ) -> pl.DataFrame | None:
        return pair_frames.get((ticker_1, ticker_2))

    top_pairs = [("P1", 3.0), ("P2", 2.0), ("P3", 1.0)]
    pair_ranges = {
        "window": [10, 16],
        "entry_z_score": [1.0, 1.5],
        "exit_z_score": [0.25, 0.5],
    }
    cached_pair, cached_pair_params, cached_pair_metrics = (
        optimise_pairs_trading_tickers(
            top_pairs,
            start_date,
            end_date,
            pair_ranges,
            optimise=True,
            load_two_tickers=load_pair,
            same_company_check=lambda *_: False,
            transaction_cost_bps=6.0,
            slippage_bps=2.0,
        )
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            "quant_trading_strategy_backtester.optimiser.run_backtest",
            uncached_wrapper,
        )
        uncached_pair, uncached_pair_params, uncached_pair_metrics = (
            optimise_pairs_trading_tickers(
                top_pairs,
                start_date,
                end_date,
                pair_ranges,
                optimise=True,
                load_two_tickers=load_pair,
                same_company_check=lambda *_: False,
                transaction_cost_bps=6.0,
                slippage_bps=2.0,
            )
        )

    assert cached_pair == uncached_pair
    assert cached_pair_params == uncached_pair_params
    assert cached_pair_metrics == pytest.approx(uncached_pair_metrics, nan_ok=True)


@pytest.mark.parametrize(
    ("initial_capital", "transaction_cost_bps", "slippage_bps", "error_match"),
    [
        (0.0, 5.0, 2.0, "initial_capital must be finite and greater than 0"),
        (-100.0, 5.0, 2.0, "initial_capital must be finite and greater than 0"),
        (float("nan"), 5.0, 2.0, "initial_capital must be finite and greater than 0"),
        (100_000.0, -1.0, 2.0, "transaction_cost_bps must be finite and non-negative"),
        (
            100_000.0,
            float("inf"),
            2.0,
            "transaction_cost_bps must be finite and non-negative",
        ),
        (100_000.0, 5.0, -0.5, "slippage_bps must be finite and non-negative"),
        (100_000.0, 5.0, float("nan"), "slippage_bps must be finite and non-negative"),
    ],
)
def test_cached_grid_search_validates_trading_assumptions(
    initial_capital: float,
    transaction_cost_bps: float,
    slippage_bps: float,
    error_match: str,
) -> None:
    """Verify invalid capital or cost assumptions raise on the cached path."""
    frame = _make_parity_single_frame(40)
    with pytest.raises(ValueError, match=error_match):
        optimise_strategy_params(
            frame,
            "Moving Average Crossover",
            {"short_window": [3], "long_window": [10]},
            "SYN",
            initial_capital=initial_capital,
            transaction_cost_bps=transaction_cost_bps,
            slippage_bps=slippage_bps,
        )


def test_optimise_strategy_params_grid_results_callback_cached_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify grid_results_callback matches on cached and fallback paths."""
    full_frame = _make_parity_single_frame(120)
    train_frame = full_frame[:80]
    test_frame = full_frame[80:]
    param_ranges: dict[str, range | list[int | float]] = {
        "short_window": [3, 5, 8],
        "long_window": [10, 15],
    }

    cached_captures: list[list[dict[str, Any]]] = []
    cached_params, cached_metrics = optimise_strategy_params(
        train_frame,
        "Moving Average Crossover",
        param_ranges,
        "SYN",
        test_data=test_frame,
        transaction_cost_bps=8.0,
        slippage_bps=2.0,
        grid_results_callback=cached_captures.append,
    )

    real_run_backtest = run_backtest

    def uncached_wrapper(*args: Any, **kwargs: Any) -> Any:
        return real_run_backtest(*args, **kwargs)

    fallback_captures: list[list[dict[str, Any]]] = []
    with monkeypatch.context() as mp:
        mp.setattr(
            "quant_trading_strategy_backtester.optimiser.run_backtest",
            uncached_wrapper,
        )
        fallback_params, fallback_metrics = optimise_strategy_params(
            train_frame,
            "Moving Average Crossover",
            param_ranges,
            "SYN",
            test_data=test_frame,
            transaction_cost_bps=8.0,
            slippage_bps=2.0,
            grid_results_callback=fallback_captures.append,
        )

    assert cached_params == fallback_params
    assert cached_metrics == pytest.approx(fallback_metrics, nan_ok=True)
    assert len(cached_captures) == 1
    assert len(fallback_captures) == 1
    cached_grid = cached_captures[0]
    fallback_grid = fallback_captures[0]
    # 3 short_window x 2 long_window = 6 valid combinations.
    assert len(cached_grid) == 6
    assert len(fallback_grid) == 6

    for cached_row, fallback_row in zip(cached_grid, fallback_grid, strict=True):
        assert cached_row["short_window"] == fallback_row["short_window"]
        assert cached_row["long_window"] == fallback_row["long_window"]
        assert cached_row["Total Return"] == pytest.approx(
            fallback_row["Total Return"], nan_ok=True
        )
        assert cached_row["Sharpe Ratio"] == pytest.approx(
            fallback_row["Sharpe Ratio"], nan_ok=True
        )
        # Verify strictly in-sample training evaluation (no test-data leakage).
        _, direct_train_metrics = real_run_backtest(
            train_frame,
            "Moving Average Crossover",
            {
                "short_window": cached_row["short_window"],
                "long_window": cached_row["long_window"],
            },
            "SYN",
            transaction_cost_bps=8.0,
            slippage_bps=2.0,
        )
        assert cached_row["Total Return"] == pytest.approx(
            direct_train_metrics["Total Return"], nan_ok=True
        )
        assert cached_row["Sharpe Ratio"] == pytest.approx(
            direct_train_metrics["Sharpe Ratio"], nan_ok=True
        )


def test_run_optimisation_forwards_grid_results_callback() -> None:
    """Verify run_optimisation forwards grid_results_callback in both modes."""
    frame = _make_parity_single_frame(140)
    dates = frame["Date"].to_list()
    param_ranges: dict[str, Any] = {
        "window": [5, 10],
        "std_dev": [1.0, 1.5],
    }

    standard_captures: list[list[dict[str, Any]]] = []
    run_optimisation(
        frame,
        "Mean Reversion",
        param_ranges,
        dates[0],
        dates[-1],
        "SYN",
        walk_forward=False,
        grid_results_callback=standard_captures.append,
    )
    assert len(standard_captures) == 1
    assert len(standard_captures[0]) == 4
    assert all(
        {"window", "std_dev", "Total Return", "Sharpe Ratio"} == set(row.keys())
        for row in standard_captures[0]
    )

    wf_captures: list[list[dict[str, Any]]] = []
    run_optimisation(
        frame,
        "Mean Reversion",
        param_ranges,
        dates[0],
        dates[-1],
        "SYN",
        walk_forward=True,
        grid_results_callback=wf_captures.append,
    )
    assert len(wf_captures) == 1
    assert len(wf_captures[0]) == 4


def test_optimise_pairs_trading_tickers_grid_results_callback_cached_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify pairs optimisation emits only the winning pair's IS grid once."""
    n_rows = 120
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    base = [80.0 + 0.25 * i + 2.5 * math.sin(i / 8.0) for i in range(n_rows)]
    batch_data = pl.DataFrame(
        {
            "Date": dates,
            "AAA": [
                10.0 + 1.5 * base[i] + 8.0 * math.sin(i / 4.0) for i in range(n_rows)
            ],
            "BBB": base,
            "CCC": [
                20.0 + 1.2 * base[i] + 6.0 * math.cos(i / 3.0) + 0.05 * i
                for i in range(n_rows)
            ],
        }
    )
    top_companies = [("AAA", 3.0), ("BBB", 2.0), ("CCC", 1.0)]
    param_ranges: dict[str, Any] = {
        "window": [10, 15],
        "entry_z_score": [1.5, 2.0],
        "exit_z_score": [0.5],
    }

    monkeypatch.setattr(
        "quant_trading_strategy_backtester.optimiser.evaluate_cointegration",
        lambda *_args, **_kwargs: _cointegration_result(True),
    )

    cached_captures: list[list[dict[str, Any]]] = []
    cached_cutoffs: list[datetime.date] = []
    cached_pair, cached_params, cached_metrics = optimise_pairs_trading_tickers(
        top_companies,
        dates[0],
        dates[-1],
        param_ranges,
        optimise=True,
        load_many_tickers=lambda *_args, **_kwargs: batch_data,
        same_company_check=lambda *_args: False,
        transaction_cost_bps=8.0,
        slippage_bps=2.0,
        cutoff_callback=cached_cutoffs.append,
        grid_results_callback=cached_captures.append,
    )

    real_optimise_strategy_params = optimise_strategy_params

    def fallback_optimise_wrapper(*args: Any, **kwargs: Any) -> Any:
        return real_optimise_strategy_params(*args, **kwargs)

    fallback_captures: list[list[dict[str, Any]]] = []
    with monkeypatch.context() as mp:
        mp.setattr(
            "quant_trading_strategy_backtester.optimiser.optimise_strategy_params",
            fallback_optimise_wrapper,
        )
        fallback_pair, fallback_params, fallback_metrics = (
            optimise_pairs_trading_tickers(
                top_companies,
                dates[0],
                dates[-1],
                param_ranges,
                optimise=True,
                load_many_tickers=lambda *_args, **_kwargs: batch_data,
                same_company_check=lambda *_args: False,
                transaction_cost_bps=8.0,
                slippage_bps=2.0,
                grid_results_callback=fallback_captures.append,
            )
        )

    assert cached_pair == fallback_pair
    assert cached_params == fallback_params
    assert cached_metrics == pytest.approx(fallback_metrics, nan_ok=True)
    assert len(cached_captures) == 1
    assert len(fallback_captures) == 1
    assert len(cached_captures[0]) == 4
    assert len(fallback_captures[0]) == 4
    assert len(cached_cutoffs) == 1

    # Confirm the emitted grid matches strictly in-sample training backtests
    # for the winning pair only (no out-of-sample leakage).
    winning_pair_data = extract_pair_close_data(
        batch_data, cached_pair[0], cached_pair[1]
    )
    assert winning_pair_data is not None
    winning_train, _ = split_data_by_cutoff_date(winning_pair_data, cached_cutoffs[0])

    for cached_row, fallback_row in zip(
        cached_captures[0], fallback_captures[0], strict=True
    ):
        assert cached_row["window"] == fallback_row["window"]
        assert cached_row["entry_z_score"] == fallback_row["entry_z_score"]
        assert cached_row["exit_z_score"] == fallback_row["exit_z_score"]
        assert cached_row["Total Return"] == pytest.approx(
            fallback_row["Total Return"], nan_ok=True
        )
        assert cached_row["Sharpe Ratio"] == pytest.approx(
            fallback_row["Sharpe Ratio"], nan_ok=True
        )
        _, direct_train_metrics = run_backtest(
            winning_train,
            "Pairs Trading",
            {
                "window": cached_row["window"],
                "entry_z_score": cached_row["entry_z_score"],
                "exit_z_score": cached_row["exit_z_score"],
            },
            list(cached_pair),
            transaction_cost_bps=8.0,
            slippage_bps=2.0,
        )
        assert cached_row["Total Return"] == pytest.approx(
            direct_train_metrics["Total Return"], nan_ok=True
        )
        assert cached_row["Sharpe Ratio"] == pytest.approx(
            direct_train_metrics["Sharpe Ratio"], nan_ok=True
        )


def test_run_walk_forward_optimisation_forwards_grid_results_callback() -> None:
    """Verify run_walk_forward_optimisation emits final-fold IS grid once."""
    frame = _make_parity_single_frame(140)
    param_ranges: dict[str, Any] = {
        "window": [5, 10],
        "std_dev": [1.0, 1.5],
    }
    n_folds = 3
    captures: list[list[dict[str, Any]]] = []

    run_walk_forward_optimisation(
        frame,
        "Mean Reversion",
        param_ranges,
        "SYN",
        n_folds=n_folds,
        transaction_cost_bps=8.0,
        slippage_bps=2.0,
        grid_results_callback=captures.append,
    )

    assert len(captures) == 1
    assert len(captures[0]) == 4
    segment_size = len(frame) // (n_folds + 1)
    final_train = frame[: segment_size * n_folds]
    for row in captures[0]:
        _, direct_train_metrics = run_backtest(
            final_train,
            "Mean Reversion",
            {"window": row["window"], "std_dev": row["std_dev"]},
            "SYN",
            transaction_cost_bps=8.0,
            slippage_bps=2.0,
        )
        assert row["Total Return"] == pytest.approx(
            direct_train_metrics["Total Return"], nan_ok=True
        )
        assert row["Sharpe Ratio"] == pytest.approx(
            direct_train_metrics["Sharpe Ratio"], nan_ok=True
        )


def test_optimise_strategy_params_objectives_cached_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify different optimisation objectives select distinct winners cleanly."""
    dates = [datetime.date(2022, 1, 1) + datetime.timedelta(days=i) for i in range(8)]
    frame = pl.DataFrame(
        {"Date": dates, "Close": [100.0 + i for i in range(len(dates))]}
    )
    # Four synthetic parameter candidates with distinct winners per objective:
    # (3, 10): best Sharpe Ratio
    # (3, 15): best Sortino Ratio
    # (5, 10): best Calmar Ratio
    # (5, 15): best Total Return (high return but volatile/deep drawdown)
    synthetic_metrics = {
        (3, 10): {
            "Sharpe Ratio": 2.4,
            "Sortino Ratio": 1.8,
            "Calmar Ratio": 1.2,
            "Total Return": 0.15,
            "Trade Events": 4.0,
        },
        (3, 15): {
            "Sharpe Ratio": 1.9,
            "Sortino Ratio": 3.5,
            "Calmar Ratio": 1.5,
            "Total Return": 0.18,
            "Trade Events": 4.0,
        },
        (5, 10): {
            "Sharpe Ratio": 1.6,
            "Sortino Ratio": 2.1,
            "Calmar Ratio": 4.2,
            "Total Return": 0.22,
            "Trade Events": 4.0,
        },
        (5, 15): {
            "Sharpe Ratio": 1.2,
            "Sortino Ratio": 1.3,
            "Calmar Ratio": 0.9,
            "Total Return": 0.45,
            "Trade Events": 4.0,
        },
    }
    param_ranges: dict[str, range | list[int | float]] = {
        "short_window": [3, 5],
        "long_window": [10, 15],
    }

    def fake_run_backtest(
        _data: pl.DataFrame,
        _strategy_type: str,
        params: dict[str, Any],
        _tickers: str | list[str],
        **_kwargs: Any,
    ) -> tuple[pl.DataFrame, dict[str, float]]:
        key = (int(params["short_window"]), int(params["long_window"]))
        return pl.DataFrame(), dict(synthetic_metrics[key])

    with monkeypatch.context() as mp:
        mp.setattr(
            "quant_trading_strategy_backtester.optimiser.run_backtest",
            fake_run_backtest,
        )
        expected_winners = {
            "Sharpe Ratio": {"short_window": 3, "long_window": 10},
            "Sortino Ratio": {"short_window": 3, "long_window": 15},
            "Calmar Ratio": {"short_window": 5, "long_window": 10},
            "Total Return": {"short_window": 5, "long_window": 15},
        }
        for metric, expected in expected_winners.items():
            captured: list[list[dict[str, Any]]] = []
            best_params, _ = optimise_strategy_params(
                frame,
                "Moving Average Crossover",
                param_ranges,
                "SYN",
                optimisation_metric=metric,
                grid_results_callback=captured.append,
            )
            assert best_params == expected
            assert len(captured) == 1
            assert len(captured[0]) == 4
            for row in captured[0]:
                assert metric in row
                assert "Sharpe Ratio" in row
                assert "Total Return" in row
                assert "Trade Events" not in row

    # Verify exact cached-vs-fallback parity across all 4 objectives on real data.
    real_frame = _make_parity_single_frame(120)
    real_train, real_test = real_frame[:80], real_frame[80:]
    real_ranges: dict[str, range | list[int | float]] = {
        "window": [5, 10, 15],
        "std_dev": [1.0, 1.5, 2.0],
    }
    real_run_backtest = run_backtest
    for metric in ("Sharpe Ratio", "Sortino Ratio", "Calmar Ratio", "Total Return"):
        cached_grid: list[list[dict[str, Any]]] = []
        cached_params, cached_metrics = optimise_strategy_params(
            real_train,
            "Mean Reversion",
            real_ranges,
            "SYN",
            test_data=real_test,
            transaction_cost_bps=6.0,
            slippage_bps=2.0,
            optimisation_metric=metric,
            grid_results_callback=cached_grid.append,
        )
        fallback_grid: list[list[dict[str, Any]]] = []
        with monkeypatch.context() as mp:
            mp.setattr(
                "quant_trading_strategy_backtester.optimiser.run_backtest",
                lambda *a, **k: real_run_backtest(*a, **k),
            )
            fallback_params, fallback_metrics = optimise_strategy_params(
                real_train,
                "Mean Reversion",
                real_ranges,
                "SYN",
                test_data=real_test,
                transaction_cost_bps=6.0,
                slippage_bps=2.0,
                optimisation_metric=metric,
                grid_results_callback=fallback_grid.append,
            )
        assert cached_params == fallback_params
        assert cached_metrics == pytest.approx(fallback_metrics, nan_ok=True)
        assert len(cached_grid) == 1 and len(fallback_grid) == 1
        for c_row, f_row in zip(cached_grid[0], fallback_grid[0], strict=True):
            assert c_row[metric] == pytest.approx(f_row[metric], nan_ok=True)
            assert "Trade Events" not in c_row
            assert "Trade Events" not in f_row


def test_min_trades_filters_candidates_and_raises_when_none_qualify(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify min_trades excludes low-trade candidates across cached and WF."""
    real_frame = _make_parity_single_frame(120)
    real_ranges: dict[str, range | list[int | float]] = {
        "window": [5, 10, 20],
        "std_dev": [0.5, 1.5, 2.5],
    }

    # Inspect trade counts across the grid first via direct backtests.
    trade_counts_by_params = {
        (w, sd): int(
            run_backtest(
                real_frame,
                "Mean Reversion",
                {"window": w, "std_dev": sd},
                "SYN",
            )[1]["Trade Events"]
        )
        for w in [5, 10, 20]
        for sd in [0.5, 1.5, 2.5]
    }
    counts = sorted(set(trade_counts_by_params.values()))
    assert len(counts) >= 2
    threshold = counts[-1]

    # Requiring min_trades = max count must only pick a candidate with >= threshold.
    filtered_params, filtered_metrics = optimise_strategy_params(
        real_frame,
        "Mean Reversion",
        real_ranges,
        "SYN",
        min_trades=threshold,
    )
    assert filtered_metrics["Trade Events"] >= threshold
    assert filtered_params in [
        {"window": w, "std_dev": sd}
        for (w, sd), count in trade_counts_by_params.items()
        if count >= threshold
    ]

    # Impossible min_trades raises a clear ValueError on both cached and fallback.
    impossible = counts[-1] + 50
    min_trade_pattern = (
        f"No valid parameter combinations met the minimum trade "
        f"requirement \\({impossible}\\)"
    )
    with pytest.raises(ValueError, match=min_trade_pattern):
        optimise_strategy_params(
            real_frame,
            "Mean Reversion",
            real_ranges,
            "SYN",
            min_trades=impossible,
        )

    real_run_backtest = run_backtest
    with (
        monkeypatch.context() as mp,
        pytest.raises(ValueError, match=min_trade_pattern),
    ):
        mp.setattr(
            "quant_trading_strategy_backtester.optimiser.run_backtest",
            lambda *a, **k: real_run_backtest(*a, **k),
        )
        optimise_strategy_params(
            real_frame,
            "Mean Reversion",
            real_ranges,
            "SYN",
            min_trades=impossible,
        )

    with pytest.raises(ValueError, match=min_trade_pattern):
        walk_forward_optimise(
            real_frame,
            "Mean Reversion",
            real_ranges,
            "SYN",
            n_folds=3,
            min_trades=impossible,
        )


def test_ticker_optimisers_support_optimisation_metric_and_min_trades(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ticker and pair optimisers respect objective and min_trades."""
    n_rows = 40
    dates = [
        datetime.date(2020, 1, 1) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    # Steady upward stock B has high Sharpe but lower Total Return;
    # volatile stock A has higher Total Return but lower Sharpe.
    prices_a = [
        100.0 + (2.0 * i) + (18.0 if i % 2 == 0 else -12.0) for i in range(n_rows)
    ]
    prices_b = [100.0 + 0.5 * i + 0.05 * math.sin(i) for i in range(n_rows)]
    batch = pl.DataFrame({"Date": dates, "AAA": prices_a, "BBB": prices_b})
    top_companies = [("AAA", 2.0), ("BBB", 1.0)]

    # Buy and Hold default ranks by Total Return -> AAA; Sharpe Ratio -> BBB.
    winner_tr, _, _ = optimise_buy_and_hold_ticker(
        top_companies,
        dates[0],
        dates[-1],
        load_many_tickers=lambda *_a, **_k: batch,
    )
    winner_sharpe, _, _ = optimise_buy_and_hold_ticker(
        top_companies,
        dates[0],
        dates[-1],
        load_many_tickers=lambda *_a, **_k: batch,
        optimisation_metric="Sharpe Ratio",
    )
    assert winner_tr == "AAA"
    assert winner_sharpe == "BBB"

    # Buy and Hold has 1 trade event -> min_trades=2 rejects all candidates.
    with pytest.raises(ValueError, match="minimum trade requirement \\(2\\)"):
        optimise_buy_and_hold_ticker(
            top_companies,
            dates[0],
            dates[-1],
            load_many_tickers=lambda *_a, **_k: batch,
            min_trades=2,
        )

    # Single-ticker and pairs optimisers forward objective and min_trades.
    with monkeypatch.context() as mp:
        metrics_by_ticker = {
            "AAA": {"Sharpe Ratio": 0.8, "Total Return": 0.40, "Trade Events": 5.0},
            "BBB": {"Sharpe Ratio": 2.2, "Total Return": 0.15, "Trade Events": 2.0},
        }
        mp.setattr(
            "quant_trading_strategy_backtester.optimiser.run_backtest",
            lambda _d, _st, _p, ticker, **_k: (
                pl.DataFrame(),
                dict(metrics_by_ticker[str(ticker)]),
            ),
        )
        assert (
            optimise_single_ticker_strategy_ticker(
                top_companies,
                dates[0],
                dates[-1],
                "Mean Reversion",
                {"window": 5, "std_dev": 1.0},
                load_many_tickers=lambda *_a, **_k: batch,
                optimisation_metric="Sharpe Ratio",
            )
            == "BBB"
        )
        assert (
            optimise_single_ticker_strategy_ticker(
                top_companies,
                dates[0],
                dates[-1],
                "Mean Reversion",
                {"window": 5, "std_dev": 1.0},
                load_many_tickers=lambda *_a, **_k: batch,
                optimisation_metric="Total Return",
            )
            == "AAA"
        )
        # min_trades=3 filters out BBB (2 trades) even under Sharpe Ratio.
        assert (
            optimise_single_ticker_strategy_ticker(
                top_companies,
                dates[0],
                dates[-1],
                "Mean Reversion",
                {"window": 5, "std_dev": 1.0},
                load_many_tickers=lambda *_a, **_k: batch,
                optimisation_metric="Sharpe Ratio",
                min_trades=3,
            )
            == "AAA"
        )
        with pytest.raises(ValueError, match="minimum trade requirement \\(10\\)"):
            optimise_single_ticker_strategy_ticker(
                top_companies,
                dates[0],
                dates[-1],
                "Mean Reversion",
                {"window": 5, "std_dev": 1.0},
                load_many_tickers=lambda *_a, **_k: batch,
                min_trades=10,
            )

    # Pairs ticker optimiser honours optimisation_metric and min_trades.
    pairs_batch = pl.DataFrame(
        {
            "Date": dates,
            "AAA": prices_a,
            "BBB": prices_b,
            "CCC": [100.0 + 0.3 * i for i in range(n_rows)],
        }
    )
    pair_top = [("AAA", 3.0), ("BBB", 2.0), ("CCC", 1.0)]
    pair_metrics = {
        ("AAA", "BBB"): {
            "Sharpe Ratio": 0.9,
            "Total Return": 0.35,
            "Sortino Ratio": 1.1,
            "Trade Events": 6.0,
        },
        ("AAA", "CCC"): {
            "Sharpe Ratio": 2.4,
            "Total Return": 0.12,
            "Sortino Ratio": 3.0,
            "Trade Events": 2.0,
        },
        ("BBB", "CCC"): {
            "Sharpe Ratio": 1.2,
            "Total Return": 0.20,
            "Sortino Ratio": 1.5,
            "Trade Events": 4.0,
        },
    }
    with monkeypatch.context() as mp:
        mp.setattr(
            "quant_trading_strategy_backtester.optimiser.evaluate_cointegration",
            lambda *_a, **_k: _cointegration_result(True),
        )
        mp.setattr(
            "quant_trading_strategy_backtester.optimiser.run_backtest",
            lambda _d, _st, _p, tickers, **_k: (
                pl.DataFrame(),
                dict(pair_metrics[tuple(tickers)]),
            ),
        )
        mp.setattr(
            "quant_trading_strategy_backtester.optimiser.evaluate_validation_period",
            lambda _c, _v, _st, _p, tickers, **_k: (
                pl.DataFrame(),
                dict(pair_metrics[tuple(tickers)]),
            ),
        )
        fixed_pair_params = {"window": 10, "entry_z_score": 2.0, "exit_z_score": 0.5}
        best_sharpe_pair, _, _ = optimise_pairs_trading_tickers(
            pair_top,
            dates[0],
            dates[-1],
            fixed_pair_params,
            optimise=False,
            load_many_tickers=lambda *_a, **_k: pairs_batch,
            same_company_check=lambda *_: False,
            optimisation_metric="Sharpe Ratio",
        )
        assert best_sharpe_pair == ("AAA", "CCC")

        best_tr_pair, _, _ = optimise_pairs_trading_tickers(
            pair_top,
            dates[0],
            dates[-1],
            fixed_pair_params,
            optimise=False,
            load_many_tickers=lambda *_a, **_k: pairs_batch,
            same_company_check=lambda *_: False,
            optimisation_metric="Total Return",
        )
        assert best_tr_pair == ("AAA", "BBB")

        best_filtered_pair, _, _ = optimise_pairs_trading_tickers(
            pair_top,
            dates[0],
            dates[-1],
            fixed_pair_params,
            optimise=False,
            load_many_tickers=lambda *_a, **_k: pairs_batch,
            same_company_check=lambda *_: False,
            optimisation_metric="Sharpe Ratio",
            min_trades=4,
        )
        assert best_filtered_pair == ("BBB", "CCC")

        with pytest.raises(ValueError, match="minimum trade requirement \\(10\\)"):
            optimise_pairs_trading_tickers(
                pair_top,
                dates[0],
                dates[-1],
                fixed_pair_params,
                optimise=False,
                load_many_tickers=lambda *_a, **_k: pairs_batch,
                same_company_check=lambda *_: False,
                min_trades=10,
            )


def test_optimisation_functions_validate_metric_and_min_trades() -> None:
    """Verify invalid optimisation_metric or negative min_trades raise ValueError."""
    frame = _make_parity_single_frame(40)
    dates = frame["Date"].to_list()
    param_ranges: dict[str, Any] = {"window": [5, 10], "std_dev": [1.0, 1.5]}
    top = [("AAA", 2.0), ("BBB", 1.0)]

    with pytest.raises(ValueError, match="Unsupported optimisation_metric"):
        optimise_strategy_params(
            frame, "Mean Reversion", param_ranges, "SYN", optimisation_metric="Bad"
        )
    with pytest.raises(ValueError, match="min_trades must be a non-negative integer"):
        optimise_strategy_params(
            frame, "Mean Reversion", param_ranges, "SYN", min_trades=-1
        )
    with pytest.raises(ValueError, match="Unsupported optimisation_metric"):
        run_optimisation(
            frame,
            "Mean Reversion",
            param_ranges,
            dates[0],
            dates[-1],
            "SYN",
            optimisation_metric="Bad",
        )
    with pytest.raises(ValueError, match="min_trades must be a non-negative integer"):
        run_walk_forward_optimisation(
            frame, "Mean Reversion", param_ranges, "SYN", min_trades=-2
        )
    with pytest.raises(ValueError, match="Unsupported optimisation_metric"):
        walk_forward_optimise(
            frame, "Mean Reversion", param_ranges, "SYN", optimisation_metric="Bad"
        )
    with pytest.raises(ValueError, match="Unsupported optimisation_metric"):
        optimise_buy_and_hold_ticker(
            top, dates[0], dates[-1], optimisation_metric="Bad"
        )
    with pytest.raises(ValueError, match="min_trades must be a non-negative integer"):
        optimise_single_ticker_strategy_ticker(
            top, dates[0], dates[-1], "Mean Reversion", param_ranges, min_trades=-1
        )
    with pytest.raises(ValueError, match="Unsupported optimisation_metric"):
        optimise_pairs_trading_tickers(
            top,
            dates[0],
            dates[-1],
            {"window": 10, "entry_z_score": 2.0, "exit_z_score": 0.5},
            optimise=False,
            optimisation_metric="Bad",
        )


def test_next_open_execution_across_optimisers_and_walk_forward_carry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify next_open threads cleanly through validation, optimisation, and WF."""
    n_rows = 90
    dates = [
        datetime.date(2022, 1, 1) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    closes = [100.0 + 10.0 * math.sin(i / 4.0) + 0.3 * i for i in range(n_rows)]
    opens = [closes[0]] + [
        closes[i - 1] * (1.0 + 0.008 * math.cos(i / 2.0)) for i in range(1, n_rows)
    ]
    single_df = pl.DataFrame({"Date": dates, "Open": opens, "Close": closes})

    # Unsupported execution_price raises ValueError across entry points.
    with pytest.raises(ValueError, match="Unsupported execution_price"):
        run_backtest(
            single_df, "Buy and Hold", {}, "SYN", execution_price="invalid_mode"
        )
    with pytest.raises(ValueError, match="Unsupported execution_price"):
        optimise_strategy_params(
            single_df,
            "Mean Reversion",
            {"window": [5, 10], "std_dev": [1.0]},
            "SYN",
            execution_price="invalid_mode",
        )
    with pytest.raises(ValueError, match="Unsupported execution_price"):
        walk_forward_optimise(
            single_df,
            "Mean Reversion",
            {"window": [5, 10], "std_dev": [1.0]},
            "SYN",
            n_folds=3,
            execution_price="invalid_mode",
        )

    # Walk-forward fold carry invariance under execution_price="next_open":
    # With a single parameter combination, stitched walk-forward OOS matches a
    # continuous single-pass next_open backtest sliced over the exact OOS rows!
    n_folds = 3
    segment_size = n_rows // (n_folds + 1)
    mr_params: dict[str, Any] = {"window": [8], "std_dev": [1.0]}
    _, wf_stitched_res, wf_stitched_metrics = run_walk_forward_optimisation(
        single_df,
        "Mean Reversion",
        mr_params,
        "SYN",
        n_folds=n_folds,
        transaction_cost_bps=10.0,
        slippage_bps=3.0,
        execution_price="next_open",
    )
    full_res, _ = run_backtest(
        single_df,
        "Mean Reversion",
        {"window": 8, "std_dev": 1.0},
        "SYN",
        transaction_cost_bps=10.0,
        slippage_bps=3.0,
        execution_price="next_open",
    )
    expected_oos = full_res[segment_size:]
    assert wf_stitched_res.height == expected_oos.height
    assert wf_stitched_res["strategy_returns"].to_list() == pytest.approx(
        expected_oos["strategy_returns"].to_list(), rel=1e-11, abs=1e-11
    )
    assert wf_stitched_res["trade_turnover"].to_list() == pytest.approx(
        expected_oos["trade_turnover"].to_list(), rel=1e-11, abs=1e-11
    )
    assert wf_stitched_res["effective_weight"].to_list() == pytest.approx(
        expected_oos["effective_weight"].to_list(), rel=1e-11, abs=1e-11
    )
    assert math.isfinite(wf_stitched_metrics["Total Return"])

    # Pairs walk-forward fold carry invariance under execution_price="next_open".
    c2 = [80.0 + 0.4 * i + 2.0 * math.cos(i / 5.0) for i in range(n_rows)]
    c1 = [15.0 + 1.5 * c2[i] + 7.0 * math.sin(i / 3.0) for i in range(n_rows)]
    o1 = [c1[0]] + [c1[i - 1] * (1.0 + 0.004 * math.sin(i)) for i in range(1, n_rows)]
    o2 = [c2[0]] + [c2[i - 1] * (1.0 - 0.004 * math.cos(i)) for i in range(1, n_rows)]
    pair_df = pl.DataFrame(
        {"Date": dates, "Open_1": o1, "Open_2": o2, "Close_1": c1, "Close_2": c2}
    )
    pair_fixed = {"window": [10], "entry_z_score": [1.0], "exit_z_score": [0.2]}
    _, pair_wf_res, _ = run_walk_forward_optimisation(
        pair_df,
        "Pairs Trading",
        pair_fixed,
        ["AAA", "BBB"],
        n_folds=n_folds,
        transaction_cost_bps=8.0,
        slippage_bps=2.0,
        execution_price="next_open",
    )
    pair_full_res, _ = run_backtest(
        pair_df,
        "Pairs Trading",
        {"window": 10, "entry_z_score": 1.0, "exit_z_score": 0.2},
        ["AAA", "BBB"],
        transaction_cost_bps=8.0,
        slippage_bps=2.0,
        execution_price="next_open",
    )
    expected_pair_oos = pair_full_res[segment_size:]
    assert pair_wf_res["strategy_returns"].to_list() == pytest.approx(
        expected_pair_oos["strategy_returns"].to_list(), rel=1e-11, abs=1e-11
    )
    assert pair_wf_res["trade_turnover"].to_list() == pytest.approx(
        expected_pair_oos["trade_turnover"].to_list(), rel=1e-11, abs=1e-11
    )
    assert pair_wf_res["effective_leg_1_weight"].to_list() == pytest.approx(
        expected_pair_oos["effective_leg_1_weight"].to_list(), rel=1e-11, abs=1e-11
    )

    # Standard optimise_strategy_params & run_optimisation with next_open.
    train_df, test_df = single_df[:60], single_df[60:]
    best_p, test_m = optimise_strategy_params(
        train_df,
        "Mean Reversion",
        {"window": [5, 10], "std_dev": [1.0, 1.5]},
        "SYN",
        test_data=test_df,
        transaction_cost_bps=8.0,
        slippage_bps=2.0,
        execution_price="next_open",
    )
    val_res, val_m = evaluate_validation_period(
        single_df,
        test_df,
        "Mean Reversion",
        best_p,
        "SYN",
        transaction_cost_bps=8.0,
        slippage_bps=2.0,
        execution_price="next_open",
    )
    assert test_m == pytest.approx(val_m, nan_ok=True)
    assert "execution_fill_price" in val_res.columns

    ro_params, ro_metrics = run_optimisation(
        single_df,
        "Mean Reversion",
        {"window": [5, 10], "std_dev": [1.0, 1.5]},
        dates[0],
        dates[-1],
        "SYN",
        execution_price="next_open",
    )
    assert set(ro_params.keys()) == {"window", "std_dev"}
    assert math.isfinite(ro_metrics["Total Return"])

    # Ticker optimisers with custom OHLC loaders work under execution_price="next_open".
    df_alt = pl.DataFrame(
        {
            "Date": dates,
            "Open": [o * 0.9 for o in opens],
            "Close": [c * 0.9 for c in closes],
        }
    )
    frames_by_ticker = {"AAA": single_df, "BBB": df_alt}
    bh_winner, _, bh_metrics = optimise_buy_and_hold_ticker(
        [("AAA", 2.0), ("BBB", 1.0)],
        dates[0],
        dates[-1],
        load_one_ticker=lambda t, _s, _e: frames_by_ticker[t],
        execution_price="next_open",
    )
    assert bh_winner in ("AAA", "BBB")
    assert math.isfinite(bh_metrics["Total Return"])

    single_winner = optimise_single_ticker_strategy_ticker(
        [("AAA", 2.0), ("BBB", 1.0)],
        dates[0],
        dates[-1],
        "Mean Reversion",
        {"window": [5, 8], "std_dev": [1.0]},
        load_one_ticker=lambda t, _s, _e: frames_by_ticker[t],
        execution_price="next_open",
    )
    assert single_winner in ("AAA", "BBB")

    with monkeypatch.context() as mp:
        mp.setattr(
            "quant_trading_strategy_backtester.optimiser.evaluate_cointegration",
            lambda *_a, **_k: _cointegration_result(True),
        )
        pair_winner, _, pair_metrics = optimise_pairs_trading_tickers(
            [("AAA", 2.0), ("BBB", 1.0)],
            dates[0],
            dates[-1],
            {"window": 10, "entry_z_score": 1.0, "exit_z_score": 0.2},
            optimise=False,
            load_two_tickers=lambda _t1, _t2, _s, _e: pair_df,
            same_company_check=lambda *_: False,
            execution_price="next_open",
        )
    assert pair_winner == ("AAA", "BBB")
    assert math.isfinite(pair_metrics["Total Return"])


def test_run_optimisation_buy_and_hold_preserves_total_return_default() -> None:
    """Verify run_optimisation defaults Buy and Hold to Total Return, not Sharpe."""
    dates = [datetime.date(2023, 1, 1) + datetime.timedelta(days=i) for i in range(40)]
    # AAA: higher total return with larger swings (lower Sharpe).
    aaa_closes = [
        100.0 * (1.02**i) * (1.0 + 0.08 * math.sin(i)) for i in range(len(dates))
    ]
    # BBB: smooth steady gain with tiny variance (higher Sharpe, lower Total Return).
    bbb_closes = [
        100.0 * (1.005**i) * (1.0 + 0.002 * math.sin(i)) for i in range(len(dates))
    ]
    frames = {
        "AAA": pl.DataFrame({"Date": dates, "Close": aaa_closes}),
        "BBB": pl.DataFrame({"Date": dates, "Close": bbb_closes}),
    }

    default_statuses: list[str] = []
    run_optimisation(
        frames["AAA"],
        "Buy and Hold",
        {},
        dates[0],
        dates[-1],
        "AAA",
        status_callback=default_statuses.append,
        load_one_ticker=lambda t, _s, _e: frames[t],
        get_top_companies=lambda _n: [("AAA", 2.0), ("BBB", 1.0)],
    )
    assert any("AAA" in msg for msg in default_statuses)

    sharpe_statuses: list[str] = []
    run_optimisation(
        frames["AAA"],
        "Buy and Hold",
        {},
        dates[0],
        dates[-1],
        "AAA",
        status_callback=sharpe_statuses.append,
        load_one_ticker=lambda t, _s, _e: frames[t],
        get_top_companies=lambda _n: [("AAA", 2.0), ("BBB", 1.0)],
        optimisation_metric="Sharpe Ratio",
    )
    assert any("BBB" in msg for msg in sharpe_statuses)


def test_validation_next_open_without_prior_context_avoids_spurious_exit() -> None:
    """Verify next_open with prior_position and no prior context keeps row 0 intact."""
    dates = [datetime.date(2024, 1, d) for d in range(1, 6)]
    single_df = pl.DataFrame(
        {
            "Date": dates,
            "Open": [100.0, 102.0, 105.0, 108.0, 110.0],
            "Close": [102.0, 105.0, 108.0, 110.0, 115.0],
        }
    )
    val_res, val_metrics = evaluate_validation_period(
        single_df,
        single_df,
        "Buy and Hold",
        {},
        "SYN",
        transaction_cost_bps=25.0,
        slippage_bps=10.0,
        prior_position=PortfolioPosition(signal=1.0, effective_weight=1.0),
        execution_price="next_open",
    )
    # Row 0 and Row 1 must preserve the carried long without exit/re-entry.
    assert val_res["signal"][0] == pytest.approx(1.0)
    assert val_res["position_change"][0] == pytest.approx(0.0)
    assert val_res["trade_turnover"][0] == pytest.approx(0.0)
    assert val_res["transaction_costs"][0] == pytest.approx(0.0)
    assert val_res["position_change"][1] == pytest.approx(0.0)
    assert val_res["trade_turnover"][1] == pytest.approx(0.0)
    assert val_res["transaction_costs"][1] == pytest.approx(0.0)
    assert val_metrics["Trade Events"] == pytest.approx(0.0)
    assert val_metrics["Total Return"] == pytest.approx(115.0 / 100.0 - 1.0)

    # Pairs equivalent without preceding context.
    pair_df = pl.DataFrame(
        {
            "Date": dates,
            "Open_1": [100.0, 102.0, 104.0, 106.0, 108.0],
            "Close_1": [102.0, 104.0, 106.0, 108.0, 110.0],
            "Open_2": [50.0, 50.0, 50.0, 50.0, 50.0],
            "Close_2": [50.0, 50.0, 50.0, 50.0, 50.0],
        }
    )
    prior_pair = PortfolioPosition(
        signal=1.0,
        leg_1_weight=0.6,
        leg_2_weight=-0.4,
        effective_leg_1_weight=0.62,
        effective_leg_2_weight=-0.38,
    )
    pair_res, _ = evaluate_validation_period(
        pair_df,
        pair_df,
        "Pairs Trading",
        {"window": 3, "entry_z_score": 1.5, "exit_z_score": 0.2},
        ["A", "B"],
        transaction_cost_bps=15.0,
        slippage_bps=5.0,
        prior_position=prior_pair,
        execution_price="next_open",
    )
    assert pair_res["signal"][0] == pytest.approx(1.0)
    assert pair_res["leg_1_weight"][0] == pytest.approx(0.6)
    assert pair_res["leg_2_weight"][0] == pytest.approx(-0.4)
    assert pair_res["position_change"][0] == pytest.approx(0.0)
    assert pair_res["trade_turnover"][0] == pytest.approx(0.0)
    assert pair_res["transaction_costs"][0] == pytest.approx(0.0)


def test_sparse_validation_omitted_next_open_bankruptcy_no_bogus_ledger_fill() -> None:
    """Verify omitted next_open wipeout keeps -100% return without bogus ledger fill."""
    dates = [datetime.date(2024, 1, d) for d in range(1, 6)]
    # Day 0 (1 Jan): flat. Day 1 (2 Jan): decides short (-1) at Close_1=100.
    # Day 2 (3 Jan): enters short at Open_2=100 and wipes out intraday at Close_2=240.
    # Day 3 (4 Jan): Open=230, Close=230 (post-bankruptcy frozen).
    # Day 4 (5 Jan): Open=220, Close=220 (post-bankruptcy frozen).
    params = {"window": 2, "std_dev": 0.5}
    df = pl.DataFrame(
        {
            "Date": dates,
            "Open": [90.0, 100.0, 100.0, 230.0, 220.0],
            "Close": [90.0, 100.0, 240.0, 230.0, 220.0],
        }
    )
    val_subset = df[[1, 3, 4]]
    val_res, val_metrics = evaluate_validation_period(
        df,
        val_subset,
        "Mean Reversion",
        params,
        "SYN",
        transaction_cost_bps=10.0,
        slippage_bps=0.0,
        execution_price="next_open",
    )
    assert val_metrics["Total Return"] == pytest.approx(-1.0)
    assert val_metrics["Total Turnover"] == pytest.approx(1.0)
    assert val_metrics["Trade Events"] == pytest.approx(1.0)
    assert val_res["equity_curve"][1] == pytest.approx(0.0)

    ledger = build_trade_ledger(val_res)
    # Must NEVER emit a bogus fill on 4 Jan at Open=230.
    for row in ledger.iter_rows(named=True):
        assert row["Date"] != datetime.date(2024, 1, 4)
        assert row["Execution Price"] != pytest.approx(230.0)


def test_grid_results_callback_feeds_heatmap_directly_without_trade_events() -> None:
    """Verify grid_results_callback output works directly with sensitivity heatmap."""
    frame = _make_parity_single_frame(100)
    param_ranges: dict[str, range | list[int | float]] = {
        "window": [5, 10, 15],
        "std_dev": [0.8, 1.5],
    }
    for metric in ("Sharpe Ratio", "Sortino Ratio"):
        captured: list[list[dict[str, Any]]] = []
        best_params, _ = optimise_strategy_params(
            frame,
            "Mean Reversion",
            param_ranges,
            "SYN",
            optimisation_metric=metric,
            grid_results_callback=captured.append,
        )
        assert len(captured) == 1
        assert all("Trade Events" not in row for row in captured[0])
        fig = plot_parameter_sensitivity_heatmap(
            captured[0],
            strategy_type="Mean Reversion",
            metric=metric,
            best_params=best_params,
        )
        assert fig is not None
        layout = fig.to_dict()["layout"]
        x_title = layout["xaxis"]["title"]["text"]
        y_title = layout["yaxis"]["title"]["text"]
        assert {x_title, y_title} == {"Window", "Standard Deviation"}
        assert "Trade" not in x_title and "Trade" not in y_title


def test_next_open_default_batch_loaders_and_missing_open_error_not_min_trades(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify next_open works with default loaders and reports missing Open cleanly."""
    n_rows = 45
    dates = [
        datetime.date(2023, 1, 1) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    pd_dates = pd.to_datetime(dates)
    c_aaa = [100.0 + 0.5 * i + 6.0 * math.sin(i / 2.5) for i in range(n_rows)]
    o_aaa = [c_aaa[0]] + [c_aaa[i - 1] * 1.002 for i in range(1, n_rows)]
    c_bbb = [80.0 + 0.25 * i + 2.0 * math.cos(i / 4.0) for i in range(n_rows)]
    o_bbb = [c_bbb[0]] + [c_bbb[i - 1] * 0.999 for i in range(1, n_rows)]
    mi_cols = pd.MultiIndex.from_tuples(
        [
            ("Close", "AAA"),
            ("Open", "AAA"),
            ("Close", "BBB"),
            ("Open", "BBB"),
        ]
    )
    yf_frame = pd.DataFrame(
        list(zip(c_aaa, o_aaa, c_bbb, o_bbb, strict=True)),
        index=pd_dates,
        columns=mi_cols,
    )

    with monkeypatch.context() as mp:
        mp.setattr(
            "quant_trading_strategy_backtester.optimiser.load_yfinance_data_many_tickers",
            _REAL_LOAD_YFINANCE_DATA_MANY_TICKERS,
        )
        mp.setattr("yfinance.download", lambda *_a, **_k: yf_frame)
        mp.setattr(
            "quant_trading_strategy_backtester.optimiser.evaluate_cointegration",
            lambda *_a, **_k: _cointegration_result(True),
        )
        companies = [("AAA", 2.0), ("BBB", 1.0)]

        bh_winner, _, bh_metrics = optimise_buy_and_hold_ticker(
            companies, dates[0], dates[-1], execution_price="next_open"
        )
        assert bh_winner in ("AAA", "BBB")
        assert math.isfinite(bh_metrics["Total Return"])

        ro_params, ro_metrics = run_optimisation(
            pl.DataFrame(),
            "Buy and Hold",
            {},
            dates[0],
            dates[-1],
            "AAA",
            get_top_companies=lambda _n: companies,
            execution_price="next_open",
        )
        assert ro_params == {}
        assert math.isfinite(ro_metrics["Total Return"])

        single_winner = optimise_single_ticker_strategy_ticker(
            companies,
            dates[0],
            dates[-1],
            "Mean Reversion",
            {"window": [4, 6], "std_dev": [0.8]},
            execution_price="next_open",
        )
        assert single_winner in ("AAA", "BBB")

        pair_winner, pair_params, pair_metrics = optimise_pairs_trading_tickers(
            companies,
            dates[0],
            dates[-1],
            {"window": [6, 8], "entry_z_score": [0.8], "exit_z_score": [0.2]},
            optimise=True,
            same_company_check=lambda *_: False,
            execution_price="next_open",
        )
        assert pair_winner == ("AAA", "BBB")
        assert set(pair_params.keys()) == {"window", "entry_z_score", "exit_z_score"}
        assert math.isfinite(pair_metrics["Total Return"])

    # Missing Open with min_trades=1 must NEVER be misreported as a min_trades error.
    close_only_one = {
        "AAA": pl.DataFrame({"Date": dates, "Close": c_aaa}),
        "BBB": pl.DataFrame({"Date": dates, "Close": c_bbb}),
    }
    close_only_batch = pl.DataFrame({"Date": dates, "AAA": c_aaa, "BBB": c_bbb})
    close_only_pair = pl.DataFrame({"Date": dates, "Close_1": c_aaa, "Close_2": c_bbb})

    with pytest.raises(ValueError, match="Open") as bh_exc:
        optimise_buy_and_hold_ticker(
            [("AAA", 2.0), ("BBB", 1.0)],
            dates[0],
            dates[-1],
            load_one_ticker=lambda t, _s, _e: close_only_one[t],
            min_trades=1,
            execution_price="next_open",
        )
    assert "minimum trade" not in str(bh_exc.value)

    with pytest.raises(ValueError, match="Open") as single_batch_exc:
        optimise_single_ticker_strategy_ticker(
            [("AAA", 2.0), ("BBB", 1.0)],
            dates[0],
            dates[-1],
            "Mean Reversion",
            {"window": [4, 6], "std_dev": [0.8]},
            load_many_tickers=lambda _t, _s, _e: close_only_batch,
            min_trades=1,
            execution_price="next_open",
        )
    assert "minimum trade" not in str(single_batch_exc.value)

    with (
        monkeypatch.context() as mp,
        pytest.raises(ValueError, match="Open") as pair_exc,
    ):
        mp.setattr(
            "quant_trading_strategy_backtester.optimiser.evaluate_cointegration",
            lambda *_a, **_k: _cointegration_result(True),
        )
        optimise_pairs_trading_tickers(
            [("AAA", 2.0), ("BBB", 1.0)],
            dates[0],
            dates[-1],
            {"window": [6, 8], "entry_z_score": [0.8], "exit_z_score": [0.2]},
            optimise=True,
            load_two_tickers=lambda _t1, _t2, _s, _e: close_only_pair,
            same_company_check=lambda *_: False,
            min_trades=1,
            execution_price="next_open",
        )
    assert "minimum trade" not in str(pair_exc.value)


def test_cached_ticker_and_pair_grid_min_trades_filtering_and_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise cached _optimise_strategy_params_for_ranking min_trades paths."""
    n_rows = 100
    dates = [
        datetime.date(2023, 1, 1) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    c1 = [100.0 + 10.0 * math.sin(i / 2.5) + 0.15 * i for i in range(n_rows)]
    c2 = [90.0 + 0.15 * i + 2.0 * math.cos(i / 5.0) for i in range(n_rows)]
    single_batch = pl.DataFrame({"Date": dates, "AAA": c1, "BBB": c2})
    pair_df = pl.DataFrame({"Date": dates, "Close_1": c1, "Close_2": c2})
    companies = [("AAA", 2.0), ("BBB", 1.0)]

    # Selective min_trades on real cached multi-combo single-ticker grid (no
    # run_backtest monkeypatch).
    single_winner = optimise_single_ticker_strategy_ticker(
        companies,
        dates[0],
        dates[-1],
        "Mean Reversion",
        {"window": [5, 10], "std_dev": [0.5, 2.5]},
        load_many_tickers=lambda _t, _s, _e: single_batch,
        optimise=True,
        min_trades=5,
    )
    assert single_winner in ("AAA", "BBB")

    # Impossible min_trades rejects every cached combination and raises clearly.
    with pytest.raises(ValueError, match="minimum trade requirement \\(500\\)"):
        optimise_single_ticker_strategy_ticker(
            companies,
            dates[0],
            dates[-1],
            "Mean Reversion",
            {"window": [5, 10], "std_dev": [0.5, 2.5]},
            load_many_tickers=lambda _t, _s, _e: single_batch,
            optimise=True,
            min_trades=500,
        )

    # Same for cached multi-combo pairs selection grid.
    with monkeypatch.context() as mp:
        mp.setattr(
            "quant_trading_strategy_backtester.optimiser.evaluate_cointegration",
            lambda *_a, **_k: _cointegration_result(True),
        )
        pair_winner, pair_params, _ = optimise_pairs_trading_tickers(
            companies,
            dates[0],
            dates[-1],
            {"window": [6, 12], "entry_z_score": [0.5, 2.5], "exit_z_score": [0.1]},
            optimise=True,
            load_two_tickers=lambda _t1, _t2, _s, _e: pair_df,
            same_company_check=lambda *_: False,
            min_trades=4,
        )
        assert pair_winner == ("AAA", "BBB")
        assert set(pair_params.keys()) == {"window", "entry_z_score", "exit_z_score"}

        with pytest.raises(ValueError, match="minimum trade requirement \\(500\\)"):
            optimise_pairs_trading_tickers(
                companies,
                dates[0],
                dates[-1],
                {
                    "window": [6, 12],
                    "entry_z_score": [0.5, 2.5],
                    "exit_z_score": [0.1],
                },
                optimise=True,
                load_two_tickers=lambda _t1, _t2, _s, _e: pair_df,
                same_company_check=lambda *_: False,
                min_trades=500,
            )


def test_stitch_walk_forward_handles_mixed_omitted_bankruptcy_attribution() -> None:
    """Verify stitching normalises _omitted_bankruptcy_attribution across folds."""
    dates = [datetime.date(2024, 1, d) for d in range(1, 8)]
    df = pl.DataFrame(
        {
            "Date": dates,
            "Close": [100.0, 100.0, 90.0, 100.0, 110.0, 240.0, 220.0],
        }
    )
    params = {"window": 2, "std_dev": 0.5}
    fold_1_res, _ = evaluate_validation_period(
        df,
        df[[0, 1]],
        "Mean Reversion",
        params,
        "SYN",
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    fold_2_res, _ = evaluate_validation_period(
        df,
        df[[2, 3, 4, 6]],
        "Mean Reversion",
        params,
        "SYN",
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    assert "_omitted_bankruptcy_attribution" not in fold_1_res.columns
    assert "_omitted_bankruptcy_attribution" in fold_2_res.columns

    stitched_res, stitched_metrics = stitch_walk_forward_oos_results(
        [
            {"fold": 1, "oos_results": fold_1_res, "params": params},
            {"fold": 2, "oos_results": fold_2_res, "params": params},
        ],
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    assert stitched_res.height == 6
    assert stitched_metrics["Total Return"] == pytest.approx(-1.0)
    assert stitched_res["_omitted_bankruptcy_attribution"].to_list() == [
        False,
        False,
        False,
        False,
        False,
        True,
    ]

    # Also exercise column-order alignment when extra fold params append after
    # _omitted_bankruptcy_attribution on one fold and before on another.
    pairs_style_params = {"entry_z_score": 2.0, "exit_z_score": 0.5}
    _, reordered_metrics = stitch_walk_forward_oos_results(
        [
            {"fold": 1, "oos_results": fold_1_res, "params": pairs_style_params},
            {"fold": 2, "oos_results": fold_2_res, "params": pairs_style_params},
        ],
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    assert reordered_metrics["Total Return"] == pytest.approx(-1.0)


def test_omitted_next_open_bankruptcy_round_trip_analytics_records_full_loss() -> None:
    """Verify omitted next_open wipeout bars close active trades at -100%."""
    params = {"window": 2, "std_dev": 0.5}

    # Case 1: Overnight wipeout on omitted bar 3 while short.
    dates_1 = [datetime.date(2024, 2, d) for d in range(1, 7)]
    df_1 = pl.DataFrame(
        {
            "Date": dates_1,
            "Open": [90.0, 100.0, 100.0, 240.0, 230.0, 220.0],
            "Close": [90.0, 100.0, 110.0, 230.0, 220.0, 210.0],
        }
    )
    val_res_1, val_metrics_1 = evaluate_validation_period(
        df_1,
        df_1[[1, 2, 4, 5]],
        "Mean Reversion",
        params,
        "SYN",
        initial_capital=10_000.0,
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        execution_price="next_open",
    )
    assert val_metrics_1["Total Return"] == pytest.approx(-1.0)
    stats_1 = calculate_round_trip_trade_analytics(val_res_1, initial_capital=10_000.0)
    assert stats_1["Closed Trades"] == 1.0
    assert stats_1["Win Rate"] == pytest.approx(0.0)
    assert stats_1["Average Loss"] == pytest.approx(-1.0)

    # Case 2: Intraday wipeout on omitted bar 4 after profitable prior bar.
    dates_2 = [datetime.date(2024, 3, d) for d in range(1, 8)]
    df_2 = pl.DataFrame(
        {
            "Date": dates_2,
            "Open": [100.0, 110.0, 120.0, 112.0, 113.0, 260.0, 270.0],
            "Close": [100.0, 110.0, 112.0, 113.0, 260.0, 270.0, 280.0],
        }
    )
    val_res_2, val_metrics_2 = evaluate_validation_period(
        df_2,
        df_2[[2, 3, 5, 6]],
        "Mean Reversion",
        params,
        "SYN",
        initial_capital=10_000.0,
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        execution_price="next_open",
    )
    assert val_metrics_2["Total Return"] == pytest.approx(-1.0)
    stats_2 = calculate_round_trip_trade_analytics(val_res_2, initial_capital=10_000.0)
    assert stats_2["Closed Trades"] == 1.0
    assert stats_2["Win Rate"] == pytest.approx(0.0)
    assert stats_2["Profit Factor"] == pytest.approx(0.0)
    assert stats_2["Average Loss"] == pytest.approx(-1.0)


def test_evaluate_validation_period_carried_next_open_includes_bar0_return() -> None:
    """Verify carried next_open position includes bar-0 intraday return."""
    dates = [datetime.date(2024, 4, d) for d in range(1, 4)]
    df = pl.DataFrame(
        {
            "Date": dates,
            "Open": [100.0, 99.0, 100.0],
            "Close": [99.0, 100.0, 100.0],
        }
    )
    active_prior = PortfolioPosition(signal=1.0, effective_weight=1.0)
    carried_res, carried_metrics = evaluate_validation_period(
        df,
        df,
        "Buy and Hold",
        {},
        "SYN",
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        prior_position=active_prior,
        execution_price="next_open",
    )
    assert math.isfinite(carried_metrics["Sharpe Ratio"])
    assert math.isfinite(carried_metrics["Sortino Ratio"])
    assert carried_metrics["Sharpe Ratio"] == pytest.approx(0.05318, rel=1e-2)
    assert carried_metrics["Sortino Ratio"] == pytest.approx(0.09257, rel=1e-2)

    # Confirm exact match with include_initial_period=True on Backtester.
    bt = Backtester(
        df,
        BuyAndHoldStrategy({}),
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        execution_price="next_open",
    )
    bt.results = carried_res
    expected = bt.get_performance_metrics(include_initial_period=True)
    assert expected is not None
    assert carried_metrics["Sharpe Ratio"] == pytest.approx(expected["Sharpe Ratio"])
    assert carried_metrics["Sortino Ratio"] == pytest.approx(expected["Sortino Ratio"])

    # Flat prior_position preserves cold-start include_initial_period=False.
    flat_prior = PortfolioPosition(signal=0.0, effective_weight=0.0)
    _, flat_metrics = evaluate_validation_period(
        df,
        df,
        "Buy and Hold",
        {},
        "SYN",
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        prior_position=flat_prior,
        execution_price="next_open",
    )
    _, cold_metrics = evaluate_validation_period(
        df,
        df,
        "Buy and Hold",
        {},
        "SYN",
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        prior_position=None,
        execution_price="next_open",
    )
    assert math.isnan(flat_metrics["Sortino Ratio"])
    assert math.isnan(cold_metrics["Sortino Ratio"])


def test_next_open_boundary_flip_and_carried_hold_analytics_and_ledger() -> None:
    """Verify bar-0 flip excludes exit cost and bar-0 hold keeps overnight PnL."""
    params = {"window": 2, "std_dev": 0.5}

    # Case 1: Validation-boundary flip (+1 -> -1) on bar 0 with 100 bps costs.
    dates_1 = [datetime.date(2024, 5, d) for d in range(1, 7)]
    df_1 = pl.DataFrame(
        {
            "Date": dates_1,
            "Open": [100.0, 90.0, 100.0, 120.0, 108.0, 105.0],
            "Close": [100.0, 90.0, 110.0, 108.0, 105.0, 100.0],
        }
    )
    val_res_1, _ = evaluate_validation_period(
        df_1,
        df_1[3:],
        "Mean Reversion",
        params,
        "SYN",
        initial_capital=10_000.0,
        transaction_cost_bps=100.0,
        slippage_bps=0.0,
        execution_price="next_open",
    )
    stats_1 = calculate_round_trip_trade_analytics(val_res_1, initial_capital=10_000.0)
    assert stats_1["Closed Trades"] == 1.0
    assert stats_1["Average Win"] == pytest.approx(0.07998, rel=1e-3)

    ledger_1 = build_trade_ledger(val_res_1)
    assert not ledger_1.is_empty()
    assert ledger_1["Action"][0] == "Flip Long To Short"
    assert ledger_1["Previous Signal"][0] == pytest.approx(1.0)
    assert ledger_1["Signal"][0] == pytest.approx(-1.0)

    # Case 2: Carried-in hold on bar 0 retains bar-0 overnight PnL.
    dates_2 = [datetime.date(2024, 6, d) for d in range(1, 7)]
    df_2 = pl.DataFrame(
        {
            "Date": dates_2,
            "Open": [100.0, 90.0, 85.0, 95.0, 95.0, 95.0],
            "Close": [100.0, 90.0, 85.0, 95.0, 95.0, 95.0],
        }
    )
    val_open, _ = evaluate_validation_period(
        df_2,
        df_2[3:],
        "Mean Reversion",
        params,
        "SYN",
        initial_capital=10_000.0,
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        execution_price="next_open",
    )
    val_close, _ = evaluate_validation_period(
        df_2,
        df_2[3:],
        "Mean Reversion",
        params,
        "SYN",
        initial_capital=10_000.0,
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        execution_price="close",
    )
    stats_open = calculate_round_trip_trade_analytics(
        val_open, initial_capital=10_000.0
    )
    stats_open_inferred = calculate_round_trip_trade_analytics(val_open)
    stats_close = calculate_round_trip_trade_analytics(
        val_close, initial_capital=10_000.0
    )
    assert stats_open["Closed Trades"] == 2.0
    assert stats_open["Win Rate"] == pytest.approx(0.5)
    assert stats_open["Average Win"] == pytest.approx(0.117647, rel=1e-4)
    assert stats_open_inferred["Average Win"] == pytest.approx(
        stats_open["Average Win"]
    )
    assert stats_open["Average Win"] == pytest.approx(stats_close["Average Win"])


def test_sortino_and_calmar_grid_callback_direct_to_sharpe_heatmap() -> None:
    """Verify Sortino/Calmar grid callbacks feed Sharpe heatmap cleanly."""
    frame = _make_parity_single_frame(100)
    for objective in ("Sortino Ratio", "Calmar Ratio"):
        captured_1d: list[list[dict[str, Any]]] = []
        optimise_strategy_params(
            frame,
            "Mean Reversion",
            {"window": [5, 10, 15], "std_dev": [1.0]},
            "SYN",
            optimisation_metric=objective,
            grid_results_callback=captured_1d.append,
        )
        assert len(captured_1d) == 1
        assert (
            plot_parameter_sensitivity_heatmap(
                captured_1d[0],
                strategy_type="Mean Reversion",
                metric="Sharpe Ratio",
            )
            is None
        )

        captured_2d: list[list[dict[str, Any]]] = []
        best_params, _ = optimise_strategy_params(
            frame,
            "Mean Reversion",
            {"window": [5, 10, 15], "std_dev": [0.8, 1.5]},
            "SYN",
            optimisation_metric=objective,
            grid_results_callback=captured_2d.append,
        )
        assert len(captured_2d) == 1
        fig = plot_parameter_sensitivity_heatmap(
            captured_2d[0],
            strategy_type="Mean Reversion",
            metric="Sharpe Ratio",
            best_params=best_params,
        )
        assert fig is not None
        layout = fig.to_dict()["layout"]
        axes = {
            layout["xaxis"]["title"]["text"],
            layout["yaxis"]["title"]["text"],
        }
        assert axes == {"Window", "Standard Deviation"}


def test_next_open_keyword_only_include_open_custom_loaders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify custom individual and pair loaders receive include_open=True."""
    n_rows = 80
    dates = [
        datetime.date(2023, 1, 1) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    c1 = [100.0 + 0.3 * i + 5.0 * math.sin(i / 3.0) for i in range(n_rows)]
    c2 = [90.0 + 0.25 * i + 2.0 * math.cos(i / 4.0) for i in range(n_rows)]
    o1 = [c1[0]] + [c1[i - 1] * 1.002 for i in range(1, n_rows)]
    o2 = [c2[0]] + [c2[i - 1] * 0.998 for i in range(1, n_rows)]
    single_frames = {
        "AAA": pl.DataFrame({"Date": dates, "Open": o1, "Close": c1}),
        "BBB": pl.DataFrame({"Date": dates, "Open": o2, "Close": c2}),
    }
    pair_frame = pl.DataFrame(
        {"Date": dates, "Open_1": o1, "Close_1": c1, "Open_2": o2, "Close_2": c2}
    )
    companies = [("AAA", 2.0), ("BBB", 1.0)]

    one_calls: list[tuple[str, bool]] = []

    def load_one_kw(
        ticker: str,
        start_date: datetime.date,
        end_date: datetime.date,
        *,
        include_open: bool = False,
    ) -> pl.DataFrame:
        assert include_open is True
        one_calls.append((ticker, include_open))
        return single_frames[ticker]

    bh_ticker, bh_params, bh_metrics = optimise_buy_and_hold_ticker(
        companies,
        dates[0],
        dates[-1],
        load_one_ticker=load_one_kw,
        execution_price="next_open",
    )
    assert bh_ticker in ("AAA", "BBB")
    assert bh_params == {}
    assert math.isfinite(bh_metrics["Total Return"])
    assert one_calls == [("AAA", True), ("BBB", True)]

    one_calls.clear()
    mr_winner = optimise_single_ticker_strategy_ticker(
        companies,
        dates[0],
        dates[-1],
        "Mean Reversion",
        {"window": 10, "std_dev": 1.0},
        load_one_ticker=load_one_kw,
        optimise=False,
        execution_price="next_open",
    )
    assert mr_winner in ("AAA", "BBB")
    assert one_calls == [("AAA", True), ("BBB", True)]

    pair_calls: list[tuple[str, str, bool]] = []

    def load_two_kw(
        ticker_1: str,
        ticker_2: str,
        start_date: datetime.date,
        end_date: datetime.date,
        *,
        include_open: bool = False,
    ) -> pl.DataFrame:
        assert include_open is True
        pair_calls.append((ticker_1, ticker_2, include_open))
        return pair_frame

    with monkeypatch.context() as mp:
        mp.setattr(
            "quant_trading_strategy_backtester.optimiser.evaluate_cointegration",
            lambda *_a, **_k: _cointegration_result(True),
        )
        best_pair, best_params, best_metrics = optimise_pairs_trading_tickers(
            companies,
            dates[0],
            dates[-1],
            {"window": 10, "entry_z_score": 1.0, "exit_z_score": 0.2},
            optimise=False,
            load_two_tickers=load_two_kw,
            same_company_check=lambda *_: False,
            execution_price="next_open",
        )
    assert best_pair == ("AAA", "BBB")
    assert best_params == {"window": 10, "entry_z_score": 1.0, "exit_z_score": 0.2}
    assert math.isfinite(best_metrics["Total Return"])
    assert pair_calls == [("AAA", "BBB", True)]


def test_omitted_next_open_bankruptcy_preserves_flip_attribution_and_stitch() -> None:
    """Verify omitted bankruptcy preserves open-phase flip attribution."""
    params = {"window": 2, "std_dev": 0.5}
    dates = [datetime.date(2024, 7, d) for d in range(1, 7)]
    df = pl.DataFrame(
        {
            "Date": dates,
            "Open": [100.0, 90.0, 100.0, 110.0, 250.0, 250.0],
            "Close": [100.0, 90.0, 110.0, 240.0, 250.0, 250.0],
        }
    )

    contig_res, contig_metrics = evaluate_validation_period(
        df,
        df[1:],
        "Mean Reversion",
        params,
        "SYN",
        initial_capital=10_000.0,
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        execution_price="next_open",
    )
    sparse_res, sparse_metrics = evaluate_validation_period(
        df,
        df[[1, 2, 4, 5]],
        "Mean Reversion",
        params,
        "SYN",
        initial_capital=10_000.0,
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        execution_price="next_open",
    )
    assert contig_metrics["Total Return"] == pytest.approx(-1.0)
    assert sparse_metrics["Total Return"] == pytest.approx(-1.0)

    contig_stats = calculate_round_trip_trade_analytics(
        contig_res, initial_capital=10_000.0
    )
    sparse_stats = calculate_round_trip_trade_analytics(
        sparse_res, initial_capital=10_000.0
    )
    for stats in (contig_stats, sparse_stats):
        assert stats["Closed Trades"] == 2.0
        assert stats["Win Rate"] == pytest.approx(0.5)
        assert stats["Average Win"] == pytest.approx(0.10)
        assert stats["Average Loss"] == pytest.approx(-1.0)

    # Ledger still suppresses fabricated fills on the omitted-bankruptcy row.
    sparse_ledger = build_trade_ledger(sparse_res)
    assert sparse_ledger["Date"].to_list() == [dates[2]]
    assert sparse_ledger["Action"].to_list() == ["Enter Long"]

    # Stitching a fold with _omitted_bankruptcy_signal and a normal fold works.
    normal_dates = [datetime.date(2024, 7, d) for d in range(10, 14)]
    normal_df = pl.DataFrame(
        {
            "Date": normal_dates,
            "Open": [100.0, 101.0, 102.0, 103.0],
            "Close": [100.0, 101.0, 102.0, 103.0],
        }
    )
    normal_res, _ = evaluate_validation_period(
        normal_df,
        normal_df[1:],
        "Mean Reversion",
        params,
        "SYN",
        initial_capital=10_000.0,
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        execution_price="next_open",
    )
    assert "_omitted_bankruptcy_signal" in sparse_res.columns
    assert "_omitted_bankruptcy_signal" not in normal_res.columns
    stitched_res, stitched_metrics = stitch_walk_forward_oos_results(
        [
            {"fold": 1, "oos_results": sparse_res},
            {"fold": 2, "oos_results": normal_res},
        ],
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
    )
    assert "_omitted_bankruptcy_signal" in stitched_res.columns
    assert stitched_metrics["Total Return"] == pytest.approx(-1.0)


def test_next_open_first_validation_bar_overnight_bankruptcy_records_trade() -> None:
    """Verify bar-0 overnight bankruptcy records the carried losing trade."""
    params = {"window": 2, "std_dev": 0.5}
    dates = [datetime.date(2024, 8, d) for d in range(1, 6)]
    df = pl.DataFrame(
        {
            "Date": dates,
            "Open": [90.0, 100.0, 100.0, 210.0, 205.0],
            "Close": [90.0, 100.0, 110.0, 210.0, 205.0],
        }
    )

    val_res, val_metrics = evaluate_validation_period(
        df,
        df[3:],
        "Mean Reversion",
        params,
        "SYN",
        initial_capital=10_000.0,
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        execution_price="next_open",
    )
    assert val_metrics["Total Return"] == pytest.approx(-1.0)
    stats = calculate_round_trip_trade_analytics(val_res, initial_capital=10_000.0)
    assert stats["Closed Trades"] == 1.0
    assert stats["Win Rate"] == pytest.approx(0.0)
    assert stats["Average Loss"] == pytest.approx(-1.0)
    assert stats["Median Holding Period (Bars)"] == pytest.approx(1.0)

    # Genuinely flat validation slice reports zero closed trades.
    flat_df = pl.DataFrame(
        {
            "Date": dates,
            "Open": [100.0] * 5,
            "Close": [100.0] * 5,
        }
    )
    flat_res, _ = evaluate_validation_period(
        flat_df,
        flat_df[3:],
        "Mean Reversion",
        params,
        "SYN",
        initial_capital=10_000.0,
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        execution_price="next_open",
    )
    flat_stats = calculate_round_trip_trade_analytics(
        flat_res, initial_capital=10_000.0
    )
    assert flat_stats["Closed Trades"] == 0.0


def test_next_open_unchanged_close_optimisation_no_sortino_calmar_winner_flip() -> None:
    """Verify Sortino and Calmar winners ignore flat-bar Open gaps."""
    dates = [datetime.date(2024, 9, d) for d in range(1, 7)]
    # Training slice (first 4 rows) has unchanged Close[2]==Close[1]==100.
    # Ticker AAA has zero real drawdown (Sortino/Calmar NaN); Ticker BBB has a
    # real small dip and strong gain so BBB must win regardless of Open[2].
    frames_split = {
        "AAA": pl.DataFrame(
            {
                "Date": dates,
                "Open": [100.0, 100.0, 90.34, 100.0, 101.0, 102.0],
                "Close": [100.0, 100.0, 100.0, 101.0, 102.0, 103.0],
            }
        ),
        "BBB": pl.DataFrame(
            {
                "Date": dates,
                "Open": [100.0, 100.0, 99.0, 99.0, 105.0, 106.0],
                "Close": [100.0, 100.0, 99.0, 105.0, 106.0, 107.0],
            }
        ),
    }
    frames_flat = {
        "AAA": frames_split["AAA"].with_columns(
            pl.Series("Open", [100.0, 100.0, 100.0, 100.0, 101.0, 102.0])
        ),
        "BBB": frames_split["BBB"],
    }
    companies = [("AAA", 2.0), ("BBB", 1.0)]

    for metric in ("Sortino Ratio", "Calmar Ratio"):
        winner_split, _, _ = optimise_buy_and_hold_ticker(
            companies,
            dates[0],
            dates[-1],
            load_one_ticker=lambda t, _s, _e, *, include_open=False: frames_split[t],
            transaction_cost_bps=0.0,
            slippage_bps=0.0,
            optimisation_metric=metric,
            execution_price="next_open",
        )
        winner_flat, _, _ = optimise_buy_and_hold_ticker(
            companies,
            dates[0],
            dates[-1],
            load_one_ticker=lambda t, _s, _e, *, include_open=False: frames_flat[t],
            transaction_cost_bps=0.0,
            slippage_bps=0.0,
            optimisation_metric=metric,
            execution_price="next_open",
        )
        assert winner_split == "BBB"
        assert winner_flat == "BBB"


def test_sparse_next_open_validation_classifies_post_gap_flip() -> None:
    """Verify sparse validation after row 0 classifies post-gap flips."""
    params = {"window": 2, "std_dev": 0.5}
    dates = [datetime.date(2024, 10, d) for d in range(1, 7)]
    df = pl.DataFrame(
        {
            "Date": dates,
            "Open": [90.0, 100.0, 100.0, 90.0, 110.0, 100.0],
            "Close": [90.0, 100.0, 90.0, 110.0, 100.0, 120.0],
        }
    )

    val_res, _ = evaluate_validation_period(
        df,
        df[[1, 2, 4, 5]],
        "Mean Reversion",
        params,
        "SYN",
        initial_capital=10_000.0,
        transaction_cost_bps=0.0,
        slippage_bps=0.0,
        execution_price="next_open",
    )
    ledger = build_trade_ledger(val_res)
    row_4 = ledger.filter(pl.col("Date") == dates[4])
    assert row_4.height == 1
    assert row_4["Action"][0] == "Flip Long To Short"
    assert row_4["Previous Signal"][0] == pytest.approx(1.0)
    assert row_4["Signal"][0] == pytest.approx(-1.0)
    assert row_4["Position Change"][0] == pytest.approx(-2.0)

    stats = calculate_round_trip_trade_analytics(val_res, initial_capital=10_000.0)
    assert stats["Closed Trades"] == 2.0


def test_next_open_missing_open_error_dispatch_single_and_pairs_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify missing-Open errors survive min_trades and partial batches."""
    n_rows = 40
    dates = [
        datetime.date(2024, 1, 1) + datetime.timedelta(days=i) for i in range(n_rows)
    ]
    closes_a = [100.0 + 0.2 * i + 4.0 * math.sin(i / 3.0) for i in range(n_rows)]
    closes_b = [90.0 + 0.15 * i + 3.0 * math.cos(i / 3.0) for i in range(n_rows)]
    companies = [("AAA", 2.0), ("BBB", 1.0)]

    # 1. Close-only individual single-ticker loader with min_trades=1 raises
    # missing-Open ValueError rather than _MinTradesNotMetError.
    close_only_single = {
        "AAA": pl.DataFrame({"Date": dates, "Close": closes_a}),
        "BBB": pl.DataFrame({"Date": dates, "Close": closes_b}),
    }
    with pytest.raises(ValueError, match="requires 'Open' column"):
        optimise_single_ticker_strategy_ticker(
            companies,
            dates[0],
            dates[-1],
            "Mean Reversion",
            {"window": 5, "std_dev": 1.0},
            load_one_ticker=lambda t, _s, _e: close_only_single[t],
            optimise=False,
            min_trades=1,
            execution_price="next_open",
        )

    # 2. Close-only batched pairs loader with min_trades=1 raises missing-Open.
    close_only_batch = pl.DataFrame({"Date": dates, "AAA": closes_a, "BBB": closes_b})
    with monkeypatch.context() as mp:
        mp.setattr(
            "quant_trading_strategy_backtester.optimiser.evaluate_cointegration",
            lambda *_a, **_k: _cointegration_result(True),
        )
        with pytest.raises(
            ValueError,
            match="Next-open execution requires 'Open_1' and 'Open_2' columns",
        ):
            optimise_pairs_trading_tickers(
                companies,
                dates[0],
                dates[-1],
                {"window": 5, "entry_z_score": 1.0, "exit_z_score": 0.2},
                optimise=False,
                load_many_tickers=lambda _ts, _s, _e: close_only_batch,
                same_company_check=lambda *_: False,
                min_trades=1,
                execution_price="next_open",
            )

        # 3. Partial-Open batched pairs loader (only AAA has Open__) raises.
        partial_open_batch = pl.DataFrame(
            {
                "Date": dates,
                "AAA": closes_a,
                "BBB": closes_b,
                "Open__AAA": closes_a,
            }
        )
        with pytest.raises(
            ValueError,
            match="Next-open execution requires 'Open_1' and 'Open_2' columns",
        ):
            optimise_pairs_trading_tickers(
                companies,
                dates[0],
                dates[-1],
                {"window": 5, "entry_z_score": 1.0, "exit_z_score": 0.2},
                optimise=False,
                load_many_tickers=lambda _ts, _s, _e, *, include_open=False: (
                    partial_open_batch
                ),
                same_company_check=lambda *_: False,
                execution_price="next_open",
            )
