"""Tests for lazy database setup and strategy persistence stores."""

import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import pytest
import sqlalchemy

from quant_trading_strategy_backtester import models
from quant_trading_strategy_backtester.backtester import Backtester
from quant_trading_strategy_backtester.models import StrategyModel
from quant_trading_strategy_backtester.storage import (
    InMemoryStrategyStore,
    SQLiteStrategyStore,
    StrategyRecord,
)
from quant_trading_strategy_backtester.strategies.buy_and_hold import BuyAndHoldStrategy
from quant_trading_strategy_backtester.utils import clear_database


def _make_record(
    *,
    name: str = "BuyAndHoldStrategy",
    parameters: dict[str, object] | None = None,
    total_return: float = 0.12,
    sharpe_ratio: float | None = 1.25,
    max_drawdown: float = -0.05,
    tickers: str | list[str] | None = "AAPL",
    start_date: date = date(2020, 1, 1),
    end_date: date = date(2020, 12, 31),
    date_created: datetime | None = None,
) -> StrategyRecord:
    """Create a StrategyRecord with sensible defaults for testing."""
    return StrategyRecord(
        name=name,
        parameters={} if parameters is None else parameters,
        total_return=total_return,
        sharpe_ratio=sharpe_ratio,
        max_drawdown=max_drawdown,
        tickers=tickers,
        start_date=start_date,
        end_date=end_date,
        date_created=(
            datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC)
            if date_created is None
            else date_created
        ),
    )


def test_importing_core_modules_creates_no_db_or_streamlit_import(
    tmp_path: Path,
) -> None:
    """Verify importing models, storage, and backtester stays lazy and pure."""
    code = (
        "import sys; "
        "import quant_trading_strategy_backtester.models; "
        "import quant_trading_strategy_backtester.storage; "
        "import quant_trading_strategy_backtester.backtester; "
        "assert 'streamlit' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "strategies.db").exists()


def test_backtester_construction_and_run_do_not_touch_database(
    monkeypatch: pytest.MonkeyPatch,
    mock_polars_data: pl.DataFrame,
) -> None:
    """Verify constructing and running Backtester allocates no DB session."""

    def _fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("Database access should not occur during backtest")

    monkeypatch.setattr(models, "get_session_factory", _fail)
    monkeypatch.setattr(models, "get_engine", _fail)
    monkeypatch.setattr(sqlalchemy, "create_engine", _fail)

    backtester = Backtester(
        mock_polars_data,
        BuyAndHoldStrategy({}),
        tickers="AAPL",
    )
    results = backtester.run()
    metrics = backtester.get_performance_metrics()
    record = backtester.build_strategy_record()

    assert not results.is_empty()
    assert metrics is not None
    assert record.name == "BuyAndHoldStrategy"
    assert record.tickers == "AAPL"


def test_sqlite_store_saves_distinct_tickers_on_same_dates(
    sqlite_store: SQLiteStrategyStore,
) -> None:
    """Verify Buy and Hold saves MSFT after AAPL over the same date range."""
    aapl_record = _make_record(
        tickers="AAPL",
        date_created=datetime(2024, 1, 1, 10, 0, 0, tzinfo=UTC),
    )
    msft_record = _make_record(
        tickers="MSFT",
        date_created=datetime(2024, 1, 1, 11, 0, 0, tzinfo=UTC),
    )

    assert sqlite_store.save(aapl_record) is True
    assert sqlite_store.save(msft_record) is True

    recent = sqlite_store.list_recent()
    assert len(recent) == 2
    assert [item.tickers for item in recent] == ["MSFT", "AAPL"]


def test_sqlite_store_deduplicates_regardless_of_param_key_order(
    sqlite_store: SQLiteStrategyStore,
) -> None:
    """Verify duplicate check ignores parameter dictionary key ordering."""
    first = _make_record(
        name="MovingAverageCrossoverStrategy",
        parameters={"short_window": 5, "long_window": 20},
        tickers="AAPL",
    )
    second = _make_record(
        name="MovingAverageCrossoverStrategy",
        parameters={"long_window": 20, "short_window": 5},
        tickers="AAPL",
    )

    assert sqlite_store.save(first) is True
    assert sqlite_store.save(second) is False
    assert len(sqlite_store.list_recent()) == 1


def test_sqlite_store_stores_native_json_without_double_encoding(
    sqlite_store: SQLiteStrategyStore,
    session_factory,
) -> None:
    """Verify parameters and tickers are stored as native JSON objects."""
    record = _make_record(
        name="PairsTradingStrategy",
        parameters={"z_exit": 0.5, "window": 20},
        tickers=["AAPL", "MSFT"],
    )

    assert sqlite_store.save(record) is True

    with session_factory() as session:
        row = session.query(StrategyModel).one()
        assert isinstance(row.parameters, dict)
        assert row.parameters == {"window": 20, "z_exit": 0.5}
        assert list(row.parameters.keys()) == ["window", "z_exit"]
        assert isinstance(row.tickers, list)
        assert row.tickers == ["AAPL", "MSFT"]


def test_sqlite_store_reads_and_deduplicates_legacy_double_encoded_rows(
    sqlite_store: SQLiteStrategyStore,
    session_factory,
) -> None:
    """Verify legacy rows with json.dumps strings decode cleanly."""
    with session_factory() as session:
        session.add(
            StrategyModel(
                date_created=datetime(2024, 1, 2, 12, 0, 0, tzinfo=UTC),
                name="PairsTradingStrategy",
                parameters=json.dumps({"window": 20, "entry_z_score": 2.0}),
                total_return=0.15,
                sharpe_ratio=1.1,
                max_drawdown=-0.04,
                tickers=json.dumps(["AAPL", "MSFT"]),
                start_date=date(2020, 1, 1),
                end_date=date(2020, 12, 31),
            )
        )
        session.commit()

    recent = sqlite_store.list_recent()
    assert len(recent) == 1
    assert recent[0].parameters == {"entry_z_score": 2.0, "window": 20}
    assert recent[0].tickers == ["AAPL", "MSFT"]

    duplicate = _make_record(
        name="PairsTradingStrategy",
        parameters={"entry_z_score": 2.0, "window": 20},
        tickers=["AAPL", "MSFT"],
    )
    assert sqlite_store.save(duplicate) is False


def test_sqlite_store_normalises_non_finite_sharpe_and_handles_none_tickers(
    sqlite_store: SQLiteStrategyStore,
) -> None:
    """Verify NaN Sharpe becomes None, 0.0 stays 0.0, and None tickers work."""
    nan_record = _make_record(
        tickers=None,
        sharpe_ratio=float("nan"),
        date_created=datetime(2024, 1, 1, 9, 0, 0, tzinfo=UTC),
    )
    zero_record = _make_record(
        tickers="NVDA",
        sharpe_ratio=0.0,
        date_created=datetime(2024, 1, 1, 10, 0, 0, tzinfo=UTC),
    )

    assert sqlite_store.save(nan_record) is True
    assert sqlite_store.save(zero_record) is True

    recent = sqlite_store.list_recent()
    assert len(recent) == 2
    assert recent[0].tickers == "NVDA"
    assert recent[0].sharpe_ratio == 0.0
    assert recent[1].tickers is None
    assert recent[1].sharpe_ratio is None


def test_in_memory_store_deduplicates_and_orders_newest_first() -> None:
    """Verify InMemoryStrategyStore wraps a list, deduplicates, and sorts."""
    backing_list: list[dict[str, object]] = []
    store = InMemoryStrategyStore(backing_list)

    older = _make_record(
        name="MeanReversionStrategy",
        parameters={"window": 10, "std_dev": 2.0},
        tickers="AAPL",
        sharpe_ratio=float("nan"),
        date_created=datetime(2024, 1, 1, 8, 0, 0, tzinfo=UTC),
    )
    duplicate = _make_record(
        name="MeanReversionStrategy",
        parameters={"std_dev": 2.0, "window": 10},
        tickers="AAPL",
        sharpe_ratio=1.0,
        date_created=datetime(2024, 1, 1, 9, 0, 0, tzinfo=UTC),
    )
    newer = _make_record(
        name="MeanReversionStrategy",
        parameters={"window": 10, "std_dev": 2.0},
        tickers="MSFT",
        sharpe_ratio=0.0,
        date_created=datetime(2024, 1, 1, 10, 0, 0, tzinfo=UTC),
    )

    assert store.save(older) is True
    assert store.save(duplicate) is False
    assert store.save(newer) is True
    assert len(backing_list) == 2

    recent = store.list_recent()
    assert [item.tickers for item in recent] == ["MSFT", "AAPL"]
    assert recent[0].sharpe_ratio == 0.0
    assert recent[1].sharpe_ratio is None


def test_clear_database_resets_target_database_only(tmp_path: Path) -> None:
    """Verify clear_database drops and recreates tables for a custom URL."""
    db_path = tmp_path / "custom.db"
    db_url = f"sqlite:///{db_path}"
    store = SQLiteStrategyStore(database_url=db_url)

    assert store.save(_make_record(tickers="AAPL")) is True
    assert len(store.list_recent()) == 1

    clear_database(database_url=db_url)

    assert store.list_recent() == []
    assert db_path.exists()


def test_sqlite_store_rolls_back_and_closes_session_on_commit_error() -> None:
    """Verify save() rolls back, closes the session, and raises ValueError."""
    events: list[str] = []

    class _FailingQuery:
        def filter_by(self, **kwargs: object) -> "_FailingQuery":
            return self

        def all(self) -> list[object]:
            return []

    class _FailingSession:
        def query(self, model: object) -> _FailingQuery:
            return _FailingQuery()

        def add(self, item: object) -> None:
            events.append("add")

        def commit(self) -> None:
            events.append("commit")
            raise RuntimeError("disk full")

        def rollback(self) -> None:
            events.append("rollback")

        def close(self) -> None:
            events.append("close")

    store = SQLiteStrategyStore(session_factory=_FailingSession)

    with pytest.raises(ValueError, match="Failed to save strategy results"):
        store.save(_make_record())

    assert events == ["add", "commit", "rollback", "close"]


def test_sqlite_store_saves_none_tickers_against_legacy_not_null_schema(
    tmp_path: Path,
) -> None:
    """Verify tickers=None saves and deduplicates on legacy NOT NULL schema."""
    db_path = tmp_path / "legacy.db"
    db_url = f"sqlite:///{db_path}"
    engine = sqlalchemy.create_engine(db_url)
    with engine.begin() as connection:
        connection.exec_driver_sql(
            """
            CREATE TABLE strategies (
                id INTEGER PRIMARY KEY,
                date_created DATETIME,
                name VARCHAR NOT NULL,
                parameters JSON NOT NULL,
                total_return FLOAT NOT NULL,
                sharpe_ratio FLOAT,
                max_drawdown FLOAT NOT NULL,
                tickers JSON NOT NULL,
                start_date DATE NOT NULL,
                end_date DATE NOT NULL
            )
            """
        )

    store = SQLiteStrategyStore(database_url=db_url)
    record = _make_record(tickers=None)

    assert store.save(record) is True
    assert store.save(record) is False

    recent = store.list_recent()
    assert len(recent) == 1
    assert recent[0].tickers is None


def test_in_memory_store_sorts_mixed_naive_and_aware_timestamps() -> None:
    """Verify InMemoryStrategyStore orders naive and UTC datetimes safely."""
    store = InMemoryStrategyStore()
    naive_older = _make_record(
        tickers="AAPL",
        # Explicitly construct a naive legacy timestamp to test mixed sorting.
        date_created=datetime(2024, 1, 1, 10, 0, 0),  # noqa: DTZ001
    )
    aware_newer = _make_record(
        tickers="MSFT",
        date_created=datetime(2024, 1, 1, 11, 0, 0, tzinfo=UTC),
    )

    assert store.save(naive_older) is True
    assert store.save(aware_newer) is True

    recent = store.list_recent()
    assert [item.tickers for item in recent] == ["MSFT", "AAPL"]


def test_in_memory_sqlite_stores_are_isolated_and_thread_safe() -> None:
    """Verify :memory: URLs stay isolated per store and work cross-thread."""
    store_a = SQLiteStrategyStore(database_url="sqlite:///:memory:")
    store_b = SQLiteStrategyStore(database_url="sqlite:///:memory:")

    assert store_a.save(_make_record(tickers="AAPL")) is True
    assert store_b.list_recent() == []

    with ThreadPoolExecutor(max_workers=1) as executor:
        recent = executor.submit(store_a.list_recent).result()
    assert [item.tickers for item in recent] == ["AAPL"]


@pytest.mark.parametrize(
    "field_name,bad_value",
    [
        ("total_return", float("nan")),
        ("total_return", float("inf")),
        ("total_return", float("-inf")),
        ("max_drawdown", float("nan")),
        ("max_drawdown", float("inf")),
        ("max_drawdown", float("-inf")),
    ],
)
def test_stores_reject_non_finite_required_metrics(
    sqlite_store: SQLiteStrategyStore,
    field_name: str,
    bad_value: float,
) -> None:
    """Verify SQLite and in-memory stores reject NaN/inf return or drawdown."""
    record = (
        _make_record(total_return=bad_value)
        if field_name == "total_return"
        else _make_record(max_drawdown=bad_value)
    )
    memory_store = InMemoryStrategyStore()

    with pytest.raises(ValueError, match=f"{field_name} must be finite"):
        sqlite_store.save(record)
    with pytest.raises(ValueError, match=f"{field_name} must be finite"):
        memory_store.save(record)

    assert sqlite_store.list_recent() == []
    assert memory_store.list_recent() == []


def test_list_recent_honours_limit_and_validates_negative_limit(
    sqlite_store: SQLiteStrategyStore,
) -> None:
    """Verify list_recent respects limit on both SQLite and in-memory stores."""
    memory_store = InMemoryStrategyStore()
    for idx, ticker in enumerate(["AAPL", "MSFT", "NVDA", "GOOGL"]):
        record = _make_record(
            tickers=ticker,
            date_created=datetime(2024, 1, 1, 10 + idx, 0, 0, tzinfo=UTC),
        )
        assert sqlite_store.save(record) is True
        assert memory_store.save(record) is True

    for store in (sqlite_store, memory_store):
        assert [r.tickers for r in store.list_recent()] == [
            "GOOGL",
            "NVDA",
            "MSFT",
            "AAPL",
        ]
        assert [r.tickers for r in store.list_recent(limit=2)] == ["GOOGL", "NVDA"]
        assert store.list_recent(limit=0) == []
        with pytest.raises(ValueError, match="limit must be non-negative"):
            store.list_recent(limit=-1)


def test_sqlite_store_distinguishes_evaluation_mode_metadata_on_same_dates(
    sqlite_store: SQLiteStrategyStore,
) -> None:
    """Verify plain, held-out, and walk-forward runs do not collide in SQLite."""
    plain = _make_record(
        name="MovingAverageCrossoverStrategy",
        parameters={"short_window": 5, "long_window": 20},
        tickers="AAPL",
    )
    held_out = _make_record(
        name="MovingAverageCrossoverStrategy",
        parameters={
            "short_window": 5,
            "long_window": 20,
            "evaluation_mode": "held_out_validation",
        },
        tickers="AAPL",
    )
    walk_forward = _make_record(
        name="MovingAverageCrossoverStrategy",
        parameters={
            "short_window": 5,
            "long_window": 20,
            "evaluation_mode": "walk_forward",
            "walk_forward_folds": 5,
        },
        tickers="AAPL",
    )

    assert sqlite_store.save(plain) is True
    assert sqlite_store.save(held_out) is True
    assert sqlite_store.save(walk_forward) is True
    assert sqlite_store.save(walk_forward) is False
    assert len(sqlite_store.list_recent()) == 3


def test_ordinary_save_still_skips_duplicate_when_metrics_differ(
    sqlite_store: SQLiteStrategyStore,
) -> None:
    """Verify save() keeps its duplicate-skipping contract on metric changes."""
    memory_store = InMemoryStrategyStore()
    first = _make_record(
        total_return=0.10,
        sharpe_ratio=1.0,
        max_drawdown=-0.05,
        tickers="AAPL",
        date_created=datetime(2024, 1, 1, 10, 0, 0, tzinfo=UTC),
    )
    changed = _make_record(
        total_return=0.30,
        sharpe_ratio=2.5,
        max_drawdown=-0.01,
        tickers="AAPL",
        date_created=datetime(2024, 1, 1, 11, 0, 0, tzinfo=UTC),
    )

    for store in (sqlite_store, memory_store):
        assert store.save(first) is True
        assert store.save(changed) is False
        stored = store.list_recent()
        assert len(stored) == 1
        assert stored[0].total_return == pytest.approx(0.10)
        assert stored[0].sharpe_ratio == pytest.approx(1.0)
        assert stored[0].max_drawdown == pytest.approx(-0.05)


def test_upsert_inserts_skips_identical_and_updates_revised_metrics(
    sqlite_store: SQLiteStrategyStore,
) -> None:
    """Verify upsert inserts once, skips identical runs, and updates metrics."""
    memory_store = InMemoryStrategyStore()
    other_record = _make_record(
        tickers="MSFT",
        total_return=0.20,
        sharpe_ratio=1.5,
        max_drawdown=-0.03,
        date_created=datetime(2024, 1, 1, 11, 0, 0, tzinfo=UTC),
    )
    initial = _make_record(
        tickers="AAPL",
        total_return=0.10,
        sharpe_ratio=1.0,
        max_drawdown=-0.05,
        date_created=datetime(2024, 1, 1, 10, 0, 0, tzinfo=UTC),
    )
    identical = _make_record(
        tickers="AAPL",
        total_return=0.10,
        sharpe_ratio=1.0,
        max_drawdown=-0.05,
        date_created=datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC),
    )
    revised = _make_record(
        tickers="AAPL",
        total_return=0.30,
        sharpe_ratio=2.4,
        max_drawdown=-0.01,
        date_created=datetime(2024, 1, 1, 13, 0, 0, tzinfo=UTC),
    )

    for store in (sqlite_store, memory_store):
        assert store.upsert(initial) is True
        assert store.upsert(other_record) is True
        assert store.upsert(identical) is False
        assert [r.tickers for r in store.list_recent()] == ["MSFT", "AAPL"]

        assert store.upsert(revised) is True
        recent = store.list_recent()
        assert len(recent) == 2
        assert [r.tickers for r in recent] == ["AAPL", "MSFT"]
        assert recent[0].total_return == pytest.approx(0.30)
        assert recent[0].sharpe_ratio == pytest.approx(2.4)
        assert recent[0].max_drawdown == pytest.approx(-0.01)
        assert recent[0].date_created == datetime(2024, 1, 1, 13, 0, 0, tzinfo=UTC)


def test_upsert_overwrites_corrupt_stored_sharpe_ratio(
    sqlite_store: SQLiteStrategyStore,
    session_factory,
) -> None:
    """Verify upsert cleanly overwrites corrupt non-numeric stored Sharpe."""
    with session_factory() as session:
        session.connection().exec_driver_sql(
            """
            INSERT INTO strategies (
                date_created,
                name,
                parameters,
                total_return,
                sharpe_ratio,
                max_drawdown,
                tickers,
                start_date,
                end_date
            ) VALUES (
                '2024-01-01 10:00:00',
                'BuyAndHoldStrategy',
                '{}',
                0.10,
                'corrupt',
                -0.05,
                '"AAPL"',
                '2020-01-01',
                '2020-12-31'
            )
            """
        )
        session.commit()

    memory_store = InMemoryStrategyStore(
        [
            {
                "date_created": datetime(2024, 1, 1, 10, 0, 0, tzinfo=UTC),
                "name": "BuyAndHoldStrategy",
                "parameters": {},
                "total_return": 0.10,
                "sharpe_ratio": "corrupt",
                "max_drawdown": -0.05,
                "tickers": "AAPL",
                "start_date": date(2020, 1, 1),
                "end_date": date(2020, 12, 31),
            }
        ]
    )

    clean = _make_record(
        tickers="AAPL",
        total_return=0.10,
        sharpe_ratio=1.25,
        max_drawdown=-0.05,
        date_created=datetime(2024, 1, 1, 12, 0, 0, tzinfo=UTC),
    )

    for store in (sqlite_store, memory_store):
        assert store.upsert(clean) is True
        recent = store.list_recent()
        assert len(recent) == 1
        assert recent[0].total_return == pytest.approx(0.10)
        assert recent[0].sharpe_ratio == pytest.approx(1.25)
        assert recent[0].max_drawdown == pytest.approx(-0.05)


@pytest.mark.parametrize(
    "field_name,bad_value",
    [
        ("total_return", float("nan")),
        ("total_return", float("inf")),
        ("max_drawdown", float("nan")),
        ("max_drawdown", float("-inf")),
    ],
)
def test_upsert_rejects_non_finite_required_metrics(
    sqlite_store: SQLiteStrategyStore,
    field_name: str,
    bad_value: float,
) -> None:
    """Verify upsert rejects non-finite total_return or max_drawdown."""
    record = (
        _make_record(total_return=bad_value)
        if field_name == "total_return"
        else _make_record(max_drawdown=bad_value)
    )
    memory_store = InMemoryStrategyStore()

    with pytest.raises(ValueError, match=f"{field_name} must be finite"):
        sqlite_store.upsert(record)
    with pytest.raises(ValueError, match=f"{field_name} must be finite"):
        memory_store.upsert(record)


def test_sqlite_upsert_rolls_back_and_handles_non_sqlite_session() -> None:
    """Verify upsert rolls back on error and skips BEGIN IMMEDIATE off-SQLite."""
    events: list[str] = []

    class _FakeDialect:
        name = "postgresql"

    class _FakeConnection:
        dialect = _FakeDialect()

        def exec_driver_sql(self, _sql: str) -> None:
            events.append("begin_immediate")

    class _FakeQuery:
        def filter_by(self, **kwargs: object) -> "_FakeQuery":
            return self

        def all(self) -> list[object]:
            return []

    class _FailingPostgresSession:
        def connection(self) -> _FakeConnection:
            return _FakeConnection()

        def query(self, model: object) -> _FakeQuery:
            return _FakeQuery()

        def add(self, item: object) -> None:
            events.append("add")

        def commit(self) -> None:
            events.append("commit")
            raise RuntimeError("commit failure")

        def rollback(self) -> None:
            events.append("rollback")

        def close(self) -> None:
            events.append("close")

    store = SQLiteStrategyStore(session_factory=_FailingPostgresSession)
    with pytest.raises(ValueError, match="Failed to save strategy results"):
        store.upsert(_make_record())

    assert events == ["add", "commit", "rollback", "close"]

    # Minimal session without .connection() and already-in-tx SQLite session
    # both skip BEGIN IMMEDIATE cleanly.
    minimal_events: list[str] = []

    class _MinimalSession:
        def query(self, model: object) -> _FakeQuery:
            return _FakeQuery()

        def add(self, item: object) -> None:
            minimal_events.append("add")

        def commit(self) -> None:
            minimal_events.append("commit")

        def rollback(self) -> None:
            minimal_events.append("rollback")

        def close(self) -> None:
            minimal_events.append("close")

    minimal_store = SQLiteStrategyStore(session_factory=_MinimalSession)
    assert minimal_store.upsert(_make_record()) is True
    assert minimal_events == ["add", "commit", "close"]

    class _ActiveSqliteTxConnection:
        dialect = type("_D", (), {"name": "sqlite"})()
        connection = type("_C", (), {"in_transaction": True})()

        def exec_driver_sql(self, _sql: str) -> None:
            raise AssertionError("Should not emit BEGIN IMMEDIATE inside active tx")

    class _ActiveTxSession(_MinimalSession):
        def connection(self) -> _ActiveSqliteTxConnection:
            return _ActiveSqliteTxConnection()

    active_tx_store = SQLiteStrategyStore(session_factory=_ActiveTxSession)
    assert active_tx_store.upsert(_make_record()) is True


def test_sqlite_upsert_serialises_concurrent_threads_without_mixing_metrics(
    tmp_path: Path,
) -> None:
    """Verify concurrent SQLite upserts never merge metrics across payloads."""
    db_url = f"sqlite:///{tmp_path / 'concurrent_upsert.db'}"
    store = SQLiteStrategyStore(database_url=db_url)
    seed = _make_record(
        tickers="AAPL",
        total_return=0.05,
        sharpe_ratio=0.5,
        max_drawdown=-0.02,
        date_created=datetime(2024, 1, 1, 9, 0, 0, tzinfo=UTC),
    )
    assert store.upsert(seed) is True

    for round_idx in range(10):
        payload_a = _make_record(
            tickers="AAPL",
            total_return=0.10 + round_idx * 0.01,
            sharpe_ratio=1.1 + round_idx * 0.1,
            max_drawdown=-0.04 - round_idx * 0.001,
            date_created=datetime(2024, 1, 2, 10, round_idx, 0, tzinfo=UTC),
        )
        payload_b = _make_record(
            tickers="AAPL",
            total_return=0.40 + round_idx * 0.01,
            sharpe_ratio=3.2 + round_idx * 0.1,
            max_drawdown=-0.12 - round_idx * 0.001,
            date_created=datetime(2024, 1, 2, 11, round_idx, 0, tzinfo=UTC),
        )

        barrier = threading.Barrier(2)
        errors: list[Exception] = []

        def _run_upsert(
            rec: StrategyRecord,
            sync: threading.Barrier = barrier,
            errs: list[Exception] = errors,
        ) -> None:
            try:
                sync.wait(timeout=5.0)
                store.upsert(rec)
            except Exception as exc:  # noqa: BLE001
                errs.append(exc)

        thread_a = threading.Thread(target=_run_upsert, args=(payload_a,))
        thread_b = threading.Thread(target=_run_upsert, args=(payload_b,))
        thread_a.start()
        thread_b.start()
        thread_a.join(timeout=10.0)
        thread_b.join(timeout=10.0)

        assert errors == []
        recent = store.list_recent()
        assert len(recent) == 1
        persisted = recent[0]
        persisted_tuple = (
            persisted.total_return,
            persisted.sharpe_ratio,
            persisted.max_drawdown,
            persisted.date_created,
        )
        expected_a = (
            payload_a.total_return,
            payload_a.sharpe_ratio,
            payload_a.max_drawdown,
            payload_a.date_created,
        )
        expected_b = (
            payload_b.total_return,
            payload_b.sharpe_ratio,
            payload_b.max_drawdown,
            payload_b.date_created,
        )
        assert persisted_tuple in (expected_a, expected_b)
