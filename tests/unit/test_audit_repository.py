from contextlib import contextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock
from uuid import uuid4

import psycopg
import pytest

from ecommerce_platform.audit.repository import (
    AuditRepository,
    AuditRepositoryError,
    DuplicateRunError,
    SnapshotAuditConflictError,
)
from ecommerce_platform.ingestion.bronze import (
    FILE_STATUS_FAILED,
    FILE_STATUS_SKIPPED,
    FILE_STATUS_UPLOADED,
    RUN_STATUS_FAILED,
    RUN_STATUS_PARTIAL,
    RUN_STATUS_SUCCESS,
    FileIngestionResult,
    IngestionResult,
)

SNAPSHOT_ID = "a" * 64
SHA_CUSTOMERS = "b" * 64
SHA_ORDERS = "c" * 64
SOURCE = "olist"


def _make_mock_db() -> tuple[Any, MagicMock, MagicMock, dict[str, bool]]:
    """Build a mock psycopg connection/cursor with tracked transaction state."""
    tx_state = {"entered": False, "committed": False, "rolled_back": False}
    mock_cursor = MagicMock()
    mock_conn = MagicMock()

    @contextmanager
    def fake_transaction() -> Any:
        tx_state["entered"] = True
        try:
            yield
        except Exception:
            tx_state["rolled_back"] = True
            raise
        else:
            tx_state["committed"] = True

    @contextmanager
    def fake_cursor() -> Any:
        yield mock_cursor

    @contextmanager
    def fake_connect() -> Any:
        yield mock_conn

    mock_conn.transaction.side_effect = fake_transaction
    mock_conn.cursor.side_effect = fake_cursor
    return fake_connect, mock_conn, mock_cursor, tx_state


def _make_result(
    status: str = RUN_STATUS_SUCCESS,
    files: tuple[FileIngestionResult, ...] | None = None,
    error: str | None = None,
) -> IngestionResult:
    default_files = (
        FileIngestionResult(
            filename="customers.csv",
            object_key=f"{SOURCE}/snapshots/{SNAPSHOT_ID}/data/customers.csv",
            status=FILE_STATUS_UPLOADED,
            sha256=SHA_CUSTOMERS,
            size_bytes=120,
        ),
        FileIngestionResult(
            filename="orders.csv",
            object_key=f"{SOURCE}/snapshots/{SNAPSHOT_ID}/data/orders.csv",
            status=FILE_STATUS_UPLOADED,
            sha256=SHA_ORDERS,
            size_bytes=340,
        ),
    )
    return IngestionResult(
        run_id=str(uuid4()),
        snapshot_id=SNAPSHOT_ID,
        status=status,
        files=files if files is not None else default_files,
        started_at="2026-12-16T10:00:00+00:00",
        completed_at="2026-12-16T10:00:05+00:00",
        error=error,
    )


def test_init_requires_dsn_or_connection_factory() -> None:
    with pytest.raises(ValueError, match="dsn"):
        AuditRepository()


def test_record_successful_run_inserts_snapshot_run_and_files() -> None:
    factory, _, cur, tx_state = _make_mock_db()
    cur.fetchone.return_value = {"snapshot_id": SNAPSHOT_ID}
    repo = AuditRepository(connection_factory=factory)
    result = _make_result(status=RUN_STATUS_SUCCESS)

    repo.record_ingestion_run(result=result, source=SOURCE)

    assert tx_state == {"entered": True, "committed": True, "rolled_back": False}
    executed_sql = [call.args[0] for call in cur.execute.call_args_list]
    assert len(executed_sql) == 4
    assert "INSERT INTO dataset_snapshots" in executed_sql[0]
    assert "INSERT INTO ingestion_runs" in executed_sql[1]
    assert "INSERT INTO ingestion_run_files" in executed_sql[2]
    assert "INSERT INTO ingestion_run_files" in executed_sql[3]


def test_record_partial_run_skips_snapshot_registration() -> None:
    factory, _, cur, tx_state = _make_mock_db()
    repo = AuditRepository(connection_factory=factory)
    result = _make_result(
        status=RUN_STATUS_PARTIAL,
        files=(
            FileIngestionResult(
                filename="customers.csv",
                object_key=f"{SOURCE}/snapshots/{SNAPSHOT_ID}/data/customers.csv",
                status=FILE_STATUS_UPLOADED,
                sha256=SHA_CUSTOMERS,
                size_bytes=120,
            ),
            FileIngestionResult(
                filename="orders.csv",
                object_key=f"{SOURCE}/snapshots/{SNAPSHOT_ID}/data/orders.csv",
                status=FILE_STATUS_FAILED,
                sha256=SHA_ORDERS,
                size_bytes=340,
                error="Upload timeout",
            ),
        ),
    )

    repo.record_ingestion_run(result=result, source=SOURCE)

    assert tx_state["committed"] is True
    executed_sql = [call.args[0] for call in cur.execute.call_args_list]
    assert not any("INSERT INTO dataset_snapshots" in sql for sql in executed_sql)
    assert "INSERT INTO ingestion_runs" in executed_sql[0]
    assert len(executed_sql) == 3


def test_record_failed_run_skips_snapshot_registration() -> None:
    factory, _, cur, tx_state = _make_mock_db()
    repo = AuditRepository(connection_factory=factory)
    result = _make_result(
        status=RUN_STATUS_FAILED,
        files=(
            FileIngestionResult(
                filename="customers.csv",
                object_key=f"{SOURCE}/snapshots/{SNAPSHOT_ID}/data/customers.csv",
                status=FILE_STATUS_FAILED,
                sha256=SHA_CUSTOMERS,
                size_bytes=120,
                error="Integrity mismatch",
            ),
        ),
        error="Integrity mismatch",
    )

    repo.record_ingestion_run(result=result, source=SOURCE)

    assert tx_state["committed"] is True
    executed_sql = [call.args[0] for call in cur.execute.call_args_list]
    assert not any("INSERT INTO database_snapshots" in sql for sql in executed_sql)
    assert "INSERT INTO ingestion_runs" in executed_sql[0]
    assert "INSERT INTO ingestion_run_files" in executed_sql[1]


def test_record_duplicate_run_id_raises_duplicate_run_error_and_rolls_back() -> None:
    factory, _, cur, tx_state = _make_mock_db()
    cur.fetchone.return_value = {"snapshot_id": SNAPSHOT_ID}

    def fail_on_run_insert(sql: str, params: tuple[Any, ...]) -> None:
        if "INSERT INTO ingestion_runs" in sql:
            raise _FakeUniqueViolation("duplicate key value", "ingestion_runs_pkey")

    cur.execute.side_effect = fail_on_run_insert
    repo = AuditRepository(connection_factory=factory)

    with pytest.raises(DuplicateRunError, match="already exists"):
        repo.record_ingestion_run(result=_make_result(), source=SOURCE)

    assert tx_state["rolled_back"] is True
    assert tx_state["committed"] is False


def test_record_non_run_unique_violation_raises_audit_repository_error() -> None:
    factory, _, cur, tx_state = _make_mock_db()
    cur.fetchone.return_value = {"snapshot_id": SNAPSHOT_ID}

    def faile_on_file_insert(sql: str, params: tuple[Any, ...]) -> None:
        if "INSERT INTO ingestion_run_files" in sql:
            raise _FakeUniqueViolation(
                "diplicate filename in run",
                "ingestion_run_files_pkey",
            )

    cur.execute.side_effect = faile_on_file_insert
    repo = AuditRepository(connection_factory=factory)

    with pytest.raises(
        AuditRepositoryError, match="ingestion_run_files_pkey"
    ) as exc_info:
        repo.record_ingestion_run(result=_make_result(), source=SOURCE)

    assert not isinstance(exc_info.value, DuplicateRunError)
    assert tx_state["rolled_back"] is True
    assert tx_state["committed"] is False


def test_record_invalid_file_status_rolls_back_transaction() -> None:
    factory, _, cur, tx_state = _make_mock_db()

    def fail_on_file_insert(sql: str, params: tuple[Any, ...]) -> None:
        if "INSERT INTO ingestion_run_files" in sql:
            raise psycopg.errors.CheckViolation("chk_ingestion_run_files_status_valid")

    cur.execute.side_effect = fail_on_file_insert
    repo = AuditRepository(connection_factory=factory)
    bad_result = _make_result(
        status=RUN_STATUS_FAILED,
        files=(
            FileIngestionResult(
                filename="customers.csv",
                object_key=f"{SOURCE}/snapshots/{SNAPSHOT_ID}/data/customers.csv",
                status="INVALID_STATUS",
                sha256=SHA_CUSTOMERS,
                size_bytes=120,
                error="Invalid status",
            ),
        ),
    )

    with pytest.raises(AuditRepositoryError, match="Failed to record ingestion run"):
        repo.record_ingestion_run(result=bad_result, source=SOURCE)

    assert tx_state["rolled_back"] is True
    assert tx_state["committed"] is False


def test_existing_matching_snapshot_is_verified_without_overwriting() -> None:
    factory, _, cur, tx_state = _make_mock_db()
    cur.fetchone.side_effect = [
        None,
        {
            "snapshot_id": SNAPSHOT_ID,
            "source": SOURCE,
            "manifest_key": f"{SOURCE}/snapshots/{SNAPSHOT_ID}/manifest.json",
            "file_count": 2,
            "total_size_bytes": 460,
            "checksum_algorithm": "SHA256",
        },
    ]
    repo = AuditRepository(connection_factory=factory)

    repo.record_ingestion_run(result=_make_result(), source=SOURCE)

    assert tx_state["committed"] is True


def test_existing_conflicting_snapshot_raises_conflict_and_rolls_back() -> None:
    factory, _, cur, tx_state = _make_mock_db()
    cur.fetchone.side_effect = [
        None,
        {
            "snapshot_id": SNAPSHOT_ID,
            "source": SOURCE,
            "manifest_key": f"{SOURCE}/snapshots/{SNAPSHOT_ID}/manifest.json",
            "file_count": 9,
            "total_size_bytes": 460,
            "checksum_algorithm": "SHA256",
        },
    ]
    repo = AuditRepository(connection_factory=factory)

    with pytest.raises(SnapshotAuditConflictError, match="file_count"):
        repo.record_ingestion_run(result=_make_result(), source=SOURCE)

    assert tx_state["rolled_back"] is True
    assert tx_state["committed"] is False


def test_get_ingestion_run_returns_record_with_files() -> None:
    factory, _, cur, _ = _make_mock_db()
    run_id = str(uuid4())
    cur.fetchone.return_value = {
        "run_id": run_id,
        "source": SOURCE,
        "snapshot_id": SNAPSHOT_ID,
        "status": RUN_STATUS_SUCCESS,
        "started_at": datetime(2026, 12, 16, 10, 0, 0, tzinfo=UTC),
        "completed_at": datetime(2026, 12, 16, 10, 0, 5, tzinfo=UTC),
        "expected_file_count": 1,
        "uploaded_file_count": 0,
        "skipped_file_count": 1,
        "failed_file_count": 0,
        "error": None,
        "recorded_at": datetime(2026, 12, 16, 10, 0, 6, tzinfo=UTC),
    }
    cur.fetchall.return_value = [
        {
            "filename": "customers.csv",
            "object_key": f"{SOURCE}/snapshots/{SNAPSHOT_ID}/data/customers.csv",
            "status": FILE_STATUS_SKIPPED,
            "sha256": SHA_CUSTOMERS,
            "size_bytes": 120,
            "error": None,
        }
    ]
    repo = AuditRepository(connection_factory=factory)

    record = repo.get_ingestion_run(run_id)

    assert record is not None
    assert record.run_id == run_id
    assert record.snapshot_id == SNAPSHOT_ID
    assert record.status == RUN_STATUS_SUCCESS
    assert record.skipped_file_count == 1
    assert len(record.files) == 1
    assert record.files[0].filename == "customers.csv"
    assert record.files[0].status == FILE_STATUS_SKIPPED


def test_get_ingestion_run_returns_none_for_unknown_run_id() -> None:
    factory, _, cur, _ = _make_mock_db()
    cur.fetchone.return_value = None
    repo = AuditRepository(connection_factory=factory)

    record = repo.get_ingestion_run(str(uuid4()))

    assert record is None


class _FakeUniqueViolation(psycopg.errors.UniqueViolation):
    def __init__(self, message: str, constraint_name: str | None) -> None:
        super().__init__(message)
        self._diag = SimpleNamespace(constraint_name=constraint_name)

    @property
    def diag(self) -> Any:
        return self._diag
