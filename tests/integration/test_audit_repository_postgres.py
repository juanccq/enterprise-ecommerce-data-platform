import hashlib
import os
from collections.abc import Iterator
from uuid import uuid4

import psycopg
import pytest
from dotenv import load_dotenv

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

pytestmark = pytest.mark.integration


def _sha256_hex(seed: str) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def _audit_dsn() -> str:
    load_dotenv()
    explicit = os.getenv("AUDIT_DATABASE_URL")
    if explicit:
        return explicit
    user = os.getenv("POSTGRES_USER", "postgres")
    password = os.getenv("POSTGRES_PASSWORD", "postgres")
    host = os.getenv("POSTGRES_HOST", "127.0.0.1")
    port = os.getenv("POSTGRES_PORT", "55432")
    database = os.getenv("AUDIT_DB_NAME", "ecommerce_audit")
    return f"postgresql://{user}:{password}@{host}:{port}/{database}"


@pytest.fixture(scope="module")
def dsn() -> str:
    return _audit_dsn()


@pytest.fixture(scope="module")
def repository(dsn: str) -> AuditRepository:
    return AuditRepository(dsn=dsn)


@pytest.fixture
def tracked_records(dsn: str) -> Iterator[dict[str, list[str]]]:
    """Track test-created run_ids and snapshots_ids and delete only those rows."""
    created: dict[str, list[str]] = {"run_ids": [], "snapshot_ids": []}
    try:
        yield created
    finally:
        with psycopg.connect(dsn) as conn, conn.transaction(), conn.cursor() as cur:
            if created["run_ids"]:
                cur.execute(
                    "DELETE FROM ingestion_run_files WHERE run_id = ANY(%s::uuid[])",
                    (created["run_ids"],),
                )
                cur.execute(
                    "DELETE FROM ingestion_runs WHERE run_id = ANY(%s::uuid[])",
                    (created["run_ids"],),
                )
            if created["snapshot_ids"]:
                cur.execute(
                    "DELETE FROM dataset_snapshots WHERE snapshot_id = ANY(%s)",
                    (created["snapshot_ids"],),
                )


def _build_files(
    source: str,
    snapshot_id: str,
    statuses: tuple[tuple[str, str, str | None], ...],
) -> tuple[FileIngestionResult, ...]:
    return tuple(
        FileIngestionResult(
            filename=filename,
            object_key=f"{source}/snapshots/{snapshot_id}/data/{filename}",
            status=status,
            sha256=_sha256_hex(f"{snapshot_id}:{filename}"),
            size_bytes=256,
            error=error,
        )
        for filename, status, error in statuses
    )


def test_record_successful_run_saves_run_snapshot_and_files(
    repository: AuditRepository,
    tracked_records: dict[str, list[str]],
) -> None:
    run_id = str(uuid4())
    snapshot_id = _sha256_hex(f"snap-{run_id}")
    source = f"integration-audit/{uuid4().hex}"
    tracked_records["run_ids"].append(run_id)
    tracked_records["snapshot_ids"].append(snapshot_id)

    result = IngestionResult(
        run_id=run_id,
        snapshot_id=snapshot_id,
        status=RUN_STATUS_SUCCESS,
        files=_build_files(
            source,
            snapshot_id,
            (
                ("customers.csv", FILE_STATUS_UPLOADED, None),
                ("orders.csv", FILE_STATUS_UPLOADED, None),
            ),
        ),
        started_at="2026-12-16T12:00:00+00:00",
        completed_at="2026-12-16T12:00:04+00:00",
        error=None,
    )

    repository.record_ingestion_run(result=result, source=source)

    stored_run = repository.get_ingestion_run(run_id)
    assert stored_run is not None
    assert stored_run.run_id == run_id
    assert stored_run.source == source
    assert stored_run.snapshot_id == snapshot_id
    assert stored_run.status == RUN_STATUS_SUCCESS
    assert stored_run.expected_file_count == 2
    assert stored_run.uploaded_file_count == 2
    assert stored_run.skipped_file_count == 0
    assert stored_run.failed_file_count == 0
    assert stored_run.error is None
    assert [f.filename for f in stored_run.files] == ["customers.csv", "orders.csv"]

    stored_snapshot = repository.get_snapshot(snapshot_id)
    assert stored_snapshot is not None
    assert stored_snapshot.snapshot_id == snapshot_id
    assert stored_snapshot.source == source
    assert stored_snapshot.file_count == 2
    assert stored_snapshot.total_size_bytes == 512


def test_record_partial_run_saves_run_and_files_without_snapshot(
    repository: AuditRepository,
    tracked_records: dict[str, list[str]],
) -> None:
    run_id = str(uuid4())
    snapshot_id = _sha256_hex(f"snap-{run_id}")
    source = f"integration-audit/{uuid4().hex}"
    tracked_records["run_ids"].append(run_id)

    result = IngestionResult(
        run_id=run_id,
        snapshot_id=snapshot_id,
        status=RUN_STATUS_PARTIAL,
        files=_build_files(
            source,
            snapshot_id,
            (
                ("customers.csv", FILE_STATUS_UPLOADED, None),
                ("orders.csv", FILE_STATUS_FAILED, "Network error"),
            ),
        ),
        started_at="2026-12-16T12:05:00+00:00",
        completed_at="2026-12-16T12:05:03+00:00",
        error=None,
    )

    repository.record_ingestion_run(result=result, source=source)

    stored_run = repository.get_ingestion_run(run_id)
    assert stored_run is not None
    assert stored_run.status == RUN_STATUS_PARTIAL
    assert stored_run.uploaded_file_count == 1
    assert stored_run.failed_file_count == 1
    assert len(stored_run.files) == 2

    assert repository.get_snapshot(snapshot_id) is None


def test_record_failed_run_saves_run_and_files_without_snapshot(
    repository: AuditRepository,
    tracked_records: dict[str, list[str]],
) -> None:
    run_id = str(uuid4())
    snapshot_id = _sha256_hex(f"snap-{run_id}")
    source = f"integration-audit/{uuid4().hex}"
    tracked_records["run_ids"].append(run_id)

    result = IngestionResult(
        run_id=run_id,
        snapshot_id=snapshot_id,
        status=RUN_STATUS_FAILED,
        files=_build_files(
            source,
            snapshot_id,
            (
                ("customers.csv", FILE_STATUS_FAILED, "Checksum mismatch"),
                ("orders.csv", FILE_STATUS_FAILED, "Checksum mismatch"),
            ),
        ),
        started_at="2026-12-16T12:10:00+00:00",
        completed_at="2026-12-16T12:10:02+00:00",
        error="Snapshot failed integrity verification",
    )

    repository.record_ingestion_run(result=result, source=source)

    stored_run = repository.get_ingestion_run(run_id)
    assert stored_run is not None
    assert stored_run.status == RUN_STATUS_FAILED
    assert stored_run.failed_file_count == 2
    assert stored_run.error == "Snapshot failed integrity verification"
    assert len(stored_run.files) == 2

    assert repository.get_snapshot(snapshot_id) is None


def test_duplicate_run_id_is_rejected_by_database(
    repository: AuditRepository,
    tracked_records: dict[str, list[str]],
) -> None:
    run_id = str(uuid4())
    snapshot_id = _sha256_hex(f"snap-{run_id}")
    source = f"integration-audit/{uuid4().hex}"
    tracked_records["run_ids"].append(run_id)
    tracked_records["snapshot_ids"].append(snapshot_id)

    result = IngestionResult(
        run_id=run_id,
        snapshot_id=snapshot_id,
        status=RUN_STATUS_SUCCESS,
        files=_build_files(
            source,
            snapshot_id,
            (("customers.csv", FILE_STATUS_UPLOADED, None),),
        ),
        started_at="2026-12-16T12:15:00+00:00",
        completed_at="2026-12-16T12:15:01+00:00",
        error=None,
    )

    repository.record_ingestion_run(result=result, source=source)

    with pytest.raises(DuplicateRunError, match=run_id):
        repository.record_ingestion_run(result=result, source=source)


def test_invalid_file_status_rolls_back_entire_transaction(
    repository: AuditRepository,
    tracked_records: dict[str, list[str]],
) -> None:
    run_id = str(uuid4())
    snapshot_id = _sha256_hex(f"snap-{run_id}")
    source = f"integration-audit/{uuid4().hex}"
    tracked_records["run_ids"].append(run_id)
    tracked_records["snapshot_ids"].append(snapshot_id)

    bad_result = IngestionResult(
        run_id=run_id,
        snapshot_id=snapshot_id,
        status=RUN_STATUS_PARTIAL,
        files=_build_files(
            source,
            snapshot_id,
            (
                ("customers.csv", FILE_STATUS_UPLOADED, None),
                ("orders.csv", "INVALID_STATUS", "Bad status"),
            ),
        ),
        started_at="2026-12-16T12:20:00+00:00",
        completed_at="2026-12-16T12:20:02+00:00",
        error=None,
    )

    with pytest.raises(AuditRepositoryError):
        repository.record_ingestion_run(result=bad_result, source=source)

    assert repository.get_ingestion_run(run_id) is None
    assert repository.get_snapshot(snapshot_id) is None


def test_repeated_successful_run_verifies_immutable_snapshot_and_rejects_conflict(
    repository: AuditRepository,
    tracked_records: dict[str, list[str]],
) -> None:
    run_id_1 = str(uuid4())
    run_id_2 = str(uuid4())
    run_id_3 = str(uuid4())
    snapshot_id = _sha256_hex(f"snap-{run_id_1}")
    source = f"integration-audit/{uuid4().hex}"
    tracked_records["run_ids"].extend([run_id_1, run_id_2, run_id_3])
    tracked_records["snapshot_ids"].append(snapshot_id)

    first = IngestionResult(
        run_id=run_id_1,
        snapshot_id=snapshot_id,
        status=RUN_STATUS_SUCCESS,
        files=_build_files(
            source,
            snapshot_id,
            (("customers.csv", FILE_STATUS_UPLOADED, None),),
        ),
        started_at="2026-12-16T12:25:00+00:00",
        completed_at="2026-12-16T12:25:01+00:00",
        error=None,
    )
    second = IngestionResult(
        run_id=run_id_2,
        snapshot_id=snapshot_id,
        status=RUN_STATUS_SUCCESS,
        files=_build_files(
            source,
            snapshot_id,
            (("customers.csv", FILE_STATUS_SKIPPED, None),),
        ),
        started_at="2026-12-16T12:26:00+00:00",
        completed_at="2026-12-16T12:26:01+00:00",
        error=None,
    )

    repository.record_ingestion_run(result=first, source=source)
    repository.record_ingestion_run(result=second, source=source)

    assert repository.get_ingestion_run(run_id_2) is not None

    conflicting = IngestionResult(
        run_id=run_id_3,
        snapshot_id=snapshot_id,
        status=RUN_STATUS_SUCCESS,
        files=_build_files(
            source,
            snapshot_id,
            (
                ("customers.csv", FILE_STATUS_SKIPPED, None),
                ("orders.csv", FILE_STATUS_SKIPPED, None),
            ),
        ),
        started_at="2026-12-16T12:27:00+00:00",
        completed_at="2026-12-16T12:27:01+00:00",
        error=None,
    )

    with pytest.raises(SnapshotAuditConflictError, match="file_count"):
        repository.record_ingestion_run(result=conflicting, source=source)

    assert repository.get_ingestion_run(run_id_3) is None


def test_retrieve_unknown_run_id_returns_none(repository: AuditRepository) -> None:
    assert repository.get_ingestion_run(str(uuid4())) is None


def test_duplicate_filename_in_same_run_raises_audit_error_and_rolls_back(
    repository: AuditRepository,
    tracked_records: dict[str, list[str]],
) -> None:
    run_id = str(uuid4())
    snapshot_id = _sha256_hex(f"snap-{run_id}")
    source = f"integration-audit/{uuid4().hex}"
    tracked_records["run_ids"].append(run_id)
    tracked_records["snapshot_ids"].append(snapshot_id)

    duplicate_files = _build_files(
        source,
        snapshot_id,
        (
            ("customers.csv", FILE_STATUS_UPLOADED, None),
            ("customers.csv", FILE_STATUS_UPLOADED, None),
        ),
    )
    result = IngestionResult(
        run_id=run_id,
        snapshot_id=snapshot_id,
        status=RUN_STATUS_SUCCESS,
        files=duplicate_files,
        started_at="2026-12-16T12:30:00+00:00",
        completed_at="2026-12-16T12:30:02+00:00",
        error=None,
    )

    with pytest.raises(
        AuditRepositoryError, match="ingestion_run_files_pkey"
    ) as exc_info:
        repository.record_ingestion_run(result=result, source=source)

    assert not isinstance(exc_info.value, DuplicateRunError)
    assert repository.get_ingestion_run(run_id) is None
    assert repository.get_snapshot(snapshot_id) is None
