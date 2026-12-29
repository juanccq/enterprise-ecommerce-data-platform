import logging
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import psycopg
from psycopg.rows import dict_row

from ecommerce_platform.ingestion.bronze import (
    FILE_STATUS_SKIPPED,
    FILE_STATUS_UPLOADED,
    RUN_STATUS_SUCCESS,
    FileIngestionResult,
    IngestionResult,
)
from ecommerce_platform.ingestion.manifest import CHECKSUM_ALGORITHM

logger = logging.getLogger(__name__)

ConnectionFactory = Callable[[], AbstractContextManager[Any]]


class AuditRepositoryError(Exception):
    """Base exception for PostgreSQL audit persistence failures."""


class DuplicateRunError(AuditRepositoryError):
    """Raised when attempting to record an ingestion run with an existing run_id."""


class SnapshotAuditConflictError(AuditRepositoryError):
    """Raised when an existing published snapshot conflicts with expected metadata."""


@dataclass(frozen=True)
class SnapshotAuditRecord:
    snapshot_id: str
    source: str
    manifest_key: str
    file_count: int
    total_size_bytes: int
    checksum_algorithm: str = CHECKSUM_ALGORITHM
    published_at: str | None = None


@dataclass(frozen=True)
class IngestionRunRecord:
    run_id: str
    source: str
    snapshot_id: str
    status: str
    started_at: str
    completed_at: str
    expected_file_count: int
    uploaded_file_count: int
    skipped_file_count: int
    failed_file_count: int
    error: str | None
    files: tuple[FileIngestionResult, ...]
    recorded_at: str | None = None


def _to_iso_utc(value: Any) -> str:
    """Normalize a datetime or ISO string from PostgreSQL to a UTC ISO-8601 string."""
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC).isoformat()
        return value.astimezone(UTC).isoformat()
    return str(value)


class AuditRepository:
    """PostgreSQL persistence layer for Bronze ingestion audit records."""

    def __init__(
        self,
        dsn: str | None = None,
        connection_factory: ConnectionFactory | None = None,
    ) -> None:
        if connection_factory is None and (dsn is None or not dsn.strip()):
            raise ValueError(
                "Either a non-empty 'dsn' or a 'connection_factory' must be provided."
            )
        self._dsn = dsn
        self._connection_factory = connection_factory

    def _connect(self) -> AbstractContextManager[Any]:
        if self._connection_factory is not None:
            return self._connection_factory()
        assert self._dsn is not None
        return psycopg.connect(self._dsn, row_factory=dict_row)

    def register_snapshot(self, snapshot: SnapshotAuditRecord) -> None:
        """Register an immutable published snapshot or verify an existing record."""
        try:
            with self._connect() as conn, conn.transaction(), conn.cursor() as cur:
                self._register_snapshot_with_cursor(cur, snapshot)
        except SnapshotAuditConflictError:
            raise
        except psycopg.Error as exc:
            logger.error(
                "Failed to register snapshot_id=%s in PostgreSQL: %s",
                snapshot.snapshot_id,
                exc,
            )
            raise AuditRepositoryError(
                f"Failed to register snapshot '{snapshot.snapshot_id}': {exc}"
            ) from exc

    def record_ingestion_run(
        self,
        result: IngestionResult,
        source: str,
        manifest_key: str | None = None,
        checksum_algorithm: str = CHECKSUM_ALGORITHM,
    ) -> None:
        """Atomically record a run, its file outcomes, and (if SUCCESS) its snapshot."""
        expected_file_count = len(result.files)
        uploaded_file_count = sum(
            1 for item in result.files if item.status == FILE_STATUS_UPLOADED
        )
        skipped_file_count = sum(
            1 for item in result.files if item.status == FILE_STATUS_SKIPPED
        )
        failed_file_count = sum(
            1
            for item in result.files
            if item.status not in {FILE_STATUS_UPLOADED, FILE_STATUS_SKIPPED}
        )

        resolved_manifest_key = (
            manifest_key
            if manifest_key is not None
            else f"{source}/snapshots/{result.snapshot_id}/manifest.json"
        )

        try:
            with self._connect() as conn, conn.transaction(), conn.cursor() as cur:
                if result.status == RUN_STATUS_SUCCESS:
                    snapshot = SnapshotAuditRecord(
                        snapshot_id=result.snapshot_id,
                        source=source,
                        manifest_key=resolved_manifest_key,
                        file_count=expected_file_count,
                        total_size_bytes=sum(item.size_bytes for item in result.files),
                        checksum_algorithm=checksum_algorithm,
                    )
                    self._register_snapshot_with_cursor(cur, snapshot)

                cur.execute(
                    """
                    INSERT INTO ingestion_runs (
                        run_id,
                        source,
                        snapshot_id,
                        status,
                        started_at,
                        completed_at,
                        expected_file_count,
                        uploaded_file_count,
                        skipped_file_count,
                        failed_file_count,
                        error
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        result.run_id,
                        source,
                        result.snapshot_id,
                        result.status,
                        result.started_at,
                        result.completed_at,
                        expected_file_count,
                        uploaded_file_count,
                        skipped_file_count,
                        failed_file_count,
                        result.error,
                    ),
                )

                for file_result in result.files:
                    cur.execute(
                        """
                        INSERT INTO ingestion_run_files (
                            run_id,
                            filename,
                            object_key,
                            status,
                            sha256,
                            size_bytes,
                            error
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s)
                        """,
                        (
                            result.run_id,
                            file_result.filename,
                            file_result.object_key,
                            file_result.status,
                            file_result.sha256,
                            file_result.size_bytes,
                            file_result.error,
                        ),
                    )
        except SnapshotAuditConflictError:
            raise
        except psycopg.errors.UniqueViolation as exc:
            constraint_name = exc.diag.constraint_name
            if constraint_name == "ingestion_runs_pkey":
                logger.error(
                    "Duplicate audit record for run_id=%s (constraint=%s): %s",
                    result.run_id,
                    constraint_name,
                    exc,
                )
                raise DuplicateRunError(
                    f"Ingestion run '{result.run_id}' already exists in audit database."
                ) from exc

            logger.error(
                "Unique constraint violation while recording run_id=%s (constraint=%s): %s",
                result.run_id,
                constraint_name,
                exc,
            )
            raise AuditRepositoryError(
                f"Unique constraint violation while recording ingestion run "
                f"'{result.run_id}': {constraint_name}"
            ) from exc
        except psycopg.Error as exc:
            logger.error(
                "Failed to record ingestion run_id=%s in PostgreSQL: %s",
                result.run_id,
                exc,
            )
            raise AuditRepositoryError(
                f"Failed to record ingestion run '{result.run_id}': {exc}"
            ) from exc

    def get_ingestion_run(self, run_id: str) -> IngestionRunRecord | None:
        """Retrieve an ingestion run and its file outcomes by run_id, or None."""
        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        run_id,
                        source,
                        snapshot_id,
                        status,
                        started_at,
                        completed_at,
                        expected_file_count,
                        uploaded_file_count,
                        skipped_file_count,
                        failed_file_count,
                        error,
                        recorded_at
                    FROM ingestion_runs
                    WHERE run_id = %s
                    """,
                    (run_id,),
                )
                run_row = cur.fetchone()
                if run_row is None:
                    return None

                cur.execute(
                    """
                    SELECT
                        filename,
                        object_key,
                        status,
                        sha256,
                        size_bytes,
                        error
                    FROM ingestion_run_files
                    WHERE run_id = %s
                    ORDER BY filename ASC
                    """,
                    (run_id,),
                )
                file_rows = cur.fetchall()
        except psycopg.Error as exc:
            logger.error(
                "Failed to retrieve ingestion run_id=%s from PostgreSQL: %s",
                run_id,
                exc,
            )
            raise AuditRepositoryError(
                f"Failed to retrieve ingestion run '{run_id}': {exc}"
            ) from exc

        files = tuple(
            FileIngestionResult(
                filename=row["filename"],
                object_key=row["object_key"],
                status=row["status"],
                sha256=row["sha256"],
                size_bytes=row["size_bytes"],
                error=row["error"],
            )
            for row in file_rows
        )

        return IngestionRunRecord(
            run_id=str(run_row["run_id"]),
            source=run_row["source"],
            snapshot_id=run_row["snapshot_id"],
            status=run_row["status"],
            started_at=_to_iso_utc(run_row["started_at"]),
            completed_at=_to_iso_utc(run_row["completed_at"]),
            expected_file_count=run_row["expected_file_count"],
            uploaded_file_count=run_row["uploaded_file_count"],
            skipped_file_count=run_row["skipped_file_count"],
            failed_file_count=run_row["failed_file_count"],
            error=run_row["error"],
            files=files,
            recorded_at=(
                _to_iso_utc(run_row["recorded_at"])
                if run_row.get("recorded_at") is not None
                else None
            ),
        )

    def get_snapshot(self, snapshot_id: str) -> SnapshotAuditRecord | None:
        """Retrieve a published snapshot record by snapshot_id, or None."""
        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        snapshot_id,
                        source,
                        manifest_key,
                        file_count,
                        total_size_bytes,
                        checksum_algorithm,
                        published_at
                    FROM dataset_snapshots
                    WHERE snapshot_id = %s
                    """,
                    (snapshot_id,),
                )
                row = cur.fetchone()
        except psycopg.Error as exc:
            logger.error(
                "Failed to retrieve snapshot_id=%s from PostgreSQL: %s",
                snapshot_id,
                exc,
            )
            raise AuditRepositoryError(
                f"Failed to retrieve snapshot '{snapshot_id}': {exc}"
            ) from exc

        if row is None:
            return None

        return SnapshotAuditRecord(
            snapshot_id=row["snapshot_id"],
            source=row["source"],
            manifest_key=row["manifest_key"],
            file_count=row["file_count"],
            total_size_bytes=row["total_size_bytes"],
            checksum_algorithm=row["checksum_algorithm"],
            published_at=(
                _to_iso_utc(row["published_at"])
                if row.get("published_at") is not None
                else None
            ),
        )

    def _register_snapshot_with_cursor(
        self,
        cur: Any,
        snapshot: SnapshotAuditRecord,
    ) -> None:
        """Insert a snapshot immutably; if it exists, verify all fields match."""
        cur.execute(
            """
            INSERT INTO dataset_snapshots (
                snapshot_id,
                source,
                manifest_key,
                file_count,
                total_size_bytes,
                checksum_algorithm
            )
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (snapshot_id) DO NOTHING
            RETURNING snapshot_id
            """,
            (
                snapshot.snapshot_id,
                snapshot.source,
                snapshot.manifest_key,
                snapshot.file_count,
                snapshot.total_size_bytes,
                snapshot.checksum_algorithm,
            ),
        )
        inserted = cur.fetchone()
        if inserted is not None:
            return

        cur.execute(
            """
            SELECT
                snapshot_id,
                source,
                manifest_key,
                file_count,
                total_size_bytes,
                checksum_algorithm
            FROM dataset_snapshots
            WHERE snapshot_id = %s
            """,
            (snapshot.snapshot_id,),
        )
        existing = cur.fetchone()
        if existing is None:
            raise AuditRepositoryError(
                f"Snapshot '{snapshot.snapshot_id}' conflicted on insert "
                "but could not be read back"
            )

        expected_fields = {
            "source": snapshot.source,
            "manifest_key": snapshot.manifest_key,
            "file_count": snapshot.file_count,
            "total_size_bytes": snapshot.total_size_bytes,
            "checksum_algorithm": snapshot.checksum_algorithm,
        }
        mismatches = [
            f"{field}: expected {expected!r}, found {existing[field]!r}"
            for field, expected in expected_fields.items()
            if existing[field] != expected
        ]
        if mismatches:
            raise SnapshotAuditConflictError(
                f"Existing snapshot '{snapshot.snapshot_id}' does not match "
                f"expected metadata ({'; '.join(mismatches)})."
            )
