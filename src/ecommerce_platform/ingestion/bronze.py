import hashlib
import json
import logging
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from ecommerce_platform.ingestion.manifest import (
    DatasetManifest,
    SourceFile,
    build_manifest,
    calculate_sha256,
)
from ecommerce_platform.storage.s3_client import S3StorageClient, S3StorageError

logger = logging.getLogger(__name__)

FILE_STATUS_UPLOADED = "UPLOADED"
FILE_STATUS_SKIPPED = "SKIPPED"
FILE_STATUS_FAILED = "FAILED"

RUN_STATUS_SUCCESS = "SUCCESS"
RUN_STATUS_PARTIAL = "PARTIAL"
RUN_STATUS_FAILED = "FAILED"


class BronzeIngestionError(Exception):
    """Base exception for Bronze ingestion failures."""


class SnapshotConflictError(BronzeIngestionError):
    """Raised when an existing S3 object violates snapshot immutability."""


class IntegrityVerificationError(BronzeIngestionError):
    """Raised when an newly uploaded S3 object fails byte-level SHA-256 verification."""


@dataclass(frozen=True)
class FileIngestionResult:
    filename: str
    object_key: str
    status: str
    sha256: str
    size_bytes: int
    error: str | None = None


@dataclass(frozen=True)
class IngestionResult:
    run_id: str
    snapshot_id: str
    status: str
    files: tuple[FileIngestionResult, ...]
    started_at: str
    completed_at: str
    error: str | None = None


class RunManifestPublicationError(Exception):
    """Raised when publishing the S3 run manifest fails after IngestionResult is built."""

    def __init__(
        self,
        message: str,
        result: IngestionResult,
        cause: Exception,
    ) -> None:
        super().__init__(message)
        self.result = result
        self.cause = cause


def _build_run_error_summary(
    file_results: tuple[FileIngestionResult, ...],
) -> str | None:
    """Build a concise run-level error summary when one or more files fail."""
    failed_files = [item for item in file_results if item.status == FILE_STATUS_FAILED]
    if not failed_files:
        return None

    total = len(file_results)
    if len(failed_files) == 1:
        failed = failed_files[0]
        return (
            f"1 of {total} files failed ingestion ({failed.filename}: {failed.error})."
        )

    failed_names = ", ".join(item.filename for item in failed_files)
    return (
        f"{len(failed_files)} of {total} files failed ingestion "
        f"({failed_names}). See file results for details."
    )


class BronzeIngestionService:
    """Ingest validated raw datasets into the S3 Bronze layer."""

    def __init__(
        self,
        storage: S3StorageClient,
        bucket: str,
        source: str = "olist",
    ) -> None:
        self._storage = storage
        self._bucket = bucket
        self._source = source

    def ingest(
        self,
        source_dir: Path,
        expected_files: tuple[str, ...],
    ) -> IngestionResult:
        """Execute an idempotent, verified Bronze ingestion run."""
        run_id = str(uuid4())
        started_at = datetime.now(UTC).isoformat()

        manifest = build_manifest(
            source_dir=source_dir, expected_files=expected_files, source=self._source
        )

        logger.info(
            "Starting Bronze ingestion run_id=%s snapshot_id=%s source=%s files=%d",
            run_id,
            manifest.snapshot_id,
            self._source,
            manifest.file_count,
        )

        file_results: list[FileIngestionResult] = []
        conflict_error: SnapshotConflictError | None = None

        for source_file in manifest.files:
            object_key = self._data_object_key(
                manifest.snapshot_id,
                source_file.filename,
            )
            local_path = source_dir / source_file.filename

            try:
                status = self._ingest_single_file(
                    local_path=local_path,
                    source_file=source_file,
                    snapshot_id=manifest.snapshot_id,
                    object_key=object_key,
                )
                file_results.append(
                    FileIngestionResult(
                        filename=source_file.filename,
                        object_key=object_key,
                        status=status,
                        sha256=source_file.sha256,
                        size_bytes=source_file.size_bytes,
                    )
                )
            except SnapshotConflictError as exc:
                logger.error(
                    "Snapshot immutability conflict for '%s': %s",
                    object_key,
                    exc,
                )
                file_results.append(
                    FileIngestionResult(
                        filename=source_file.filename,
                        object_key=object_key,
                        status=FILE_STATUS_FAILED,
                        sha256=source_file.sha256,
                        size_bytes=source_file.size_bytes,
                        error=str(exc),
                    )
                )
                if conflict_error is None:
                    conflict_error = exc
            except (S3StorageError, IntegrityVerificationError) as exc:
                logger.error(
                    "Failed to ingest '%s' to 's3://%s/%s': %s",
                    source_file.filename,
                    self._bucket,
                    object_key,
                    exc,
                )
                file_results.append(
                    FileIngestionResult(
                        filename=source_file.filename,
                        object_key=object_key,
                        status=FILE_STATUS_FAILED,
                        sha256=source_file.sha256,
                        size_bytes=source_file.size_bytes,
                        error=str(exc),
                    )
                )

        results_tuple = tuple(file_results)
        succeeded_statuses = {FILE_STATUS_UPLOADED, FILE_STATUS_SKIPPED}
        all_succeeded = all(item.status in succeeded_statuses for item in results_tuple)
        any_succeeded = any(item.status in succeeded_statuses for item in results_tuple)

        run_error = _build_run_error_summary(results_tuple)

        if all_succeeded:
            try:
                self._publish_snapshot_manifest(manifest)
                execution_status = RUN_STATUS_SUCCESS
            except (SnapshotConflictError, S3StorageError) as exc:
                execution_status = RUN_STATUS_FAILED
                run_error = str(exc)
                logger.error(
                    "Snapshot manifest publication failed for snapshot_id=%s: %s",
                    manifest.snapshot_id,
                    exc,
                )
        elif any_succeeded:
            execution_status = RUN_STATUS_PARTIAL
        else:
            execution_status = RUN_STATUS_FAILED

        completed_at = datetime.now(UTC).isoformat()
        ingestion_result = IngestionResult(
            run_id=run_id,
            snapshot_id=manifest.snapshot_id,
            status=execution_status,
            files=results_tuple,
            started_at=started_at,
            completed_at=completed_at,
            error=run_error,
        )

        self._publish_run_manifest(ingestion_result)

        logger.info(
            "Completed Bronze ingestion run_id=%s snapshot_id=%s status=%s",
            run_id,
            manifest.snapshot_id,
            execution_status,
        )
        return ingestion_result

    def _ingest_single_file(
        self,
        local_path: Path,
        source_file: SourceFile,
        snapshot_id: str,
        object_key: str,
    ) -> str:
        """Verify existing object for idempotency or upload and verify a new object."""
        if self._storage.object_exists(self._bucket, object_key):
            self._verify_existing_object(
                object_key=object_key,
                source_file=source_file,
                snapshot_id=snapshot_id,
            )
            logger.info(
                "Skipping already verified object 's3://%s/%s'",
                self._bucket,
                object_key,
            )
            return FILE_STATUS_SKIPPED

        self._storage.upload_file(
            local_path=local_path,
            bucket=self._bucket,
            object_key=object_key,
            metadata={"sha256": source_file.sha256, "snapshot-id": snapshot_id},
        )

        try:
            self._verify_uploaded_object(
                object_key=object_key,
                source_file=source_file,
                snapshot_id=snapshot_id,
            )
        except IntegrityVerificationError:
            try:
                self._storage.delete_object(
                    bucket=self._bucket,
                    object_key=object_key,
                )
            except S3StorageError as cleanup_exc:
                logger.error(
                    "Failed to delete corrupted object 's3://%s/%s' during cleanup: %s",
                    self._bucket,
                    object_key,
                    cleanup_exc,
                )
            raise

        return FILE_STATUS_UPLOADED

    def _verify_existing_object(
        self,
        object_key: str,
        source_file: SourceFile,
        snapshot_id: str,
    ) -> None:
        """Verify metadata and actual bytes of an existing object; raise on mismatch"""
        self._verify_stored_object(
            object_key=object_key,
            source_file=source_file,
            snapshot_id=snapshot_id,
            error_cls=SnapshotConflictError,
            context="Existing object",
        )

    def _verify_uploaded_object(
        self,
        object_key: str,
        source_file: SourceFile,
        snapshot_id: str,
    ) -> None:
        """Verify metadata and actual bytes of a newly uploaded object."""
        self._verify_stored_object(
            object_key=object_key,
            source_file=source_file,
            snapshot_id=snapshot_id,
            error_cls=IntegrityVerificationError,
            context="Uploaded object",
        )

    def _verify_stored_object(
        self,
        object_key: str,
        source_file: SourceFile,
        snapshot_id: str,
        error_cls: type[BronzeIngestionError],
        context: str,
    ) -> None:
        """Validate S3 object size, user metadata, and downloaded SHA-256 digest."""
        head = self._storage.get_object_metadata(self._bucket, object_key)

        actual_size = head.get("ContentLength")
        if actual_size != source_file.size_bytes:
            raise error_cls(
                f"{context} 's3://{self._bucket}/{object_key}' size mismatch: "
                f"expected {source_file.size_bytes} bytes, found {actual_size}."
            )

        user_metadata = head.get("Metadata") or {}
        stored_sha256 = user_metadata.get("sha256")
        if stored_sha256 != source_file.sha256:
            raise error_cls(
                f"{context} 's3://{self._bucket}/{object_key}' metadata checksum "
                f"mismatch: expected '{source_file.sha256}', found '{stored_sha256}'"
            )

        stored_snapshot_id = user_metadata.get("snapshot-id")
        if stored_snapshot_id != snapshot_id:
            raise error_cls(
                f"{context} 's3://{self._bucket}/{object_key}' has an incorrect "
                f"snapshot ID: expected '{snapshot_id}', found '{stored_snapshot_id}'."
            )

        actual_sha256 = self._download_and_hash(object_key, source_file.filename)
        if actual_sha256 != source_file.sha256:
            raise error_cls(
                f"{context} 's3://{self._bucket}/{object_key}' failed integrity "
                f"verification (content checksum mismatch): "
                f"expected '{source_file.sha256}' found '{actual_sha256}'"
            )

    def _download_and_hash(self, object_key: str, filename: str) -> str:
        """Download an S3 object to a temporary directory and return its SHA-256."""
        with tempfile.TemporaryDirectory() as temp_dir:
            download_path = Path(temp_dir) / filename
            self._storage.download_file(
                bucket=self._bucket,
                object_key=object_key,
                local_path=download_path,
            )
            return calculate_sha256(download_path)

    def _publish_snapshot_manifest(self, manifest: DatasetManifest) -> None:
        """Publish snapshots/<snapshot_id>/manifest.json as the commit marker."""
        manifest_key = self._snapshot_manifest_key(manifest.snapshot_id)
        payload: dict[str, Any] = {
            "source": manifest.source,
            "snapshot_id": manifest.snapshot_id,
            "file_count": manifest.file_count,
            "total_size_bytes": manifest.total_size_bytes,
            "checksum_algorithm": manifest.checksum_algorithm,
            "files": [asdict(item) for item in manifest.files],
        }
        expected_json = json.dumps(payload, indent=2, sort_keys=True)
        expected_bytes = expected_json.encode("utf-8")
        expected_sha256 = hashlib.sha256(expected_bytes).hexdigest()

        if self._storage.object_exists(self._bucket, manifest_key):
            self._verify_existing_snapshot_manifest(
                manifest_key=manifest_key,
                snapshot_id=manifest.snapshot_id,
                expected_size=len(expected_bytes),
                expected_sha256=expected_sha256,
            )
            logger.info(
                "Snapshot manifest already published at 's3://%s/%s'",
                self._bucket,
                manifest_key,
            )
            return

        self._upload_json_text(
            json_text=expected_json,
            object_key=manifest_key,
            filename="manifest.json",
            metadata={
                "sha256": expected_sha256,
                "snapshot-id": manifest.snapshot_id,
            },
        )

    def _verify_existing_snapshot_manifest(
        self,
        manifest_key: str,
        snapshot_id: str,
        expected_size: int,
        expected_sha256: str,
    ) -> None:
        """Verify metadata and bytes of an already published manifest.json"""
        head = self._storage.get_object_metadata(self._bucket, manifest_key)

        actual_size = head.get("ContentLength")
        if actual_size != expected_size:
            raise SnapshotConflictError(
                f"Existing snapshot manifest 's3://{self._bucket}/{manifest_key}' "
                f"size mismatch: expected {expected_size} bytes, found {actual_size}."
            )

        user_metadata = head.get("Metadata") or {}
        stored_snapshot_id = user_metadata.get("snapshot-id")
        if stored_snapshot_id != snapshot_id:
            raise SnapshotConflictError(
                f"Existing snapshot manifest 's3://{self._bucket}/{manifest_key}' "
                f"snapshot ID mismatch: expected '{snapshot_id}', "
                f"found '{stored_snapshot_id}'."
            )

        stored_sha256 = user_metadata.get("sha256")
        if stored_sha256 != expected_sha256:
            raise SnapshotConflictError(
                f"Existing snapshot manifest 's3://{self._bucket}/{manifest_key}' "
                f"metadata checksum mismatch: expected '{expected_sha256}', "
                f"found '{stored_sha256}'."
            )

        actual_sha256 = self._download_and_hash(manifest_key, "manifest.json")
        if actual_sha256 != expected_sha256:
            raise SnapshotConflictError(
                f"Existing snapshot manifest 's3://{self._bucket}/{manifest_key}' "
                f"content mismatch: expected '{expected_sha256}', "
                f"found '{actual_sha256}'."
            )

    def _publish_run_manifest(self, result: IngestionResult) -> None:
        """Publish ingestion_runs/<run_id>.json with execution tracking details."""
        run_key = self._run_manifest_key(result.run_id)
        payload: dict[str, Any] = {
            "run_id": result.run_id,
            "snapshot_id": result.snapshot_id,
            "source": self._source,
            "status": result.status,
            "started_at": result.started_at,
            "completed_at": result.completed_at,
            "error": result.error,
            "files": [asdict(item) for item in result.files],
        }

        try:
            with tempfile.TemporaryDirectory() as tmp_dir:
                manifest_path = Path(tmp_dir) / f"{result.run_id}.json"
                manifest_path.write_text(
                    json.dumps(payload, indent=2),
                    encoding="utf-8",
                )
                self._storage.upload_file(
                    local_path=manifest_path,
                    bucket=self._bucket,
                    object_key=run_key,
                    metadata={
                        "run-id": result.run_id,
                        "snapshot-id": result.snapshot_id,
                    },
                )
        except S3StorageError as exc:
            logger.error(
                "Failed to publish run manifest 's3://%s/%s' for run_id=%s: %s",
                self._bucket,
                run_key,
                result.run_id,
                exc,
            )
            raise RunManifestPublicationError(
                f"Failed to publish ru manifest 's3://{self._bucket}/{run_key}' "
                f"for run_id={result.run_id}: {exc}",
                result=result,
                cause=exc,
            ) from exc

    def _upload_json_text(
        self,
        json_text: str,
        object_key: str,
        filename: str,
        metadata: dict[str, str] | None = None,
    ) -> None:
        """Write serialized UTF-8 JSON to a temp file and upload it to S3."""
        with tempfile.TemporaryDirectory() as temp_dir:
            json_path = Path(temp_dir) / filename
            json_path.write_text(json_text, encoding="utf-8")
            self._storage.upload_file(
                local_path=json_path,
                bucket=self._bucket,
                object_key=object_key,
                metadata=metadata,
            )

    def _data_object_key(self, snapshot_id: str, filename: str) -> str:
        return f"{self._source}/snapshots/{snapshot_id}/data/{filename}"

    def _snapshot_manifest_key(self, snapshot_id: str) -> str:
        return f"{self._source}/snapshots/{snapshot_id}/manifest.json"

    def _run_manifest_key(self, run_id: str) -> str:
        return f"{self._source}/ingestion_runs/{run_id}.json"

    @staticmethod
    def _aggregate_status(
        results: tuple[FileIngestionResult, ...],
        expected_count: int,
    ) -> str:
        succeeded = sum(
            1
            for item in results
            if item.status in {FILE_STATUS_UPLOADED, FILE_STATUS_SKIPPED}
        )
        if succeeded == expected_count:
            return RUN_STATUS_SUCCESS
        if succeeded == 0:
            return RUN_STATUS_FAILED
        return RUN_STATUS_PARTIAL
