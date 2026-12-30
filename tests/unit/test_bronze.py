import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from ecommerce_platform.ingestion.bronze import (
    FILE_STATUS_FAILED,
    FILE_STATUS_SKIPPED,
    FILE_STATUS_UPLOADED,
    RUN_STATUS_FAILED,
    RUN_STATUS_PARTIAL,
    RUN_STATUS_SUCCESS,
    BronzeIngestionService,
    RunManifestPublicationError,
)
from ecommerce_platform.ingestion.manifest import build_manifest
from ecommerce_platform.storage.s3_client import S3StorageClient, S3StorageError

BUCKET = "olist-ecommerce-bronze"
EXPECTED_FILES: tuple[str, ...] = ("customers.csv", "orders.csv")


def _create_dataset(base_dir: Path, orders_content: str = "id,total\n1,50.0\n") -> None:
    (base_dir / "customers.csv").write_text("id,city\n10,SP\n", encoding="utf-8")
    (base_dir / "orders.csv").write_text(orders_content, encoding="utf-8")


def _make_in_memory_storage() -> tuple[MagicMock, dict[str, dict[str, Any]]]:
    """Create a MagicMock(spec=S3StorageClient) backed by an in-memory object store."""
    store: dict[str, dict[str, Any]] = {}
    mock_storage = MagicMock(spec=S3StorageClient)

    def fake_object_exists(bucket: str, object_key: str) -> bool:
        return object_key in store

    def fake_upload_file(
        local_path: str | Path,
        bucket: str,
        object_key: str,
        metadata: dict[str, str] | None = None,
    ) -> None:
        raw_bytes = Path(local_path).read_bytes()
        store[object_key] = {
            "body": raw_bytes,
            "ContentLength": len(raw_bytes),
            "Metadata": dict(metadata or {}),
            "ETag": '"fake-etag"',
        }

    def fake_download_file(
        bucket: str,
        object_key: str,
        local_path: str | Path,
    ) -> None:
        target = Path(local_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(store[object_key]["body"])

    def fake_get_object_metadata(bucket: str, object_key: str) -> dict[str, Any]:
        obj = store[object_key]
        return {
            "ContentLength": obj["ContentLength"],
            "Metadata": dict(obj["Metadata"]),
            "ETag": obj["ETag"],
        }

    def fake_delete_object(bucket: str, object_key: str) -> None:
        store.pop(object_key, None)

    mock_storage.object_exists.side_effect = fake_object_exists
    mock_storage.upload_file.side_effect = fake_upload_file
    mock_storage.download_file.side_effect = fake_download_file
    mock_storage.get_object_metadata.side_effect = fake_get_object_metadata
    mock_storage.delete_object.side_effect = fake_delete_object
    return mock_storage, store


def test_first_ingestion_uploads_all_files_and_publishes_manifests(
    tmp_path: Path,
) -> None:
    _create_dataset(tmp_path)
    storage, store = _make_in_memory_storage()
    service = BronzeIngestionService(storage=storage, bucket=BUCKET)

    result = service.ingest(tmp_path, EXPECTED_FILES)

    assert result.status == RUN_STATUS_SUCCESS
    assert len(result.files) == 2
    assert all(f.status == FILE_STATUS_UPLOADED for f in result.files)
    assert all(f.error is None for f in result.files)

    manifest_key = f"olist/snapshots/{result.snapshot_id}/manifest.json"
    run_key = f"olist/ingestion_runs/{result.run_id}.json"
    assert manifest_key in store
    assert run_key in store

    for file_result in result.files:
        stored = store[file_result.object_key]
        assert stored["Metadata"]["sha256"] == file_result.sha256
        assert stored["Metadata"]["snapshot-id"] == result.snapshot_id

    run_payload = json.loads(store[run_key]["body"].decode("utf-8"))
    assert run_payload["run_id"] == result.run_id
    assert run_payload["snapshot_id"] == result.snapshot_id
    assert run_payload["status"] == RUN_STATUS_SUCCESS


def test_repeated_ingestion_skips_already_verified_files(tmp_path: Path) -> None:
    _create_dataset(tmp_path)
    storage, store = _make_in_memory_storage()
    service = BronzeIngestionService(storage=storage, bucket=BUCKET)

    first = service.ingest(tmp_path, EXPECTED_FILES)
    storage.upload_file.reset_mock()

    second = service.ingest(tmp_path, EXPECTED_FILES)

    assert second.snapshot_id == first.snapshot_id
    assert second.status == RUN_STATUS_SUCCESS
    assert all(f.status == FILE_STATUS_SKIPPED for f in second.files)

    uploaded_keys = [
        call.kwargs["object_key"] for call in storage.upload_file.call_args_list
    ]
    assert uploaded_keys == [f"olist/ingestion_runs/{second.run_id}.json"]
    assert f"olist/snapshots/{second.snapshot_id}/manifest.json" in store


def test_different_dataset_version_creates_new_snapshot(tmp_path: Path) -> None:
    dir_v1 = tmp_path / "v1"
    dir_v2 = tmp_path / "v2"
    dir_v1.mkdir()
    dir_v2.mkdir()
    _create_dataset(dir_v1, orders_content="id,total\n1,50.0\n")
    _create_dataset(dir_v2, orders_content="id,total\n1,99.0\n")

    storage, store = _make_in_memory_storage()
    service = BronzeIngestionService(storage=storage, bucket=BUCKET)

    res_v1 = service.ingest(dir_v1, EXPECTED_FILES)
    res_v2 = service.ingest(dir_v2, EXPECTED_FILES)

    assert res_v1.snapshot_id != res_v2.snapshot_id
    assert f"olist/snapshots/{res_v1.snapshot_id}/manifest.json" in store
    assert f"olist/snapshots/{res_v2.snapshot_id}/manifest.json" in store


def test_existing_object_with_wrong_metadata_checksum_returns_conflict_result(
    tmp_path: Path,
) -> None:
    _create_dataset(tmp_path)
    manifest = build_manifest(tmp_path, EXPECTED_FILES)
    storage, store = _make_in_memory_storage()

    target_file = manifest.files[0]
    target_key = f"olist/snapshots/{manifest.snapshot_id}/data/{target_file.filename}"
    raw_bytes = (tmp_path / target_file.filename).read_bytes()
    store[target_key] = {
        "body": raw_bytes,
        "ContentLength": len(raw_bytes),
        "Metadata": {"sha256": "0" * 64, "snapshot-id": manifest.snapshot_id},
        "ETag": '"fake"',
    }

    service = BronzeIngestionService(storage=storage, bucket=BUCKET)

    result = service.ingest(tmp_path, EXPECTED_FILES)

    assert result.status == RUN_STATUS_PARTIAL
    assert result.error is not None
    assert "metadata checksum mismatch" in result.error

    failed_file = next(f for f in result.files if f.status == FILE_STATUS_FAILED)
    assert failed_file.error is not None
    assert "metadata checksum mismatch" in failed_file.error

    assert f"olist/snapshots/{result.snapshot_id}/manifest.json" not in store
    assert f"olist/ingestion_runs/{result.run_id}.json" in store

    assert f"olist/snapshots/{manifest.snapshot_id}/manifest.json" not in store


def test_existing_object_with_wrong_content_checksum_returns_conflict_result(
    tmp_path: Path,
) -> None:
    _create_dataset(tmp_path)
    manifest = build_manifest(tmp_path, EXPECTED_FILES)
    storage, store = _make_in_memory_storage()

    target_file = manifest.files[0]
    target_key = f"olist/snapshots/{manifest.snapshot_id}/data/{target_file.filename}"
    corrupted_bytes = b"X" * target_file.size_bytes
    store[target_key] = {
        "body": corrupted_bytes,
        "ContentLength": target_file.size_bytes,
        "Metadata": {
            "sha256": target_file.sha256,
            "snapshot-id": manifest.snapshot_id,
        },
        "ETag": '"fake"',
    }

    service = BronzeIngestionService(storage=storage, bucket=BUCKET)

    result = service.ingest(tmp_path, EXPECTED_FILES)

    assert result.status == RUN_STATUS_PARTIAL
    assert result.error is not None
    assert "content checksum mismatch" in result.error

    failed_file = next(f for f in result.files if f.status == FILE_STATUS_FAILED)
    assert failed_file.error is not None
    assert "content checksum mismatch" in failed_file.error

    assert f"olist/snapshots/{result.snapshot_id}/manifest.json" not in store
    assert f"olist/ingestion_runs/{result.run_id}.json" in store

    assert store[target_key]["body"] == corrupted_bytes
    assert f"olist/snapshots/{manifest.snapshot_id}/manifest.json" not in store


def test_existing_object_with_wrong_size_returns_conflict_result(
    tmp_path: Path,
) -> None:
    _create_dataset(tmp_path)
    manifest = build_manifest(tmp_path, EXPECTED_FILES)
    storage, store = _make_in_memory_storage()

    target_file = manifest.files[0]
    target_key = f"olist/snapshots/{manifest.snapshot_id}/data/{target_file.filename}"
    store[target_key] = {
        "body": b"short",
        "ContentLength": 5,
        "Metadata": {
            "sha256": target_file.sha256,
            "snapshot-id": manifest.snapshot_id,
        },
        "ETag": '"fake"',
    }

    service = BronzeIngestionService(storage=storage, bucket=BUCKET)

    result = service.ingest(tmp_path, EXPECTED_FILES)

    assert result.status == RUN_STATUS_PARTIAL
    assert result.error is not None
    assert "size mismatch" in result.error

    failed_file = next(f for f in result.files if f.status == FILE_STATUS_FAILED)
    assert failed_file.error is not None
    assert "size mismatch" in failed_file.error

    assert f"olist/snapshots/{result.snapshot_id}/manifest.json" not in store
    assert f"olist/ingestion_runs/{result.run_id}.json" in store

    assert f"olist/snapshots/{manifest.snapshot_id}/manifest.json" not in store


def test_upload_failure_records_error_and_skips_snapshot_manifest(
    tmp_path: Path,
) -> None:
    _create_dataset(tmp_path)
    storage, store = _make_in_memory_storage()
    original_upload = storage.upload_file.side_effect

    def flaky_upload(
        local_path: str | Path,
        bucket: str,
        object_key: str,
        metadata: dict[str, str] | None = None,
    ) -> None:
        if object_key.endswith("orders.csv"):
            raise S3StorageError("Simulated network failure")
        original_upload(local_path, bucket, object_key, metadata)

    storage.upload_file.side_effect = flaky_upload
    service = BronzeIngestionService(storage=storage, bucket=BUCKET)

    result = service.ingest(tmp_path, EXPECTED_FILES)

    assert result.status == RUN_STATUS_PARTIAL
    statuses = {f.filename: f.status for f in result.files}
    assert statuses == {
        "customers.csv": FILE_STATUS_UPLOADED,
        "orders.csv": FILE_STATUS_FAILED,
    }
    failed_file = next(f for f in result.files if f.filename == "orders.csv")
    assert failed_file.error is not None
    assert "Simulated network failure" in failed_file.error

    assert f"olist/snapshots/{result.snapshot_id}/manifest.json" not in store
    assert f"olist/ingestion_runs/{result.run_id}.json" in store


def test_integrity_verification_failure_prevents_snapshot_publication(
    tmp_path: Path,
) -> None:
    _create_dataset(tmp_path)
    storage, store = _make_in_memory_storage()

    def corrup_download(
        bucket: str,
        object_key: str,
        local_path: str | Path,
    ) -> None:
        target = Path(local_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"corrupted-during-transfer")

    storage.download_file.side_effect = corrup_download
    service = BronzeIngestionService(storage=storage, bucket=BUCKET)

    result = service.ingest(tmp_path, EXPECTED_FILES)

    assert result.status == RUN_STATUS_FAILED
    assert all(f.status == FILE_STATUS_FAILED for f in result.files)
    assert all(
        f.error is not None and "integrity verification" in f.error
        for f in result.files
    )
    assert f"olist/snapshots/{result.snapshot_id}/manifest.json" not in store
    assert f"olist/ingestion_runs/{result.run_id}.json" in store


def test_every_execution_generates_unique_run_id(tmp_path: Path) -> None:
    _create_dataset(tmp_path)
    storage, store = _make_in_memory_storage()
    service = BronzeIngestionService(storage=storage, bucket=BUCKET)

    run_1 = service.ingest(tmp_path, EXPECTED_FILES)
    run_2 = service.ingest(tmp_path, EXPECTED_FILES)
    run_3 = service.ingest(tmp_path, EXPECTED_FILES)

    run_ids = {run_1.run_id, run_2.run_id, run_3.run_id}
    assert len(run_ids) == 3
    assert run_1.snapshot_id == run_2.snapshot_id == run_3.snapshot_id

    for run_id in run_ids:
        assert f"olist/ingestion_runs/{run_id}.json" in store


def test_integrity_failure_deletes_corrupted_object_and_allows_retry(
    tmp_path: Path,
) -> None:
    _create_dataset(tmp_path)
    storage, store = _make_in_memory_storage()
    real_download = storage.download_file.side_effect

    def corrupt_download(
        bucket: str,
        object_key: str,
        local_path: str | Path,
    ) -> None:
        target = Path(local_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"corrupted-bytes")

    storage.download_file.side_effect = corrupt_download
    service = BronzeIngestionService(storage=storage, bucket=BUCKET)

    first = service.ingest(tmp_path, EXPECTED_FILES)

    assert first.status == RUN_STATUS_FAILED
    for file_result in first.files:
        assert file_result.object_key not in store

    storage.download_file.side_effect = real_download
    second = service.ingest(tmp_path, EXPECTED_FILES)

    assert second.status == RUN_STATUS_SUCCESS
    assert all(f.status == FILE_STATUS_UPLOADED for f in second.files)
    assert f"olist/snapshots/{second.snapshot_id}/manifest.json" in store


def test_existing_object_with_wrong_snapshot_id_returns_conflict_result(
    tmp_path: Path,
) -> None:
    _create_dataset(tmp_path)
    manifest = build_manifest(tmp_path, EXPECTED_FILES)
    storage, store = _make_in_memory_storage()

    target_file = manifest.files[0]
    target_key = f"olist/snapshots/{manifest.snapshot_id}/data/{target_file.filename}"
    raw_bytes = (tmp_path / target_file.filename).read_bytes()
    store[target_key] = {
        "body": raw_bytes,
        "ContentLength": len(raw_bytes),
        "Metadata": {
            "sha256": target_file.sha256,
            "snapshot-id": "wrong-snapshot-id",
        },
        "ETag": '"fake"',
    }

    service = BronzeIngestionService(storage=storage, bucket=BUCKET)

    result = service.ingest(tmp_path, EXPECTED_FILES)

    assert result.status == RUN_STATUS_PARTIAL
    assert result.error is not None
    assert "incorrect snapshot ID" in result.error

    failed_file = next(f for f in result.files if f.status == FILE_STATUS_FAILED)
    assert failed_file.error is not None
    assert "incorrect snapshot ID" in failed_file.error

    assert f"olist/snapshots/{result.snapshot_id}/manifest.json" not in store
    assert f"olist/ingestion_runs/{result.run_id}.json" in store

    assert f"olist/snapshots/{manifest.snapshot_id}/manifest.json" not in store


def test_existing_tampered_snapshot_manifest_returns_conflict_result(
    tmp_path: Path,
) -> None:
    _create_dataset(tmp_path)
    storage, store = _make_in_memory_storage()
    service = BronzeIngestionService(storage=storage, bucket=BUCKET)

    first = service.ingest(tmp_path, EXPECTED_FILES)
    manifest_key = f"olist/snapshots/{first.snapshot_id}/manifest.json"

    original = store[manifest_key]["body"]
    tampered = b"X" + original[1:]
    assert len(tampered) == len(original)
    store[manifest_key]["body"] = tampered

    second = service.ingest(tmp_path, EXPECTED_FILES)

    assert second.status == RUN_STATUS_FAILED
    assert second.error is not None
    assert "content mismatch" in second.error
    assert store[manifest_key]["body"] == tampered

    run_keys = sorted(key for key in store if key.startswith("olist/ingestion_runs/"))
    assert len(run_keys) == 2

    second_run_key = f"olist/ingestion_runs/{second.run_id}.json"
    assert second_run_key in store
    second_run_payload = json.loads(store[second_run_key]["body"].decode("utf-8"))
    assert second_run_payload["status"] == RUN_STATUS_FAILED
    assert "content mismatch" in second_run_payload["error"]


def test_conflict_on_one_file_still_records_all_files_in_run_manifest(
    tmp_path: Path,
) -> None:
    _create_dataset(tmp_path)
    manifest = build_manifest(tmp_path, EXPECTED_FILES)
    storage, store = _make_in_memory_storage()

    target_file = manifest.files[0]
    target_key = f"olist/snapshots/{manifest.snapshot_id}/data/{target_file.filename}"
    store[target_key] = {
        "body": b"short",
        "ContentLength": 5,
        "Metadata": {
            "sha256": target_file.sha256,
            "snapshot-id": manifest.snapshot_id,
        },
        "ETag": '"fake"',
    }

    service = BronzeIngestionService(storage=storage, bucket=BUCKET)

    result = service.ingest(tmp_path, EXPECTED_FILES)

    assert result.status == RUN_STATUS_PARTIAL
    assert result.error is not None

    failed_file = next(f for f in result.files if f.status == FILE_STATUS_FAILED)
    assert failed_file.error is not None

    assert f"olist/snapshots/{result.snapshot_id}/manifest.json" not in store
    assert f"olist/ingestion_runs/{result.run_id}.json" in store

    run_keys = [key for key in store if key.startswith("olist/ingestion_runs/")]
    assert len(run_keys) == 1
    run_payload = json.loads(store[run_keys[0]]["body"].decode("utf-8"))

    assert run_payload["status"] == RUN_STATUS_PARTIAL
    recorded = {item["filename"]: item["status"] for item in run_payload["files"]}
    assert recorded == {
        "customers.csv": FILE_STATUS_FAILED,
        "orders.csv": FILE_STATUS_UPLOADED,
    }


@pytest.mark.parametrize(
    ("corrupt_field", "expected_error_fragment"),
    [
        ("size", "size mismatch"),
        ("sha256", "metadata checksum mismatch"),
        ("snapshot_id", "incorrect snapshot ID"),
    ],
)
def test_uploaded_object_metadata_mismatch_triggers_integrity_failure_and_cleanup(
    tmp_path: Path,
    corrupt_field: str,
    expected_error_fragment: str,
) -> None:
    _create_dataset(tmp_path)
    storage, store = _make_in_memory_storage()
    real_upload = storage.upload_file.side_effect

    def upload_with_bad_metadata(
        local_path: str | Path,
        bucket: str,
        object_key: str,
        metadata: dict[str, str] | None = None,
    ) -> None:
        real_upload(local_path, bucket, object_key, metadata)
        if object_key.endswith("orders.csv"):
            if corrupt_field == "size":
                store[object_key]["ContentLength"] = 1
            elif corrupt_field == "sha256":
                store[object_key]["Metadata"]["sha256"] = "0" * 64
            elif corrupt_field == "snapshot_id":
                store[object_key]["Metadata"]["snapshot-id"] = "wrong-snapshot-id"

    storage.upload_file.side_effect = upload_with_bad_metadata
    service = BronzeIngestionService(storage=storage, bucket=BUCKET)

    result = service.ingest(tmp_path, EXPECTED_FILES)

    assert result.status == RUN_STATUS_PARTIAL
    orders_result = next(f for f in result.files if f.filename == "orders.csv")
    assert orders_result.status == FILE_STATUS_FAILED
    assert orders_result.error is not None
    assert expected_error_fragment in orders_result.error

    assert orders_result.object_key not in store
    storage.delete_object.assert_called_once_with(
        bucket=BUCKET,
        object_key=orders_result.object_key,
    )
    assert f"olist/snapshots/{result.snapshot_id}/manifest.json" not in store


def test_snapshot_manifest_upload_failure_records_failed_run_manifest(
    tmp_path: Path,
) -> None:
    _create_dataset(tmp_path)
    storage, store = _make_in_memory_storage()
    real_upload = storage.upload_file.side_effect

    def fail_on_snapshot_manifest(
        local_path: str | Path,
        bucket: str,
        object_key: str,
        metadata: dict[str, str] | None = None,
    ) -> None:
        if object_key.endswith("/manifest.json"):
            raise S3StorageError("Simulated manifest upload outage")
        real_upload(local_path, bucket, object_key, metadata)

    storage.upload_file.side_effect = fail_on_snapshot_manifest
    service = BronzeIngestionService(storage=storage, bucket=BUCKET)

    result = service.ingest(tmp_path, EXPECTED_FILES)

    assert result.status == RUN_STATUS_FAILED
    assert result.error is not None
    assert "Simulated manifest upload outage" in result.error
    assert all(f.status == FILE_STATUS_UPLOADED for f in result.files)
    assert f"olist/snapshots/{result.snapshot_id}/manifest.json" not in store

    run_key = f"olist/ingestion_runs/{result.run_id}.json"
    assert run_key in store
    run_payload = json.loads(store[run_key]["body"].decode("utf-8"))
    assert run_payload["status"] == RUN_STATUS_FAILED
    assert "Simulated manifest upload outage" in run_payload["error"]


def test_cleanup_failure_preserves_original_integrity_error(tmp_path: Path) -> None:
    _create_dataset(tmp_path)
    storage, store = _make_in_memory_storage()

    def corrupt_download(
        bucket: str,
        object_key: str,
        local_path: str | Path,
    ) -> None:
        target = Path(local_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"corrupted-bytes")

    storage.download_file.side_effect = corrupt_download
    storage.delete_object.side_effect = S3StorageError("Cleanup delete timed out")
    service = BronzeIngestionService(storage=storage, bucket=BUCKET)

    result = service.ingest(tmp_path, EXPECTED_FILES)

    assert result.status == RUN_STATUS_FAILED
    assert storage.delete_object.call_count == len(EXPECTED_FILES)
    for file_result in result.files:
        assert file_result.status == FILE_STATUS_FAILED
        assert file_result.error is not None
        assert "failed integrity verification" in file_result.error
        assert "Cleanup delete timed out" not in file_result.error

    assert f"olist/snapshots/{result.snapshot_id}/manifest.json" not in store
    assert f"olist/ingestion_runs/{result.run_id}.json" in store


def test_single_file_upload_failure_populates_run_error_summary(
    tmp_path: Path,
) -> None:
    _create_dataset(tmp_path)
    storage, store = _make_in_memory_storage()
    real_upload = storage.upload_file.side_effect

    def fail_orders_upload(
        local_path: str | Path,
        bucket: str,
        object_key: str,
        metadata: dict[str, str] | None = None,
    ) -> None:
        if object_key.endswith("orders.csv"):
            raise S3StorageError("Simulated network failure")
        real_upload(local_path, bucket, object_key, metadata)

    storage.upload_file.side_effect = fail_orders_upload
    service = BronzeIngestionService(storage=storage, bucket=BUCKET)

    result = service.ingest(tmp_path, EXPECTED_FILES)

    assert result.status == RUN_STATUS_PARTIAL
    assert result.error is not None
    assert "1 of 2 files failed ingestion" in result.error
    assert "orders.csv" in result.error
    assert "Simulated network failure" in result.error

    run_payload = json.loads(
        store[f"olist/ingestion_runs/{result.run_id}.json"]["body"].decode("utf-8")
    )
    assert run_payload["error"] == result.error


def test_multiple_file_failures_populate_concise_run_error_summary(
    tmp_path: Path,
) -> None:
    _create_dataset(tmp_path)
    storage, _ = _make_in_memory_storage()
    real_upload = storage.upload_file.side_effect

    def fail_all_csv_uploads(
        local_path: str | Path,
        bucket: str,
        object_key: str,
        metadata: dict[str, str] | None = None,
    ) -> None:
        if object_key.endswith(".csv"):
            raise S3StorageError("Simulated network failure")
        real_upload(local_path, bucket, object_key, metadata)

    storage.upload_file.side_effect = fail_all_csv_uploads
    service = BronzeIngestionService(storage=storage, bucket=BUCKET)

    result = service.ingest(tmp_path, EXPECTED_FILES)

    assert result.status == RUN_STATUS_FAILED
    assert result.error is not None
    assert "2 of 2 files failed ingestion" in result.error
    assert "customers.csv" in result.error
    assert "orders.csv" in result.error
    assert all(f.error == "Simulated network failure" for f in result.files)


def test_run_manifest_publication_failure_raises_error_carrying_result(
    tmp_path: Path,
) -> None:
    _create_dataset(tmp_path)
    storage, store = _make_in_memory_storage()
    real_upload = storage.upload_file.side_effect

    def fail_run_manifest_upload(
        local_path: str | Path,
        bucket: str,
        object_key: str,
        metadata: dict[str, str] | None = None,
    ) -> None:
        if "/ingestion_runs/" in object_key:
            raise S3StorageError("Run manifest S3 timeout")
        real_upload(local_path, bucket, object_key, metadata)

    storage.upload_file.side_effect = fail_run_manifest_upload
    service = BronzeIngestionService(storage=storage, bucket=BUCKET)

    with pytest.raises(RunManifestPublicationError) as exc_info:
        service.ingest(tmp_path, EXPECTED_FILES)

    err = exc_info.value
    assert isinstance(err.cause, S3StorageError)
    assert "Run manifest S3 timeout" in str(err.cause)

    assert err.result.status == RUN_STATUS_SUCCESS
    assert err.result.error is None
    assert len(err.result.files) == len(EXPECTED_FILES)
    assert all(f.status == FILE_STATUS_UPLOADED for f in err.result.files)

    assert f"olist/snapshots/{err.result.snapshot_id}/manifest.json" in store
    assert f"olist/ingestion_runs/{err.result.run_id}.json" not in store
