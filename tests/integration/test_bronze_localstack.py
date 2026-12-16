import json
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4
from urllib.parse import urlparse
import os

import pytest

from ecommerce_platform.config import S3Config
from ecommerce_platform.ingestion.bronze import (
    FILE_STATUS_FAILED,
    FILE_STATUS_SKIPPED,
    FILE_STATUS_UPLOADED,
    RUN_STATUS_PARTIAL,
    RUN_STATUS_SUCCESS,
    BronzeIngestionService,
    SnapshotConflictError,
)
from ecommerce_platform.ingestion.manifest import build_manifest, calculate_sha256
from ecommerce_platform.storage.s3_client import S3StorageClient

pytestmark = pytest.mark.integration

EXPECTED_FILES: tuple[str, ...] = ("customers.csv", "orders.csv")

LOCAL_HOSTS = {"localhost", "127.0.0.1", "localstack"}


def _create_dataset(
    base_dir: Path,
    orders_content: str = "order_id,amount\n1,49.90\n2,85.00\n",
) -> None:
    (base_dir / "customers.csv").write_text(
        "customer_id,city\n10,SP\n20,RJ\n",
        encoding="utf-8",
    )
    (base_dir / "orders.csv").write_text(orders_content, encoding="utf-8")


def _cleanup_namespace(
    storage: S3StorageClient,
    bucket: str,
    source: str,
) -> list[str]:
    """List and delete every object under a test source namespace."""
    prefix = f"{source}/"
    keys = storage.list_objects(bucket, prefix=prefix)
    for key in keys:
        storage.delete_object(bucket=bucket, object_key=key)
    return keys


@pytest.fixture(scope="module")
def s3_config() -> S3Config:
    endpoint_url = os.getenv("S3_ENDPOINT_URL", "").strip()

    if not endpoint_url:
        pytest.skip(
            "S3_ENDPOINT_URL is not set; "
            "skipping LocalStack integration tests."
        )

    parsed = urlparse(endpoint_url)

    if (
        parsed.scheme not in {"http", "https"}
        or parsed.hostname not in LOCAL_HOSTS
    ):
        pytest.fail(
            "Refusing to execute integration tests against "
            f"a non-local endpoint: {endpoint_url!r}"
        )

    return S3Config.from_env()


@pytest.fixture(scope="module")
def storage(s3_config: S3Config) -> S3StorageClient:
    return S3StorageClient(config=s3_config)


@pytest.fixture
def test_source(
    s3_config: S3Config,
    storage: S3StorageClient,
) -> Iterator[str]:
    source = f"integration-tests/{uuid4().hex}"
    try:
        yield source
    finally:
        _cleanup_namespace(storage, s3_config.bucket_bronze, source)


def test_first_bronze_ingestion(
    s3_config: S3Config,
    storage: S3StorageClient,
    test_source: str,
    tmp_path: Path,
) -> None:
    source_dir = tmp_path / "source"
    download_dir = tmp_path / "downloads"
    source_dir.mkdir()
    download_dir.mkdir()
    _create_dataset(source_dir)

    service = BronzeIngestionService(
        storage=storage,
        bucket=s3_config.bucket_bronze,
        source=test_source,
    )

    result = service.ingest(source_dir, EXPECTED_FILES)

    assert result.status == RUN_STATUS_SUCCESS
    assert result.error is None
    assert len(result.files) == len(EXPECTED_FILES)
    assert all(file.status == FILE_STATUS_UPLOADED for file in result.files)

    for file_result in result.files:
        local_source = source_dir / file_result.filename
        expected_sha256 = calculate_sha256(local_source)

        metadata = storage.get_object_metadata(
            s3_config.bucket_bronze,
            file_result.object_key,
        )
        assert metadata["ContentLength"] == local_source.stat().st_size
        assert metadata["Metadata"]["sha256"] == expected_sha256
        assert metadata["Metadata"]["snapshot-id"] == result.snapshot_id

        downloaded_csv = download_dir / file_result.filename
        storage.download_file(
            bucket=s3_config.bucket_bronze,
            object_key=file_result.object_key,
            local_path=downloaded_csv,
        )
        assert calculate_sha256(downloaded_csv) == expected_sha256

    snapshot_manifest_key = (
        f"{test_source}/snapshots/{result.snapshot_id}/manifest.json"
    )
    snapshot_manifest_path = download_dir / "manifest.json"
    storage.download_file(
        bucket=s3_config.bucket_bronze,
        object_key=snapshot_manifest_key,
        local_path=snapshot_manifest_path,
    )
    snapshot_manifest = json.loads(snapshot_manifest_path.read_text(encoding="utf-8"))
    assert snapshot_manifest["source"] == test_source
    assert snapshot_manifest["snapshot_id"] == result.snapshot_id
    assert snapshot_manifest["file_count"] == len(EXPECTED_FILES)
    assert [item["filename"] for item in snapshot_manifest["files"]] == sorted(
        EXPECTED_FILES
    )

    run_manifest_key = f"{test_source}/ingestion_runs/{result.run_id}.json"
    run_manifest_path = download_dir / f"{result.run_id}.json"
    storage.download_file(
        bucket=s3_config.bucket_bronze,
        object_key=run_manifest_key,
        local_path=run_manifest_path,
    )
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    assert run_manifest["run_id"] == result.run_id
    assert run_manifest["snapshot_id"] == result.snapshot_id
    assert run_manifest["source"] == test_source
    assert run_manifest["status"] == RUN_STATUS_SUCCESS
    assert run_manifest["error"] is None
    assert len(run_manifest["files"]) == len(EXPECTED_FILES)


def test_repeated_bronze_ingestion(
    s3_config: S3Config,
    storage: S3StorageClient,
    test_source: str,
    tmp_path: Path,
) -> None:
    _create_dataset(tmp_path)
    service = BronzeIngestionService(
        storage=storage, bucket=s3_config.bucket_bronze, source=test_source
    )

    first = service.ingest(tmp_path, EXPECTED_FILES)
    second = service.ingest(tmp_path, EXPECTED_FILES)

    assert first.snapshot_id == second.snapshot_id
    assert first.run_id != second.run_id
    assert second.status == RUN_STATUS_SUCCESS
    assert all(file.status == FILE_STATUS_SKIPPED for file in second.files)

    run_keys = storage.list_objects(
        s3_config.bucket_bronze, prefix=f"{test_source}/ingestion_runs/"
    )
    assert sorted(run_keys) == sorted(
        [
            f"{test_source}/ingestion_runs/{first.run_id}.json",
            f"{test_source}/ingestion_runs/{second.run_id}.json",
        ]
    )


def test_modified_dataset_creates_new_snapshot(
    s3_config: S3Config,
    storage: S3StorageClient,
    test_source: str,
    tmp_path: Path,
) -> None:
    v1_dir = tmp_path / "v1"
    v2_dir = tmp_path / "v2"
    v1_dir.mkdir()
    v2_dir.mkdir()
    _create_dataset(v1_dir, orders_content="order_id,amount\n1,49.90\n")
    _create_dataset(v2_dir, orders_content="order_id,amount\n1,99.90\n")

    service = BronzeIngestionService(
        storage=storage,
        bucket=s3_config.bucket_bronze,
        source=test_source,
    )

    first = service.ingest(v1_dir, EXPECTED_FILES)
    second = service.ingest(v2_dir, EXPECTED_FILES)

    assert first.snapshot_id != second.snapshot_id
    assert first.status == RUN_STATUS_SUCCESS
    assert second.status == RUN_STATUS_SUCCESS

    assert storage.object_exists(
        s3_config.bucket_bronze,
        f"{test_source}/snapshots/{first.snapshot_id}/manifest.json",
    )
    assert storage.object_exists(
        s3_config.bucket_bronze,
        f"{test_source}/snapshots/{second.snapshot_id}/manifest.json",
    )

    v1_orders_download = tmp_path / "v1_orders_downloaded.csv"
    storage.download_file(
        bucket=s3_config.bucket_bronze,
        object_key=f"{test_source}/snapshots/{first.snapshot_id}/data/orders.csv",
        local_path=v1_orders_download,
    )
    assert v1_orders_download.read_bytes() == (v1_dir / "orders.csv").read_bytes()


def test_corrupted_existing_object_raises_conflict(
    s3_config: S3Config,
    storage: S3StorageClient,
    test_source: str,
    tmp_path: Path,
) -> None:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    _create_dataset(source_dir)

    manifest = build_manifest(
        source_dir=source_dir,
        expected_files=EXPECTED_FILES,
        source=test_source,
    )
    target_file = manifest.files[0]
    target_key = (
        f"{test_source}/snapshots/{manifest.snapshot_id}/data/{target_file.filename}"
    )

    corrupted_bytes = b"X" * target_file.size_bytes
    corrupted_file = tmp_path / "corrupted.csv"
    corrupted_file.write_bytes(corrupted_bytes)
    storage.upload_file(
        local_path=corrupted_file,
        bucket=s3_config.bucket_bronze,
        object_key=target_key,
        metadata={"sha256": target_file.sha256, "snapshot-id": manifest.snapshot_id},
    )

    service = BronzeIngestionService(
        storage=storage,
        bucket=s3_config.bucket_bronze,
        source=test_source,
    )

    with pytest.raises(SnapshotConflictError, match="content checksum mismatch"):
        service.ingest(source_dir, EXPECTED_FILES)

    verify_download = tmp_path / "verify_not_overwritten.csv"
    storage.download_file(
        bucket=s3_config.bucket_bronze,
        object_key=target_key,
        local_path=verify_download,
    )
    assert verify_download.read_bytes() == corrupted_bytes

    assert not storage.object_exists(
        s3_config.bucket_bronze,
        f"{test_source}/snapshots/{manifest.snapshot_id}/manifest.json",
    )

    run_keys = storage.list_objects(
        s3_config.bucket_bronze,
        prefix=f"{test_source}/ingestion_runs/",
    )
    assert len(run_keys) == 1

    run_manifest_path = tmp_path / "conflict_run.json"
    storage.download_file(
        bucket=s3_config.bucket_bronze,
        object_key=run_keys[0],
        local_path=run_manifest_path,
    )
    run_payload = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    assert run_payload["status"] == RUN_STATUS_PARTIAL
    assert run_payload["error"] is not None
    assert "content checksum mismatch" in run_payload["error"]
    recorded_statuses = {
        item["filename"]: item["status"] for item in run_payload["files"]
    }
    assert recorded_statuses == {
        "customers.csv": FILE_STATUS_FAILED,
        "orders.csv": FILE_STATUS_UPLOADED,
    }


def test_bronze_test_cleanup(
    s3_config: S3Config,
    storage: S3StorageClient,
    tmp_path: Path,
) -> None:
    _create_dataset(tmp_path)
    cleanup_source = f"integration-tests/{uuid4().hex}"
    service = BronzeIngestionService(
        storage=storage, bucket=s3_config.bucket_bronze, source=cleanup_source
    )

    try:
        result = service.ingest(tmp_path, EXPECTED_FILES)
        assert result.status == RUN_STATUS_SUCCESS

        created_keys = storage.list_objects(
            s3_config.bucket_bronze,
            prefix=f"{cleanup_source}/",
        )

        assert len(created_keys) == 4

        deleted_keys = _cleanup_namespace(
            storage,
            s3_config.bucket_bronze,
            cleanup_source,
        )
        assert set(deleted_keys) == set(created_keys)

        remaining_keys = storage.list_objects(
            s3_config.bucket_bronze,
            prefix=f"{cleanup_source}/",
        )
        assert remaining_keys == []
    finally:
        _cleanup_namespace(storage, s3_config.bucket_bronze, cleanup_source)
