import hashlib
import os
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlparse
from uuid import uuid4

import pytest

from ecommerce_platform.config import S3Config
from ecommerce_platform.storage.s3_client import S3StorageClient, S3StorageError

pytestmark = pytest.mark.integration

LOCAL_HOSTS = {"localhost", "127.0.0.1", "localstack"}


@pytest.fixture(scope="module")
def s3_config() -> S3Config:
    """Load S3Config and verify it targets LocalStack, never real AWS."""

    endpoint_url = os.getenv("S3_ENDPOINT_URL", "").strip()

    if not endpoint_url:
        pytest.skip(
            "S3_ENDPOINT_URL is not set; skipping LocalStack integration tests."
        )

    config = S3Config.from_env()

    parsed = urlparse(config.endpoint_url)
    if parsed.hostname not in LOCAL_HOSTS:
        pytest.fail(
            f"Refusing to run integration tests against non-local endpoint: "
            f"{config.endpoint_url!r}"
        )

    return config


@pytest.fixture(scope="module")
def storage(s3_config: S3Config) -> S3StorageClient:
    """Return a real S3StorageClient connected to LocalStack."""
    return S3StorageClient(config=s3_config)


@pytest.fixture()
def test_prefix(
    s3_config: S3Config,
    storage: S3StorageClient,
) -> Iterator[str]:
    """Provide an isolated S3 key prefix and delete all objects under it on teardown."""
    prefix = f"integration-tests/{uuid4().hex}/"

    try:
        yield prefix
    finally:
        keys = storage.list_objects(s3_config.bucket_bronze, prefix=prefix)
        if keys:
            storage._client.delete_objects(
                Bucket=s3_config.bucket_bronze,
                Delete={"Objects": [{"Key": key} for key in keys]},
            )


def test_upload_file_and_object_exists(
    s3_config: S3Config,
    storage: S3StorageClient,
    test_prefix: str,
    tmp_path: Path,
) -> None:
    source = tmp_path / "orders.csv"
    source.write_text("order_id,amount\n1,49.90\n", encoding="utf-8")
    key = f"{test_prefix}orders.csv"

    storage.upload_file(source, s3_config.bucket_bronze, key)

    assert storage.object_exists(s3_config.bucket_bronze, key) is True


def test_download_file_recovers_identical_content(
    s3_config: S3Config,
    storage: S3StorageClient,
    test_prefix: str,
    tmp_path: Path,
) -> None:
    original_content = "order_id,customer,total\n101,alice,120.50\n102,bob,89.00\n"
    source = tmp_path / "source.csv"
    source.write_text(original_content, encoding="utf-8")
    destination = tmp_path / "downloaded" / "copy.csv"
    key = f"{test_prefix}roundtrip/source.csv"

    storage.upload_file(source, s3_config.bucket_bronze, key)
    storage.download_file(s3_config.bucket_bronze, key, destination)

    assert destination.is_file()
    assert destination.read_bytes() == source.read_bytes()
    assert destination.read_text(encoding="utf-8") == original_content


def test_list_objects_and_filter_by_prefix(
    s3_config: S3Config,
    storage: S3StorageClient,
    test_prefix: str,
    tmp_path: Path,
) -> None:
    sample = tmp_path / "sample.txt"
    sample.write_text("payload", encoding="utf-8")

    order_keys = [
        f"{test_prefix}orders/2026-01.csv",
        f"{test_prefix}orders/2026-02.csv",
    ]
    customer_key = f"{test_prefix}customer/active.csv"
    all_keys = [*order_keys, customer_key]

    for key in all_keys:
        storage.upload_file(sample, s3_config.bucket_bronze, key)

    listed_all = storage.list_objects(s3_config.bucket_bronze, prefix=test_prefix)
    listed_orders = storage.list_objects(
        s3_config.bucket_bronze, prefix=f"{test_prefix}orders/"
    )

    assert sorted(listed_all) == sorted(all_keys)
    assert sorted(listed_orders) == sorted(order_keys)


def test_object_exists_returns_false_for_missing_object(
    s3_config: S3Config, storage: S3StorageClient, test_prefix: str
) -> None:
    missing_key = f"{test_prefix}does-not-exist.parquet"

    assert storage.object_exists(s3_config.bucket_bronze, missing_key) is False


def test_upload_missing_local_file_raises_file_not_found(
    s3_config: S3Config,
    storage: S3StorageClient,
    test_prefix: str,
    tmp_path: Path,
) -> None:
    missing_file = tmp_path / "nonexistent.csv"
    key = f"{test_prefix}should-not-upload.csv"

    with pytest.raises(FileNotFoundError):
        storage.upload_file(missing_file, s3_config.bucket_bronze, key)

    assert storage.object_exists(s3_config.bucket_bronze, key) is False


def test_upload_with_metadata_and_get_object_metadata(
    s3_config: S3Config,
    storage: S3StorageClient,
    test_prefix: str,
    tmp_path: Path,
) -> None:
    payload = b"order_id,amount\n1,49.90\n2,86.00\n"
    source = tmp_path / "orders.csv"
    source.write_bytes(payload)

    expected_sha256 = hashlib.sha256(payload).hexdigest()
    expected_snapshot_id = "test-snapshot-12345"
    key = f"{test_prefix}metadata/orders.csv"

    storage.upload_file(
        source,
        s3_config.bucket_bronze,
        key,
        metadata={
            "sha256": expected_sha256,
            "snapshot-id": expected_snapshot_id,
        },
    )

    meta = storage.get_object_metadata(s3_config.bucket_bronze, key)

    assert meta["ContentLength"] == len(payload)
    assert meta["ETag"]
    assert meta["Metadata"]["sha256"] == expected_sha256
    assert meta["Metadata"]["snapshot-id"] == expected_snapshot_id


def test_get_object_metadata_missing_object_raises_storage_error(
    s3_config: S3Config,
    storage: S3StorageClient,
    test_prefix: str,
) -> None:
    missing_key = f"{test_prefix}metadata/does-not-exists.csv"

    with pytest.raises(S3StorageError):
        storage.get_object_metadata(s3_config.bucket_bronze, missing_key)
