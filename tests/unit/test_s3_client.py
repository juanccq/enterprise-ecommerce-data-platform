import logging
import os
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.parse import urlparse

import pytest
from boto3.exceptions import S3UploadFailedError
from botocore.exceptions import BotoCoreError, ClientError

from ecommerce_platform.config import S3Config
from ecommerce_platform.storage.s3_client import S3StorageClient, S3StorageError

LOGGER_NAME = "ecommerce_platform.storage.s3_client"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "localstack"}


def _make_client_error(code: str, operation_name: str = "S3Operation") -> ClientError:
    return ClientError(
        error_response={"Error": {"Code": code, "Message": f"Simulated {code}"}},
        operation_name=operation_name,
    )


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


@pytest.fixture
def mock_boto_client() -> MagicMock:
    return MagicMock()


@pytest.fixture
def storage(mock_boto_client: MagicMock) -> S3StorageClient:
    return S3StorageClient(client=mock_boto_client)


@pytest.fixture
def sample_config() -> S3Config:
    return S3Config(
        region="us-east-1",
        endpoint_url="http://localhost:4566",
        addressing_style="path",
        bucket_bronze="ecommerce-bronze",
        bucket_silver="ecommerce-silver",
        bucket_gold="ecommerce-gold",
        access_key_id="test-access-key",
        secret_access_key="super-secret-key",
    )


def test_init_with_injected_client(mock_boto_client: MagicMock) -> None:
    with patch("ecommerce_platform.storage.s3_client.boto3.client") as mock_factory:
        client = S3StorageClient(client=mock_boto_client)

    assert client._client is mock_boto_client
    assert client.config is None
    mock_factory.assert_not_called()


def test_init_with_config_builds_boto_client_and_hides_secrets_in_logs(
    sample_config: S3Config,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_boto = MagicMock()
    with (
        caplog.at_level(logging.DEBUG, logger=LOGGER_NAME),
        patch(
            "ecommerce_platform.storage.s3_client.boto3.client", return_value=fake_boto
        ) as mock_factory,
    ):
        client = S3StorageClient(config=sample_config)

    assert client._client is fake_boto
    assert client.config is sample_config

    mock_factory.assert_called_once()
    service_name, kwargs = mock_factory.call_args[0][0], mock_factory.call_args[1]
    assert service_name == "s3"
    assert kwargs["region_name"] == "us-east-1"
    assert kwargs["endpoint_url"] == "http://localhost:4566"
    assert kwargs["aws_access_key_id"] == "test-access-key"
    assert kwargs["aws_secret_access_key"] == "super-secret-key"
    assert kwargs["config"].s3 == {"addressing_style": "path"}

    assert "Building S3 client" in caplog.text
    assert "super-secret-key" not in caplog.text
    assert "test-access-key" not in caplog.text


def test_init_with_config_omits_optional_credentials_and_addressing_when_unset() -> (
    None
):
    minimal_config = S3Config(
        region="us-west-2",
        endpoint_url=None,
        addressing_style=None,
        bucket_bronze="bronze",
        bucket_silver="silver",
        bucket_gold="gold",
    )

    with patch("ecommerce_platform.storage.s3_client.boto3.client") as mock_factory:
        S3StorageClient(config=minimal_config)

    mock_factory.assert_called_once_with(
        "s3", region_name="us-west-2", endpoint_url=None, config=None
    )


def test_upload_file_success(
    storage: S3StorageClient,
    mock_boto_client: MagicMock,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    source_file = tmp_path / "orders.csv"
    source_file.write_text("order_id,amount\n1,99.50\n", encoding="utf-8")

    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        storage.upload_file(source_file, "bronze-bucket", "raw/orders.csv")

    mock_boto_client.upload_file.assert_called_once_with(
        str(source_file), "bronze-bucket", "raw/orders.csv"
    )

    assert any(
        record.levelno == logging.INFO
        and "s3://bronze-bucket/raw/orders.csv" in record.getMessage()
        for record in caplog.records
    )


def test_upload_file_missing_local_file_raises_file_not_found(
    storage: S3StorageClient, mock_boto_client: MagicMock, tmp_path: Path
) -> None:
    missing_file = tmp_path / "does_not_exists.csv"

    with pytest.raises(FileNotFoundError, match="Local file not found"):
        storage.upload_file(missing_file, "bronze-bucket", "raw/missing.csv")

    mock_boto_client.upload_file.assert_not_called()


def test_upload_file_directory_raises_is_a_directory(
    storage: S3StorageClient,
    mock_boto_client: MagicMock,
    tmp_path: Path,
) -> None:
    with pytest.raises(IsADirectoryError, match="Expected a file"):
        storage.upload_file(tmp_path, "bronze-bucket", "raw/dir")

    mock_boto_client.upload_file.assert_not_called()


def test_upload_file_client_error_raises_storage_error(
    storage: S3StorageClient,
    mock_boto_client: MagicMock,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    source_file = tmp_path / "orders.csv"
    source_file.write_text("data", encoding="utf-8")
    original_exc = _make_client_error("AccessDenied", "PutObject")
    mock_boto_client.upload_file.side_effect = original_exc

    with (
        caplog.at_level(logging.ERROR, logger=LOGGER_NAME),
        pytest.raises(S3StorageError, match="AWS error: AccessDenied") as exc_info,
    ):
        storage.upload_file(source_file, "bronze-bucket", "raw/orders.csv")

    assert exc_info.value.__cause__ is original_exc
    assert any(record.levelno == logging.ERROR for record in caplog.records)


def test_download_file_success(
    storage: S3StorageClient,
    mock_boto_client: MagicMock,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    destination = tmp_path / "ordres.csv"

    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        storage.download_file("silver-bucket", "clean/orders.csv", destination)

    mock_boto_client.download_file.assert_called_once_with(
        "silver-bucket", "clean/orders.csv", str(destination)
    )

    assert any(
        record.levelno == logging.INFO
        and "s3://silver-bucket/clean/orders.csv" in record.getMessage()
        for record in caplog.records
    )


def test_download_file_creates_parent_directories(
    storage: S3StorageClient, mock_boto_client: MagicMock, tmp_path: Path
) -> None:
    destination = tmp_path / "nested" / "sub" / "orders.csv"
    assert not destination.parent.exists()

    storage.download_file("silver-bucket", "clean/orders.csv", destination)

    assert destination.parent.is_dir()
    mock_boto_client.download_file.assert_called_once_with(
        "silver-bucket", "clean/orders.csv", str(destination)
    )


def test_download_file_raises_s3_storage_error_on_client_error(
    storage: S3StorageClient,
    mock_boto_client: MagicMock,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    destination = tmp_path / "orders.csv"
    original_exc = _make_client_error("NoSuchKey", "GetObject")
    mock_boto_client.download_file.side_effect = original_exc

    with (
        caplog.at_level(logging.ERROR, logger=LOGGER_NAME),
        pytest.raises(S3StorageError, match="AWS error: NoSuchKey") as exc_info,
    ):
        storage.download_file("silver-bucket", "clean/missing.csv", destination)

    assert exc_info.value.__cause__ is original_exc
    assert any(record.levelno == logging.ERROR for record in caplog.records)


def test_download_file_raises_s3_storage_error_on_botocore_error(
    storage: S3StorageClient,
    mock_boto_client: MagicMock,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    destination = tmp_path / "orders.csv"
    original_exc = BotoCoreError()
    mock_boto_client.download_file.side_effect = original_exc

    with (
        caplog.at_level(logging.ERROR, logger=LOGGER_NAME),
        pytest.raises(
            S3StorageError, match="s3://silver-bucket/clean/orders.csv"
        ) as exc_info,
    ):
        storage.download_file("silver-bucket", "clean/orders.csv", destination)

    assert exc_info.value.__cause__ is original_exc
    assert any(record.levelno == logging.ERROR for record in caplog.records)


def test_list_objects_paginates_across_multiple_pages(
    storage: S3StorageClient,
    mock_boto_client: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    paginator = MagicMock()
    paginator.paginate.return_value = [
        {"Contents": [{"Key": "raw/2026/a.csv"}, {"Key": "raw/2026/b.csv"}]},
        {"Contents": [{"Key": "raw/2026/c.csv"}]},
    ]
    mock_boto_client.get_paginator.return_value = paginator

    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        keys = storage.list_objects("bronze-bucket", prefix="raw/2026/")

    mock_boto_client.get_paginator.assert_called_once_with("list_objects_v2")
    paginator.paginate.assert_called_once_with(
        Bucket="bronze-bucket", Prefix="raw/2026/"
    )
    assert keys == ["raw/2026/a.csv", "raw/2026/b.csv", "raw/2026/c.csv"]
    assert "Listed 3 object(s)" in caplog.text


def test_list_objects_empty_bucket_returns_empty_list(
    storage: S3StorageClient, mock_boto_client: MagicMock
) -> None:
    paginator = MagicMock()
    paginator.paginate.return_value = [{}]
    mock_boto_client.get_paginator.return_value = paginator

    keys = storage.list_objects("bronze-bucket")

    paginator.paginate.assert_called_once_with(Bucket="bronze-bucket", Prefix="")
    assert keys == []


def test_list_objects_client_error_raises_storage_error(
    storage: S3StorageClient,
    mock_boto_client: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    paginator = MagicMock()
    original_exc = _make_client_error("NoSuchBucket", "ListObjectsV2")
    paginator.paginate.side_effect = original_exc
    mock_boto_client.get_paginator.return_value = paginator

    with (
        caplog.at_level(logging.ERROR, logger=LOGGER_NAME),
        pytest.raises(S3StorageError, match="AWS error: NoSuchBucket") as exc_info,
    ):
        storage.list_objects("missing-bucket", prefix="raw/")

    assert exc_info.value.__cause__ is original_exc
    assert any(record.levelno == logging.ERROR for record in caplog.records)


def test_list_objects_botocore_error_raises_storage_error(
    storage: S3StorageClient,
    mock_boto_client: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    paginator = MagicMock()
    original_exc = BotoCoreError()
    paginator.paginate.side_effect = original_exc
    mock_boto_client.get_paginator.return_value = paginator

    with (
        caplog.at_level(logging.ERROR, logger=LOGGER_NAME),
        pytest.raises(
            S3StorageError, match="BotoCore error listing objects"
        ) as exc_info,
    ):
        storage.list_objects("bronze-bucket")

    assert exc_info.value.__cause__ is original_exc
    assert any(record.levelno == logging.ERROR for record in caplog.records)


def test_object_exists_returns_true_when_found(
    storage: S3StorageClient,
    mock_boto_client: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        exists = storage.object_exists("gold-bucket", "metrics/daily.parquet")

    assert exists is True
    mock_boto_client.head_object.assert_called_once_with(
        Bucket="gold-bucket", Key="metrics/daily.parquet"
    )
    assert "Object exists: 's3://gold-bucket/metrics/daily.parquet'" in caplog.text


@pytest.mark.parametrize("error_code", ["404", "NoSuchKey", "NotFound"])
def test_object_exists_returns_false_for_not_found_codes(
    storage: S3StorageClient,
    mock_boto_client: MagicMock,
    error_code: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    mock_boto_client.head_object.side_effect = _make_client_error(
        error_code, "HeadObject"
    )

    with caplog.at_level(logging.DEBUG, logger=LOGGER_NAME):
        exists = storage.object_exists("gold-bucket", "metrics/missing.parquet")

    assert exists is False
    assert "Object not found" in caplog.text


@pytest.mark.parametrize("error_code", ["403", "AccessDenied", "InternalError"])
def test_object_exists_raises_on_permission_or_server_errors(
    storage: S3StorageClient,
    mock_boto_client: MagicMock,
    error_code: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    original_exc = _make_client_error(error_code, "HeadObject")
    mock_boto_client.head_object.side_effect = original_exc

    with (
        caplog.at_level(logging.ERROR, logger=LOGGER_NAME),
        pytest.raises(S3StorageError, match=f"AWS error: {error_code}") as exc_info,
    ):
        storage.object_exists("gold-bucket", "metrics/secret.parquet")

    assert exc_info.value.__cause__ is original_exc
    assert any(record.levelno == logging.ERROR for record in caplog.records)


def test_object_exists_botocore_error_raises_storage_error(
    storage: S3StorageClient,
    mock_boto_client: MagicMock,
    caplog: pytest.LogCaptureFixture,
) -> None:
    original_exc = BotoCoreError()
    mock_boto_client.head_object.side_effect = original_exc

    with (
        caplog.at_level(logging.ERROR, logger=LOGGER_NAME),
        pytest.raises(
            S3StorageError, match="BotoCore error checking existence"
        ) as exc_info,
    ):
        storage.object_exists("gold-bucket", "metrics/daily.parquet")

    assert exc_info.value.__cause__ is original_exc
    assert any(record.levelno == logging.ERROR for record in caplog.records)


def test_upload_file_wraps_s3_upload_failed_error(
    storage: S3StorageClient,
    mock_boto_client: MagicMock,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    source_file = tmp_path / "orders.csv"
    source_file.write_text("data", encoding="utf-8")
    original_exc = S3UploadFailedError("Failed to upload: AccessDenied")
    mock_boto_client.upload_file.side_effect = original_exc

    with (
        caplog.at_level(logging.ERROR, logger=LOGGER_NAME),
        pytest.raises(S3StorageError, match="BotoCore error uploading") as exc_info,
    ):
        storage.upload_file(source_file, "bronze-bucket", "raw/orders.csv")

    assert exc_info.value.__cause__ is original_exc
    assert any(record.levelno == logging.ERROR for record in caplog.records)


def test_upload_file_with_metadata_passes_extra_args(
    tmp_path: Path,
    s3_config: S3Config,
) -> None:
    local_file = tmp_path / "orders.csv"
    local_file.write_text("order_id\n1\n", encoding="utf-8")

    mock_client = MagicMock()
    storage = S3StorageClient(config=s3_config, client=mock_client)
    metadata = {
        "sha256": "abc123",
        "snapshot-id": "snap-001",
    }

    storage.upload_file(
        local_file,
        "olist-ecommerce-bronze",
        "raw/orders.csv",
        metadata=metadata,
    )

    mock_client.upload_file.assert_called_once_with(
        str(local_file),
        "olist-ecommerce-bronze",
        "raw/orders.csv",
        ExtraArgs={"Metadata": metadata},
    )


def test_get_object_metadata_returns_head_object_response(
    s3_config: S3Config,
) -> None:
    expected_response = {
        "ContentLength": 128,
        "ETag": '"d41d8cd98f00b204e9800998ecf8427e"',
        "Metadata": {
            "sha256": "abc123",
            "snapshot-id": "snap-001",
        },
    }
    mock_client = MagicMock()
    mock_client.head_object.return_value = expected_response
    storage = S3StorageClient(config=s3_config, client=mock_client)

    result = storage.get_object_metadata("olist-ecommerce-bronze", "raw/orders.csv")

    assert result == expected_response
    mock_client.head_object.assert_called_once_with(
        Bucket="olist-ecommerce-bronze", Key="raw/orders.csv"
    )


def test_get_object_metadata_raises_storage_error_on_client_error(
    s3_config: S3Config,
) -> None:
    mock_client = MagicMock()
    mock_client.head_object.side_effect = ClientError(
        error_response={"Error": {"Code": "404", "Message": "Not Found"}},
        operation_name="HeadObject",
    )
    storage = S3StorageClient(config=s3_config, client=mock_client)

    with pytest.raises(S3StorageError, match="404"):
        storage.get_object_metadata("olist-ecommerce-bronze", "missing.csv")


def test_get_object_metadata_raises_storage_error_on_botocore_error(
    s3_config: S3Config,
) -> None:
    mock_client = MagicMock()
    mock_client.head_object.side_effect = BotoCoreError()
    storage = S3StorageClient(config=s3_config, client=mock_client)

    with pytest.raises(S3StorageError, match="BotoCore error"):
        storage.get_object_metadata("olist-ecommerce-bronze", "raw/orders.csv")


def test_delete_object_calls_boto3_delete_object(s3_config: S3Config) -> None:
    mock_client = MagicMock()
    storage = S3StorageClient(config=s3_config, client=mock_client)

    storage.delete_object("olist-ecommerce-bronze", "raw/orders.csv")

    mock_client.delete_object.assert_called_once_with(
        Bucket="olist-ecommerce-bronze",
        Key="raw/orders.csv",
    )


def test_delete_object_raises_storage_error_on_client_error(
    s3_config: S3Config,
) -> None:
    mock_client = MagicMock()
    mock_client.delete_object.side_effect = ClientError(
        error_response={"Error": {"Code": "AccessDenied", "Message": "Denied"}},
        operation_name="DeleteObject",
    )
    storage = S3StorageClient(config=s3_config, client=mock_client)

    with pytest.raises(S3StorageError, match="AccessDenied"):
        storage.delete_object("olist-ecommerce-bronze", "raw/orders.csv")


def test_delete_object_raises_storage_error_on_botocore_error(
    s3_config: S3Config,
) -> None:
    mock_client = MagicMock()
    mock_client.delete_object.side_effect = BotoCoreError()
    storage = S3StorageClient(config=s3_config, client=mock_client)

    with pytest.raises(S3StorageError, match="BotoCore error"):
        storage.delete_object("olist-ecommerce-bronze", "raw/orders.csv")
