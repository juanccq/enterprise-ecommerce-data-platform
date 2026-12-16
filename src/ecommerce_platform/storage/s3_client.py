import logging
from pathlib import Path
from typing import Any

import boto3
from boto3.exceptions import Boto3Error
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from ecommerce_platform.config import S3Config

logger = logging.getLogger(__name__)

NOT_FOUND_ERROR_CODES = {"404", "NoSuchKey", "NotFound"}


class S3StorageError(Exception):
    """Raused when an S3 storage operation fails"""


class S3StorageClient:
    def __init__(
        self,
        config: S3Config | None = None,
        client: Any | None = None,
    ) -> None:
        if client is not None:
            self.config = config
            self._client = client
        elif config is not None:
            self.config = config
            self._client = self._build_client(config)
        else:
            raise ValueError("Provide either 'config' or an existing 'client'.")

    @staticmethod
    def _build_client(config: S3Config) -> Any:
        boto_config = (
            Config(s3={"addressing_style": config.addressing_style})
            if config.addressing_style
            else None
        )

        client_kwargs: dict[str, Any] = {
            "region_name": config.region,
            "endpoint_url": config.endpoint_url,
            "config": boto_config,
        }

        if config.access_key_id and config.secret_access_key:
            client_kwargs["aws_access_key_id"] = config.access_key_id
            client_kwargs["aws_secret_access_key"] = config.secret_access_key

        logger.debug(
            "Building S3 client (region=%s, endpoint_url=%s, addressing_style=%s)",
            config.region,
            config.endpoint_url or "AWS default",
            config.addressing_style or "auto",
        )

        return boto3.client("s3", **client_kwargs)

    def upload_file(
        self,
        local_path: str | Path,
        bucket: str,
        object_key: str,
        metadata: dict[str, str] | None = None,
    ) -> None:
        """Upload a local file to S3 with optional user-defined metadata."""
        path = Path(local_path)

        if not path.exists():
            raise FileNotFoundError(f"Local file not found {path}")

        if not path.is_file():
            raise IsADirectoryError(f"Expected a file, but got a directory: {path}")

        upload_kwargs: dict[str, Any] = {}
        if metadata:
            upload_kwargs["ExtraArgs"] = {"Metadata": metadata}

        try:
            self._client.upload_file(str(path), bucket, object_key, **upload_kwargs)
            logger.info("Uploaded '%s' to 's3://%s/%s'", path, bucket, object_key)
        except ClientError as exc:
            error_code = exc.response.get("Error", {}).get("Code", "Unknown")
            logger.error(
                "Failed to upload '%s' to 's3://%s/%s' (AWS error: %s)",
                path,
                bucket,
                object_key,
                error_code,
            )
            raise S3StorageError(
                f"Failed to upload '{path}' to 's3://{bucket}/{object_key}' "
                f"(AWS error: {error_code})"
            ) from exc
        except (BotoCoreError, Boto3Error) as exc:
            logger.error(
                "BotoCore error uploading '%s' to 's3://%s/%s': %s",
                path,
                bucket,
                object_key,
                exc,
            )
            raise S3StorageError(
                f"BotoCore error uploading '{path}' to 's3://{bucket}/{object_key}'"
            ) from exc

    def get_object_metadata(
        self,
        bucket: str,
        object_key: str,
    ) -> dict[str, Any]:
        """Fetch S3 object metadata via head_object (ContentLenght, ETag, Metadata, etc.)."""
        try:
            response: dict[str, Any] = self._client.head_object(
                Bucket=bucket,
                Key=object_key,
            )
            logger.debug(
                "Retrieved metadata for 's3://%s/%s' (size=%s)",
                bucket,
                object_key,
                response.get("ContentLength"),
            )
            return response
        except ClientError as exc:
            error_code = exc.response.get("Error", {}).get("Code", "Unknows")
            logger.error(
                "ClientError fetching metadata for 's3://%s/%s' (code=%s)",
                bucket,
                object_key,
                error_code,
            )
            raise S3StorageError(
                f"Failed to fetch metadata for 's3://{bucket}/{object_key}' "
                f"(code={error_code})"
            ) from exc
        except BotoCoreError as exc:
            logger.error(
                "BotoCore error fetching metadata for 's3://%s/%s': %s",
                bucket,
                object_key,
                exc,
            )
            raise S3StorageError(
                f"BotoCore error fetching metadata for 's3://{bucket}/{object_key}'"
            ) from exc

    def download_file(
        self, bucket: str, object_key: str, local_path: str | Path
    ) -> None:
        path = Path(local_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        try:
            self._client.download_file(bucket, object_key, str(path))
            logger.info("Downloaded 's3://%s/%s' to '%s'", bucket, object_key, path)
        except ClientError as exc:
            error_code = exc.response.get("Error", {}).get("Code", "Unknown")
            logger.error(
                "Failed to download 's3://%s/%s' to '%s' (AWS error: %s)",
                bucket,
                object_key,
                path,
                error_code,
            )
            raise S3StorageError(
                f"Failed to download 's3://{bucket}/{object_key}' to '{path}' "
                f"(AWS error: {error_code})"
            ) from exc
        except (BotoCoreError, Boto3Error) as exc:
            logger.error(
                "BotoCore error downloading 's3://%s/%s' to '%s': %s",
                bucket,
                object_key,
                path,
                exc,
            )
            raise S3StorageError(
                f"BotoCore error downloading 's3://{bucket}/{object_key}' to '{path}'"
            ) from exc

    def list_objects(self, bucket: str, prefix: str = "") -> list[str]:
        try:
            paginator = self._client.get_paginator("list_objects_v2")
            keys: list[str] = []

            for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
                for obj in page.get("Contents", []):
                    keys.append(obj["Key"])

            logger.debug(
                "Listed %d object(s) in 's3://%s/%s'", len(keys), bucket, prefix
            )
            return keys
        except ClientError as exc:
            error_code = exc.response.get("Error", {}).get("Code", "Unknown")
            logger.error(
                "Failed to list objects in 's3://%s/%s' (AWS error: %s)",
                bucket,
                prefix,
                error_code,
            )
            raise S3StorageError(
                f"Failed to list objects in 's3://{bucket}/{prefix}' "
                f"(AWS error: {error_code})"
            ) from exc
        except BotoCoreError as exc:
            logger.error(
                "BotoCore error listing objects in 's3://%s/%s': %s",
                bucket,
                prefix,
                exc,
            )
            raise S3StorageError(
                f"BotoCore error listing objects in s3://{bucket}/{prefix}"
            ) from exc

    def object_exists(
        self,
        bucket: str,
        object_key: str,
    ) -> bool:
        try:
            self._client.head_object(Bucket=bucket, Key=object_key)
            logger.debug("Object exists: 's3://%s/%s'", bucket, object_key)
            return True
        except ClientError as exc:
            error_code = str(exc.response.get("Error", {}).get("Code", "Unknown"))
            if error_code in NOT_FOUND_ERROR_CODES:
                logger.debug("Object not found: 's3://%s/%s'", bucket, object_key)
                return False

            logger.error(
                "Failed to check existence of 's3://%s/%s' (AWS error: %s)",
                bucket,
                object_key,
                error_code,
            )

            raise S3StorageError(
                f"Failed to check existence of 's3://{bucket}/{object_key}' "
                f"(AWS error: {error_code})"
            ) from exc
        except BotoCoreError as exc:
            logger.error(
                "BotoCore error checking existence of 's3://%s/%s': %s",
                bucket,
                object_key,
                exc,
            )
            raise S3StorageError(
                f"BotoCore error checking existence of 's3://{bucket}/{object_key}'"
            ) from exc

    def delete_object(
        self,
        bucket: str,
        object_key: str,
    ) -> None:
        """Delete an object from S3."""
        try:
            self._client.delete_object(
                Bucket=bucket,
                Key=object_key,
            )
            logger.info("Deleted 's3://%s/%s'", bucket, object_key)
        except ClientError as exc:
            error_code = exc.response.get("Error", {}).get("Code", "Unknown")
            logger.error(
                "ClientError deleting 's3://%s/%s' (code=%s)",
                bucket,
                object_key,
                error_code,
            )
            raise S3StorageError(
                f"Failed to delete 's3://{bucket}/{object_key}' (code={error_code})"
            ) from exc
        except BotoCoreError as exc:
            logger.error(
                "BotoCore error deleting 's3://%s/%s': %s",
                bucket,
                object_key,
                exc,
            )
            raise S3StorageError(
                f"BotoCore error deleting 's3://{bucket}/{object_key}'"
            ) from exc
