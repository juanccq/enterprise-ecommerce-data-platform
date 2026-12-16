import logging
from pathlib import Path

from ecommerce_platform.config import S3Config
from ecommerce_platform.ingestion.bronze import (
    BronzeIngestionService,
    RUN_STATUS_SUCCESS,
)
from ecommerce_platform.ingestion.manifest import OLIST_EXPECTED_FILES
from ecommerce_platform.storage.s3_client import S3StorageClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)

logger = logging.getLogger(__name__)

def main() -> None:
    source_dir = Path("data/raw/olist")

    config = S3Config.from_env()

    storage = S3StorageClient(config=config)

    ingestion_service = BronzeIngestionService(
        storage=storage,
        bucket=config.bucket_bronze,
        source="olist",
    )

    logger.info("Starting Olist Bronze ingestion")

    result = ingestion_service.ingest(
        source_dir=source_dir,
        expected_files=OLIST_EXPECTED_FILES,
    )

    print("\n=============== INGESTION SUMMARY ================")
    print(f"RUN ID:             {result.run_id}")
    print(f"Snaptshot ID:       {result.snapshot_id}")
    print(f"Status:             {result.status}")
    print(f"Started:            {result.started_at}")
    print(f"Completed:          {result.completed_at}")

    print("\n================= FILE RESULTS ===================")

    for file_result in result.files:
        print(
            f"{file_result.filename:45} "
            f"{file_result.status:10} "
            f"{file_result.size_bytes:12} bytes"
        )

        if file_result.error:
            print(f"    Error: {file_result.error}")

    if result.error:
        print(f"\nExecution error: {result.error}")

    if result.status != RUN_STATUS_SUCCESS:
        raise SystemExit("Bronze ingestion did not complete successfully.")

    print("\nBronze ingestion completed successfully.")


if __name__ == "__main__":
    main()