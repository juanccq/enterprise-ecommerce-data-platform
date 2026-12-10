import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

CHUNK_SIZE_BYTES = 1024 * 1024
CHECKSUM_ALGORITHM = "SHA256"

OLIST_EXPECTED_FILES: tuple[str, ...] = (
    "olist_customers_dataset.csv",
    "olist_geolocation_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "product_category_name_translation.csv",
)


class ManifestValidationError(ValueError):
    """Raised when source dataset validation fails."""


@dataclass(frozen=True)
class SourceFile:
    filename: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class DatasetManifest:
    source: str
    snapshot_id: str
    file_count: int
    total_size_bytes: int
    checksum_algorithm: str
    files: tuple[SourceFile, ...]


def _validate_source_dir(source_dir: Path) -> None:
    """Ensure the source directory exists and is a directory."""
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory does not exist: '{source_dir}'")
    if not source_dir.is_dir():
        raise NotADirectoryError(f"Source path is not a directory: '{source_dir}'")


def _validate_expected_files(
    source_dir: Path,
    expected_files: tuple[str, ...],
) -> tuple[str, ...]:
    """Validate CSV inventory against expected_files and return sorted filenames."""
    if not expected_files:
        raise ManifestValidationError("expected_files must not be empty.")

    expected_set = set(expected_files)
    if len(expected_set) != len(expected_files):
        raise ManifestValidationError("expected_files contains duplicate filenames.")

    found_csv_names = {
        entry.name for entry in source_dir.iterdir() if entry.suffix.lower() == ".csv"
    }

    missing = sorted(expected_set - found_csv_names)
    if missing:
        raise ManifestValidationError(
            f"Missing expected CSV files in '{source_dir}': {', '.join(missing)}"
        )

    unexpected = sorted(found_csv_names - expected_set)
    if unexpected:
        raise ManifestValidationError(
            f"Unexpected CSV files found in '{source_dir}': {', '.join(unexpected)}"
        )

    sorted_filenames = tuple(sorted(expected_set))
    for filename in sorted_filenames:
        file_path = source_dir / filename
        if not file_path.is_file():
            raise ManifestValidationError(
                f"Expected CSV path is not a regular file: '{file_path}'"
            )
        if file_path.stat().st_size == 0:
            raise ManifestValidationError(
                f"Expected CSV file is empty (0 bytes): '{file_path}'"
            )

    return sorted_filenames


def _calculate_sha256(
    file_path: Path,
    chunk_size: int = CHUNK_SIZE_BYTES,
) -> str:
    """Compute SHA-256 hex digest using streaming reads."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as file_handle:
        while chunk := file_handle.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def _generate_snapshot_id(source: str, files: tuple[SourceFile, ...]) -> str:
    """Generate a deterministic SHA-256 snapshot ID from canonical metadata."""
    canonical_payload = {
        "source": source,
        "files": [
            {
                "filename": item.filename,
                "size_bytes": item.size_bytes,
                "sha256": item.sha256,
            }
            for item in files
        ],
    }
    canonical_json = json.dumps(
        canonical_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


def build_manifest(
    source_dir: Path,
    expected_files: tuple[str, ...],
    source: str = "olist",
) -> DatasetManifest:
    """Inspect a source directory and build a deterministic DatasetManifest."""

    if not source or not source.strip():
        raise ManifestValidationError(
            "source must be a non-empty string."
        )

    _validate_source_dir(source_dir)
    sorted_filenames = _validate_expected_files(source_dir, expected_files)

    source_files = tuple(
        SourceFile(
            filename=filename,
            size_bytes=(source_dir / filename).stat().st_size,
            sha256=_calculate_sha256(source_dir / filename),
        )
        for filename in sorted_filenames
    )

    total_size_bytes = sum(item.size_bytes for item in source_files)
    snapshot_id = _generate_snapshot_id(source=source, files=source_files)

    return DatasetManifest(
        source=source,
        snapshot_id=snapshot_id,
        file_count=len(source_files),
        total_size_bytes=total_size_bytes,
        checksum_algorithm=CHECKSUM_ALGORITHM,
        files=source_files,
    )
