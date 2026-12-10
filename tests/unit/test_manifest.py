import hashlib
from pathlib import Path

import pytest

from ecommerce_platform.ingestion.manifest import (
    CHECKSUM_ALGORITHM,
    DatasetManifest,
    ManifestValidationError,
    build_manifest,
)

EXPECTED_FILES: tuple[str, ...] = ("orders.csv", "customers.csv", "products.csv")


def _create_sample_dataset(base_dir: Path) -> None:
    """Write three small valid CSV files into base_dir."""
    (base_dir / "orders.csv").write_text("order_id,amount\n1,49.90\n", encoding="utf-8")
    (base_dir / "customers.csv").write_text(
        "customer_id,city\n10,SP\n", encoding="utf-8"
    )
    (base_dir / "products.csv").write_text(
        "product_id,cat\n99,books\n", encoding="utf-8"
    )


def test_build_manifest_valid_source_directory(tmp_path: Path) -> None:
    _create_sample_dataset(tmp_path)
    (tmp_path / "README.md").write_text("ignore me", encoding="utf-8")

    manifest = build_manifest(tmp_path, EXPECTED_FILES)

    assert isinstance(manifest, DatasetManifest)
    assert manifest.source == "olist"
    assert manifest.file_count == 3
    assert manifest.checksum_algorithm == CHECKSUM_ALGORITHM
    assert len(manifest.snapshot_id) == 64
    assert [f.filename for f in manifest.files] == [
        "customers.csv",
        "orders.csv",
        "products.csv",
    ]
    expected_total = sum((tmp_path / name).stat().st_size for name in EXPECTED_FILES)
    assert manifest.total_size_bytes == expected_total


def test_build_manifest_missing_source_directory(tmp_path: Path) -> None:
    missing_dir = tmp_path / "does_not_exist"

    with pytest.raises(FileNotFoundError, match="does not exist"):
        build_manifest(missing_dir, EXPECTED_FILES)


def test_build_manifest_source_path_is_file(tmp_path: Path) -> None:
    file_path = tmp_path / "not_a_dir.csv"
    file_path.write_text("id\n1\n", encoding="utf-8")

    with pytest.raises(NotADirectoryError, match="not a directory"):
        build_manifest(file_path, EXPECTED_FILES)


def test_build_manifest_missing_expected_file(tmp_path: Path) -> None:
    (tmp_path / "orders.csv").write_text("order_id\n1\n", encoding="utf-8")
    (tmp_path / "customers.csv").write_text("customer_id\n10\n", encoding="utf-8")

    with pytest.raises(ManifestValidationError, match="products.csv"):
        build_manifest(tmp_path, EXPECTED_FILES)


def test_build_manifest_unexpected_csv_file(tmp_path: Path) -> None:
    _create_sample_dataset(tmp_path)
    (tmp_path / "extra.csv").write_text("col\nval\n", encoding="utf-8")

    with pytest.raises(ManifestValidationError, match="extra.csv"):
        build_manifest(tmp_path, EXPECTED_FILES)


def test_build_manifest_empty_csv_file(tmp_path: Path) -> None:
    _create_sample_dataset(tmp_path)
    (tmp_path / "orders.csv").write_text("", encoding="utf-8")

    with pytest.raises(ManifestValidationError, match="empty"):
        build_manifest(tmp_path, EXPECTED_FILES)


def test_build_manifest_expected_csv_is_directory(tmp_path: Path) -> None:
    _create_sample_dataset(tmp_path)
    (tmp_path / "orders.csv").unlink()
    (tmp_path / "orders.csv").mkdir()

    with pytest.raises(ManifestValidationError, match="not a regular file"):
        build_manifest(tmp_path, EXPECTED_FILES)


def test_build_manifest_checksum_matches_hashlib(tmp_path: Path) -> None:
    payload = b"order_id,amount\n" + (b"1,49.90\n" * 150_000)
    target = tmp_path / "orders.csv"
    target.write_bytes(payload)

    manifest = build_manifest(tmp_path, ("orders.csv",))
    expected_digest = hashlib.sha256(payload).hexdigest()

    assert manifest.files[0].sha256 == expected_digest
    assert manifest.files[0].size_bytes == len(payload)


def test_build_manifest_different_expected_file_order_same_snapshot_id(
    tmp_path: Path,
) -> None:
    _create_sample_dataset(tmp_path)

    manifest_a = build_manifest(
        tmp_path, ("orders.csv", "customers.csv", "products.csv")
    )
    manifest_b = build_manifest(
        tmp_path, ("products.csv", "orders.csv", "customers.csv")
    )

    assert manifest_a.snapshot_id == manifest_b.snapshot_id
    assert manifest_a.files == manifest_b.files


def test_build_manifest_same_data_twice_same_snapshot_id(tmp_path: Path) -> None:
    _create_sample_dataset(tmp_path)

    first = build_manifest(tmp_path, EXPECTED_FILES)
    second = build_manifest(tmp_path, EXPECTED_FILES)

    assert first.snapshot_id == second.snapshot_id
    assert first == second


def test_build_manifest_modified_file_changes_snapshot_id(tmp_path: Path) -> None:
    _create_sample_dataset(tmp_path)
    before = build_manifest(tmp_path, EXPECTED_FILES)

    (tmp_path / "orders.csv").write_text("order_id,amount\n1,99.90\n", encoding="utf-8")
    after = build_manifest(tmp_path, EXPECTED_FILES)

    assert before.snapshot_id != after.snapshot_id
