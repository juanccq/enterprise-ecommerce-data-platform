import json
from dataclasses import asdict
from pathlib import Path

from ecommerce_platform.ingestion.manifest import (
    OLIST_EXPECTED_FILES,
    build_manifest,
)


def main():
    source_dir = Path("data/raw/olist")

    manifest = build_manifest(
        source_dir=source_dir,
        expected_files=OLIST_EXPECTED_FILES
    )

    assert manifest.file_count == 9
    assert manifest.total_size_bytes == 126_186_995

    print(f"Source: {manifest.source}")
    print(f"Snapshot ID: {manifest.snapshot_id}")
    print(f"Files: {manifest.file_count}")
    print(f"Total bytes: {manifest.total_size_bytes}")

    print("\nFile inventory:")

    for file in manifest.files:
        print(
            f"{file.filename:45} "
            f"{file.size_bytes:12} bytes "
            f"{file.sha256}"
        )

    output_path = Path("data/processed/olist/manifest.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        json.dumps(asdict(manifest), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    print(f"\nManifest saved to: {output_path}")


if __name__ == "__main__":
    main()