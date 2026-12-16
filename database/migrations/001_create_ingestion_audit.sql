BEGIN;

CREATE TABLE IF NOT EXISTS dataset_snapshots (
    snapshot_id         TEXT        PRIMARY KEY,
    source              TEXT        NOT NULL,
    manifest_key        TEXT        NOT NULL,
    file_count          INTEGER     NOT NULL,
    total_size_bytes    BIGINT      NOT NULL,
    checksum_algorithm  TEXT        NOT NULL DEFAULT 'SHA256',
    published_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT chk_dataset_snapshots_id_sha256
        CHECK (snapshot_id ~ '^[0-9a-f]{64}$'),
    CONSTRAINT chk_dataset_snapshots_source_non_empty
        CHECK (length(btrim(source)) > 0),
    CONSTRAINT chk_dataset_snapshots_manifest_key_non_empty
        CHECK (length(btrim(manifest_key)) > 0),
    CONSTRAINT chk_dataset_snapshots_file_count_positive
        CHECK (file_count > 0),
    CONSTRAINT chk_dataset_snapshots_total_size_positive
        CHECK (total_size_bytes > 0),
    CONSTRAINT chk_dataset_snapshots_checksum_algorithm
        CHECK (checksum_algorithm = 'SHA256'),
    CONSTRAINT uq_dataset_snapshots_source_manifest_key
        UNIQUE (source, manifest_key)
);

CREATE TABLE IF NOT EXISTS ingestion_runs (
    run_id              UUID        PRIMARY KEY,
    source              TEXT        NOT NULL,
    snapshot_id         TEXT        NOT NULL,
    status              TEXT        NOT NULL,
    started_at          TIMESTAMPTZ NOT NULL,
    completed_at        TIMESTAMPTZ NOT NULL,
    expected_file_count INTEGER     NOT NULL,
    uploaded_file_count INTEGER     NOT NULL,
    skipped_file_count  INTEGER     NOT NULL,
    failed_file_count   INTEGER     NOT NULL,
    error               TEXT,
    recorded_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT chk_ingestion_runs_source_non_empty
        CHECK (length(btrim(source)) > 0),
    CONSTRAINT chk_ingestion_runs_snapshot_id_sha256
        CHECK (snapshot_id ~ '^[0-9a-f]{64}$'),
    CONSTRAINT chk_ingestion_runs_status_valid
        CHECK (status IN ('SUCCESS', 'PARTIAL', 'FAILED')),
    CONSTRAINT chk_ingestion_runs_time_order
        CHECK (completed_at >= started_at),
    CONSTRAINT chk_ingestion_runs_expected_positive
        CHECK (expected_file_count > 0),
    CONSTRAINT chk_ingestion_runs_counts_non_negative
        CHECK (
            uploaded_file_count >= 0
            AND skipped_file_count >= 0
            AND failed_file_count >= 0
        ),
    CONSTRAINT chk_ingestion_runs_counts_total
        CHECK (
            uploaded_file_count + skipped_file_count + failed_file_count
            = expected_file_count
        ),
    CONSTRAINT chk_ingestion_runs_success_consistency
        CHECK (
            status <> 'SUCCESS'
            OR (failed_file_count = 0 AND error IS NULL)
        ),
    CONSTRAINT chk_ingestion_runs_partial_consistency
        CHECK (
            status <> 'PARTIAL'
            OR (
                failed_file_count > 0
                AND  uploaded_file_count + skipped_file_count > 0
            )
        )
);

CREATE TABLE IF NOT EXISTS ingestion_run_files (
    run_id          UUID        NOT NULL 
        REFERENCES ingestion_runs (run_id) ON DELETE RESTRICT,
    filename        TEXT        NOT NULL,
    object_key      TEXT        NOT NULL,
    status          TEXT        NOT NULL,
    sha256          TEXT        NOT NULL,
    size_bytes      BIGINT      NOT NULL,
    error           TEXT,

    PRIMARY KEY (run_id, filename),

    CONSTRAINT chk_ingestion_run_files_filename_non_empty
        CHECK (length(btrim(filename)) > 0),
    CONSTRAINT chk_ingestion_run_files_object_key_non_empty
        CHECK (length(btrim(object_key)) > 0),
    CONSTRAINT chk_ingestion_run_files_status_valid
        CHECK (status IN ('UPLOADED', 'SKIPPED', 'FAILED')),
    CONSTRAINT chk_ingestion_run_files_sha256_format
        CHECK (sha256 ~ '^[0-9a-f]{64}$'),
    CONSTRAINT chk_ingestion_run_files_size_positive
        CHECK (size_bytes > 0),
    CONSTRAINT chk_ingestion_run_files_error_matches_status
        CHECK (
            (status = 'FAILED' AND error IS NOT NULL AND length(btrim(error)) > 0)
            OR (status <> 'FAILED' AND error IS NULL)
        )
);

CREATE INDEX IF NOT EXISTS idx_dataset_snapshots_source_published_at
    ON dataset_snapshots (source, published_at DESC);

CREATE INDEX IF NOT EXISTS idx_ingestion_runs_source_started_at
    ON ingestion_runs (source, started_at DESC);

CREATE INDEX IF NOT EXISTS idx_ingestion_runs_snapshot_id_started_at
    ON ingestion_runs (snapshot_id, started_at DESC);

CREATE INDEX IF NOT EXISTS idx_ingestion_runs_non_success
    ON ingestion_runs (status, started_at DESC)
    WHERE status <> 'SUCCESS';

CREATE INDEX IF NOT EXISTS idx_ingestion_runs_latest_success
    ON ingestion_runs (completed_at DESC)
    WHERE status = 'SUCCESS';

CREATE INDEX IF NOT EXISTS idx_ingestion_run_files_failed_filename
    ON ingestion_run_files (filename, run_id)
    WHERE status = 'FAILED';

COMMIT;
