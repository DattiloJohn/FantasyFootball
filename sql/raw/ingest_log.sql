-- raw._ingest_log: one row per (source, season) ingestion attempt.
-- Reproducibility record per brief §24 — never silently overwritten, always appended.
CREATE TABLE IF NOT EXISTS raw._ingest_log (
    ingest_run_id   UUID,
    source          VARCHAR,     -- raw table name, e.g. 'player_stats'
    season          INTEGER,     -- NULL for full-refresh (non-season-keyed) sources
    row_count       BIGINT,
    started_at      TIMESTAMP,
    finished_at     TIMESTAMP,
    status          VARCHAR,     -- 'success' | 'failed' | 'skipped_below_floor' | 'not_yet_available'
    error_message   VARCHAR
);
