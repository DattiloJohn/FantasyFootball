-- clean._dq_results: one row per (check, run) -- reusable, re-runnable
-- record of data-quality checks, per brief §15. Never overwritten in place;
-- each validation run appends a fresh set of rows.
CREATE TABLE IF NOT EXISTS clean._dq_results (
    run_id          UUID,
    run_at          TIMESTAMP,
    check_name      VARCHAR,
    category        VARCHAR,   -- uniqueness | completeness | referential | logical_bounds | fantasy_reconciliation
    table_name      VARCHAR,
    violation_count BIGINT,
    total_count     BIGINT,
    violation_rate  DOUBLE,
    status          VARCHAR,   -- PASS | WARN | FAIL
    detail          VARCHAR
);
