"""Generic raw-layer ingestion: nflverse source -> raw.<table>, per-season
delete+insert so re-running a season is idempotent and incremental updates
never require a full rebuild (brief §23).
"""

import logging
import uuid
from datetime import datetime, timezone

import duckdb
import polars as pl

from src.ingestion.sources import SourceDef, SOURCES

logger = logging.getLogger(__name__)


def _with_provenance(df: pl.DataFrame, source_name: str, run_id: str) -> pl.DataFrame:
    retrieved_at = datetime.now(timezone.utc)
    df = df.with_columns(
        pl.lit(retrieved_at).alias("_retrieved_at"),
        pl.lit(f"nflverse:{source_name}").alias("_source"),
        pl.lit(run_id).alias("_ingest_run_id"),
    )
    return _with_inferred_season(df)


def _with_inferred_season(df: pl.DataFrame) -> pl.DataFrame:
    """Some nflverse sources publish the most recent (in-progress/offseason)
    period in a different shape than finalized historical seasons — observed
    for depth_charts, whose current-season file uses a `dt` timestamp with no
    `season`/`week` columns at all, instead of the season/week-keyed shape
    every prior season uses. Rather than silently dropping those rows (they'd
    fail to match `WHERE season = ?` and never get inserted), derive a
    `_inferred_season` bookkeeping column used only for our own per-season
    slicing. The source's own `season` column, if present, is left untouched.
    NFL league year turns over in March, so a `dt` before March belongs to
    the prior season.
    """
    if "season" not in df.columns:
        if "dt" in df.columns:
            df = df.with_columns(
                pl.when(pl.col("dt").str.slice(5, 2).cast(pl.Int32, strict=False) >= 3)
                .then(pl.col("dt").str.slice(0, 4).cast(pl.Int32, strict=False))
                .otherwise(pl.col("dt").str.slice(0, 4).cast(pl.Int32, strict=False) - 1)
                .alias("_inferred_season")
            )
        return df

    if "dt" in df.columns:
        derived_from_dt = (
            pl.when(pl.col("dt").str.slice(5, 2).cast(pl.Int32, strict=False) >= 3)
            .then(pl.col("dt").str.slice(0, 4).cast(pl.Int32, strict=False))
            .otherwise(pl.col("dt").str.slice(0, 4).cast(pl.Int32, strict=False) - 1)
        )
        df = df.with_columns(
            pl.when(pl.col("season").is_not_null())
            .then(pl.col("season"))
            .otherwise(derived_from_dt)
            .alias("_inferred_season")
        )
    else:
        df = df.with_columns(pl.col("season").alias("_inferred_season"))
    return df


def _log_ingest(
    con: duckdb.DuckDBPyConnection,
    run_id: str,
    source: str,
    season: int | None,
    row_count: int,
    started_at: datetime,
    status: str,
    error_message: str | None = None,
) -> None:
    con.execute(
        """
        INSERT INTO raw._ingest_log
        (ingest_run_id, source, season, row_count, started_at, finished_at, status, error_message)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        [
            run_id,
            source,
            season,
            row_count,
            started_at,
            datetime.now(timezone.utc),
            status,
            error_message,
        ],
    )


def _reconcile_schema(con: duckdb.DuckDBPyConnection, table: str, view: str) -> None:
    """Add any columns present in the incoming view but missing from the
    existing table, so schema drift in the source (nflverse adds a column)
    doesn't break future incremental inserts."""
    existing_cols = {r[0] for r in con.execute(f"DESCRIBE {table}").fetchall()}
    incoming = con.execute(f"DESCRIBE {view}").fetchall()
    for col_name, col_type, *_ in incoming:
        if col_name not in existing_cols:
            logger.info("Adding new column %s (%s) to %s", col_name, col_type, table)
            con.execute(f'ALTER TABLE {table} ADD COLUMN "{col_name}" {col_type}')


def _write_full_refresh(
    con: duckdb.DuckDBPyConnection, source: SourceDef, run_id: str
) -> None:
    table = f"raw.{source.name}"
    started_at = datetime.now(timezone.utc)
    try:
        df = _with_provenance(source.loader(), source.name, run_id)
        con.register("_incoming", df)
        con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM _incoming")
        row_count = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        con.unregister("_incoming")
        _log_ingest(con, run_id, source.name, None, row_count, started_at, "success")
        logger.info("raw.%s: full refresh, %d rows", source.name, row_count)
    except Exception as exc:  # noqa: BLE001 - logged and re-raised
        _log_ingest(con, run_id, source.name, None, 0, started_at, "failed", str(exc))
        raise


def _write_season_keyed(
    con: duckdb.DuckDBPyConnection, source: SourceDef, seasons: list[int], run_id: str
) -> None:
    table = f"raw.{source.name}"
    requested = sorted(seasons)
    below_floor = [s for s in requested if source.min_season is not None and s < source.min_season]
    for season in below_floor:
        _log_ingest(con, run_id, source.name, season, 0, datetime.now(timezone.utc), "skipped_below_floor")
        logger.info("raw.%s: season %d below source floor %d, skipped", source.name, season, source.min_season)

    to_fetch = [s for s in requested if s not in below_floor]
    if not to_fetch:
        return

    started_at = datetime.now(timezone.utc)
    try:
        raw_df = source.loader(seasons=to_fetch)
    except (ValueError, ConnectionError) as exc:
        # A future season that hasn't been published upstream yet -- distinct
        # from a genuine failure. nflreadpy signals this two ways depending
        # on the source: some loaders hard-validate `season <= current_season`
        # and raise ValueError; others have no such check and just 404 when
        # the file doesn't exist yet, raising ConnectionError. Either way this
        # resolves itself once the season is actually played -- log and move
        # on to the next source rather than aborting the whole ingestion run.
        for season in to_fetch:
            _log_ingest(con, run_id, source.name, season, 0, started_at, "not_yet_available", str(exc))
            logger.info("raw.%s: season %d not yet available upstream (%s), skipped", source.name, season, exc)
        return

    try:
        df = _with_provenance(raw_df, source.name, run_id)
        con.register("_incoming", df)

        table_exists = con.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_schema='raw' AND table_name=?",
            [source.name],
        ).fetchone()[0] > 0
        if not table_exists:
            con.execute(f"CREATE TABLE {table} AS SELECT * FROM _incoming WHERE 0=1")
        else:
            _reconcile_schema(con, table, "_incoming")

        for season in to_fetch:
            season_started = datetime.now(timezone.utc)
            con.execute("BEGIN TRANSACTION")
            try:
                con.execute(f"DELETE FROM {table} WHERE _inferred_season = ?", [season])
                con.execute(
                    f"INSERT INTO {table} BY NAME SELECT * FROM _incoming WHERE _inferred_season = ?",
                    [season],
                )
                row_count = con.execute(
                    f"SELECT COUNT(*) FROM {table} WHERE _inferred_season = ?", [season]
                ).fetchone()[0]
                con.execute("COMMIT")
                _log_ingest(con, run_id, source.name, season, row_count, season_started, "success")
                logger.info("raw.%s: season %d, %d rows", source.name, season, row_count)
            except Exception:
                con.execute("ROLLBACK")
                raise

        con.unregister("_incoming")
    except Exception as exc:  # noqa: BLE001 - logged and re-raised
        _log_ingest(con, run_id, source.name, None, 0, started_at, "failed", str(exc))
        raise


def ingest_sources(
    con: duckdb.DuckDBPyConnection,
    seasons: list[int],
    sources: list[SourceDef] = SOURCES,
) -> str:
    """Ingest each source in `sources` for the given season list. Returns the
    run id logged to raw._ingest_log for every (source, season) attempted."""
    run_id = str(uuid.uuid4())
    for source in sources:
        logger.info("Ingesting raw.%s ...", source.name)
        if source.min_season is None:
            _write_full_refresh(con, source, run_id)
        else:
            _write_season_keyed(con, source, seasons, run_id)
    return run_id
