"""DuckDB connection management and schema bootstrap."""

import duckdb

from config.settings import DUCKDB_PATH, SQL_DIR

SCHEMAS = ["raw", "clean", "features", "model", "projections", "validation"]


def get_connection(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(DUCKDB_PATH), read_only=read_only)
    if not read_only:
        _ensure_schemas(con)
    return con


def _ensure_schemas(con: duckdb.DuckDBPyConnection) -> None:
    for schema in SCHEMAS:
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
    con.execute((SQL_DIR / "raw" / "ingest_log.sql").read_text())
