"""Central paths and season constants for the pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DUCKDB_PATH = PROJECT_ROOT / "fantasy_football.duckdb"
SQL_DIR = PROJECT_ROOT / "sql"

# Earliest season the pipeline is designed to cover. Do not backfill earlier
# than this without checking source coverage for tables that don't reach back
# this far (see plan doc / DATA_SOURCES for per-table coverage floors).
EARLIEST_SEASON = 2010

ROLLING_WINDOWS = [3, 5, 8, 12]
