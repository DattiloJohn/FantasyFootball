"""Ingests PFF Premium Stats QB passing grades (manually exported CSVs, one
per season -- PFF+ doesn't offer a free API, see the conversation this was
scoped in) and merges a curated subset of columns into
features.player_season_totals.

CRITICAL leakage note: PFF's export is a SEASON-TOTAL aggregate (one row per
player per season, covering that whole season), not a per-game box score.
Using season Y's grade as a feature for a game played DURING season Y would
leak that game's own outcome (and every other game in that season) into its
own prediction. The only leakage-safe way to use this is exactly how
features.player_history_3yr already uses features.player_season_totals:
season Y's grade becomes available as historical input for games in season
Y+1 or later, never for games within season Y itself. That's why this
module's ONLY integration point is a straight LEFT JOIN into
features.player_season_totals (never into features._player_game_base or
any rolling/current-season feature) -- player_history_3yr's existing
`season < reference_season` join condition and dynamic column pickup
(season_totals_stat_cols()) then propagate these columns to
model.training_dataset / player_current_state / the live projection path
automatically, with zero further code changes, exactly as they already do
for every other stat in that table.

Player matching: clean.players.pff_id already equals PFF's own numeric
player_id (verified directly -- Bo Nix=97790, Dak Prescott=10769, Peyton
Manning=327, Drew Brees=802, all exact matches) for ~86% of active QBs.
Normalized name+position fills the gap, same technique (and same
ambiguous-match exclusion) as sql/validation/player_mapping.sql.
"""

import logging
import re

import duckdb

from config.settings import PROJECT_ROOT

logger = logging.getLogger(__name__)

PFF_PASSING_DIR = PROJECT_ROOT / "PFF" / "Passing Grades"

# output column -> source CSV column. Only the columns actually requested
# for the model -- clean.pff_passing_grades keeps a few extra identity/
# context columns (see build_clean_pff_passing_grades) but deliberately
# doesn't import PFF's whole schema just because it's there.
PFF_STAT_COLS = {
    "pff_pass_grade": "grades_pass",
    "pff_btt_rate": "btt_rate",
    "pff_twp_rate": "twp_rate",
    "pff_adj_completion_pct": "accuracy_percent",
    "pff_pressure_to_sack_rate": "pressure_to_sack_rate",
    "pff_avg_depth_of_target": "avg_depth_of_target",
    "pff_avg_time_to_throw": "avg_time_to_throw",
}


def build_clean_pff_passing_grades(con: duckdb.DuckDBPyConnection) -> None:
    if not PFF_PASSING_DIR.exists():
        raise FileNotFoundError(f"{PFF_PASSING_DIR} not found -- export PFF passing grade CSVs there first")

    csv_glob = str(PFF_PASSING_DIR / "passing_grades_*.csv").replace("'", "''")
    # TRY_CAST guards against a column being entirely blank in one year's
    # CSV producing a different inferred type than years with real numeric
    # values (union_by_name would otherwise coerce the whole column to
    # VARCHAR, which LightGBM rejects outright) -- see src/pff/ingest.py's
    # ingest_pff_export for the same fix applied generically.
    stat_select = ",\n        ".join(f"TRY_CAST(raw.{src} AS DOUBLE) AS {dst}" for dst, src in PFF_STAT_COLS.items())

    con.execute(f"""
        CREATE OR REPLACE TABLE _pff_passing_raw AS
        SELECT *, regexp_extract(filename, 'passing_grades_(\\d{{4}})\\.csv', 1)::INTEGER AS season
        FROM read_csv_auto('{csv_glob}', filename=true)
    """)

    # Normalized-name fallback, same suffix-stripping/punctuation-removal
    # convention as sql/validation/player_mapping.sql, so a player who
    # matches one way matches the other the same way.
    con.execute("""
        CREATE OR REPLACE TABLE _pff_name_norm AS
        SELECT rowid, *, lower(trim(regexp_replace(regexp_replace(player, '\\s+(Jr\\.?|Sr\\.?|III|II|IV|V)$', '', 'i'), '[^a-zA-Z0-9 ]', '', 'g'))) AS name_norm
        FROM _pff_passing_raw
    """)
    con.execute("""
        CREATE OR REPLACE TABLE _pff_players_name_norm AS
        SELECT player_id, display_name, position, pff_id,
               lower(trim(regexp_replace(regexp_replace(display_name, '\\s+(Jr\\.?|Sr\\.?|III|II|IV|V)$', '', 'i'), '[^a-zA-Z0-9 ]', '', 'g'))) AS name_norm
        FROM clean.players
    """)

    con.execute("""
        CREATE OR REPLACE TABLE _pff_id_matched AS
        SELECT raw.rowid AS raw_rowid, p.player_id AS canonical_player_id, 'exact_id' AS match_confidence
        FROM _pff_passing_raw raw
        JOIN clean.players p ON p.pff_id = CAST(raw.player_id AS VARCHAR)
    """)
    con.execute("""
        CREATE OR REPLACE TABLE _pff_name_matched AS
        WITH unmatched AS (
            SELECT n.* FROM _pff_name_norm n
            WHERE n.rowid NOT IN (SELECT raw_rowid FROM _pff_id_matched)
        ),
        pff_unique AS (
            SELECT name_norm, MIN(rowid) AS rowid, COUNT(*) AS n FROM unmatched GROUP BY name_norm HAVING COUNT(*) = 1
        ),
        players_unique AS (
            SELECT name_norm, position, MIN(player_id) AS player_id, COUNT(*) AS n
            FROM _pff_players_name_norm WHERE position = 'QB' GROUP BY name_norm, position HAVING COUNT(*) = 1
        )
        SELECT u.rowid AS raw_rowid, pu.player_id AS canonical_player_id, 'name_position' AS match_confidence
        FROM pff_unique u
        JOIN unmatched raw ON raw.rowid = u.rowid
        JOIN players_unique pu ON pu.name_norm = u.name_norm
    """)

    con.execute(f"""
        CREATE OR REPLACE TABLE clean.pff_passing_grades AS
        SELECT
            COALESCE(idm.canonical_player_id, nm.canonical_player_id) AS player_id,
            raw.season,
            raw.player AS pff_player_name,
            raw.player_id AS pff_player_id,
            raw.team_name AS pff_team,
            raw.player_game_count AS games,
            raw.dropbacks,
            raw.attempts,
            {stat_select},
            CASE WHEN idm.canonical_player_id IS NOT NULL THEN 'exact_id'
                 WHEN nm.canonical_player_id IS NOT NULL THEN 'name_position'
                 ELSE 'none' END AS match_confidence,
            CASE WHEN COALESCE(idm.canonical_player_id, nm.canonical_player_id) IS NOT NULL
                 THEN 'matched' ELSE 'unmatched_source' END AS match_status
        FROM _pff_passing_raw raw
        LEFT JOIN _pff_id_matched idm ON idm.raw_rowid = raw.rowid
        LEFT JOIN _pff_name_matched nm ON nm.raw_rowid = raw.rowid
    """)
    con.execute(
        "COMMENT ON TABLE clean.pff_passing_grades IS "
        "'one row per (pff_player_id, season); manually-exported PFF Premium Stats QB passing grades, mapped to canonical player_id where possible'"
    )

    counts = con.execute(
        "SELECT season, match_status, match_confidence, COUNT(*) FROM clean.pff_passing_grades GROUP BY 1, 2, 3 ORDER BY 1"
    ).fetchall()
    total = con.execute("SELECT COUNT(*) FROM clean.pff_passing_grades").fetchone()[0]
    unmatched = con.execute(
        "SELECT COUNT(*) FROM clean.pff_passing_grades WHERE match_status = 'unmatched_source'"
    ).fetchone()[0]
    logger.info("clean.pff_passing_grades: %d rows (%d unmatched to a canonical player_id)", total, unmatched)
    logger.debug("clean.pff_passing_grades by season/match: %s", counts)


def merge_pff_into_season_totals(con: duckdb.DuckDBPyConnection) -> None:
    """LEFT JOIN the curated PFF stat columns into
    features.player_season_totals -- see this module's docstring for why
    this specific join point (not _player_game_base) is what keeps this
    leakage-safe. Purely additive: never adds or removes a
    player_season_totals row, only populates new columns (NULL where no
    PFF match exists -- every non-QB row, plus the ~unmatched QB rows)."""
    stat_cols = list(PFF_STAT_COLS.keys())
    select_cols = ", ".join(f"pff.{c}" for c in stat_cols)

    con.execute(f"""
        CREATE OR REPLACE TABLE features.player_season_totals AS
        SELECT pst.*, {select_cols}
        FROM features.player_season_totals pst
        LEFT JOIN clean.pff_passing_grades pff
            ON pff.player_id = pst.player_id AND pff.season = pst.season AND pff.match_status = 'matched'
    """)
    con.execute(
        "COMMENT ON TABLE features.player_season_totals IS "
        "'one row per player-season (completed-season aggregate); includes PFF QB passing grade columns where matched'"
    )
    matched_rows = con.execute(
        f"SELECT COUNT(*) FROM features.player_season_totals WHERE {stat_cols[0]} IS NOT NULL"
    ).fetchone()[0]
    logger.info("features.player_season_totals: PFF columns populated for %d rows", matched_rows)


def ingest_pff_passing_grades(con: duckdb.DuckDBPyConnection) -> None:
    build_clean_pff_passing_grades(con)
    merge_pff_into_season_totals(con)
