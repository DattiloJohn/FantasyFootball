"""Generic PFF Premium Stats CSV ingestion -- shared by every category
(passing pressure, receiving, rushing; src/pff/ingest_passing_grades.py
predates this and is left as its own already-tested module rather than
refactored to match, per "don't touch working code without a reason"). See
that module's docstring for the full leakage-safety rationale: this is
season-grain data, so the ONLY safe integration point is a LEFT JOIN into
features.player_season_totals, never features._player_game_base --
player_history_3yr's existing `season < reference_season` join and dynamic
column pickup do the rest with zero further code changes.

PFF labels running backs 'HB', not 'RB' -- normalized here so the
name+position fallback match actually works for that position; verified
empirically across all three new export types before writing this.
"""

import logging
from pathlib import Path

import duckdb

logger = logging.getLogger(__name__)

# PFF's own position codes, normalized to this pipeline's convention.
POSITION_NORMALIZE = {"HB": "RB"}


def _normalize_position_sql(col: str) -> str:
    cases = " ".join(f"WHEN {col} = '{pff_pos}' THEN '{ours}'" for pff_pos, ours in POSITION_NORMALIZE.items())
    return f"CASE {cases} ELSE {col} END"


def ingest_pff_export(
    con: duckdb.DuckDBPyConnection,
    *,
    directory: Path,
    filename_glob: str,
    season_regex: str,
    clean_table: str,
    output_prefix: str,
    stat_cols: dict[str, str],
    table_comment: str,
) -> None:
    """Loads every CSV in `directory` matching `filename_glob`, extracts
    season from the filename via `season_regex` (must have one capture
    group), maps players onto the canonical player_id (exact pff_id match
    first, normalized-name+position fallback for the gap -- ambiguous
    matches excluded rather than guessed at, same as
    sql/validation/player_mapping.sql), writes `clean_table`, then merges
    `stat_cols` (output_col -> source_col) into
    features.player_season_totals with an `{output_prefix}` prefix.

    union_by_name=true handles PFF's own schema drift across years (e.g.
    passing_pressure_2010.csv is missing a handful of columns that
    2011+ has) -- missing columns become NULL for years that lack them,
    not a hard failure.
    """
    if not directory.exists():
        raise FileNotFoundError(f"{directory} not found")

    csv_glob = str(directory / filename_glob).replace("'", "''")

    con.execute(f"""
        CREATE OR REPLACE TABLE _pff_import_raw AS
        SELECT *, regexp_extract(filename, '{season_regex}', 1)::INTEGER AS season,
               {_normalize_position_sql('position')} AS position_normalized
        FROM read_csv_auto('{csv_glob}', filename=true, union_by_name=true)
    """)

    con.execute("""
        CREATE OR REPLACE TABLE _pff_import_name_norm AS
        SELECT rowid, *, lower(trim(regexp_replace(regexp_replace(player, '\\s+(Jr\\.?|Sr\\.?|III|II|IV|V)$', '', 'i'), '[^a-zA-Z0-9 ]', '', 'g'))) AS name_norm
        FROM _pff_import_raw
    """)
    con.execute("""
        CREATE OR REPLACE TABLE _pff_import_players_name_norm AS
        SELECT player_id, display_name, position, pff_id,
               lower(trim(regexp_replace(regexp_replace(display_name, '\\s+(Jr\\.?|Sr\\.?|III|II|IV|V)$', '', 'i'), '[^a-zA-Z0-9 ]', '', 'g'))) AS name_norm
        FROM clean.players
    """)

    con.execute("""
        CREATE OR REPLACE TABLE _pff_import_id_matched AS
        SELECT raw.rowid AS raw_rowid, p.player_id AS canonical_player_id, 'exact_id' AS match_confidence
        FROM _pff_import_raw raw
        JOIN clean.players p ON p.pff_id = CAST(raw.player_id AS VARCHAR)
    """)
    con.execute("""
        CREATE OR REPLACE TABLE _pff_import_name_matched AS
        WITH unmatched AS (
            SELECT n.* FROM _pff_import_name_norm n
            WHERE n.rowid NOT IN (SELECT raw_rowid FROM _pff_import_id_matched)
        ),
        pff_unique AS (
            SELECT name_norm, position_normalized, MIN(rowid) AS rowid, COUNT(*) AS n
            FROM unmatched GROUP BY name_norm, position_normalized HAVING COUNT(*) = 1
        ),
        players_unique AS (
            SELECT name_norm, position, MIN(player_id) AS player_id, COUNT(*) AS n
            FROM _pff_import_players_name_norm GROUP BY name_norm, position HAVING COUNT(*) = 1
        )
        SELECT u.rowid AS raw_rowid, pu.player_id AS canonical_player_id, 'name_position' AS match_confidence
        FROM pff_unique u
        JOIN unmatched raw ON raw.rowid = u.rowid
        JOIN players_unique pu ON pu.name_norm = u.name_norm AND pu.position = u.position_normalized
    """)

    # TRY_CAST to DOUBLE explicitly rather than trusting DuckDB's per-file
    # type inference across the union_by_name glob -- a column that's
    # entirely blank in one year's CSV (real gap, not a data error; PFF's
    # own schema drifts slightly year to year, e.g. passing_pressure_2010
    # is missing several sub-columns 2011+ has) gets inferred as a
    # different type in that file than in years where it has real numeric
    # values, and the union produces VARCHAR for the whole column --
    # LightGBM then rejects it outright. TRY_CAST converts any genuinely
    # non-numeric value to NULL instead of crashing, which is the correct
    # behavior for a column PFF didn't populate that year.
    stat_select = ",\n        ".join(f"TRY_CAST(raw.{src} AS DOUBLE) AS {dst}" for dst, src in stat_cols.items())
    con.execute(f"""
        CREATE OR REPLACE TABLE {clean_table} AS
        SELECT
            COALESCE(idm.canonical_player_id, nm.canonical_player_id) AS player_id,
            raw.season,
            raw.player AS pff_player_name,
            raw.player_id AS pff_player_id,
            raw.position_normalized AS pff_position,
            raw.team_name AS pff_team,
            raw.player_game_count AS games,
            {stat_select},
            CASE WHEN idm.canonical_player_id IS NOT NULL THEN 'exact_id'
                 WHEN nm.canonical_player_id IS NOT NULL THEN 'name_position'
                 ELSE 'none' END AS match_confidence,
            CASE WHEN COALESCE(idm.canonical_player_id, nm.canonical_player_id) IS NOT NULL
                 THEN 'matched' ELSE 'unmatched_source' END AS match_status
        FROM _pff_import_raw raw
        LEFT JOIN _pff_import_id_matched idm ON idm.raw_rowid = raw.rowid
        LEFT JOIN _pff_import_name_matched nm ON nm.raw_rowid = raw.rowid
    """)
    con.execute(f"COMMENT ON TABLE {clean_table} IS '{table_comment}'")

    total = con.execute(f"SELECT COUNT(*) FROM {clean_table}").fetchone()[0]
    unmatched = con.execute(f"SELECT COUNT(*) FROM {clean_table} WHERE match_status = 'unmatched_source'").fetchone()[0]
    logger.info("%s: %d rows (%d unmatched to a canonical player_id)", clean_table, total, unmatched)

    # A column PFF exports but never populates in ANY season carries no
    # information, yet still propagates: player_season_totals picks it up,
    # player_history_3yr fans it out to _y1/_y2/_y3, and it lands in
    # model.training_dataset as three all-NULL feature columns. That
    # happened for real with no_pressure_pressure_to_sack_rate (a
    # pressure-to-sack rate on plays with no pressure is undefined, so PFF
    # ships the column empty). Dropped here rather than downstream, so the
    # dead column never enters the feature layer at all -- and reported, so
    # a genuine ingestion failure isn't silently swallowed as "empty".
    empty_cols = [
        c for c in stat_cols
        if con.execute(f"SELECT COUNT({c}) FROM {clean_table}").fetchone()[0] == 0
    ]
    if empty_cols:
        logger.warning(
            "%s: %d column(s) are NULL in every row and will NOT be merged into "
            "features.player_season_totals: %s",
            clean_table, len(empty_cols), ", ".join(empty_cols),
        )
    merge_stat_cols = [c for c in stat_cols if c not in empty_cols]
    if not merge_stat_cols:
        raise ValueError(f"{clean_table}: every stat column is empty -- check the PFF export")

    merge_cols = ", ".join(f"pff.{c} AS {output_prefix}{c}" for c in merge_stat_cols)
    con.execute(f"""
        CREATE OR REPLACE TABLE features.player_season_totals AS
        SELECT pst.*, {merge_cols}
        FROM features.player_season_totals pst
        LEFT JOIN {clean_table} pff
            ON pff.player_id = pst.player_id AND pff.season = pst.season AND pff.match_status = 'matched'
    """)
    populated = con.execute(
        f"SELECT COUNT(*) FROM features.player_season_totals WHERE {output_prefix}{merge_stat_cols[0]} IS NOT NULL"
    ).fetchone()[0]
    logger.info("features.player_season_totals: %s* columns populated for %d rows", output_prefix, populated)

    for tmp in ("_pff_import_raw", "_pff_import_name_norm", "_pff_import_players_name_norm",
                "_pff_import_id_matched", "_pff_import_name_matched"):
        con.execute(f"DROP TABLE IF EXISTS {tmp}")
