"""Builds the clean.* layer from raw.* via the SQL files in sql/clean/ plus
the PPR scoring calculation (which needs config/scoring.py, so it's built in
Python rather than a static .sql file). Clean tables are always rebuilt in
full from raw -- unlike raw ingestion, this isn't season-sliced, since
rebuilding a transformation is cheap relative to the network fetch raw
ingestion does.
"""

import logging

import duckdb

from config.settings import SQL_DIR
from src.cleaning.fantasy_scoring import build_calculated_ppr_sql
from src.cleaning.franchises import CANONICAL_TEAMS, franchise_norm_sql

logger = logging.getLogger(__name__)

# Tables whose team columns arrive in a non-canonical vocabulary and are
# normalized after the table is built. Applied as a post-pass rather than
# inlined into each sql/clean/*.sql file so the alias map lives in exactly
# one place (src/cleaning/franchises.py) and cannot drift between six
# copies. The fact tables (player_game_stats, team_game_stats,
# fantasy_game_stats, players) are already canonical in raw and are listed
# anyway -- normalizing an already-canonical value is a no-op, and listing
# them means a future upstream change can't silently reintroduce the split.
FRANCHISE_COLUMNS = {
    "games": ["home_team", "away_team"],
    "player_team_week": ["team"],
    "snap_counts": ["team"],
    "injuries": ["team"],
    "depth_charts": ["team"],
    "player_game_stats": ["team", "opponent_team"],
    "team_game_stats": ["team", "opponent_team"],
    "players": ["latest_team", "draft_team"],
}

# (table name, grain) -- also drives file discovery order (sql/clean/<name>.sql)
CLEAN_TABLES = [
    ("players", "one row per player"),
    ("teams", "one row per team"),
    ("games", "one row per game"),
    ("player_team_week", "one row per player-team-week"),
    ("player_game_stats", "one row per player-game"),
    ("team_game_stats", "one row per team-game"),
    ("snap_counts", "one row per player-game"),
    ("depth_charts", "one row per player-team-week-position_slot (or per dated snapshot for the current season -- see sql/clean/depth_charts.sql)"),
    ("injuries", "one row per player-team-week (deduped to latest report)"),
]


def build_clean_layer(con: duckdb.DuckDBPyConnection) -> None:
    for table, grain in CLEAN_TABLES:
        sql_path = SQL_DIR / "clean" / f"{table}.sql"
        con.execute(sql_path.read_text())
        con.execute(f"COMMENT ON TABLE clean.{table} IS '{grain}'")
        row_count = con.execute(f"SELECT COUNT(*) FROM clean.{table}").fetchone()[0]
        logger.info("clean.%s: %d rows", table, row_count)

    _normalize_franchise_codes(con)
    _build_fantasy_game_stats(con)


def _normalize_franchise_codes(con: duckdb.DuckDBPyConnection) -> None:
    """Collapses every team column onto the one canonical franchise
    vocabulary (see src/cleaning/franchises.py for why the sources disagree
    and what it silently broke).

    clean.teams is handled separately: normalizing it merges rows rather
    than just rewriting values (LA, LAR and STL all map to LA), so it has to
    be deduplicated back to one row per franchise.
    """
    for table, columns in FRANCHISE_COLUMNS.items():
        sets = ", ".join(f"{c} = {franchise_norm_sql(c)}" for c in columns)
        con.execute(f"UPDATE clean.{table} SET {sets}")

    # Keep the row whose source code already was the canonical one (LA over
    # LAR/STL), so the surviving branding matches the franchise's current
    # identity rather than an arbitrary historical entry.
    con.execute(f"""
        CREATE OR REPLACE TABLE clean.teams AS
        SELECT * EXCLUDE (_rn) FROM (
            SELECT * EXCLUDE (team), {franchise_norm_sql('team')} AS team,
                   ROW_NUMBER() OVER (
                       PARTITION BY {franchise_norm_sql('team')}
                       ORDER BY CASE WHEN team = {franchise_norm_sql('team')} THEN 0 ELSE 1 END, team
                   ) AS _rn
            FROM clean.teams
        ) WHERE _rn = 1
    """)

    unresolved = con.execute(f"""
        SELECT DISTINCT team FROM (
            {' UNION ALL '.join(
                f'SELECT {c} AS team FROM clean.{t}'
                for t, cols in FRANCHISE_COLUMNS.items() for c in cols
            )}
        ) WHERE team IS NOT NULL AND team NOT IN ({','.join(f"'{t}'" for t in sorted(CANONICAL_TEAMS))})
        ORDER BY 1
    """).fetchdf()["team"].tolist()
    if unresolved:
        raise ValueError(
            f"Franchise normalization left non-canonical team codes: {unresolved}. "
            "Add them to FRANCHISE_ALIASES in src/cleaning/franchises.py."
        )
    n_teams = con.execute("SELECT COUNT(*) FROM clean.teams").fetchone()[0]
    logger.info("Franchise codes normalized across %d tables; clean.teams: %d rows", len(FRANCHISE_COLUMNS), n_teams)


def _build_fantasy_game_stats(con: duckdb.DuckDBPyConnection) -> None:
    from config.scoring import SCORING_VERSION

    calc_sql = build_calculated_ppr_sql()
    con.execute(f"""
        CREATE OR REPLACE TABLE clean.fantasy_game_stats AS
        SELECT
            player_id,
            game_id,
            season,
            week,
            season_type,
            team,
            fantasy_points AS source_fantasy_points_standard,
            fantasy_points_ppr AS source_ppr_points,
            ({calc_sql}) AS calculated_ppr_points,
            ABS(fantasy_points_ppr - ({calc_sql})) AS ppr_discrepancy,
            '{SCORING_VERSION}' AS scoring_version
        FROM raw.player_stats
        WHERE player_id IS NOT NULL
    """)
    con.execute(
        "COMMENT ON TABLE clean.fantasy_game_stats IS "
        "'one row per player-game; source_ppr_points vs calculated_ppr_points from config/scoring.py'"
    )
    row_count = con.execute("SELECT COUNT(*) FROM clean.fantasy_game_stats").fetchone()[0]
    logger.info("clean.fantasy_game_stats: %d rows", row_count)
