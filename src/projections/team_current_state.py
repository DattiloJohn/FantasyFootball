"""Builds projections.team_current_state: one row per team, the "as of
right now" pace/rate and defense-allowed snapshot -- the team-level
counterpart to player_current_state, needed for every future week's
opponent-defense features (build_season_weekly.py looks this up once per
team and reuses it across every week that team is someone's opponent).
Same inclusive-rolling-then-latest-row technique as player_current_state.
"""

import logging

import duckdb

from config.settings import ROLLING_WINDOWS
from src.features.build_features import DEFENSE_ROLLING_STATS, TEAM_ROLLING_STATS
from src.features.rolling import build_rolling_select_sql

logger = logging.getLogger(__name__)


def _latest_row_per_team(con: duckdb.DuckDBPyConnection, table_name: str, select_sql: str) -> None:
    con.execute(f"CREATE OR REPLACE TABLE {table_name}_inclusive AS\n{select_sql}")
    con.execute(f"""
        CREATE OR REPLACE TABLE {table_name} AS
        SELECT * EXCLUDE (rn) FROM (
            SELECT *, ROW_NUMBER() OVER (PARTITION BY team ORDER BY game_date DESC, game_id DESC) AS rn
            FROM {table_name}_inclusive
        ) WHERE rn = 1
    """)


def build_team_current_state(con: duckdb.DuckDBPyConnection) -> None:
    offense_select = build_rolling_select_sql(
        source_table="features._team_game_base",
        partition_cols=["team"],
        order_col="game_date",
        passthrough_cols=["team", "game_id", "game_date"],
        stats=TEAM_ROLLING_STATS,
        availability_col="plays",
        include_current_row=True,
    )
    _latest_row_per_team(con, "projections._team_offense_latest", offense_select)

    defense_select = build_rolling_select_sql(
        source_table="features._defense_game_base",
        partition_cols=["team"],
        order_col="game_date",
        passthrough_cols=["team", "game_id", "game_date"],
        stats=DEFENSE_ROLLING_STATS,
        availability_col="points_allowed",
        include_current_row=True,
    )
    _latest_row_per_team(con, "projections._team_defense_latest", defense_select)

    # Both sides prefixed (off_/def_) -- this table holds offense and
    # defense snapshots for the same team side by side, so an unprefixed
    # games_available_last_N would be ambiguous about which side it counts.
    offense_cols = ", ".join(
        f"off.{name}_avg_last_{w} AS off_{name}_avg_last_{w}" for w in ROLLING_WINDOWS for name in TEAM_ROLLING_STATS
    )
    offense_avail = ", ".join(f"COALESCE(off.games_available_last_{w}, 0) AS off_games_available_last_{w}" for w in ROLLING_WINDOWS)
    defense_cols = ", ".join(
        f"def.{name}_avg_last_{w} AS def_{name}_avg_last_{w}" for w in ROLLING_WINDOWS for name in DEFENSE_ROLLING_STATS
    )
    defense_avail = ", ".join(f"COALESCE(def.games_available_last_{w}, 0) AS def_games_available_last_{w}" for w in ROLLING_WINDOWS)

    con.execute(f"""
        CREATE OR REPLACE TABLE projections.team_current_state AS
        SELECT
            all_teams.team,
            {offense_cols},
            {offense_avail},
            {defense_cols},
            {defense_avail}
        FROM (SELECT DISTINCT team FROM clean.teams) all_teams
        LEFT JOIN projections._team_offense_latest off ON off.team = all_teams.team
        LEFT JOIN projections._team_defense_latest def ON def.team = all_teams.team
    """)
    con.execute(
        "COMMENT ON TABLE projections.team_current_state IS "
        "'one row per team, as-of-right-now offensive pace and defense-allowed snapshot'"
    )
    row_count = con.execute("SELECT COUNT(*) FROM projections.team_current_state").fetchone()[0]
    logger.info("projections.team_current_state: %d rows", row_count)
