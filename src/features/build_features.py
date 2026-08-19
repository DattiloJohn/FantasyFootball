"""Builds the features.* layer from clean.*. Base tables (joins) come from
static SQL files; the rolling-window tables are generated in Python from
src/features/rolling.py so the leakage-safe ROWS BETWEEN framing is defined
once and reused across player/team/defense rather than hand-duplicated.
"""

import logging

import duckdb

from config.settings import SQL_DIR
from src.features.rolling import build_rolling_table_sql

logger = logging.getLogger(__name__)

PLAYER_ROLLING_STATS = {
    "pass_attempts": "pass_attempts",
    "passing_yards": "passing_yards",
    "carries": "carries",
    "rushing_yards": "rushing_yards",
    "targets": "targets",
    "receptions": "receptions",
    "receiving_yards": "receiving_yards",
    "snap_pct": "snap_pct",
    "target_share": "target_share",
    "carry_share": "carry_share",
    "ppr_points": "ppr_points",
    # Added for the three-year-history feature layer (see
    # docs/three_year_history_evaluation_*.md) -- real columns that were
    # already sitting unused in clean.player_game_stats/_player_game_base,
    # or trivially-derived per-game ratios computed the same way carry_share
    # already was. Every consumer of this dict (features.player_rolling_stats,
    # model.training_dataset via build_training_dataset.py's dynamic
    # DESCRIBE-based column pickup, player_current_state.py,
    # held_out_sanity_check.py) picks these up automatically.
    "completions": "completions",
    "passing_tds": "passing_tds",
    "passing_interceptions": "passing_interceptions",
    "rushing_tds": "rushing_tds",
    "receiving_tds": "receiving_tds",
    "air_yards_share": "air_yards_share",
    "wopr": "wopr",
    "racr": "racr",
    "fumbles_lost": "fumbles_lost",
    "yards_per_carry": "yards_per_carry",
    "yards_per_target": "yards_per_target",
    "catch_rate": "catch_rate",
    "yards_per_attempt": "yards_per_attempt",
    "completion_pct": "completion_pct",
}

TEAM_ROLLING_STATS = {
    "plays": "plays",
    "pass_rate": "pass_rate",
    "points_scored": "points_scored",
    "total_yards": "total_yards",
}

DEFENSE_ROLLING_STATS = {
    "points_allowed": "points_allowed",
    "passing_yards_allowed": "passing_yards_allowed",
    "rushing_yards_allowed": "rushing_yards_allowed",
    "passing_tds_allowed": "passing_tds_allowed",
    "rushing_tds_allowed": "rushing_tds_allowed",
    "fantasy_pts_allowed_qb": "fantasy_pts_allowed_qb",
    "fantasy_pts_allowed_rb": "fantasy_pts_allowed_rb",
    "fantasy_pts_allowed_wr": "fantasy_pts_allowed_wr",
    "fantasy_pts_allowed_te": "fantasy_pts_allowed_te",
}

# (sql file, table name, grain) for the static base/passthrough tables, run in order
BASE_TABLES = [
    ("player_game_base", "_player_game_base", "internal: one row per player-game"),
    ("team_game_base", "_team_game_base", "internal: one row per team-game"),
    ("defense_game_base", "_defense_game_base", "internal: one row per team-game (defense perspective)"),
    ("game_environment", "game_environment", "one row per game"),
    ("player_season_to_date", "player_season_to_date", "one row per player-game"),
    ("player_season_totals", "player_season_totals", "one row per player-season (completed-season aggregate)"),
]


def build_features_layer(con: duckdb.DuckDBPyConnection) -> None:
    for sql_file, table, grain in BASE_TABLES:
        con.execute((SQL_DIR / "features" / f"{sql_file}.sql").read_text())
        con.execute(f"COMMENT ON TABLE features.{table} IS '{grain}'")
        row_count = con.execute(f"SELECT COUNT(*) FROM features.{table}").fetchone()[0]
        logger.info("features.%s: %d rows", table, row_count)

    con.execute(
        build_rolling_table_sql(
            target_table="features.player_rolling_stats",
            source_table="features._player_game_base",
            partition_cols=["player_id"],
            order_col="game_date",
            passthrough_cols=["player_id", "game_id", "season", "week", "game_date", "team", "position"],
            stats=PLAYER_ROLLING_STATS,
            availability_col="ppr_points",
        )
    )
    con.execute("COMMENT ON TABLE features.player_rolling_stats IS 'one row per player-game; trailing N-game averages, N in [3,5,8,12], excluding the current game'")
    logger.info("features.player_rolling_stats: %d rows", con.execute("SELECT COUNT(*) FROM features.player_rolling_stats").fetchone()[0])

    con.execute(
        build_rolling_table_sql(
            target_table="features.team_rolling_stats",
            source_table="features._team_game_base",
            partition_cols=["team"],
            order_col="game_date",
            passthrough_cols=["team", "game_id", "season", "week", "game_date"],
            stats=TEAM_ROLLING_STATS,
            availability_col="plays",
        )
    )
    con.execute("COMMENT ON TABLE features.team_rolling_stats IS 'one row per team-game; trailing N-game averages of pace/pass-rate/points/yards, N in [3,5,8,12]'")
    logger.info("features.team_rolling_stats: %d rows", con.execute("SELECT COUNT(*) FROM features.team_rolling_stats").fetchone()[0])

    con.execute(
        build_rolling_table_sql(
            target_table="features.defense_rolling_stats",
            source_table="features._defense_game_base",
            partition_cols=["team"],
            order_col="game_date",
            passthrough_cols=["team", "game_id", "season", "week", "game_date"],
            stats=DEFENSE_ROLLING_STATS,
            availability_col="points_allowed",
        )
    )
    con.execute("COMMENT ON TABLE features.defense_rolling_stats IS 'one row per team-game; trailing N-game averages of points/yards/TDs/fantasy-points allowed by that defense, N in [3,5,8,12]'")
    logger.info("features.defense_rolling_stats: %d rows", con.execute("SELECT COUNT(*) FROM features.defense_rolling_stats").fetchone()[0])
