"""Builds projections.player_current_state -- see
sql/projections/player_current_state.sql for the grain/design rationale.
The rolling (last-N-games) portion is generated here rather than as a
static .sql file because it reuses src/features/rolling.py's
include_current_row option (build_rolling_select_sql), not new logic.
"""

import logging

import duckdb

from config.settings import ROLLING_WINDOWS, SQL_DIR
from src.features.build_features import PLAYER_ROLLING_STATS
from src.features.rolling import build_rolling_select_sql
from src.projections.build_season_weekly import PROJECTION_SEASON

logger = logging.getLogger(__name__)


def _history_3yr_cols(con: duckdb.DuckDBPyConnection) -> str:
    """Every features.player_history_3yr column except its join keys,
    aliased with an h3. prefix -- picked up dynamically (same technique as
    build_training_dataset.py's _aliased_cols) so this stays in sync with
    whatever stats/trend/weighted columns that table actually has, without
    a manually maintained list."""
    cols = [
        r[0] for r in con.execute("DESCRIBE features.player_history_3yr").fetchall()
        if r[0] not in ("player_id", "reference_season")
    ]
    return ", ".join(f"h3.{c} AS {c}" for c in cols)


def build_player_current_state(con: duckdb.DuckDBPyConnection) -> None:
    con.execute((SQL_DIR / "projections" / "player_current_state.sql").read_text())

    rolling_select = build_rolling_select_sql(
        source_table="features._player_game_base",
        partition_cols=["player_id"],
        order_col="game_date",
        passthrough_cols=["player_id", "game_id", "game_date"],
        stats=PLAYER_ROLLING_STATS,
        availability_col="ppr_points",
        include_current_row=True,
    )
    con.execute(f"CREATE OR REPLACE TABLE projections._player_rolling_inclusive AS\n{rolling_select}")
    con.execute("""
        CREATE OR REPLACE TABLE projections._player_rolling_latest AS
        SELECT * EXCLUDE (rn) FROM (
            SELECT *, ROW_NUMBER() OVER (PARTITION BY player_id ORDER BY game_date DESC, game_id DESC) AS rn
            FROM projections._player_rolling_inclusive
        ) WHERE rn = 1
    """)

    # Count-type columns (games_available_last_N, games_played_*) must be 0
    # -- not NULL -- for a player with no qualifying history, to match how
    # the historical training data represents "zero games so far": COUNT()
    # over an empty window frame is 0 in SQL, never NULL. The trained model
    # never saw NULL for these columns (only ever a real 0-N integer), so
    # feeding it a genuine NULL here would hit an untrained code path
    # instead of the "no history yet" case it actually is.
    rolling_stat_cols = ", ".join(
        f"prl.{name}_avg_last_{w} AS {name}_avg_last_{w}"
        for w in ROLLING_WINDOWS
        for name in PLAYER_ROLLING_STATS
    )
    games_available_cols = ", ".join(
        f"COALESCE(prl.games_available_last_{w}, 0) AS games_available_last_{w}" for w in ROLLING_WINDOWS
    )
    history_cols = _history_3yr_cols(con)

    con.execute(f"""
        CREATE OR REPLACE TABLE projections.player_current_state AS
        SELECT
            u.player_id,
            u.display_name,
            u.position,
            u.team,
            u.draft_round,
            u.draft_pick,
            u.birth_date,
            {rolling_stat_cols},
            {games_available_cols},
            NULL::DOUBLE AS ppr_points_season_to_date_avg,
            0::BIGINT AS games_played_season_to_date,
            NULL::DOUBLE AS targets_season_to_date_avg,
            NULL::DOUBLE AS carries_season_to_date_avg,
            NULL::DOUBLE AS snap_pct_season_to_date_avg,
            cs.ppr_points_career_avg_to_date,
            COALESCE(cs.games_played_career_to_date, 0) AS games_played_career_to_date,
            cs.ppr_points_prior_season_avg,
            COALESCE(cs.games_played_prior_season, 0) AS games_played_prior_season,
            {history_cols},
            prl.game_date AS as_of_date
        FROM projections._player_universe u
        LEFT JOIN projections._player_rolling_latest prl ON prl.player_id = u.player_id
        LEFT JOIN projections._player_career_state cs ON cs.player_id = u.player_id
        LEFT JOIN features.player_history_3yr h3 ON h3.player_id = u.player_id AND h3.reference_season = {PROJECTION_SEASON}
    """)
    con.execute(
        "COMMENT ON TABLE projections.player_current_state IS "
        "'one row per active QB/RB/WR/TE, as-of-right-now feature snapshot for generating future-week projections'"
    )
    row_count = con.execute("SELECT COUNT(*) FROM projections.player_current_state").fetchone()[0]
    rookie_count = con.execute(
        "SELECT COUNT(*) FROM projections.player_current_state WHERE as_of_date IS NULL"
    ).fetchone()[0]
    logger.info("projections.player_current_state: %d rows (%d with no NFL game history)", row_count, rookie_count)
