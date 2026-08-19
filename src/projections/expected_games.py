"""Builds projections.expected_games: expected_games and probability_playing
per player, via empirical-Bayes shrinkage (see
sql/projections/expected_games.sql for the design rationale -- same pattern
as model.baseline_projections.baseline_position_adjusted).
"""

import logging

import duckdb

from config.settings import SQL_DIR

logger = logging.getLogger(__name__)

# "Seasons worth of trust" given to the position average -- a player with K
# seasons of their own history is weighted 50/50 against the position
# average; more history and their own rate dominates.
GAMES_SHRINKAGE_K = 1.0

MAX_GAMES = 17
MIN_GAMES = 1


def build_expected_games(con: duckdb.DuckDBPyConnection) -> None:
    con.execute((SQL_DIR / "projections" / "expected_games.sql").read_text())

    overall_avg_games = con.execute(
        "SELECT AVG(games_most_recent) FROM projections._player_recent_games_played"
    ).fetchone()[0]

    con.execute(f"""
        CREATE OR REPLACE TABLE projections.expected_games AS
        SELECT
            u.player_id,
            u.position,
            dt.depth_tier,
            LEAST({MAX_GAMES}, GREATEST({MIN_GAMES},
                (
                    COALESCE(rgp.games_both_seasons, 0)
                    + {GAMES_SHRINKAGE_K} * COALESCE(pos_tier.avg_games_played, {overall_avg_games})
                ) / (COALESCE(rgp.n_seasons_present, 0) + {GAMES_SHRINKAGE_K})
            )) AS expected_games,
            COALESCE(rgp.n_seasons_present, 0) AS seasons_of_history_used
        FROM projections._player_universe u
        LEFT JOIN projections._player_recent_games_played rgp ON rgp.player_id = u.player_id
        LEFT JOIN projections._player_depth_tier dt ON dt.player_id = u.player_id
        LEFT JOIN projections._position_tier_avg_games_played pos_tier
            ON pos_tier.position = u.position AND pos_tier.tier = dt.depth_tier
    """)
    con.execute("""
        ALTER TABLE projections.expected_games ADD COLUMN probability_playing DOUBLE
    """)
    con.execute(f"""
        UPDATE projections.expected_games SET probability_playing = expected_games / {MAX_GAMES}
    """)
    con.execute(
        "COMMENT ON TABLE projections.expected_games IS "
        "'one row per player; expected season games played via empirical-Bayes shrinkage toward position average'"
    )
    row_count = con.execute("SELECT COUNT(*) FROM projections.expected_games").fetchone()[0]
    logger.info("projections.expected_games: %d rows", row_count)
