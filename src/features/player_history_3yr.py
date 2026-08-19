"""Builds features.player_history_3yr: one row per (reference_season,
player_id), giving the model access to a player's previous three completed
seasons -- see docs/three_year_history_evaluation_*.md for the full design
rationale and brief.

Grounded entirely in features.player_season_totals (a completed-season
aggregate), self-joined three times with a strict `season < reference_season`
condition -- the leakage guard brief §16 asks for. reference_season is a
parameter, never hardcoded: the exact same function call
(build_player_history_3yr(con, weights=...)) produces the live 2026
snapshot and every historical walk-forward-backtest fold's row set, so there
is no separate code path that could drift between "live" and "backtest" and
accidentally leak (see brief §17).

Column set is generated dynamically from features.player_season_totals'
actual columns (brief §20's explicit "do not hard-code a manually selected
list") -- every stat in that table gets a _y1/_y2/_y3 version and a has_y1/
has_y2/has_y3 flag automatically; only a short, explicit list of primary
usage/production stats (PRIMARY_STATS) gets trend-delta and weighted-blend
columns, matching brief §6's own examples rather than exploding every one of
~39 stats into 3 extra derived columns apiece.
"""

import logging

import duckdb

logger = logging.getLogger(__name__)

EXCLUDE_FROM_HISTORY_STATS = {"player_id", "season", "position", "team", "games_played"}

# Trend/weighted columns are scoped to these -- the primary usage/production
# signals brief §6/§7/§12 actually give examples for. Per-game (not total)
# for counting stats, so a player who simply missed games doesn't show a
# fake "decline" purely from a lower season total.
PRIMARY_STATS = [
    "ppr_points_per_game",
    "targets_per_game",
    "carries_per_game",
    "target_share",
    "carry_share",
    "snap_pct",
]

DEFAULT_WEIGHTS = (1 / 3, 1 / 3, 1 / 3)  # equal-weighted -- a neutral default until Phase 4's backtest picks a winner


def season_totals_stat_cols(con: duckdb.DuckDBPyConnection) -> list[str]:
    return [
        r[0] for r in con.execute("DESCRIBE features.player_season_totals").fetchall()
        if r[0] not in EXCLUDE_FROM_HISTORY_STATS
    ]


def build_player_history_3yr(
    con: duckdb.DuckDBPyConnection,
    earliest_reference_season: int,
    latest_reference_season: int,
    weights: tuple[float, float, float] = DEFAULT_WEIGHTS,
) -> None:
    """weights: (w1, w2, w3) applied to y1/y2/y3 in the weighted-blend
    columns -- renormalized over whichever of y1/y2/y3 are actually present
    for a given player (a 2nd-year player's weighted blend uses only y1/y2,
    reweighted to sum to 1, rather than going NULL just because y3 doesn't
    exist -- brief §9's missing-seasons handling applied to the weighted
    feature specifically)."""
    stat_cols = season_totals_stat_cols(con)

    con.execute(f"""
        CREATE OR REPLACE TABLE features._history_reference_seasons AS
        SELECT UNNEST(GENERATE_SERIES({earliest_reference_season}, {latest_reference_season})) AS reference_season
    """)
    con.execute("""
        CREATE OR REPLACE TABLE features._history_player_universe AS
        SELECT DISTINCT player_id FROM features.player_season_totals
    """)
    con.execute("""
        CREATE OR REPLACE TABLE features._history_grid AS
        SELECT rs.reference_season, pu.player_id
        FROM features._history_reference_seasons rs
        CROSS JOIN features._history_player_universe pu
    """)

    yn_cols = ",\n        ".join(
        f"y{n}.{stat} AS {stat}_y{n}" for n in (1, 2, 3) for stat in stat_cols
    )
    has_cols = ",\n        ".join(
        f"(y{n}.games_played IS NOT NULL) AS has_y{n}" for n in (1, 2, 3)
    )
    games_played_cols = ",\n        ".join(
        f"y{n}.games_played AS games_played_y{n}" for n in (1, 2, 3)
    )

    trend_cols_parts = []
    weighted_cols_parts = []
    w1, w2, w3 = weights
    for stat in PRIMARY_STATS:
        trend_cols_parts.append(f"(y1.{stat} - y2.{stat}) AS {stat}_change_y1_y2")
        trend_cols_parts.append(f"(y2.{stat} - y3.{stat}) AS {stat}_change_y2_y3")
        trend_cols_parts.append(f"(y1.{stat} - y3.{stat}) AS {stat}_change_y1_y3")

        weighted_num = (
            f"(COALESCE(y1.{stat}, 0) * {w1} * (CASE WHEN y1.{stat} IS NOT NULL THEN 1 ELSE 0 END)"
            f" + COALESCE(y2.{stat}, 0) * {w2} * (CASE WHEN y2.{stat} IS NOT NULL THEN 1 ELSE 0 END)"
            f" + COALESCE(y3.{stat}, 0) * {w3} * (CASE WHEN y3.{stat} IS NOT NULL THEN 1 ELSE 0 END))"
        )
        weighted_denom = (
            f"NULLIF({w1} * (CASE WHEN y1.{stat} IS NOT NULL THEN 1 ELSE 0 END)"
            f" + {w2} * (CASE WHEN y2.{stat} IS NOT NULL THEN 1 ELSE 0 END)"
            f" + {w3} * (CASE WHEN y3.{stat} IS NOT NULL THEN 1 ELSE 0 END), 0)"
        )
        weighted_cols_parts.append(f"({weighted_num} / {weighted_denom}) AS {stat}_weighted")

    trend_cols = ",\n        ".join(trend_cols_parts)
    weighted_cols = ",\n        ".join(weighted_cols_parts)

    con.execute(f"""
        CREATE OR REPLACE TABLE features.player_history_3yr AS
        SELECT
            g.reference_season,
            g.player_id,
            {has_cols},
            {games_played_cols},
            {yn_cols},
            {trend_cols},
            {weighted_cols}
        FROM features._history_grid g
        LEFT JOIN features.player_season_totals y1 ON y1.player_id = g.player_id AND y1.season = g.reference_season - 1
        LEFT JOIN features.player_season_totals y2 ON y2.player_id = g.player_id AND y2.season = g.reference_season - 2
        LEFT JOIN features.player_season_totals y3 ON y3.player_id = g.player_id AND y3.season = g.reference_season - 3
    """)
    con.execute(
        "COMMENT ON TABLE features.player_history_3yr IS "
        "'one row per (reference_season, player_id); y1/y2/y3 = the 1st/2nd/3rd completed season strictly before reference_season, plus has_yN flags, trend deltas, and weighted blends for primary usage/production stats'"
    )
    row_count = con.execute("SELECT COUNT(*) FROM features.player_history_3yr").fetchone()[0]
    has_any = con.execute(
        "SELECT COUNT(*) FROM features.player_history_3yr WHERE has_y1 OR has_y2 OR has_y3"
    ).fetchone()[0]
    logger.info(
        "features.player_history_3yr: %d rows (reference_season %d-%d, weights=%s), %d with at least one prior season",
        row_count, earliest_reference_season, latest_reference_season, weights, has_any,
    )
