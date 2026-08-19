"""Fetches ESPN's public season-long default-league projections and writes
validation.external_projections. Raw stat projections are decoded via
espn_stat_map.STAT_ID_NAME and PPR points are recomputed from scratch with
config.scoring.calculate_ppr_points -- the same scoring function the rest of
this pipeline uses -- rather than trusting ESPN's own appliedTotal, so the
comparison in comparison.py is guaranteed apples-to-apples scoring (brief
"Important Scoring Requirement": never compare incompatible scoring systems).

No separate sql/validation/*.sql DDL file for this table -- it's built
entirely from a fetched+decoded dataframe, the same situation
src/projections/season_long.py is in, which follows the same
register-a-dataframe-then-CREATE-OR-REPLACE-TABLE pattern with no .sql file
of its own.
"""

import logging
from datetime import datetime, timezone

import duckdb
import pandas as pd

from config.scoring import SCORING_VERSION, calculate_ppr_points
from src.benchmarking.espn_client import fetch_season_projections
from src.benchmarking.espn_stat_map import (
    POSITION_ID_NAME,
    PRO_TEAM_ABBR_TO_NFLVERSE,
    PRO_TEAM_ID_ABBR,
    stats_dict_to_scoring_stats,
)

logger = logging.getLogger(__name__)


def _season_total_projection_block(player: dict, season: int) -> dict | None:
    """ESPN's `stats` array holds every week/season x actual/projected combo
    for this player. We want the one and only season-total *projection*:
    statSourceId=1 (projected, not actual), statSplitTypeId=0 (season total,
    not a single week), seasonId=<the season we asked for>."""
    for block in player.get("stats", []):
        if block.get("seasonId") == season and block.get("statSourceId") == 1 and block.get("statSplitTypeId") == 0:
            return block
    return None


def _normalize_team(pro_team_id: int) -> str | None:
    abbr = PRO_TEAM_ID_ABBR.get(pro_team_id)
    if abbr is None:
        return None
    return PRO_TEAM_ABBR_TO_NFLVERSE.get(abbr, abbr)


def build_external_projections(con: duckdb.DuckDBPyConnection, season: int) -> None:
    raw_players = fetch_season_projections(season)
    retrieved_at = datetime.now(timezone.utc)

    rows = []
    skipped_no_projection = 0
    for entry in raw_players:
        player = entry.get("player", {})
        position = POSITION_ID_NAME.get(player.get("defaultPositionId"))
        if position is None:
            continue  # not QB/RB/WR/TE (K, D/ST, etc.) -- out of scope

        block = _season_total_projection_block(player, season)
        if block is None:
            skipped_no_projection += 1
            continue

        scoring_stats = stats_dict_to_scoring_stats(block.get("stats", {}))
        rows.append({
            "season": season,
            "source": "espn",
            "source_player_id": str(player["id"]),
            "source_player_name": player.get("fullName"),
            "source_position": position,
            "source_team": _normalize_team(player.get("proTeamId")),
            "retrieved_at": retrieved_at,
            **scoring_stats,
            "espn_applied_total": block.get("appliedTotal"),
            "ppr_projection": round(calculate_ppr_points(scoring_stats), 2),
            "scoring_version": SCORING_VERSION,
        })

    if skipped_no_projection:
        logger.info("ESPN season=%d: %d QB/RB/WR/TE with no season-total projection block (skipped)", season, skipped_no_projection)

    df = pd.DataFrame(rows)
    con.register("_external_projections_incoming", df)
    con.execute("""
        CREATE OR REPLACE TABLE validation.external_projections AS
        SELECT * FROM _external_projections_incoming
    """)
    con.unregister("_external_projections_incoming")
    con.execute(
        "COMMENT ON TABLE validation.external_projections IS "
        "'one row per (season, source, source_player_id); raw projected stats + PPR recomputed under our own scoring config'"
    )

    row_count = con.execute("SELECT COUNT(*) FROM validation.external_projections").fetchone()[0]
    by_position = con.execute(
        "SELECT source_position, COUNT(*) FROM validation.external_projections GROUP BY 1 ORDER BY 1"
    ).fetchall()
    logger.info("validation.external_projections: %d rows, by position: %s", row_count, by_position)
