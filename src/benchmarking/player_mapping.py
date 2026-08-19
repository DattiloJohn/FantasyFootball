"""Builds validation.player_mapping -- see sql/validation/player_mapping.sql
for the matching strategy (exact espn_id join, falling back to normalized
name+position for the gap, ambiguous matches excluded rather than guessed
at).

Every player in projections.season_long gets a row (match_status='matched'
or 'unmatched_mine' if ESPN has no equivalent), and every ESPN player with
no canonical match gets a source-only row (match_status='unmatched_source')
-- unmatched rows are visible, not silently dropped.
"""

import logging

import duckdb

from config.settings import SQL_DIR

logger = logging.getLogger(__name__)


def build_player_mapping(con: duckdb.DuckDBPyConnection) -> None:
    con.execute((SQL_DIR / "validation" / "player_mapping.sql").read_text())

    con.execute("""
        CREATE OR REPLACE TABLE validation.player_mapping AS
        SELECT
            sl.player_id AS canonical_player_id,
            'espn' AS source,
            c.source_player_id,
            COALESCE(c.match_confidence, 'none') AS match_confidence,
            CASE WHEN c.source_player_id IS NOT NULL THEN 'matched' ELSE 'unmatched_mine' END AS match_status
        FROM projections.season_long sl
        LEFT JOIN validation._player_mapping_candidates c ON c.player_id = sl.player_id
        UNION ALL
        SELECT
            NULL AS canonical_player_id,
            'espn' AS source,
            e.source_player_id,
            'none' AS match_confidence,
            'unmatched_source' AS match_status
        FROM validation._player_mapping_espn_norm e
        WHERE e.source_player_id NOT IN (SELECT source_player_id FROM validation._player_mapping_candidates)
    """)
    con.execute(
        "COMMENT ON TABLE validation.player_mapping IS "
        "'canonical player_id <-> external source player_id crosswalk, one row per canonical player per source plus source-only unmatched rows'"
    )

    counts = con.execute(
        "SELECT match_status, match_confidence, COUNT(*) FROM validation.player_mapping GROUP BY 1, 2 ORDER BY 1, 2"
    ).fetchall()
    logger.info("validation.player_mapping: %s", counts)
