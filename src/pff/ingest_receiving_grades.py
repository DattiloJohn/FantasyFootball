"""PFF Receiving Grades: WR/TE/RB receiving-specific advanced stats.
Excludes only identity columns and franchise_id (a team ID, not a stat) --
everything else is genuinely new (no overlap with the QB-focused passing
exports), so no duplicate-column exclusion needed here.
"""

import duckdb

from config.settings import PROJECT_ROOT
from src.pff.ingest import ingest_pff_export

PFF_RECEIVING_DIR = PROJECT_ROOT / "PFF" / "Receiving Grades"

PFF_RECEIVING_STAT_COLS = {
    c: c for c in [
        "avg_depth_of_target", "avoided_tackles", "caught_percent", "contested_catch_rate",
        "contested_receptions", "contested_targets", "declined_penalties", "drop_rate", "drops",
        "epa", "first_downs", "fumbles", "grades_hands_drop", "grades_hands_fumble",
        "grades_offense", "grades_pass_block", "grades_pass_route", "inline_rate", "inline_snaps",
        "interceptions", "longest", "pass_block_rate", "pass_blocks", "pass_plays", "penalties",
        "positive_epa_percent", "receptions", "route_rate", "routes", "slot_rate", "slot_snaps",
        "targeted_qb_rating", "targets", "touchdowns", "wide_rate", "wide_snaps", "yards",
        "yards_after_catch", "yards_after_catch_per_reception", "yards_per_reception", "yprr",
    ]
}


def ingest_pff_receiving_grades(con: duckdb.DuckDBPyConnection) -> None:
    ingest_pff_export(
        con,
        directory=PFF_RECEIVING_DIR,
        filename_glob="receiving_summary_*.csv",
        season_regex=r"receiving_summary_(\d{4})\.csv",
        clean_table="clean.pff_receiving_grades",
        output_prefix="pff_rec_",
        stat_cols=PFF_RECEIVING_STAT_COLS,
        table_comment="one row per (pff_player_id, season); PFF Premium Stats receiving advanced stats, mapped to canonical player_id where possible",
    )
