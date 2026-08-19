"""PFF Rushing Grades: RB (PFF labels this 'HB', normalized to 'RB' in
src/pff/ingest.py)/WR/QB rushing-specific advanced stats. Excludes only
identity columns and franchise_id -- everything else is genuinely new
(no overlap with the QB passing exports).
"""

import duckdb

from config.settings import PROJECT_ROOT
from src.pff.ingest import ingest_pff_export

PFF_RUSHING_DIR = PROJECT_ROOT / "PFF" / "Rushing Grades"

PFF_RUSHING_STAT_COLS = {
    c: c for c in [
        "attempts", "avoided_tackles", "breakaway_attempts", "breakaway_percent", "breakaway_yards",
        "declined_penalties", "designed_yards", "drops", "elu_recv_mtf", "elu_rush_mtf", "elu_yco",
        "elusive_rating", "explosive", "first_downs", "fumbles", "gap_attempts",
        "grades_hands_fumble", "grades_offense", "grades_offense_penalty", "grades_pass",
        "grades_pass_block", "grades_pass_route", "grades_run", "grades_run_block", "longest",
        "penalties", "rec_yards", "receptions", "routes", "run_plays", "scramble_yards",
        "scrambles", "targets", "total_touches", "touchdowns", "yards", "yards_after_contact",
        "yco_attempt", "ypa", "yprr", "zone_attempts",
    ]
}


def ingest_pff_rushing_grades(con: duckdb.DuckDBPyConnection) -> None:
    ingest_pff_export(
        con,
        directory=PFF_RUSHING_DIR,
        filename_glob="rushing_summary_*.csv",
        season_regex=r"rushing_summary_(\d{4})\.csv",
        clean_table="clean.pff_rushing_grades",
        output_prefix="pff_rush_",
        stat_cols=PFF_RUSHING_STAT_COLS,
        table_comment="one row per (pff_player_id, season); PFF Premium Stats rushing advanced stats, mapped to canonical player_id where possible",
    )
