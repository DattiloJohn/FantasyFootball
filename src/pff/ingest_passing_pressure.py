"""PFF Passing Pressure: situational passing splits (blitz / no-blitz /
under-pressure / no-pressure), QB only.

Excludes from every situational prefix: defense/tackle/coverage grades
(*_grades_coverage_defense, *_grades_defense, *_grades_defense_penalty,
*_grades_overall_tackle, *_grades_tackle, *_grades_pass_rush_defense) --
these belong to the DEFENDER involved in the play, not the passer, and are
structurally never populated for a QB's own row in this export (verified
against a real 2025 sample: blank for every case checked). Also excludes
*_grades_pass_route (a receiver's route grade, not the passer's) and
*_grades_hands_drop (the target's drop grade). Also excludes the
unprefixed grades_offense/grades_pass/grades_run/grades_hands_fumble/
franchise_id/declined_penalties/penalties -- the first four are exact
duplicates of the same player-season's values already ingested from
src/pff/ingest_passing_grades.py (PFF repeats the season base grade in
every report); franchise_id is a team ID, not a stat.
"""

import duckdb

from config.settings import PROJECT_ROOT
from src.pff.ingest import ingest_pff_export

PFF_PASSING_PRESSURE_DIR = PROJECT_ROOT / "PFF" / "Passing Pressure"

_SITUATIONAL_PREFIXES = ["blitz", "no_blitz", "pressure", "no_pressure"]
_SITUATIONAL_METRICS = [
    "accuracy_percent", "aimed_passes", "attempts", "avg_depth_of_target", "avg_time_to_throw",
    "bats", "big_time_throws", "btt_rate", "completion_percent", "completions",
    "def_gen_pressures", "drop_rate", "dropbacks", "dropbacks_percent", "drops", "epa",
    "first_downs", "grades_hands_fumble", "grades_offense", "grades_offense_penalty",
    "grades_pass", "grades_run", "hit_as_threw", "interceptions", "passing_snaps",
    "positive_epa_percent", "pressure_to_sack_rate", "qb_rating", "sack_percent", "sacks",
    "scrambles", "spikes", "thrown_aways", "touchdowns", "turnover_worthy_plays", "twp_rate",
    "yards", "ypa",
]

PFF_PASSING_PRESSURE_STAT_COLS = {"base_dropbacks": "base_dropbacks"}
for _prefix in _SITUATIONAL_PREFIXES:
    for _metric in _SITUATIONAL_METRICS:
        _src = f"{_prefix}_{_metric}"
        PFF_PASSING_PRESSURE_STAT_COLS[_src] = _src


def ingest_pff_passing_pressure(con: duckdb.DuckDBPyConnection) -> None:
    ingest_pff_export(
        con,
        directory=PFF_PASSING_PRESSURE_DIR,
        filename_glob="passing_pressure_*.csv",
        season_regex=r"passing_pressure_(\d{4})\.csv",
        clean_table="clean.pff_passing_pressure",
        output_prefix="pff_pp_",
        stat_cols=PFF_PASSING_PRESSURE_STAT_COLS,
        table_comment="one row per (pff_player_id, season); PFF Premium Stats QB passing-pressure situational splits (blitz/pressure), mapped to canonical player_id where possible",
    )
