"""Independently recomputes PPR from a hand-built ESPN raw-stat-ID dict and
checks it matches a hand-computed total -- same "recompute from scratch,
don't just agree with the code under test" spirit as test_leakage.py, and
the same check performed live against a real ESPN response during
development (see espn_stat_map.py's docstring).
"""

from config.scoring import calculate_ppr_points
from src.benchmarking.espn_stat_map import stats_dict_to_scoring_stats

TOLERANCE = 1e-6


def test_rb_stat_line_matches_hand_computed_ppr():
    # A plausible RB projection: 250 rushing yards, 2 rushing TDs, 45 receiving
    # yards, 5 receptions, 1 lost fumble, 1 rushing 2pt conversion.
    raw_stats = {
        "23": 60,     # rushingAttempts (not scored directly)
        "24": 250.0,  # rushingYards
        "25": 2.0,    # rushingTouchdowns
        "26": 1.0,    # rushing2PtConversions
        "42": 45.0,   # receivingYards
        "53": 5.0,    # receivingReceptions
        "58": 7.0,    # receivingTargets (not scored directly)
        "72": 1.0,    # lostFumbles
    }
    scoring_stats = stats_dict_to_scoring_stats(raw_stats)
    expected = (
        250.0 * 0.1  # rush yards
        + 2.0 * 6.0  # rush TDs
        + 45.0 * 0.1  # rec yards
        + 5.0 * 1.0  # receptions (full PPR)
        + 1.0 * -2.0  # lost fumble
        + 1.0 * 2.0  # two-point conversion
    )
    actual = calculate_ppr_points(scoring_stats)
    assert abs(actual - expected) < TOLERANCE


def test_qb_stat_line_matches_hand_computed_ppr():
    raw_stats = {
        "0": 550,     # passingAttempts (not scored directly)
        "3": 4200.0,  # passingYards
        "4": 28.0,    # passingTouchdowns
        "19": 1.0,    # passing2PtConversions
        "20": 10.0,   # passingInterceptions
        "23": 45,     # rushingAttempts (not scored directly)
        "24": 300.0,  # rushingYards
        "25": 3.0,    # rushingTouchdowns
    }
    scoring_stats = stats_dict_to_scoring_stats(raw_stats)
    expected = (
        4200.0 * 0.04  # pass yards
        + 28.0 * 4.0  # pass TDs
        + 10.0 * -2.0  # interceptions
        + 300.0 * 0.1  # rush yards
        + 3.0 * 6.0  # rush TDs
        + 1.0 * 2.0  # two-point conversion
    )
    actual = calculate_ppr_points(scoring_stats)
    assert abs(actual - expected) < TOLERANCE


def test_unknown_stat_ids_are_ignored_not_erroring():
    # ESPN's stat-ID space includes kicking/defense IDs this pipeline never
    # maps (only QB/RB/WR/TE offense categories are in STAT_ID_NAME) --
    # decoding a dict containing one shouldn't raise or silently score it.
    raw_stats = {"24": 100.0, "999": 12345.0}
    scoring_stats = stats_dict_to_scoring_stats(raw_stats)
    assert calculate_ppr_points(scoring_stats) == 100.0 * 0.1
