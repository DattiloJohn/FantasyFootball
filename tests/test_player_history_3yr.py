"""Validation tests for the three-year player-history feature layer (brief
§21, docs/three_year_history_evaluation_*.md) -- same "recompute from
scratch and check it matches" discipline as tests/test_leakage.py, applied
to features.player_season_totals and features.player_history_3yr.
"""

import random

import duckdb
import pytest

from config.settings import DUCKDB_PATH

SAMPLE_SIZE = 20
TOLERANCE = 1e-6


@pytest.fixture(scope="module")
def con():
    connection = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    yield connection
    connection.close()


def test_player_season_totals_no_duplicates(con):
    total = con.execute("SELECT COUNT(*) FROM features.player_season_totals").fetchone()[0]
    distinct = con.execute(
        "SELECT COUNT(*) FROM (SELECT DISTINCT player_id, season FROM features.player_season_totals)"
    ).fetchone()[0]
    assert total == distinct, "features.player_season_totals must be exactly one row per (player_id, season)"


def test_player_history_3yr_no_duplicates(con):
    total = con.execute("SELECT COUNT(*) FROM features.player_history_3yr").fetchone()[0]
    distinct = con.execute(
        "SELECT COUNT(*) FROM (SELECT DISTINCT reference_season, player_id FROM features.player_history_3yr)"
    ).fetchone()[0]
    assert total == distinct, "features.player_history_3yr must be exactly one row per (reference_season, player_id)"


def test_season_totals_recomputed_from_raw_stats(con):
    """Independently recompute season totals/per-game rates directly from
    clean.player_game_stats (not features._player_game_base, and not
    reusing any SQL from player_season_totals.sql) and check they match."""
    samples = con.execute(
        "SELECT player_id, season FROM features.player_season_totals ORDER BY random() LIMIT ?", [SAMPLE_SIZE]
    ).fetchall()
    assert samples
    for player_id, season in samples:
        raw = con.execute(
            """
            SELECT COUNT(*), SUM(attempts), SUM(passing_yards), SUM(carries), SUM(rushing_yards),
                   SUM(targets), SUM(receptions), SUM(receiving_yards)
            FROM clean.player_game_stats WHERE player_id = ? AND season = ?
            """,
            [player_id, season],
        ).fetchone()
        games_played, sum_att, sum_py, sum_carries, sum_ry, sum_tgt, sum_rec, sum_recy = raw

        stored = con.execute(
            """
            SELECT games_played, pass_attempts_total, pass_attempts_per_game,
                   passing_yards_total, carries_total, rushing_yards_total,
                   targets_total, receptions_total, receiving_yards_total
            FROM features.player_season_totals WHERE player_id = ? AND season = ?
            """,
            [player_id, season],
        ).fetchone()
        assert stored is not None
        stored_games, stored_att_total, stored_att_pg, stored_py, stored_carries, stored_ry, stored_tgt, stored_rec, stored_recy = stored

        assert stored_games == games_played
        assert stored_att_total == sum_att
        assert abs(float(stored_att_pg) - float(sum_att) / games_played) < TOLERANCE
        assert stored_py == sum_py
        assert stored_carries == sum_carries
        assert stored_ry == sum_ry
        assert stored_tgt == sum_tgt
        assert stored_rec == sum_rec
        assert stored_recy == sum_recy


def test_history_3yr_y1_y2_y3_match_season_totals(con):
    """y1/y2/y3 must be exactly the season_totals row for
    reference_season-1/-2/-3 -- verified by an independent join, not by
    trusting player_history_3yr.py's own SQL."""
    samples = con.execute(
        "SELECT reference_season, player_id FROM features.player_history_3yr WHERE has_y1 ORDER BY random() LIMIT ?",
        [SAMPLE_SIZE],
    ).fetchall()
    assert samples
    for reference_season, player_id in samples:
        expected = con.execute(
            "SELECT ppr_points_total, games_played FROM features.player_season_totals WHERE player_id=? AND season=?",
            [player_id, reference_season - 1],
        ).fetchone()
        assert expected is not None, f"has_y1=true but no season_totals row for {player_id}/{reference_season - 1}"
        stored = con.execute(
            "SELECT ppr_points_total_y1, games_played_y1 FROM features.player_history_3yr WHERE reference_season=? AND player_id=?",
            [reference_season, player_id],
        ).fetchone()
        assert abs(float(stored[0]) - float(expected[0])) < TOLERANCE
        assert stored[1] == expected[1]


def test_has_yn_distinguishes_real_zero_from_missing(con):
    """A player with a real, played season of 0 targets (e.g. a QB) must
    get has_y1=true with targets_total_y1=0 -- not the same as a player who
    has no row for that season at all (has_y1=false, targets_total_y1
    NULL)."""
    zero_target_season = con.execute("""
        SELECT player_id, season FROM features.player_season_totals
        WHERE targets_total = 0 AND games_played >= 4 LIMIT 1
    """).fetchone()
    assert zero_target_season, "expected at least one real season with 0 targets (e.g. a pocket QB) to test against"
    player_id, season = zero_target_season
    row = con.execute(
        "SELECT has_y1, targets_total_y1 FROM features.player_history_3yr WHERE reference_season=? AND player_id=?",
        [season + 1, player_id],
    ).fetchone()
    assert row is not None
    assert row[0] is True
    assert row[1] == 0  # real zero, not NULL

    no_data_row = con.execute("""
        SELECT has_y1, targets_total_y1 FROM features.player_history_3yr
        WHERE player_id = ? AND has_y1 = false LIMIT 1
    """, [player_id]).fetchone()
    if no_data_row is not None:
        assert no_data_row[1] is None


def test_no_leakage_reference_season_never_sees_current_or_future(con):
    """Adversarial check: pick a reference_season with plenty of real data
    on both sides of the boundary (players who also have a season ==
    reference_season or later, so a leak would have a real chance to show
    up) and confirm y1 is exactly the reference_season-1 total via direct
    recomputation -- not a coincidental-value match, which is exactly the
    kind of flaky check tests/test_leakage.py already documented removing
    for this same "0-for-0 across many rows" reason."""
    reference_season = 2024
    samples = con.execute(
        """
        SELECT h.player_id FROM features.player_history_3yr h
        WHERE h.reference_season = ? AND h.has_y1
          AND EXISTS (SELECT 1 FROM features.player_season_totals s WHERE s.player_id = h.player_id AND s.season >= ?)
        ORDER BY random() LIMIT ?
        """,
        [reference_season, reference_season, SAMPLE_SIZE],
    ).fetchall()
    assert samples, "expected players with both prior AND current/future season data to make this check meaningful"
    for (player_id,) in samples:
        y1 = con.execute(
            "SELECT ppr_points_total_y1 FROM features.player_history_3yr WHERE reference_season=? AND player_id=?",
            [reference_season, player_id],
        ).fetchone()[0]
        expected_y1 = con.execute(
            "SELECT ppr_points_total FROM features.player_season_totals WHERE player_id=? AND season=?",
            [player_id, reference_season - 1],
        ).fetchone()[0]
        assert abs(float(y1) - float(expected_y1)) < TOLERANCE, (
            f"y1 for {player_id}/{reference_season} doesn't match the season-{reference_season - 1} total exactly"
        )


def test_ratio_stats_bounded(con):
    """Season-grain ratio stats (averages of per-game ratios in [0,1]) must
    stay in [0,1] -- a bug in the underlying per-game ratio or the season
    aggregation would show up as an out-of-range value here."""
    bad = con.execute("""
        SELECT COUNT(*) FROM features.player_season_totals
        WHERE (target_share IS NOT NULL AND (target_share < 0 OR target_share > 1))
           OR (carry_share IS NOT NULL AND (carry_share < 0 OR carry_share > 1))
           OR (snap_pct IS NOT NULL AND (snap_pct < 0 OR snap_pct > 1.01))
           OR (catch_rate IS NOT NULL AND (catch_rate < 0 OR catch_rate > 1))
           OR (completion_pct IS NOT NULL AND (completion_pct < 0 OR completion_pct > 1))
    """).fetchone()[0]
    assert bad == 0
