"""Automated leakage tests (brief §27): for a sample of player-games and
team-games, independently recompute each rolling/cumulative feature using
only rows strictly before the target game's date, and assert it matches
what's stored in features.*. This is a from-scratch recomputation in plain
Python -- it does not reuse src/features/rolling.py -- so it can actually
catch a mistake in that module's SQL, not just confirm it agrees with
itself.
"""

import random

import duckdb
import pytest

from config.settings import DUCKDB_PATH, ROLLING_WINDOWS

SAMPLE_SIZE = 25
TOLERANCE = 1e-6


@pytest.fixture(scope="module")
def con():
    connection = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    yield connection
    connection.close()


def _sample_player_games(con, n=SAMPLE_SIZE, min_games=15):
    players = [
        r[0]
        for r in con.execute(
            "SELECT player_id FROM features._player_game_base GROUP BY player_id HAVING COUNT(*) >= ? ORDER BY player_id",
            [min_games],
        ).fetchall()
    ]
    rng = random.Random(1234)
    chosen = rng.sample(players, min(n, len(players)))
    out = []
    for pid in chosen:
        rows = con.execute(
            "SELECT game_id, game_date FROM features._player_game_base WHERE player_id = ? ORDER BY game_date",
            [pid],
        ).fetchall()
        idx = rng.randrange(min_games - 1, len(rows))
        out.append((pid, rows[idx][0], rows[idx][1]))
    return out


def test_player_rolling_stats_no_leakage(con):
    samples = _sample_player_games(con)
    assert samples, "no eligible players found -- is the features layer built?"

    for player_id, game_id, target_date in samples:
        history = con.execute(
            """
            SELECT game_date, ppr_points, targets FROM features._player_game_base
            WHERE player_id = ? AND game_date < ?
            ORDER BY game_date
            """,
            [player_id, target_date],
        ).fetchall()

        stored = con.execute(
            """
            SELECT ppr_points_avg_last_3, ppr_points_avg_last_5, ppr_points_avg_last_8, ppr_points_avg_last_12,
                   targets_avg_last_3, targets_avg_last_5, targets_avg_last_8, targets_avg_last_12,
                   games_available_last_3, games_available_last_5, games_available_last_8, games_available_last_12
            FROM features.player_rolling_stats WHERE player_id = ? AND game_id = ?
            """,
            [player_id, game_id],
        ).fetchone()
        assert stored is not None, f"no stored row for {player_id}/{game_id}"

        for i, w in enumerate(ROLLING_WINDOWS):
            window_rows = history[-w:] if w <= len(history) else history
            expected_available = len(window_rows)
            assert int(stored[8 + i]) == expected_available, (
                f"games_available_last_{w} mismatch for {player_id}: "
                f"stored={stored[8 + i]} expected={expected_available}"
            )
            if expected_available == 0:
                continue
            expected_ppr = float(sum(r[1] for r in window_rows)) / expected_available
            expected_targets = float(sum(r[2] for r in window_rows)) / expected_available
            assert abs(float(stored[i]) - expected_ppr) < TOLERANCE, (
                f"ppr_points_avg_last_{w} leakage/mismatch for {player_id}/{game_id}: "
                f"stored={stored[i]} expected={expected_ppr}"
            )
            assert abs(float(stored[4 + i]) - expected_targets) < TOLERANCE, (
                f"targets_avg_last_{w} leakage/mismatch for {player_id}/{game_id}: "
                f"stored={stored[4 + i]} expected={expected_targets}"
            )


# A companion "including-current-game" coincidence check used to live here,
# on the theory that a leaked ROWS BETWEEN would make the stored value
# coincidentally match a same-value swap "exceedingly unlikely" across 25
# random draws. Removed: it's redundant with test_player_rolling_stats_no_leakage
# above (which already proves leakage-safety rigorously via exact
# recomputation, and is structurally incapable of passing if the current row
# were leaked in) and its own "unlikely" assumption turned out to be false
# for this dataset -- the full (non-skill-position-filtered) player universe
# includes many OL/DL/LB/etc. rows that score exactly 0 PPR across several
# consecutive games, so a swapped-in-vs-swapped-out 0-for-0 coincidence is
# common enough to make the check flaky rather than meaningful (verified: it
# failed on real, correct, already-independently-proven-safe data).


def test_player_season_to_date_no_leakage(con):
    samples = _sample_player_games(con)
    for player_id, game_id, target_date in samples:
        season = con.execute(
            "SELECT season FROM features._player_game_base WHERE player_id=? AND game_id=?", [player_id, game_id]
        ).fetchone()[0]

        prior_season_rows = con.execute(
            "SELECT ppr_points FROM features._player_game_base WHERE player_id=? AND game_date < ? AND season = ?",
            [player_id, target_date, season],
        ).fetchall()
        career_rows = con.execute(
            "SELECT ppr_points FROM features._player_game_base WHERE player_id=? AND game_date < ?",
            [player_id, target_date],
        ).fetchall()

        stored = con.execute(
            """
            SELECT ppr_points_season_to_date_avg, games_played_season_to_date,
                   ppr_points_career_avg_to_date, games_played_career_to_date
            FROM features.player_season_to_date WHERE player_id=? AND game_id=?
            """,
            [player_id, game_id],
        ).fetchone()

        assert int(stored[1]) == len(prior_season_rows)
        assert int(stored[3]) == len(career_rows)
        if prior_season_rows:
            expected = float(sum(r[0] for r in prior_season_rows)) / len(prior_season_rows)
            assert abs(float(stored[0]) - expected) < TOLERANCE
        if career_rows:
            expected = float(sum(r[0] for r in career_rows)) / len(career_rows)
            assert abs(float(stored[2]) - expected) < TOLERANCE


def test_prior_season_avg_excludes_current_season(con):
    """ppr_points_prior_season_avg for a season-N game must be computed
    purely from season N-1 -- never from season N itself, even partially."""
    rows = con.execute(
        """
        SELECT b.player_id, b.season, s.ppr_points_prior_season_avg
        FROM features._player_game_base b
        JOIN features.player_season_to_date s ON s.player_id=b.player_id AND s.game_id=b.game_id
        WHERE s.ppr_points_prior_season_avg IS NOT NULL
        LIMIT 25
        """
    ).fetchall()
    assert rows
    for player_id, season, prior_avg in rows:
        expected = con.execute(
            "SELECT AVG(ppr_points) FROM features._player_game_base WHERE player_id=? AND season=?",
            [player_id, season - 1],
        ).fetchone()[0]
        assert expected is not None
        assert abs(float(prior_avg) - float(expected)) < TOLERANCE


def test_team_rolling_stats_no_leakage(con):
    teams = [r[0] for r in con.execute(
        "SELECT team FROM features._team_game_base GROUP BY team HAVING COUNT(*) >= 15 ORDER BY team"
    ).fetchall()]
    rng = random.Random(99)
    for team in rng.sample(teams, min(10, len(teams))):
        rows = con.execute(
            "SELECT game_id, game_date FROM features._team_game_base WHERE team=? ORDER BY game_date", [team]
        ).fetchall()
        game_id, target_date = rows[rng.randrange(10, len(rows))]

        history = con.execute(
            "SELECT points_scored FROM features._team_game_base WHERE team=? AND game_date < ? ORDER BY game_date",
            [team, target_date],
        ).fetchall()
        window = history[-3:]
        expected = float(sum(r[0] for r in window)) / len(window)

        stored = con.execute(
            "SELECT points_scored_avg_last_3 FROM features.team_rolling_stats WHERE team=? AND game_id=?",
            [team, game_id],
        ).fetchone()[0]
        assert abs(float(stored) - expected) < TOLERANCE


def test_defense_rolling_stats_no_leakage(con):
    teams = [r[0] for r in con.execute(
        "SELECT team FROM features._defense_game_base GROUP BY team HAVING COUNT(*) >= 15 ORDER BY team"
    ).fetchall()]
    rng = random.Random(7)
    for team in rng.sample(teams, min(10, len(teams))):
        rows = con.execute(
            "SELECT game_id, game_date FROM features._defense_game_base WHERE team=? ORDER BY game_date", [team]
        ).fetchall()
        game_id, target_date = rows[rng.randrange(10, len(rows))]

        history = con.execute(
            "SELECT points_allowed FROM features._defense_game_base WHERE team=? AND game_date < ? ORDER BY game_date",
            [team, target_date],
        ).fetchall()
        window = history[-5:]
        expected = float(sum(r[0] for r in window)) / len(window)

        stored = con.execute(
            "SELECT points_allowed_avg_last_5 FROM features.defense_rolling_stats WHERE team=? AND game_id=?",
            [team, game_id],
        ).fetchone()[0]
        assert abs(float(stored) - expected) < TOLERANCE


def test_games_available_never_exceeds_window(con):
    for w in ROLLING_WINDOWS:
        bad = con.execute(
            f"SELECT COUNT(*) FROM features.player_rolling_stats WHERE games_available_last_{w} > {w}"
        ).fetchone()[0]
        assert bad == 0, f"games_available_last_{w} exceeds {w} for {bad} rows"


# --- model.training_dataset regression tests --------------------------------

def test_training_dataset_excludes_unconfirmed_pregame_weather(con):
    """temp/wind are excluded from the leakage-safe feature set because
    nflverse's own dictionary doesn't confirm forecast vs. actual-observed
    -- see src/models/build_training_dataset.py docstring. This is a
    regression guard: if someone adds them back via a `SELECT *` later,
    this test should catch it."""
    cols = {r[0] for r in con.execute("DESCRIBE model.training_dataset").fetchall()}
    assert "temp" not in cols
    assert "wind" not in cols


def test_training_dataset_grain_and_target(con):
    total = con.execute("SELECT COUNT(*) FROM model.training_dataset").fetchone()[0]
    distinct = con.execute(
        "SELECT COUNT(*) FROM (SELECT DISTINCT player_id, game_id FROM model.training_dataset)"
    ).fetchone()[0]
    assert total == distinct, "model.training_dataset must be exactly one row per player-game"

    null_target = con.execute(
        "SELECT COUNT(*) FROM model.training_dataset WHERE actual_ppr_points IS NULL"
    ).fetchone()[0]
    assert null_target == 0

    mismatched = con.execute(
        """
        SELECT COUNT(*) FROM model.training_dataset td
        JOIN clean.fantasy_game_stats fgs ON fgs.player_id = td.player_id AND fgs.game_id = td.game_id
        WHERE ABS(td.actual_ppr_points - fgs.calculated_ppr_points) > 1e-9
        """
    ).fetchone()[0]
    assert mismatched == 0


def test_training_dataset_features_match_source_feature_tables(con):
    """The join in build_training_dataset.py must not alter feature values
    -- spot check against features.player_rolling_stats and
    features.player_season_to_date directly."""
    samples = con.execute(
        """
        SELECT player_id, game_id FROM model.training_dataset
        WHERE ppr_points_avg_last_5 IS NOT NULL
        ORDER BY random() LIMIT 25
        """
    ).fetchall()
    assert samples
    for player_id, game_id in samples:
        td_val = con.execute(
            "SELECT ppr_points_avg_last_5 FROM model.training_dataset WHERE player_id=? AND game_id=?",
            [player_id, game_id],
        ).fetchone()[0]
        prs_val = con.execute(
            "SELECT ppr_points_avg_last_5 FROM features.player_rolling_stats WHERE player_id=? AND game_id=?",
            [player_id, game_id],
        ).fetchone()[0]
        assert abs(float(td_val) - float(prs_val)) < TOLERANCE


def test_training_dataset_age_recomputed_from_raw_dates(con):
    """age is trivially non-leaky (birth_date is fixed, game_date is
    scheduled well ahead of kickoff) but still worth an independent
    from-scratch recomputation -- catches a wrong join, a unit mistake
    (days vs years), or a stale CAST if clean.players.birth_date's type
    ever changes."""
    samples = con.execute(
        """
        SELECT td.player_id, td.game_id, td.game_date, td.age
        FROM model.training_dataset td
        WHERE td.age IS NOT NULL
        ORDER BY random() LIMIT 25
        """
    ).fetchall()
    assert samples
    for player_id, game_id, game_date, stored_age in samples:
        birth_date = con.execute(
            "SELECT CAST(birth_date AS DATE) FROM clean.players WHERE player_id = ?", [player_id]
        ).fetchone()[0]
        assert birth_date is not None
        expected_age = (game_date - birth_date).days / 365.25
        assert abs(float(stored_age) - expected_age) < TOLERANCE
        # sanity bound -- no NFL player is under 18 or over 50 at kickoff
        assert 18 < stored_age < 50


def test_training_dataset_stat_targets_recomputed_from_raw_stats(con):
    """The 9 actual_{stat} columns (targets for src/models/train_stat_models.py)
    must be exact passthroughs of clean.player_game_stats for the same
    player-game -- independently recomputed, not trusted from the join."""
    stat_cols = {
        "actual_passing_yards": "passing_yards",
        "actual_passing_tds": "passing_tds",
        "actual_interceptions": "passing_interceptions",
        "actual_rushing_yards": "rushing_yards",
        "actual_rushing_tds": "rushing_tds",
        "actual_receptions": "receptions",
        "actual_receiving_yards": "receiving_yards",
        "actual_receiving_tds": "receiving_tds",
        "actual_fumbles_lost": "fumbles_lost",
    }
    samples = con.execute(
        "SELECT player_id, game_id FROM model.training_dataset ORDER BY random() LIMIT 25"
    ).fetchall()
    assert samples
    for player_id, game_id in samples:
        raw = con.execute(
            f"SELECT {', '.join(stat_cols.values())} FROM clean.player_game_stats WHERE player_id=? AND game_id=?",
            [player_id, game_id],
        ).fetchone()
        assert raw is not None
        td_row = con.execute(
            f"SELECT {', '.join(stat_cols.keys())} FROM model.training_dataset WHERE player_id=? AND game_id=?",
            [player_id, game_id],
        ).fetchone()
        for expected, actual in zip(raw, td_row):
            assert expected == actual


def test_encode_features_excludes_all_target_cols_regardless_of_active_target(con):
    """The core leakage guard for the 9 stat-specific models: training the
    receiving_yards model must never see actual_receptions (or any other
    sibling's actual outcome) as an input feature -- exactly the same
    leakage actual_ppr_points was already excluded to prevent, just for 9
    more columns at once. Verified against a real query result, not just
    by reading feature_prep.py's source."""
    from src.models.feature_prep import TARGET_COLS, encode_features

    df = con.execute("SELECT * FROM model.training_dataset LIMIT 50").fetchdf()
    encoded = encode_features(df)
    leaked = [c for c in TARGET_COLS if c in encoded.columns]
    assert leaked == [], f"target columns leaked into the feature matrix: {leaked}"


def test_training_dataset_age_null_only_for_missing_birth_date(con):
    """age should be NULL if and only if clean.players.birth_date is NULL
    for that player -- never silently zero-filled or defaulted."""
    mismatched = con.execute(
        """
        SELECT COUNT(*) FROM model.training_dataset td
        JOIN clean.players p ON p.player_id = td.player_id
        WHERE (td.age IS NULL) != (p.birth_date IS NULL)
        """
    ).fetchone()[0]
    assert mismatched == 0
