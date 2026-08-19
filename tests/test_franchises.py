"""Tests for franchise-code normalization (src/cleaning/franchises.py).

The defect this guards against was silent, not loud: three raw sources used
three different team vocabularies (PFR ARZ/BLT/CLV/HST/SL, era-correct
STL/SD/OAK, franchise-normalized LA/LAC/LV), and joining across them dropped
rows rather than erroring. It cost 73-83 of ~490 players per backtest fold
for eval seasons <=2015 and manufactured 24 false "team switchers".

The invariant is therefore asserted against the live database, not just
against the mapping function: it is the clean layer being uniform that
matters, and only a database-level check can catch a new source, a new
column, or a rebuilt table reintroducing the split.
"""

import duckdb
import pytest

from config.settings import DUCKDB_PATH
from src.cleaning.build_clean import FRANCHISE_COLUMNS
from src.cleaning.franchises import (
    CANONICAL_TEAMS, FRANCHISE_ALIASES, franchise_norm_sql, normalize_franchise,
)


@pytest.fixture(scope="module")
def con():
    connection = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    yield connection
    connection.close()


def test_there_are_exactly_32_canonical_franchises():
    assert len(CANONICAL_TEAMS) == 32


def test_every_alias_maps_to_a_canonical_code():
    for alias, canonical in FRANCHISE_ALIASES.items():
        assert canonical in CANONICAL_TEAMS, f"{alias} -> {canonical} is not canonical"
        assert alias not in CANONICAL_TEAMS, f"{alias} is both an alias and canonical"


def test_normalization_is_idempotent():
    """Applied twice must equal applied once -- the clean build runs the
    normalization over columns that may already be canonical."""
    for code in list(CANONICAL_TEAMS) + list(FRANCHISE_ALIASES):
        once = normalize_franchise(code)
        assert normalize_franchise(once) == once


def test_relocated_franchises_collapse_to_one_code():
    assert normalize_franchise("STL") == normalize_franchise("SL") == normalize_franchise("LAR") == "LA"
    assert normalize_franchise("SD") == "LAC"
    assert normalize_franchise("OAK") == "LV"
    assert normalize_franchise("ARZ") == "ARI"
    assert normalize_franchise("BLT") == "BAL"
    assert normalize_franchise("CLV") == "CLE"
    assert normalize_franchise("HST") == "HOU"


def test_normalize_franchise_passes_through_unknown_and_null():
    assert normalize_franchise(None) is None
    assert normalize_franchise("KC") == "KC"


def test_sql_and_python_normalization_agree(con):
    """The SQL CASE and the Python dict are two implementations of one rule;
    a divergence would normalize the database differently from any Python
    caller (e.g. src/analysis/team_switch.py)."""
    codes = sorted(set(FRANCHISE_ALIASES) | CANONICAL_TEAMS)
    values = ", ".join(f"('{c}')" for c in codes)
    rows = con.execute(
        f"SELECT code, {franchise_norm_sql('code')} FROM (VALUES {values}) AS t(code)"
    ).fetchall()
    for code, sql_result in rows:
        assert sql_result == normalize_franchise(code), f"mismatch for {code}"


def test_every_clean_team_column_is_canonical(con):
    """The load-bearing invariant. Any non-canonical value here means some
    join in the pipeline is silently dropping rows."""
    offenders = {}
    for table, columns in FRANCHISE_COLUMNS.items():
        for column in columns:
            values = {
                r[0] for r in con.execute(
                    f"SELECT DISTINCT {column} FROM clean.{table} WHERE {column} IS NOT NULL"
                ).fetchall()
            }
            extra = sorted(values - CANONICAL_TEAMS)
            if extra:
                offenders[f"clean.{table}.{column}"] = extra
    assert not offenders, f"non-canonical franchise codes: {offenders}"


def test_clean_teams_has_one_row_per_franchise(con):
    """Normalizing merges rows (LA/LAR/STL all become LA), so the dedup in
    _normalize_franchise_codes has to collapse them back to one."""
    rows, distinct = con.execute("SELECT COUNT(*), COUNT(DISTINCT team) FROM clean.teams").fetchone()
    assert rows == distinct == 32


def test_player_team_week_has_one_row_per_player_week(con):
    """clean.player_team_week is documented as the authoritative
    player+week -> team resolver, so it must return exactly one team per
    player-week. It previously partitioned its dedup by team as well, which
    let a player listed on two teams in one source week survive twice (13
    player-weeks, all Quinnen Williams 2019 on NYJ and NYG) -- silently
    contradicting the contract every caller relies on."""
    dupes = con.execute("""
        SELECT COUNT(*) FROM (
            SELECT season, week, player_id FROM clean.player_team_week
            GROUP BY 1, 2, 3 HAVING COUNT(*) > 1
        )
    """).fetchone()[0]
    assert dupes == 0


def test_player_team_week_keeps_the_active_team_when_a_week_is_contested(con):
    """A contested week must be resolved by roster status, never by engine
    row order. Quinnen Williams was a Jets player all of 2019 (NYJ:ACT) but
    the source also lists him on a Giants reserve/suspended list; in every
    week where BOTH appear, NYJ:ACT must win.

    Scoped to contested weeks deliberately. The source has one week (2019
    wk 4) carrying only the spurious NYG:RES row with no NYJ row to
    outrank it -- an upstream error that deduplication cannot repair, and
    out of scope for a grain fix. Asserted below so it is tracked rather
    than mistaken for a dedup failure."""
    contested = con.execute("""
        SELECT week FROM raw.rosters_weekly
        WHERE gsis_id = '00-0035718' AND season = 2019
        GROUP BY week HAVING COUNT(DISTINCT team) > 1
    """).fetchall()
    assert contested, "fixture player missing -- source data changed"

    weeks = ", ".join(str(w[0]) for w in contested)
    resolved = con.execute(f"""
        SELECT DISTINCT team FROM clean.player_team_week
        WHERE player_id = '00-0035718' AND season = 2019 AND week IN ({weeks})
    """).fetchall()
    assert {t for (t,) in resolved} == {"NYJ"}


def test_uncontested_source_error_is_tracked_not_silently_fixed(con):
    """Documents the known residual: 2019 wk 4 resolves to NYG because that
    is the only row the source provides. If nflverse ever corrects it this
    test fails and the note above should be removed."""
    team = con.execute("""
        SELECT team FROM clean.player_team_week
        WHERE player_id = '00-0035718' AND season = 2019 AND week = 4
    """).fetchone()
    assert team == ("NYG",), f"source data changed: week 4 now resolves to {team}"


def test_roster_teams_all_appear_in_the_schedule(con):
    """The exact join that used to fail silently."""
    unresolved = con.execute("""
        SELECT DISTINCT ptw.season, ptw.team
        FROM clean.player_team_week ptw
        WHERE NOT EXISTS (
            SELECT 1 FROM clean.games g
            WHERE g.season = ptw.season AND (g.home_team = ptw.team OR g.away_team = ptw.team)
        )
        ORDER BY 1, 2
    """).fetchall()
    assert unresolved == []
