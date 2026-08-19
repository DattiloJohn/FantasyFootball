"""Tests for the team-switch analysis (src/analysis/).

Two classes of risk are covered. First, the LABELS: this analysis joins the
week-1 roster (clean.player_team_week) against prior-season game stats
(clean.fantasy_game_stats), and those two tables use different team
vocabularies, so a relocation reads as a team change unless normalized.
That failure is silent and would inflate the headline. Second, the
STATISTICS: the bootstrap replaces a physical resample with a weighted one
for speed, which is only valid if the weighted estimator is identical to
the plain one -- asserted here rather than assumed.
"""

import duckdb
import numpy as np
import pandas as pd
import pytest

from config.settings import DUCKDB_PATH
from src.analysis.team_switch import (
    DEFAULT_EVAL_SEASONS, assert_universe_teams_resolve, build_switch_labels,
)
from src.analysis.team_switch_stats import (
    _weighted_stratified_gap, cluster_bootstrap_ci, prepare, stratified_gap,
)


@pytest.fixture(scope="module")
def con():
    connection = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    yield connection
    connection.close()


@pytest.fixture(scope="module")
def labels(con):
    return pd.concat([build_switch_labels(con, s) for s in DEFAULT_EVAL_SEASONS], ignore_index=True)


def test_labels_are_one_row_per_player_season(labels):
    assert not labels.duplicated(["eval_season", "player_id"]).any()


def test_relocations_are_not_counted_as_team_changes(labels):
    """The Chargers' 2017 SD->LAC and Raiders' 2020 OAK->LV moves change the
    team CODE without any player changing teams. clean.player_team_week
    reports the era code while clean.fantasy_game_stats reports the
    franchise code, so an unnormalized join classifies every player on those
    rosters as a switcher. Measured: 24 such artifacts at the >=100 PPR cut."""
    for season, franchise in [(2016, "LAC"), (2018, "LV")]:
        roster = labels[
            (labels.eval_season == season)
            & (labels.eval_team == franchise)
            & (labels.prior_team == franchise)
            & (labels.switch_status != "no_prior_season")
        ]
        assert len(roster) > 0, f"no {season} {franchise} players found -- fixture assumption broke"
        assert (roster.switch_status == "stayed").all()


def test_labelled_teams_are_real_franchises(con, labels):
    valid = set(con.execute("SELECT team FROM clean.teams").fetchdf()["team"]) | {"LA", "LAC", "LV"}
    for col in ("eval_team", "prior_team"):
        assert set(labels[col].dropna()) <= valid


def test_universe_guard_passes_for_every_season(con):
    """The guard exists to catch the vocabulary mismatch that silently
    dropped 73-83 of ~490 players per fold for eval seasons <=2015. Now that
    the clean layer franchise-normalizes (src/cleaning/franchises.py), it
    must pass for EVERY season, including the ones that used to fail --
    a regression upstream fails here loudly instead of quietly shrinking the
    backtest universe."""
    for season in range(2011, 2026):
        assert_universe_teams_resolve(con, season)


def test_no_week1_skill_player_is_dropped_by_the_schedule_join(con):
    """Behavioural counterpart to the guard: every week-1 skill player must
    resolve to a team that appears in that season's schedule, or
    walk_forward_backtest._build_feature_rows yields zero rows for them and
    they disappear from the backtest with no error raised."""
    dropped = con.execute("""
        SELECT COALESCE(SUM(CASE WHEN g.team IS NULL THEN 1 ELSE 0 END), 0)
        FROM (SELECT DISTINCT season, player_id, team FROM clean.player_team_week WHERE week = 1) ptw
        JOIN clean.players p ON p.player_id = ptw.player_id AND p.position IN ('QB','RB','WR','TE')
        LEFT JOIN (
            SELECT DISTINCT season, home_team AS team FROM clean.games
            UNION SELECT DISTINCT season, away_team FROM clean.games
        ) g ON g.season = ptw.season AND g.team = ptw.team
        WHERE ptw.season BETWEEN 2011 AND 2025
    """).fetchone()[0]
    assert dropped == 0


def test_weighted_gap_matches_plain_gap_on_unit_weights(labels):
    """The bootstrap draws a player k times by WEIGHTING his rows k, not by
    concatenating them k times. That substitution is only sound if the
    weighted estimator reduces exactly to the plain one at k=1."""
    df = _synthetic_frame()
    codes, strata = pd.factorize(df.eval_season.astype(str) + "|" + df.stratum.astype(str))
    is_sw = (df.switch_status == "switched").to_numpy()
    for col in ("err", "discount"):
        plain = stratified_gap(df, col)
        weighted = _weighted_stratified_gap(
            np.ones(len(df)), df[col].to_numpy(float), is_sw, codes, len(strata)
        )
        assert weighted == pytest.approx(plain, abs=1e-9)


def test_single_stratum_gap_is_the_raw_difference_in_means():
    df = _synthetic_frame()
    df["stratum"] = 0
    df["eval_season"] = 2020
    expected = (df[df.switch_status == "switched"].err.mean()
                - df[df.switch_status == "stayed"].err.mean())
    assert stratified_gap(df, "err") == pytest.approx(expected, abs=1e-9)


def test_gap_decomposes_additively_into_decline_and_discount():
    """err = baseline_err + discount holds per player, so the same identity
    must survive ATT-weighted stratification -- it's what lets the report
    split the headline into 'how much more switchers decline' and 'how much
    more the model discounts them' with no residual."""
    df = _synthetic_frame()
    total = stratified_gap(df, "err")
    parts = stratified_gap(df, "baseline_err") + stratified_gap(df, "discount")
    assert total == pytest.approx(parts, abs=1e-9)


def test_bootstrap_is_reproducible_at_a_fixed_seed():
    df = _synthetic_frame()
    assert cluster_bootstrap_ci(df, "err", n=200) == cluster_bootstrap_ci(df, "err", n=200)


def test_bootstrap_is_invariant_to_row_order():
    """DuckDB does not guarantee row order, so two runs over identical data
    can hand these functions the same rows shuffled. The point estimate is
    order-invariant by construction (bincount), but the bootstrap's cluster
    coding was not until factorize(sort=True) -- the same seed drew a
    different set of players and moved the CI by ~0.3 points. Caught in a
    real cached-vs-fresh comparison, so it is regression-tested here."""
    df = _synthetic_frame()
    shuffled = df.sample(frac=1.0, random_state=3).reset_index(drop=True)

    assert stratified_gap(shuffled, "err") == pytest.approx(stratified_gap(df, "err"), abs=1e-9)
    assert cluster_bootstrap_ci(shuffled, "err", n=200) == pytest.approx(
        cluster_bootstrap_ci(df, "err", n=200), abs=1e-9
    )


def test_prepare_excludes_players_with_no_prior_season():
    raw = _synthetic_players()
    out = prepare(raw, prior_ppr_floor=0.0)
    assert "no_prior_season" not in set(out.switch_status)


def _synthetic_players() -> pd.DataFrame:
    """A frame shaped like build_switch_frame's output. Synthetic so the
    statistics are tested against known arithmetic rather than against
    whatever the model happened to produce."""
    rng = np.random.default_rng(7)
    n = 400
    status = rng.choice(["switched", "stayed", "no_prior_season"], n, p=[0.3, 0.6, 0.1])
    prior = np.where(status == "no_prior_season", 0.0, rng.uniform(20, 300, n))
    actual = np.clip(prior * rng.uniform(0.3, 1.4, n), 0, None)
    pred = np.clip(actual + rng.normal(-20, 40, n), 0, None)
    return pd.DataFrame({
        "eval_season": rng.choice([2020, 2021, 2022], n),
        "player_id": [f"p{i % 250:04d}" for i in range(n)],
        "position": rng.choice(["QB", "RB", "WR", "TE"], n),
        "switch_status": status,
        "switch_status_last_team": status,
        "prior_reg_ppr": prior,
        "baseline_total": prior,
        "predicted_total": pred,
        "actual_total": actual,
        "predicted_total_reg": pred * 0.97,
        "actual_total_reg": actual * 0.97,
        "eval_reg_games": rng.integers(0, 18, n),
        "n_games_projected_reg": 17,
        "probability_playing": rng.uniform(0.3, 1.0, n),
        "prior_multi_team": False,
        "eval_multi_team": False,
    })


def _synthetic_frame() -> pd.DataFrame:
    return prepare(_synthetic_players(), prior_ppr_floor=0.0)
