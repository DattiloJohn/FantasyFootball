"""Tests for the feature-selection harness (src/models/feature_selection.py).

The failure modes worth guarding here are the ones that would silently
invalidate the whole study rather than crash it:

* a fold training on data from its own evaluation season (leakage),
* the validation and test season sets overlapping (optimizing on the test set),
* an outcome column reaching a candidate feature set,
* the permutation shortcut skipping a feature that actually mattered.

Each of those produces a *plausible-looking* result, which is exactly why
they are asserted rather than eyeballed.
"""

import json

import duckdb
import numpy as np
import pandas as pd
import pytest

from config.settings import DUCKDB_PATH, PROJECT_ROOT
from src.models.feature_prep import TARGET_COL, TARGET_COLS
from src.models.feature_selection import (
    TEST_SEASONS, VALIDATION_SEASONS, _metrics, _position_from_dummies, categorize,
    consensus_importance, evaluate_cols, fit_fold_model, prepare_fold, subset_position,
)


@pytest.fixture(scope="module")
def con():
    connection = duckdb.connect(str(DUCKDB_PATH), read_only=True)
    yield connection
    connection.close()


@pytest.fixture(scope="module")
def production_cols():
    path = PROJECT_ROOT / "models" / "weekly_ppr_model_features.json"
    return json.loads(path.read_text())["feature_cols"]


@pytest.fixture(scope="module")
def fold(con):
    return prepare_fold(con, VALIDATION_SEASONS[-1])


def test_validation_and_test_seasons_are_disjoint_and_ordered():
    """Selection happens on VALIDATION_SEASONS; TEST_SEASONS is scored once
    at the end. Any overlap would mean tuning on the test set, and a test
    season earlier than a validation season would leak the future."""
    assert not set(VALIDATION_SEASONS) & set(TEST_SEASONS)
    assert min(TEST_SEASONS) > max(VALIDATION_SEASONS)


def test_fold_trains_only_on_seasons_before_its_evaluation_season(fold):
    assert fold.X_train["season"].max() == fold.eval_season - 1


def test_no_outcome_column_can_enter_a_feature_set(fold, production_cols):
    """encode_features drops every actual_* target, so no candidate built
    from its output can contain one -- including the 9 stat targets added
    for the stat-specific models, not just actual_ppr_points."""
    assert TARGET_COL in TARGET_COLS
    assert not set(TARGET_COLS) & set(fold.X_train.columns)
    assert not set(TARGET_COLS) & set(production_cols)


def test_zero_gain_features_provably_cannot_change_predictions(fold):
    """The permutation pass skips features the booster never split on,
    treating them as exactly zero importance. That is only sound if such a
    feature genuinely cannot move a prediction -- asserted here by shuffling
    one and checking the output is bit-identical.

    Deliberately uses every available column rather than the production
    feature list: after the reduction the production list is 75 features and
    may have no unused columns at all, which would make this vacuous."""
    from src.models.feature_prep import align_features_to_model, feature_columns

    all_cols = feature_columns(fold.X_train)
    model, use = fit_fold_model(fold, all_cols)
    aligned = align_features_to_model(fold.X_eval, use)
    gains = model.booster_.feature_importance("gain")
    unused = [c for c, g in zip(use, gains) if g == 0]
    assert unused, "expected some unused features in a 1,000+ column model"

    values = aligned.to_numpy(dtype=np.float32, copy=True)
    before = model.booster_.predict(values)
    rng = np.random.default_rng(0)
    for c in unused[:5]:
        rng.shuffle(values[:, use.index(c)])
    after = model.booster_.predict(values)
    assert np.array_equal(before, after)


def test_evaluate_cols_reproduces_the_walk_forward_backtest(con, fold, production_cols):
    """This harness must measure the same thing run_fold measures, or every
    comparison against the production baseline is apples-to-oranges."""
    from src.models.walk_forward_backtest import run_fold

    mine = evaluate_cols(fold, production_cols, by_position=False)
    theirs = run_fold(con, fold.eval_season, production_cols)
    theirs_all = theirs[theirs.position == "ALL"].iloc[0]
    mine_all = mine[mine.position == "ALL"].iloc[0]
    for metric in ("n", "mae", "rmse", "bias", "pearson", "spearman"):
        assert mine_all[metric] == pytest.approx(float(theirs_all[metric]), rel=1e-9)


def test_subset_position_restricts_both_train_and_eval(fold):
    qb = subset_position(fold, "QB")
    assert (_position_from_dummies(qb.X_train) == "QB").all()
    assert (qb.meta["position"] == "QB").all()
    assert len(qb.X_eval) == len(qb.meta)
    assert 0 < len(qb.X_train) < len(fold.X_train)


def test_categorize_assigns_both_axes():
    cases = [
        ("ppr_points_avg_last_12", "fantasy_production", "rolling"),
        ("targets_per_game_y1", "receiving_production", "history_3yr"),
        ("pff_pp_blitz_btt_rate_y2", "pff_passing_pressure", "history_3yr"),
        ("opp_def_points_allowed_avg_last_5", "opponent_defense", "rolling"),
        ("team_pass_rate_avg_last_8", "team_environment", "rolling"),
        ("age", "player_context", "static"),
        ("spread_line", "game_environment", "static"),
        ("snap_pct_weighted", "usage_share", "history_derived"),
        ("ppr_points_career_avg_to_date", "fantasy_production", "career"),
        # the history block spells stats as <stat>_per_game / <stat>_total,
        # unlike the rolling block's <stat>_avg_last_N -- these used to fall
        # through to "other"
        ("receptions_total_y2", "receiving_production", "history_3yr"),
        ("pass_attempts_per_game_y1", "passing_production", "history_3yr"),
        ("opponent_implied_total", "game_environment", "static"),
    ]
    for col, group, temporal in cases:
        g, t, _ = categorize(col)
        assert (g, t) == (group, temporal), f"{col} -> {(g, t)}, expected {(group, temporal)}"


def test_metrics_match_hand_computed_values():
    pred = pd.Series([10.0, 20.0, 30.0])
    actual = pd.Series([12.0, 18.0, 33.0])
    m = _metrics(pred, actual)
    assert m["n"] == 3
    assert m["mae"] == pytest.approx((2 + 2 + 3) / 3)
    assert m["rmse"] == pytest.approx(np.sqrt((4 + 4 + 9) / 3))
    assert m["bias"] == pytest.approx((-2 + 2 - 3) / 3)


def test_consensus_importance_is_deterministic():
    imp = pd.DataFrame({
        "feature": ["a", "b", "c"] * 3,
        "eval_season": [2020] * 3 + [2021] * 3 + [2022] * 3,
        "gain": [10.0, 5.0, 0.0] * 3,
        "shap": [1.0, 0.5, 0.0] * 3,
        "perm_mae_increase": [0.4, 0.1, 0.0] * 3,
    })
    first = consensus_importance(imp)
    assert first.equals(consensus_importance(imp))
    assert first.iloc[0].feature == "a"
    assert first.iloc[-1].feature == "c"
    assert (first.n_folds == 3).all()
