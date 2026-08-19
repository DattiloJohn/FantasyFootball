"""Builds projections.season_long: one row per player, aggregating
projections.season_weekly into a season total, per-game rate, and an
interim floor/median/ceiling -- plus positional_rank/overall_rank, per
brief §14, ranked by TOTAL PPR, not PPG (Player B who plays a full season
at a lower rate can out-produce Player A who's excellent but injury-prone --
that distinction is the entire point of a season-long system over a
single-game one).

projected_total_ppr = sum of expected_ppr across every scheduled week
(brief §4's "sum of expected weekly PPR" framework, not the naive
games x PPG shortcut -- though see build_season_weekly.py, since
probability_playing is currently uniform per week, these are numerically
equivalent this pass; the sum-based formula is the one that stays correct
once week-specific availability signal exists).

Floor/median/ceiling are an interim analytical approximation, NOT full
Monte Carlo (deferred -- see plan doc). Season-level uncertainty is derived
from real backtested per-game residual std (src/models/held_out_validation.py),
propagated via sqrt(expected_games) under an independent-errors
approximation, not an arbitrary fixed percentage of the point estimate.

projected_{stat} columns: season totals for the underlying box-score stats
that feed PPR scoring (config/scoring.py's PPR_SCORING keys), for context
alongside the headline PPR number. As of 2026-08-15 these come from the
SAME modeling process as projected_total_ppr -- 9 stat-specific models
(src/models/train_stat_models.py) trained on the exact same frozen feature
list as the production PPR model, applied per-game in
build_season_weekly.py exactly like predict_ppr(), then summed here via
the identical SUM(sw.expected_X) pattern used for projected_total_ppr.
Validated before wiring in: held out 2025, MAE beat the old rate-based
heuristic on every one of the 9 stats (see conversation record /
docs/three_year_history_evaluation_2026-08-08.md-style validation for this
change). They will still NOT generally sum, via calculate_ppr_points, to
exactly projected_total_ppr -- these are 9 independently-trained models,
not a literal decomposition of the 10th (the PPR model) -- but both are
now genuinely model-driven rather than one being a simpler bolted-on
heuristic. two_point_conversions and fumble_recovery_tds also feed
PPR_SCORING but aren't tracked anywhere in the features layer (no
rolling/season data exists for them) -- omitted here rather than
fabricated; both are rare, low-value events with a historically small
season-long PPR contribution.
"""

import logging

import duckdb
from scipy.stats import norm

from src.models.held_out_validation import position_residual_std, run_held_out_validation
from src.models.train_stat_models import STAT_TARGETS

logger = logging.getLogger(__name__)

HELD_OUT_THROUGH_SEASON = 2024
HELD_OUT_EVAL_SEASON = 2025

P10_Z = norm.ppf(0.10)
P90_Z = norm.ppf(0.90)


def build_season_long(con: duckdb.DuckDBPyConnection) -> None:
    validation_df = run_held_out_validation(con, HELD_OUT_THROUGH_SEASON, HELD_OUT_EVAL_SEASON)
    residual_std = position_residual_std(validation_df)
    logger.info("Per-game residual std by position (for floor/ceiling sizing): %s", residual_std)

    stat_sum_cols = ", ".join(f"SUM(sw.expected_{stat_name}) AS projected_{stat_name}" for stat_name in STAT_TARGETS)
    component_cols = [f"projected_{stat_name}" for stat_name in STAT_TARGETS]

    agg = con.execute(f"""
        SELECT
            sw.player_id,
            ANY_VALUE(sw.position) AS position,
            ANY_VALUE(sw.team) AS team,
            SUM(sw.expected_ppr) AS projected_total_ppr,
            {stat_sum_cols},
            eg.expected_games
        FROM projections.season_weekly sw
        JOIN projections.expected_games eg ON eg.player_id = sw.player_id
        GROUP BY sw.player_id, eg.expected_games
    """).fetchdf()

    agg["projected_ppr_per_game"] = agg["projected_total_ppr"] / agg["expected_games"]

    agg["per_game_std"] = agg["position"].map(residual_std)
    agg["season_std"] = agg["per_game_std"] * agg["expected_games"] ** 0.5
    agg["floor_ppr"] = (agg["projected_total_ppr"] + P10_Z * agg["season_std"]).clip(lower=0)
    agg["median_ppr"] = agg["projected_total_ppr"]
    agg["ceiling_ppr"] = agg["projected_total_ppr"] + P90_Z * agg["season_std"]

    agg["positional_rank"] = agg.groupby("position")["projected_total_ppr"].rank(ascending=False, method="min").astype(int)
    agg["overall_rank"] = agg["projected_total_ppr"].rank(ascending=False, method="min").astype(int)

    names = con.execute("SELECT player_id, display_name FROM clean.players").fetchdf()
    agg = agg.merge(names, on="player_id", how="left")

    out = agg[[
        "player_id", "display_name", "position", "team",
        "expected_games", "projected_ppr_per_game", "projected_total_ppr",
        "floor_ppr", "median_ppr", "ceiling_ppr",
        "positional_rank", "overall_rank",
        *component_cols,
    ]].round({
        "projected_ppr_per_game": 2, "projected_total_ppr": 2,
        "floor_ppr": 2, "median_ppr": 2, "ceiling_ppr": 2, "expected_games": 2,
        **{c: 2 for c in component_cols},
    })

    con.register("_season_long_incoming", out)
    con.execute("CREATE OR REPLACE TABLE projections.season_long AS SELECT * FROM _season_long_incoming")
    con.unregister("_season_long_incoming")
    con.execute(
        "COMMENT ON TABLE projections.season_long IS "
        "'one row per player; season totals + interim analytical floor/median/ceiling, ranked by total PPR, "
        "plus model-driven projected_{stat} columns for the box-score stats behind PPR scoring (9 "
        "stat-specific models, same feature set as the PPR model -- not a decomposition of "
        "projected_total_ppr, see module docstring)'"
    )

    con.execute("CREATE OR REPLACE VIEW projections.rankings AS SELECT * FROM projections.season_long ORDER BY position, positional_rank")

    row_count = con.execute("SELECT COUNT(*) FROM projections.season_long").fetchone()[0]
    logger.info("projections.season_long: %d rows", row_count)
