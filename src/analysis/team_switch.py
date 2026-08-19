"""Measures whether the model systematically mis-projects players who
changed NFL teams between seasons, relative to comparable players who
stayed put.

Motivation is structural, not a hunch. Two facts make this a live risk:
src/models/feature_prep.py's ID_COLS drops `team`/`opponent_team`, so team
identity is NEVER a model feature; and player_history_3yr.py's
EXCLUDE_FROM_HISTORY_STATS drops `team`, so there's no team_y1 either. When
a player switches, the team_*/opp_def_* context columns and the schedule all
correctly flip to the NEW team, but every player-level feature
(target_share_avg_last_N, carry_share_avg_last_N, snap_pct_avg_last_N, the
whole y1/y2/y3 history block) carries over from the OLD team undiscounted.
Nothing tells the model that share was earned somewhere else.

Reuses walk_forward_backtest.project_fold/fold_comparison rather than
reimplementing the projection, so this analysis provably describes the same
object the walk-forward backtest describes (see the reconciliation check in
tests/test_team_switch.py).

Two data hazards shaped this module. Both have since been FIXED at the clean
layer (2026-08-18, src/cleaning/franchises.py); the handling here is retained
as defence in depth, because both failed silently rather than loudly:

1. THREE team-abbreviation vocabularies used to coexist -- clean.player_team_week
   in PFR-style codes (ARZ/BLT/CLV/HST/SL), clean.games era-correct
   (STL/SD/OAK), clean.player_game_stats franchise-normalized (LA/LAC/LV).
   This analysis joins exactly across that boundary (eval team from the
   week-1 roster, prior team from game stats), and unnormalized it
   manufactured ~24 false switchers at the >=100 PPR cut. The clean layer is
   now uniformly franchise-normalized, so franchise_norm_sql() here is a
   no-op -- kept so an upstream regression cannot silently corrupt the
   switch labels again. tests/test_franchises.py asserts the invariant.

2. The backtest silently dropped players whose team code did not resolve:
   _build_feature_rows joins clean.games ON (home_team = u.team OR away_team
   = u.team), so an unmatched code produced zero feature rows and the player
   simply vanished -- 73-83 of ~490 players per fold for eval seasons <=2015,
   and 0 from 2016 on. Now 0 in every season. assert_universe_teams_resolve()
   remains as the guard that turns any recurrence into a loud failure.

DEFAULT_EVAL_SEASONS still starts at 2016, now for a different reason: the
week-1 roster universe itself jumps from ~490 to ~822 players at 2016
(rosters_weekly coverage change), so earlier folds are not comparable even
though they are no longer lossy.
"""

import json
import logging

import duckdb
import pandas as pd

from src.cleaning.franchises import FRANCHISE_ALIASES as _FRANCHISE_ALIASES
from src.cleaning.franchises import franchise_norm_sql as _franchise_norm_sql
from src.models.train_production_model import MODEL_FEATURES_PATH
from src.models.walk_forward_backtest import fold_comparison, project_fold

logger = logging.getLogger(__name__)

POSITIONS = ["QB", "RB", "WR", "TE"]

# Franchise normalization now lives in src/cleaning/franchises.py and is
# applied to the clean layer itself, so the three vocabularies described in
# hazard 1 below no longer coexist in the database. Re-applying it here is
# deliberately kept as a defensive no-op: this analysis joins the roster
# resolver to game stats, which is precisely the join the mismatch used to
# break, and a silent regression upstream should not silently corrupt the
# switch labels again.
franchise_norm_sql = _franchise_norm_sql
FRANCHISE_ALIASES = _FRANCHISE_ALIASES

# 2016-2025. The abbreviation mismatch that used to drop ~17% of the
# pre-2016 universe is fixed, but the week-1 roster universe still jumps
# from ~490 to ~822 players at 2016 (rosters_weekly coverage change), so
# earlier folds measure a structurally different population.
DEFAULT_EVAL_SEASONS = list(range(2016, 2026))

# Primary population: players with a real prior season to carry forward.
# Rookies/returnees with no prior season have no "old team" and are excluded
# from every comparison (reported separately as no_prior_season).
PRIOR_PPR_FLOOR = 50.0

def production_feature_cols() -> list[str]:
    """The frozen production list, never a dynamically-rebuilt one -- this
    project already hit a real bug from dynamic column pickup drifting from
    what's actually in production (held_out_sanity_check.py's original bug)."""
    return json.loads(MODEL_FEATURES_PATH.read_text())["feature_cols"]


def assert_universe_teams_resolve(con: duckdb.DuckDBPyConnection, eval_season: int) -> None:
    """Guard against hazard 2 in the module docstring: every week-1 roster
    team must exist in clean.games for that season, or the backtest will
    silently drop those players instead of failing."""
    unresolved = con.execute(f"""
        SELECT DISTINCT ptw.team
        FROM clean.player_team_week ptw
        JOIN clean.players p ON p.player_id = ptw.player_id
        WHERE ptw.season = {eval_season} AND ptw.week = 1 AND p.position IN ('QB','RB','WR','TE')
          AND ptw.team NOT IN (
              SELECT home_team FROM clean.games WHERE season = {eval_season}
              UNION SELECT away_team FROM clean.games WHERE season = {eval_season}
          )
        ORDER BY 1
    """).fetchdf()["team"].tolist()
    if unresolved:
        raise ValueError(
            f"eval_season={eval_season}: week-1 roster teams {unresolved} do not appear in clean.games. "
            "walk_forward_backtest._build_feature_rows would silently drop every player on them "
            "(see this module's docstring, hazard 2). Fix the team vocabulary before using this fold."
        )


def build_switch_labels(con: duckdb.DuckDBPyConnection, eval_season: int) -> pd.DataFrame:
    """One row per (eval_season, player_id) in the week-1 universe.

    Eval team = the week-1 clean.player_team_week team, because that is
    literally the team walk_forward_backtest._wf_universe assigned, and
    therefore the team whose team_*/opp_def_* features the model actually
    consumed. Prior team = modal REG team from clean.fantasy_game_stats
    (1:1 with player_game_stats, already franchise-normalized, and carries
    calculated_ppr_points so the stratification variable comes from the same
    scan). Ties broken deterministically rather than by engine row order.
    """
    norm = franchise_norm_sql
    return con.execute(f"""
        WITH prior_games AS (
            SELECT player_id, {norm('team')} AS team, week, calculated_ppr_points AS ppr
            FROM clean.fantasy_game_stats
            WHERE season = {eval_season - 1} AND season_type = 'REG'
        ),
        prior_team_games AS (
            SELECT player_id, team, COUNT(*) AS games_with_team, MAX(week) AS last_week
            FROM prior_games GROUP BY 1, 2
        ),
        prior_team AS (
            SELECT player_id, team AS prior_team, n_prior_teams
            FROM (
                SELECT ptg.*,
                       COUNT(*) OVER (PARTITION BY player_id) AS n_prior_teams,
                       ROW_NUMBER() OVER (
                           PARTITION BY player_id ORDER BY games_with_team DESC, last_week DESC, team
                       ) AS rn
                FROM prior_team_games ptg
            ) WHERE rn = 1
        ),
        prior_last AS (
            SELECT player_id, team AS prior_last_team FROM (
                SELECT player_id, team,
                       ROW_NUMBER() OVER (PARTITION BY player_id ORDER BY week DESC, team) AS rn
                FROM prior_games
            ) WHERE rn = 1
        ),
        prior_totals AS (
            SELECT player_id, SUM(ppr) AS prior_reg_ppr, COUNT(*) AS prior_reg_games
            FROM prior_games GROUP BY 1
        ),
        eval_moves AS (
            SELECT player_id, COUNT(DISTINCT {norm('team')}) AS n_eval_teams
            FROM clean.fantasy_game_stats
            WHERE season = {eval_season} AND season_type = 'REG' GROUP BY 1
        ),
        universe AS (
            SELECT DISTINCT ptw.player_id, p.display_name, p.position,
                   {norm('ptw.team')} AS eval_team, ptw.team AS eval_team_raw
            FROM clean.player_team_week ptw
            JOIN clean.players p ON p.player_id = ptw.player_id
            WHERE ptw.season = {eval_season} AND ptw.week = 1
              AND p.position IN ('QB','RB','WR','TE')
        )
        SELECT
            {eval_season} AS eval_season,
            u.player_id, u.display_name, u.position, u.eval_team, u.eval_team_raw,
            pt.prior_team, pl.prior_last_team,
            COALESCE(pt.n_prior_teams, 0) AS n_prior_teams,
            COALESCE(tot.prior_reg_ppr, 0.0) AS prior_reg_ppr,
            COALESCE(tot.prior_reg_games, 0) AS prior_reg_games,
            CASE WHEN pt.prior_team IS NULL       THEN 'no_prior_season'
                 WHEN pt.prior_team = u.eval_team THEN 'stayed'
                 ELSE 'switched' END AS switch_status,
            CASE WHEN pl.prior_last_team IS NULL       THEN 'no_prior_season'
                 WHEN pl.prior_last_team = u.eval_team THEN 'stayed'
                 ELSE 'switched' END AS switch_status_last_team,
            COALESCE(pt.n_prior_teams, 0) > 1 AS prior_multi_team,
            COALESCE(em.n_eval_teams, 0) > 1  AS eval_multi_team
        FROM universe u
        LEFT JOIN prior_team   pt  ON pt.player_id  = u.player_id
        LEFT JOIN prior_last   pl  ON pl.player_id  = u.player_id
        LEFT JOIN prior_totals tot ON tot.player_id = u.player_id
        LEFT JOIN eval_moves   em  ON em.player_id  = u.player_id
    """).fetchdf()


def _reg_only_totals(con: duckdb.DuckDBPyConnection, game_rows: pd.DataFrame, eval_season: int) -> pd.DataFrame:
    """Regular-season-only predicted and actual totals.

    The backtest is playoff-inclusive on both sides -- _build_feature_rows
    joins every clean.games row for the season (weeks run to 21) and
    fold_comparison's actuals query has no season_type filter. Live
    production (build_season_weekly.py) is naturally REG-only, since future
    playoff games don't exist in the schedule yet. That divergence is
    harmless for the backtest's own purpose but is a real confounder here:
    switchers' and stayers' teams make the playoffs at different rates, so
    playoff games would load extra games onto the stayer side. Carried as a
    robustness cut rather than silently chosen."""
    reg_games = con.execute(
        f"SELECT game_id FROM clean.games WHERE season = {eval_season} AND game_type = 'REG'"
    ).fetchdf()["game_id"]

    reg_rows = game_rows[game_rows["game_id"].isin(set(reg_games))]
    pred = reg_rows.groupby("player_id", as_index=False)["expected_ppr"].sum()
    pred = pred.rename(columns={"expected_ppr": "predicted_total_reg"})
    pred["n_games_projected_reg"] = reg_rows.groupby("player_id").size().values

    actual = con.execute(f"""
        SELECT player_id,
               SUM(calculated_ppr_points) AS actual_total_reg,
               COUNT(*) AS eval_reg_games
        FROM clean.fantasy_game_stats
        WHERE season = {eval_season} AND season_type = 'REG'
        GROUP BY player_id
    """).fetchdf()

    out = pred.merge(actual, on="player_id", how="left")
    out["actual_total_reg"] = out["actual_total_reg"].fillna(0.0)
    out["eval_reg_games"] = out["eval_reg_games"].fillna(0).astype(int)
    return out


def _early_late_split(con: duckdb.DuckDBPyConnection, game_rows: pd.DataFrame, eval_season: int) -> pd.DataFrame:
    """Per-player predicted/actual split at REG week 6.

    Interpretive caveat that belongs with any use of this: in a backtest the
    preseason feature snapshot is FROZEN across all weeks (only opponent and
    game environment vary), so an early-vs-late difference measures when the
    player's ACTUAL production diverged from the preseason projection -- it
    does not measure feature staleness decaying as new-team data arrives."""
    weeks = con.execute(
        f"SELECT game_id, week FROM clean.games WHERE season = {eval_season} AND game_type = 'REG'"
    ).fetchdf()

    rows = game_rows.merge(weeks, on="game_id", how="inner", suffixes=("", "_reg"))
    rows["bucket"] = (rows["week_reg"] > 6).map({False: "weeks_1_6", True: "weeks_7plus"})
    pred = rows.groupby(["player_id", "bucket"], as_index=False)["expected_ppr"].sum()

    actual = con.execute(f"""
        SELECT fgs.player_id,
               CASE WHEN fgs.week > 6 THEN 'weeks_7plus' ELSE 'weeks_1_6' END AS bucket,
               SUM(fgs.calculated_ppr_points) AS actual_ppr
        FROM clean.fantasy_game_stats fgs
        WHERE fgs.season = {eval_season} AND fgs.season_type = 'REG'
        GROUP BY 1, 2
    """).fetchdf()

    out = pred.merge(actual, on=["player_id", "bucket"], how="left")
    out["actual_ppr"] = out["actual_ppr"].fillna(0.0)
    out["eval_season"] = eval_season
    return out.rename(columns={"expected_ppr": "predicted_ppr"})


def run_switch_fold(
    con: duckdb.DuckDBPyConnection, eval_season: int, feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One walk-forward fold, labelled. Returns (player_grain, week_bucket_grain).

    The model is trained exactly once per fold and both grains are derived
    from that single projection, which is why project_fold and
    fold_comparison were split apart rather than exposing only the latter.
    """
    assert_universe_teams_resolve(con, eval_season)

    game_rows = project_fold(con, eval_season, feature_cols)
    comparison = fold_comparison(con, game_rows, eval_season)
    labels = build_switch_labels(con, eval_season)
    reg = _reg_only_totals(con, game_rows, eval_season)

    n_games = game_rows.groupby("player_id", as_index=False).size().rename(columns={"size": "n_games_projected"})
    prob = game_rows.groupby("player_id", as_index=False)["probability_playing"].first()

    df = (
        labels
        .merge(comparison.drop(columns=["position"]), on="player_id", how="inner")
        .merge(reg, on="player_id", how="left")
        .merge(n_games, on="player_id", how="left")
        .merge(prob, on="player_id", how="left")
    )

    # baseline_total = last season's REG total, the same "carry last year
    # forward" baseline held_out_sanity_check.py compares against. Its job
    # here is to make pred - baseline computable: that difference cancels
    # `actual` entirely, giving a near-noise-free read on whether the model
    # discounts a switcher's carried-over production at all.
    df["baseline_total"] = df["prior_reg_ppr"]

    if len(df) != len(labels):
        raise ValueError(
            f"eval_season={eval_season}: {len(labels)} labelled players but {len(df)} joined to projections "
            "-- the label universe and the backtest universe must agree exactly (see hazard 2)."
        )

    return df, _early_late_split(con, game_rows, eval_season)


def build_switch_frame(
    con: duckdb.DuckDBPyConnection,
    eval_seasons: list[int] | None = None,
    feature_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    eval_seasons = eval_seasons or DEFAULT_EVAL_SEASONS
    feature_cols = feature_cols or production_feature_cols()

    player_frames, week_frames = [], []
    for eval_season in eval_seasons:
        logger.info("Team-switch fold: train through %d, evaluate %d", eval_season - 1, eval_season)
        players, weeks = run_switch_fold(con, eval_season, feature_cols)
        player_frames.append(players)
        week_frames.append(weeks)

    # Deterministic order: DuckDB doesn't guarantee one, and an unstable row
    # order makes cached artifacts and run-to-run diffs noisy for no reason.
    players = pd.concat(player_frames, ignore_index=True)
    weeks = pd.concat(week_frames, ignore_index=True)
    return (
        players.sort_values(["eval_season", "player_id"]).reset_index(drop=True),
        weeks.sort_values(["eval_season", "player_id", "bucket"]).reset_index(drop=True),
    )
