"""Held-out-season sanity check: replays the season-projection methodology
(current-state snapshot -> full-season weekly projections -> season
aggregation) rooted at "as of just before the 2025 season" instead of "as
of right now", using a model trained only through 2024, against the real
2025 schedule -- then compares to what actually happened. Stands in for
the full 2017-2025 backtest harness, which is explicitly deferred (see
plan doc); this is the single-season evidence check for this pass.

Deliberately self-contained rather than parameterizing the live
projections/*.py builders with an as-of-season cutoff: those stay simple
and single-purpose ("as of right now"), and this reuses their core
leakage-safe primitives (build_rolling_select_sql, the empirical-Bayes
shrinkage pattern) without risking the live 2026 pipeline's tables or
correctness for the sake of a validation-only code path. Some wiring is
duplicated as a result -- an explicit, considered trade-off, not an
oversight.
"""

import json
import logging

import duckdb
import lightgbm as lgb
import pandas as pd
from scipy.stats import spearmanr

from config.settings import ROLLING_WINDOWS
from src.features.build_features import DEFENSE_ROLLING_STATS, PLAYER_ROLLING_STATS, TEAM_ROLLING_STATS
from src.features.rolling import build_rolling_select_sql
from src.models.feature_prep import TARGET_COL, align_features_to_model, encode_features
from src.models.train_production_model import LGBM_PARAMS, MODEL_FEATURES_PATH

logger = logging.getLogger(__name__)

TRAIN_THROUGH = 2024
EVAL_SEASON = 2025
PRESEASON_CUTOFF_DATE = "2025-09-10"  # 2025 Week 1 kicked off ~Sept 4; this stays pre-season
POSITIONS = ["QB", "RB", "WR", "TE"]


def _train_model(con: duckdb.DuckDBPyConnection) -> tuple[lgb.LGBMRegressor, list[str]]:
    df = con.execute(
        f"SELECT * FROM model.training_dataset WHERE position IN ('QB','RB','WR','TE') AND season <= {TRAIN_THROUGH}"
    ).fetchdf()
    X = encode_features(df)
    # Mirror the ACTUAL persisted production feature list, not "every column
    # model.training_dataset happens to have" -- that table keeps growing as
    # new feature experiments land (see src/models/model_variants.py,
    # docs/three_year_history_evaluation_*.md), and training on everything
    # dynamically would silently stop testing what's actually deployed,
    # making this sanity check no longer a faithful "retrain today's
    # production feature set through an earlier cutoff" replay.
    with open(MODEL_FEATURES_PATH) as f:
        production_cols = json.load(f)["feature_cols"]
    cols = [c for c in production_cols if c in X.columns]
    model = lgb.LGBMRegressor(**LGBM_PARAMS)
    model.fit(X[cols], df[TARGET_COL])
    return model, cols


def _build_as_of_2024_snapshot(con: duckdb.DuckDBPyConnection) -> None:
    """Materializes _sanity_player_state, _sanity_team_state (temp tables):
    the same inclusive-rolling-then-latest-row technique as
    projections/player_current_state.py and team_current_state.py, but
    sourced from data filtered to season <= TRAIN_THROUGH so nothing from
    2025 leaks in.
    """
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _sanity_pgb AS
        SELECT * FROM features._player_game_base WHERE season <= {TRAIN_THROUGH}
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _sanity_tgb AS
        SELECT * FROM features._team_game_base WHERE season <= {TRAIN_THROUGH}
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _sanity_dgb AS
        SELECT * FROM features._defense_game_base WHERE season <= {TRAIN_THROUGH}
    """)

    player_rolling_sql = build_rolling_select_sql(
        source_table="_sanity_pgb", partition_cols=["player_id"], order_col="game_date",
        passthrough_cols=["player_id", "game_id", "game_date"],
        stats=PLAYER_ROLLING_STATS, availability_col="ppr_points", include_current_row=True,
    )
    con.execute(f"CREATE OR REPLACE TEMP TABLE _sanity_player_rolling_all AS\n{player_rolling_sql}")
    con.execute("""
        CREATE OR REPLACE TEMP TABLE _sanity_player_rolling_latest AS
        SELECT * EXCLUDE (rn) FROM (
            SELECT *, ROW_NUMBER() OVER (PARTITION BY player_id ORDER BY game_date DESC, game_id DESC) AS rn
            FROM _sanity_player_rolling_all
        ) WHERE rn = 1
    """)

    team_off_sql = build_rolling_select_sql(
        source_table="_sanity_tgb", partition_cols=["team"], order_col="game_date",
        passthrough_cols=["team", "game_id", "game_date"],
        stats=TEAM_ROLLING_STATS, availability_col="plays", include_current_row=True,
    )
    con.execute(f"CREATE OR REPLACE TEMP TABLE _sanity_team_off_all AS\n{team_off_sql}")
    con.execute("""
        CREATE OR REPLACE TEMP TABLE _sanity_team_off_latest AS
        SELECT * EXCLUDE (rn) FROM (
            SELECT *, ROW_NUMBER() OVER (PARTITION BY team ORDER BY game_date DESC, game_id DESC) AS rn
            FROM _sanity_team_off_all
        ) WHERE rn = 1
    """)

    team_def_sql = build_rolling_select_sql(
        source_table="_sanity_dgb", partition_cols=["team"], order_col="game_date",
        passthrough_cols=["team", "game_id", "game_date"],
        stats=DEFENSE_ROLLING_STATS, availability_col="points_allowed", include_current_row=True,
    )
    con.execute(f"CREATE OR REPLACE TEMP TABLE _sanity_team_def_all AS\n{team_def_sql}")
    con.execute("""
        CREATE OR REPLACE TEMP TABLE _sanity_team_def_latest AS
        SELECT * EXCLUDE (rn) FROM (
            SELECT *, ROW_NUMBER() OVER (PARTITION BY team ORDER BY game_date DESC, game_id DESC) AS rn
            FROM _sanity_team_def_all
        ) WHERE rn = 1
    """)

    # Player universe + team: real 2025 Week 1 roster (a completed
    # historical fact, unlike the live 2026 case which has to approximate
    # this from depth charts since rosters_weekly isn't published yet).
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _sanity_universe AS
        SELECT DISTINCT ptw.player_id, p.position, ptw.team, p.draft_round, p.draft_pick, p.birth_date
        FROM clean.player_team_week ptw
        JOIN clean.players p ON p.player_id = ptw.player_id
        WHERE ptw.season = {EVAL_SEASON} AND ptw.week = 1 AND p.position IN ('QB','RB','WR','TE')
    """)

    # Depth-chart-based starter tier, bounded to the pre-season window so
    # it can't reflect in-season 2025 promotions/demotions.
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _sanity_depth_tier AS
        SELECT
            u.player_id,
            CASE
                WHEN u.position = 'QB' AND dc.depth_rank <= 1 THEN 'starter'
                WHEN u.position != 'QB' AND dc.depth_rank <= 2 THEN 'starter'
                ELSE 'reserve'
            END AS depth_tier
        FROM _sanity_universe u
        LEFT JOIN (
            SELECT player_id, MIN(depth_rank) AS depth_rank
            FROM clean.depth_charts
            WHERE season = {EVAL_SEASON} AND dt < '{PRESEASON_CUTOFF_DATE}'
            GROUP BY player_id
        ) dc ON dc.player_id = u.player_id
    """)

    # Expected games (same shrinkage pattern as projections/expected_games.py),
    # using the two seasons before EVAL_SEASON.
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _sanity_games_played AS
        SELECT
            player_id,
            SUM(CASE WHEN season = {TRAIN_THROUGH} THEN 1 ELSE 0 END) AS games_most_recent,
            SUM(CASE WHEN season IN ({TRAIN_THROUGH}, {TRAIN_THROUGH - 1}) THEN 1 ELSE 0 END) AS games_both_seasons,
            (CASE WHEN COUNT(DISTINCT CASE WHEN season = {TRAIN_THROUGH} THEN 1 END) > 0 THEN 1 ELSE 0 END
             + CASE WHEN COUNT(DISTINCT CASE WHEN season = {TRAIN_THROUGH - 1} THEN 1 END) > 0 THEN 1 ELSE 0 END) AS n_seasons_present
        FROM _sanity_pgb
        WHERE season IN ({TRAIN_THROUGH}, {TRAIN_THROUGH - 1})
        GROUP BY player_id
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _sanity_tier_avg_games AS
        SELECT player_position.position,
               CASE WHEN gp.games_most_recent >= 10 THEN 'starter' ELSE 'reserve' END AS tier,
               AVG(gp.games_most_recent) AS avg_games_played
        FROM (SELECT DISTINCT player_id, position FROM _sanity_pgb WHERE season = {TRAIN_THROUGH}) player_position
        JOIN _sanity_games_played gp ON gp.player_id = player_position.player_id
        GROUP BY player_position.position, CASE WHEN gp.games_most_recent >= 10 THEN 'starter' ELSE 'reserve' END
    """)
    overall_avg = con.execute("SELECT AVG(games_most_recent) FROM _sanity_games_played").fetchone()[0]
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _sanity_expected_games AS
        SELECT
            u.player_id,
            LEAST(17, GREATEST(1,
                (COALESCE(gp.games_both_seasons, 0) + 1.0 * COALESCE(t.avg_games_played, {overall_avg}))
                / (COALESCE(gp.n_seasons_present, 0) + 1.0)
            )) / 17.0 AS probability_playing
        FROM _sanity_universe u
        LEFT JOIN _sanity_games_played gp ON gp.player_id = u.player_id
        LEFT JOIN _sanity_depth_tier dt ON dt.player_id = u.player_id
        LEFT JOIN _sanity_tier_avg_games t ON t.position = u.position AND t.tier = dt.depth_tier
    """)

    # Career/prior-season aggregates, inclusive through TRAIN_THROUGH.
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE _sanity_career_state AS
        WITH per_player AS (
            SELECT player_id, AVG(ppr_points) AS ppr_points_career_avg_to_date, COUNT(*) AS games_played_career_to_date
            FROM _sanity_pgb GROUP BY player_id
        ),
        prior_season AS (
            SELECT player_id, AVG(ppr_points) AS ppr_points_prior_season_avg, COUNT(*) AS games_played_prior_season
            FROM _sanity_pgb WHERE season = {TRAIN_THROUGH} GROUP BY player_id
        )
        SELECT pp.player_id, pp.ppr_points_career_avg_to_date, pp.games_played_career_to_date,
               ps.ppr_points_prior_season_avg, ps.games_played_prior_season
        FROM per_player pp LEFT JOIN prior_season ps ON ps.player_id = pp.player_id
    """)


def _build_feature_rows(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    pcs_stat_cols = ", ".join(
        f"prl.{name}_avg_last_{w} AS {name}_avg_last_{w}" for w in ROLLING_WINDOWS for name in PLAYER_ROLLING_STATS
    )
    pcs_avail_cols = ", ".join(
        f"COALESCE(prl.games_available_last_{w}, 0) AS games_available_last_{w}" for w in ROLLING_WINDOWS
    )
    team_cols = ", ".join(
        f"trs.{name}_avg_last_{w} AS team_{name}_avg_last_{w}" for w in ROLLING_WINDOWS for name in TEAM_ROLLING_STATS
    )
    team_avail = ", ".join(
        f"COALESCE(trs.games_available_last_{w}, 0) AS team_games_available_last_{w}" for w in ROLLING_WINDOWS
    )
    opp_def_cols = ", ".join(
        f"drs.{name}_avg_last_{w} AS opp_def_{name}_avg_last_{w}" for w in ROLLING_WINDOWS for name in DEFENSE_ROLLING_STATS
    )
    opp_def_avail = ", ".join(
        f"COALESCE(drs.games_available_last_{w}, 0) AS opp_def_games_available_last_{w}" for w in ROLLING_WINDOWS
    )
    # features.player_history_3yr is already leakage-safe for ANY
    # reference_season by construction (see src/features/player_history_3yr.py)
    # -- h3.reference_season = EVAL_SEASON gives every history column
    # relative to EVAL_SEASON's own y1/y2/y3, using only data through
    # TRAIN_THROUGH. Without this join, align_features_to_model would
    # zero-fill every history column the production model expects --
    # feeding it a fabricated "this player scored exactly 0 last year"
    # instead of real data.
    history_cols = ", ".join(
        f"h3.{c} AS {c}" for c in [
            r[0] for r in con.execute("DESCRIBE features.player_history_3yr").fetchall()
            if r[0] not in ("player_id", "reference_season")
        ]
    )

    sql = f"""
    SELECT
        u.player_id, g.game_id, g.season, g.week, u.position, u.team,
        CASE WHEN g.home_team = u.team THEN g.away_team ELSE g.home_team END AS opponent_team,
        CASE WHEN g.home_team = u.team THEN 1 ELSE 0 END AS is_home,
        u.draft_round, u.draft_pick,
        DATE_DIFF('day', CAST(u.birth_date AS DATE), g.game_date) / 365.25 AS age,
        {pcs_stat_cols}, {pcs_avail_cols},
        NULL::DOUBLE AS ppr_points_season_to_date_avg, 0::BIGINT AS games_played_season_to_date,
        NULL::DOUBLE AS targets_season_to_date_avg, NULL::DOUBLE AS carries_season_to_date_avg,
        NULL::DOUBLE AS snap_pct_season_to_date_avg,
        cs.ppr_points_career_avg_to_date, COALESCE(cs.games_played_career_to_date, 0) AS games_played_career_to_date,
        cs.ppr_points_prior_season_avg, COALESCE(cs.games_played_prior_season, 0) AS games_played_prior_season,
        {history_cols},
        {team_cols}, {team_avail},
        {opp_def_cols}, {opp_def_avail},
        ge.spread_line, ge.total_line, ge.home_rest, ge.away_rest, ge.div_game, ge.roof, ge.surface,
        CASE WHEN g.home_team = u.team THEN ge.home_implied_total ELSE ge.away_implied_total END AS team_implied_total,
        CASE WHEN g.home_team = u.team THEN ge.away_implied_total ELSE ge.home_implied_total END AS opponent_implied_total
    FROM _sanity_universe u
    JOIN clean.games g ON (g.home_team = u.team OR g.away_team = u.team) AND g.season = {EVAL_SEASON}
    LEFT JOIN _sanity_player_rolling_latest prl ON prl.player_id = u.player_id
    LEFT JOIN _sanity_career_state cs ON cs.player_id = u.player_id
    LEFT JOIN features.player_history_3yr h3 ON h3.player_id = u.player_id AND h3.reference_season = {EVAL_SEASON}
    LEFT JOIN _sanity_team_off_latest trs ON trs.team = u.team
    LEFT JOIN _sanity_team_def_latest drs
        ON drs.team = CASE WHEN g.home_team = u.team THEN g.away_team ELSE g.home_team END
    LEFT JOIN features.game_environment ge ON ge.game_id = g.game_id
    """
    return con.execute(sql).fetchdf()


def _metrics(pred: pd.Series, actual: pd.Series) -> dict:
    err = pred - actual
    ss_res = (err**2).sum()
    ss_tot = ((actual - actual.mean()) ** 2).sum()
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    spearman = spearmanr(pred, actual).correlation if len(pred) > 1 else float("nan")
    return {
        "n": len(pred),
        "mae": err.abs().mean(),
        "rmse": (err**2).mean() ** 0.5,
        "bias": err.mean(),
        "pearson": pred.corr(actual),
        "r2": r2,
        "spearman": spearman,
    }


def _top_n_accuracy(pred_df: pd.DataFrame, n: int) -> float:
    predicted_top = set(pred_df.nlargest(n, "predicted_total")["player_id"])
    actual_top = set(pred_df.nlargest(n, "actual_total")["player_id"])
    return len(predicted_top & actual_top) / n


def run_sanity_check(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    logger.info("Training model through %d for held-out sanity check against %d", TRAIN_THROUGH, EVAL_SEASON)
    model, feature_cols = _train_model(con)

    _build_as_of_2024_snapshot(con)
    feature_df = _build_feature_rows(con)
    if feature_df.empty:
        raise ValueError("No feature rows generated for the sanity check -- check _sanity_universe/schedule join")

    encoded = encode_features(feature_df)
    aligned = align_features_to_model(encoded, feature_cols)
    feature_df["projected_ppr"] = pd.Series(model.predict(aligned), index=feature_df.index).clip(lower=0)

    prob = con.execute("SELECT player_id, probability_playing FROM _sanity_expected_games").fetchdf()
    feature_df = feature_df.merge(prob, on="player_id", how="left")
    feature_df["probability_playing"] = feature_df["probability_playing"].fillna(0.0)
    feature_df["expected_ppr"] = feature_df["projected_ppr"] * feature_df["probability_playing"]

    predicted_totals = feature_df.groupby(["player_id", "position"], as_index=False)["expected_ppr"].sum()
    predicted_totals = predicted_totals.rename(columns={"expected_ppr": "predicted_total"})

    actual = con.execute(f"""
        SELECT fgs.player_id, SUM(fgs.calculated_ppr_points) AS actual_total
        FROM clean.fantasy_game_stats fgs
        WHERE fgs.season = {EVAL_SEASON}
        GROUP BY fgs.player_id
    """).fetchdf()

    comparison = predicted_totals.merge(actual, on="player_id", how="left")
    comparison["actual_total"] = comparison["actual_total"].fillna(0.0)

    # Simple baseline per brief §18: does the extra complexity actually beat
    # "just use last season's total"? Same player universe, same metrics.
    prev_season_total = con.execute(f"""
        SELECT fgs.player_id, SUM(fgs.calculated_ppr_points) AS baseline_total
        FROM clean.fantasy_game_stats fgs
        WHERE fgs.season = {TRAIN_THROUGH}
        GROUP BY fgs.player_id
    """).fetchdf()
    comparison = comparison.merge(prev_season_total, on="player_id", how="left")
    comparison["baseline_total"] = comparison["baseline_total"].fillna(0.0)

    rows = []
    for model_name, col in [("lightgbm", "predicted_total"), ("baseline_prev_season_total", "baseline_total")]:
        overall = _metrics(comparison[col], comparison["actual_total"])
        rows.append({"model": model_name, "position": "ALL", **overall})
        for position in POSITIONS:
            sub = comparison[comparison["position"] == position]
            m = _metrics(sub[col], sub["actual_total"])
            top = sub[["player_id", col, "actual_total"]].rename(columns={col: "predicted_total"})
            for n in (12, 24, 36):
                m[f"top_{n}_accuracy"] = _top_n_accuracy(top, n) if len(sub) >= n else float("nan")
            rows.append({"model": model_name, "position": position, **m})

    results = pd.DataFrame(rows)
    _print_report(results)
    return results


def _print_report(results: pd.DataFrame) -> None:
    print(f"\nHeld-out-season sanity check: trained through {TRAIN_THROUGH}, evaluated on actual {EVAL_SEASON} season totals\n")
    print("=== Season-total accuracy vs. simple baseline (brief §18), chronological -- neither ever saw eval-season data ===")
    display_cols = ["model", "position", "n", "mae", "rmse", "bias", "pearson", "r2", "spearman"]
    print(results[display_cols].round(3).to_string(index=False))
    print()
    top_n_cols = [c for c in results.columns if c.startswith("top_")]
    if top_n_cols:
        print("=== Top-N accuracy by position (fraction of predicted top-N who were actually top-N by real total) ===")
        print(results[results["position"] != "ALL"][["model", "position"] + top_n_cols].round(3).to_string(index=False))
    print()
