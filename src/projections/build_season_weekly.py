"""Builds projections.season_weekly: one row per (player, upcoming game),
for every 2026 game the player's current team plays (byes excluded by
construction -- there's no game row for a team on its bye week). Applies
the persisted production model (src/models/predict.py) to get
projected_ppr, and projections.expected_games' probability_playing to get
expected_ppr = projected_ppr * probability_playing. Also applies the 9
stat-specific models (src/models/train_stat_models.py) the same way, so
projections.season_long's projected_{stat} columns come from the same
per-game modeling process as the PPR number rather than a separate
rate-based heuristic.

Column shape has to exactly match model.training_dataset's feature columns
-- see src/models/build_training_dataset.py for the canonical naming this
mirrors (team_* for the player's own team, opp_def_* for the opponent).
"""

import logging

import duckdb
import pandas as pd

from config.settings import ROLLING_WINDOWS
from src.features.build_features import DEFENSE_ROLLING_STATS, TEAM_ROLLING_STATS
from src.models.predict import predict_ppr, predict_stat
from src.models.train_stat_models import STAT_TARGETS

logger = logging.getLogger(__name__)

PROJECTION_SEASON = 2026


def _build_feature_sql(con: duckdb.DuckDBPyConnection) -> str:
    pcs_cols = [
        r[0] for r in con.execute("DESCRIBE projections.player_current_state").fetchall()
        if r[0] not in ("player_id", "display_name", "position", "team", "draft_round", "draft_pick", "birth_date", "as_of_date")
    ]
    pcs_select = ",\n        ".join(f"pcs.{c}" for c in pcs_cols)

    team_select = ",\n        ".join(
        f"trs.off_{name}_avg_last_{w} AS team_{name}_avg_last_{w}"
        for w in ROLLING_WINDOWS for name in TEAM_ROLLING_STATS
    )
    team_avail = ",\n        ".join(
        f"trs.off_games_available_last_{w} AS team_games_available_last_{w}" for w in ROLLING_WINDOWS
    )
    opp_def_select = ",\n        ".join(
        f"drs.def_{name}_avg_last_{w} AS opp_def_{name}_avg_last_{w}"
        for w in ROLLING_WINDOWS for name in DEFENSE_ROLLING_STATS
    )
    opp_def_avail = ",\n        ".join(
        f"drs.def_games_available_last_{w} AS opp_def_games_available_last_{w}" for w in ROLLING_WINDOWS
    )

    return f"""
    SELECT
        pcs.player_id,
        g.game_id,
        g.season,
        g.week,
        pcs.position,
        pcs.team,
        CASE WHEN g.home_team = pcs.team THEN g.away_team ELSE g.home_team END AS opponent_team,
        CASE WHEN g.home_team = pcs.team THEN 1 ELSE 0 END AS is_home,
        pcs.draft_round,
        pcs.draft_pick,
        DATE_DIFF('day', CAST(pcs.birth_date AS DATE), g.game_date) / 365.25 AS age,
        {pcs_select},
        {team_select},
        {team_avail},
        {opp_def_select},
        {opp_def_avail},
        ge.spread_line,
        ge.total_line,
        ge.home_rest,
        ge.away_rest,
        ge.div_game,
        ge.roof,
        ge.surface,
        CASE WHEN g.home_team = pcs.team THEN ge.home_implied_total ELSE ge.away_implied_total END AS team_implied_total,
        CASE WHEN g.home_team = pcs.team THEN ge.away_implied_total ELSE ge.home_implied_total END AS opponent_implied_total
    FROM projections.player_current_state pcs
    JOIN clean.games g ON (g.home_team = pcs.team OR g.away_team = pcs.team) AND g.season = {PROJECTION_SEASON}
    LEFT JOIN projections.team_current_state trs ON trs.team = pcs.team
    LEFT JOIN projections.team_current_state drs
        ON drs.team = CASE WHEN g.home_team = pcs.team THEN g.away_team ELSE g.home_team END
    LEFT JOIN features.game_environment ge ON ge.game_id = g.game_id
    """


def _impute_missing_game_lines(con: duckdb.DuckDBPyConnection, df: pd.DataFrame) -> None:
    """spread_line/total_line (and the implied totals derived from them) are
    populated in 100% of historical training rows -- verified against
    model.training_dataset -- because a real game's line is always posted
    by kickoff. The model has therefore never seen a genuine NULL for these
    columns; at prediction time, most future weeks *don't* have a posted
    line yet (only ~19% of the 2026 slate does as of this pass), so feeding
    raw NaN puts the model in territory its NaN-routing was never trained
    on -- verified empirically: it produced an ~8-point PPR swing for the
    same player/opponent pairing (Mahomes vs. DEN, week 1 with a line vs.
    week 8 without) that had nothing to do with anything football-relevant.

    Fix: impute a neutral prior for weeks without a posted line yet --
    spread_line = 0 (pick 'em, unbiased), total_line = this season's own
    average posted total so far (adapts as more lines post through the
    year; falls back to the historical PROJECTION_SEASON - 1 average if
    literally none are posted yet). Implied totals are then recomputed from
    the same formula features.game_environment uses, so they stay
    internally consistent (team + opponent implied = total_line) rather
    than being imputed independently.
    """
    avg_total = con.execute(
        f"SELECT AVG(total_line) FROM clean.games WHERE season = {PROJECTION_SEASON} AND total_line IS NOT NULL"
    ).fetchone()[0]
    if avg_total is None:
        avg_total = con.execute(
            f"SELECT AVG(total_line) FROM clean.games WHERE season = {PROJECTION_SEASON - 1} AND total_line IS NOT NULL"
        ).fetchone()[0]

    missing = df["spread_line"].isna()
    logger.info("Imputing neutral game lines for %d/%d rows with no posted line yet", missing.sum(), len(df))
    df.loc[missing, "spread_line"] = 0.0
    df.loc[missing, "total_line"] = avg_total
    df.loc[missing, "team_implied_total"] = avg_total / 2
    df.loc[missing, "opponent_implied_total"] = avg_total / 2


def build_season_weekly(con: duckdb.DuckDBPyConnection) -> None:
    feature_sql = _build_feature_sql(con)
    df = con.execute(feature_sql).fetchdf()
    if df.empty:
        raise ValueError(f"No {PROJECTION_SEASON} schedule rows found -- run `ingest --season {PROJECTION_SEASON}` first")

    _impute_missing_game_lines(con, df)

    df["projected_ppr"] = predict_ppr(df).clip(lower=0)
    for stat_name in STAT_TARGETS:
        df[f"projected_{stat_name}"] = predict_stat(df, stat_name).clip(lower=0)

    prob = con.execute("SELECT player_id, probability_playing FROM projections.expected_games").fetchdf()
    df = df.merge(prob, on="player_id", how="left")
    df["probability_playing"] = df["probability_playing"].fillna(0.0)
    df["expected_ppr"] = df["projected_ppr"] * df["probability_playing"]
    for stat_name in STAT_TARGETS:
        df[f"expected_{stat_name}"] = df[f"projected_{stat_name}"] * df["probability_playing"]

    stat_cols = [c for stat_name in STAT_TARGETS for c in (f"projected_{stat_name}", f"expected_{stat_name}")]
    out = df[[
        "player_id", "game_id", "season", "week", "position", "team", "opponent_team", "is_home",
        "projected_ppr", "probability_playing", "expected_ppr",
        *stat_cols,
    ]]
    con.register("_season_weekly_incoming", out)
    con.execute("CREATE OR REPLACE TABLE projections.season_weekly AS SELECT * FROM _season_weekly_incoming")
    con.unregister("_season_weekly_incoming")
    con.execute(
        "COMMENT ON TABLE projections.season_weekly IS "
        "'one row per player-upcoming_game; projected_ppr and projected_{stat} from the persisted models, "
        "expected_X = projected_X * probability_playing'"
    )
    row_count = con.execute("SELECT COUNT(*) FROM projections.season_weekly").fetchone()[0]
    logger.info("projections.season_weekly: %d rows", row_count)
