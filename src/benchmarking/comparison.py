"""Builds the validation.* comparison tables: projection_comparison (one row
per canonical player, mine vs. ESPN), position_comparison (per-position
agreement metrics), rank_comparison (per-position rank agreement), and
projection_outliers (biggest disagreements, with supporting context for
manual investigation). Also appends today's numbers to
validation.projection_snapshots so a real historical backtest is possible in
future seasons (see plan doc -- no external source publishes an archive of
what it projected in the past, so this pipeline starts building one now).

Read-only with respect to projections.season_long -- nothing here ever
writes back to the model's own output tables.
"""

import logging
from datetime import date

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

logger = logging.getLogger(__name__)

TIER_LABELS = ["Elite", "Tier 1", "Tier 2", "Tier 3", "Mid-Round", "Late-Round"]
TOP_N_OVERLAP_CUTOFFS = [12, 24, 36, 50]
OUTLIER_TOP_N = 50


def _assign_tiers(df: pd.DataFrame, value_col: str, position_col: str = "position") -> pd.Series:
    """Gap-based ("natural breaks") tiering: within each position, sort
    players by value_col descending and cut at the largest point-gaps
    between consecutively-ranked players -- not arbitrary fixed-size
    buckets. len(TIER_LABELS)-1 cut points -> len(TIER_LABELS) tiers."""
    tiers = pd.Series(index=df.index, dtype=object)
    n_cuts = len(TIER_LABELS) - 1
    for position, group in df.groupby(position_col):
        sorted_group = group.sort_values(value_col, ascending=False)
        values = sorted_group[value_col].to_numpy()
        if len(values) <= len(TIER_LABELS):
            # too few players at this position to meaningfully split into
            # every tier -- everyone just gets ranked into as many tiers as
            # there are players, largest gaps first.
            gaps = -np.diff(values) if len(values) > 1 else np.array([])
            cut_count = min(n_cuts, len(gaps))
        else:
            cut_count = n_cuts
        gaps = -np.diff(values)
        cut_positions = sorted(np.argsort(gaps)[-cut_count:]) if cut_count > 0 else []
        tier_idx = 0
        labels = []
        cut_set = set(cut_positions)
        for i in range(len(values)):
            labels.append(TIER_LABELS[min(tier_idx, len(TIER_LABELS) - 1)])
            if i in cut_set:
                tier_idx += 1
        tiers.loc[sorted_group.index] = labels
    return tiers


def _pull_base(con: duckdb.DuckDBPyConnection, season: int) -> pd.DataFrame:
    return con.execute("""
        SELECT
            sl.player_id,
            sl.display_name AS player_name,
            sl.position,
            sl.team,
            sl.projected_total_ppr AS my_projection,
            sl.projected_ppr_per_game AS my_ppr_per_game,
            eg.expected_games AS my_expected_games,
            sl.positional_rank AS my_rank,
            ep.ppr_projection AS espn_projection,
            pm.match_status,
            pm.match_confidence
        FROM projections.season_long sl
        JOIN projections.expected_games eg ON eg.player_id = sl.player_id
        LEFT JOIN validation.player_mapping pm ON pm.canonical_player_id = sl.player_id AND pm.source = 'espn'
        LEFT JOIN validation.external_projections ep
            ON ep.source_player_id = pm.source_player_id AND ep.season = ?
    """, [season]).fetchdf()


def build_projection_comparison(con: duckdb.DuckDBPyConnection, season: int) -> pd.DataFrame:
    df = _pull_base(con, season)
    df["season"] = season

    df["espn_rank"] = df.groupby("position")["espn_projection"].rank(ascending=False, method="min")
    df["consensus_projection"] = df["espn_projection"]  # v1: ESPN is the only external source
    df["consensus_rank"] = df["espn_rank"]

    df["projection_difference"] = df["my_projection"] - df["espn_projection"]
    df["projection_difference_pct"] = (df["projection_difference"] / df["espn_projection"]) * 100
    df["rank_difference"] = df["my_rank"] - df["espn_rank"]

    df["tier"] = _assign_tiers(df, "my_projection")
    has_espn = df["espn_projection"].notna()
    df.loc[has_espn, "espn_tier"] = _assign_tiers(df.loc[has_espn], "espn_projection")

    out = df[[
        "season", "player_id", "player_name", "position", "team",
        "my_projection", "my_ppr_per_game", "my_expected_games", "my_rank",
        "espn_projection", "espn_rank", "consensus_projection", "consensus_rank",
        "projection_difference", "projection_difference_pct", "rank_difference",
        "tier", "espn_tier", "match_status", "match_confidence",
    ]].round(2)

    con.register("_projection_comparison_incoming", out)
    con.execute("CREATE OR REPLACE TABLE validation.projection_comparison AS SELECT * FROM _projection_comparison_incoming")
    con.unregister("_projection_comparison_incoming")
    con.execute(
        "COMMENT ON TABLE validation.projection_comparison IS "
        "'one row per canonical player per season; my season-long PPR projection vs. ESPN, only ESPN columns populated where matched'"
    )
    logger.info(
        "validation.projection_comparison: %d rows (%d with an ESPN match)",
        len(out), int(has_espn.sum()),
    )
    return out


def build_position_comparison(con: duckdb.DuckDBPyConnection, comparison: pd.DataFrame) -> None:
    rows = []
    for position, group in comparison.groupby("position"):
        matched = group.dropna(subset=["espn_projection"])
        n = len(matched)
        if n < 2:
            rows.append({"position": position, "n_matched": n})
            continue
        diff = matched["projection_difference"]
        pearson_r, _ = pearsonr(matched["my_projection"], matched["espn_projection"])
        spearman_rho, _ = spearmanr(matched["my_projection"], matched["espn_projection"])
        rows.append({
            "position": position,
            "n_matched": n,
            "my_avg": round(matched["my_projection"].mean(), 2),
            "espn_avg": round(matched["espn_projection"].mean(), 2),
            "mean_diff": round(diff.mean(), 2),
            "median_diff": round(diff.median(), 2),
            "mean_abs_diff": round(diff.abs().mean(), 2),
            "rmse": round(float(np.sqrt((diff ** 2).mean())), 2),
            "pearson_r": round(pearson_r, 4),
            "spearman_rho": round(spearman_rho, 4),
        })
    out = pd.DataFrame(rows)
    con.register("_position_comparison_incoming", out)
    con.execute("CREATE OR REPLACE TABLE validation.position_comparison AS SELECT * FROM _position_comparison_incoming")
    con.unregister("_position_comparison_incoming")
    con.execute(
        "COMMENT ON TABLE validation.position_comparison IS "
        "'per-position (QB/RB/WR/TE) agreement metrics between my projections and ESPN, matched players only'"
    )
    logger.info("validation.position_comparison:\n%s", out.to_string())


def build_rank_comparison(con: duckdb.DuckDBPyConnection, comparison: pd.DataFrame) -> None:
    rows = []
    for position, group in comparison.groupby("position"):
        matched = group.dropna(subset=["espn_rank"])
        n = len(matched)
        if n < 2:
            rows.append({"position": position, "n_matched": n})
            continue
        rho, _ = spearmanr(matched["my_rank"], matched["espn_rank"])
        row = {
            "position": position,
            "n_matched": n,
            "mean_rank_diff": round(matched["rank_difference"].abs().mean(), 2),
            "median_rank_diff": round(matched["rank_difference"].abs().median(), 2),
            "spearman_rho": round(rho, 4),
        }
        for cutoff in TOP_N_OVERLAP_CUTOFFS:
            my_top = set(matched.loc[matched["my_rank"] <= cutoff, "player_id"])
            espn_top = set(matched.loc[matched["espn_rank"] <= cutoff, "player_id"])
            denom = min(cutoff, len(matched))
            overlap = len(my_top & espn_top)
            row[f"top_{cutoff}_overlap"] = overlap
            row[f"top_{cutoff}_overlap_pct"] = round(100 * overlap / denom, 1) if denom else None
        rows.append(row)
    out = pd.DataFrame(rows)
    con.register("_rank_comparison_incoming", out)
    con.execute("CREATE OR REPLACE TABLE validation.rank_comparison AS SELECT * FROM _rank_comparison_incoming")
    con.unregister("_rank_comparison_incoming")
    con.execute(
        "COMMENT ON TABLE validation.rank_comparison IS "
        "'per-position rank agreement between my positional ranks and ESPN, incl. Top-N overlap counts'"
    )
    logger.info("validation.rank_comparison:\n%s", out.to_string())


def build_projection_outliers(con: duckdb.DuckDBPyConnection, comparison: pd.DataFrame) -> None:
    matched = comparison.dropna(subset=["espn_projection"]).copy()

    context = con.execute("""
        SELECT
            pcs.player_id,
            pcs.target_share_avg_last_8, pcs.carry_share_avg_last_8, pcs.snap_pct_avg_last_8,
            pcs.ppr_points_avg_last_8, pcs.ppr_points_season_to_date_avg,
            p.draft_round, p.draft_pick, p.rookie_season, p.last_season
        FROM projections.player_current_state pcs
        JOIN clean.players p ON p.player_id = pcs.player_id
    """).fetchdf()
    matched = matched.merge(context, on="player_id", how="left")

    def _note(row) -> str:
        parts = []
        if pd.notna(row.get("rookie_season")) and row.get("rookie_season") == date.today().year:
            parts.append("rookie -- no NFL track record yet")
        if pd.notna(row.get("snap_pct_avg_last_8")) and row["snap_pct_avg_last_8"] < 0.4:
            parts.append(f"low recent snap share ({row['snap_pct_avg_last_8']:.0%})")
        share_col = "target_share_avg_last_8" if row["position"] in ("WR", "TE") else "carry_share_avg_last_8"
        if pd.notna(row.get(share_col)) and row.get(share_col, 0) > 0.22:
            parts.append(f"high recent {('target' if row['position'] in ('WR','TE') else 'carry')} share ({row[share_col]:.0%})")
        if pd.notna(row.get("draft_round")) and row["draft_round"] and row["draft_round"] <= 2:
            parts.append(f"Round {int(row['draft_round'])} draft capital")
        return "; ".join(parts) if parts else "no strong supporting signal found in recent usage -- worth a manual look"

    matched["outlier_note"] = matched.apply(_note, axis=1)

    cols = [
        "season", "player_id", "player_name", "position", "team",
        "my_projection", "espn_projection", "consensus_projection",
        "projection_difference", "projection_difference_pct",
        "my_rank", "espn_rank", "tier", "espn_tier",
        "snap_pct_avg_last_8", "target_share_avg_last_8", "carry_share_avg_last_8",
        "ppr_points_avg_last_8", "draft_round", "draft_pick", "outlier_note",
    ]

    higher = matched.sort_values("projection_difference", ascending=False).head(OUTLIER_TOP_N).copy()
    higher["direction"] = "mine_higher"
    lower = matched.sort_values("projection_difference", ascending=True).head(OUTLIER_TOP_N).copy()
    lower["direction"] = "mine_lower"

    out = pd.concat([higher, lower], ignore_index=True)[cols + ["direction"]]
    con.register("_projection_outliers_incoming", out)
    con.execute("CREATE OR REPLACE TABLE validation.projection_outliers AS SELECT * FROM _projection_outliers_incoming")
    con.unregister("_projection_outliers_incoming")
    con.execute(
        "COMMENT ON TABLE validation.projection_outliers IS "
        f"'top {OUTLIER_TOP_N} mine>ESPN and top {OUTLIER_TOP_N} ESPN>mine by projection_difference, with supporting usage context'"
    )
    logger.info("validation.projection_outliers: %d rows", len(out))


def append_projection_snapshots(con: duckdb.DuckDBPyConnection, comparison: pd.DataFrame, season: int) -> None:
    """Write-once, append-only dated snapshot -- the point of this table is
    that a row, once written for a given (season, source, player_id,
    snapshot_date), never changes, so a future season can compare what was
    actually said on this date against what happened. Re-running the
    pipeline again today is a no-op (idempotent on the natural key)."""
    con.execute("""
        CREATE TABLE IF NOT EXISTS validation.projection_snapshots (
            season INTEGER, source VARCHAR, player_id VARCHAR,
            projection DOUBLE, snapshot_date DATE
        )
    """)
    today = date.today()
    mine = comparison[["season", "player_id", "my_projection"]].rename(columns={"my_projection": "projection"})
    mine["source"] = "mine"
    espn = comparison.dropna(subset=["espn_projection"])[["season", "player_id", "espn_projection"]].rename(columns={"espn_projection": "projection"})
    espn["source"] = "espn"
    snap = pd.concat([mine, espn], ignore_index=True)
    snap["snapshot_date"] = today

    con.register("_snapshot_incoming", snap)
    con.execute("""
        DELETE FROM validation.projection_snapshots
        WHERE snapshot_date = ? AND (season, source, player_id) IN (
            SELECT season, source, player_id FROM _snapshot_incoming
        )
    """, [today])
    con.execute("""
        INSERT INTO validation.projection_snapshots (season, source, player_id, projection, snapshot_date)
        SELECT season, source, player_id, projection, snapshot_date FROM _snapshot_incoming
    """)
    con.unregister("_snapshot_incoming")
    con.execute(
        "COMMENT ON TABLE validation.projection_snapshots IS "
        "'append-only, write-once-per-day dated snapshot of my and ESPN projections -- accumulates so a real historical backtest is possible in future seasons'"
    )
    logger.info("validation.projection_snapshots: appended %d rows for %s", len(snap), today)


def build_all_comparisons(con: duckdb.DuckDBPyConnection, season: int) -> None:
    comparison = build_projection_comparison(con, season)
    build_position_comparison(con, comparison)
    build_rank_comparison(con, comparison)
    build_projection_outliers(con, comparison)
    append_projection_snapshots(con, comparison, season)
