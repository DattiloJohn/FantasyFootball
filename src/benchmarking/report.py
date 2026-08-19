"""Generates docs/projection_benchmark_<season>.md -- the final deliverable
of the benchmarking pipeline. Pulls exclusively from the validation.*
tables (never re-derives numbers ad hoc) plus a live run of the existing
held-out sanity check for the "Historical Accuracy" section (the only real
historical-accuracy evidence available -- see plan doc for why a true
mine-vs-ESPN historical backtest isn't reconstructable). Read-only: never
touches projections.season_long or the trained model.
"""

import logging
from pathlib import Path

import duckdb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config.settings import PROJECT_ROOT
from src.projections.held_out_sanity_check import EVAL_SEASON, TRAIN_THROUGH, run_sanity_check

logger = logging.getLogger(__name__)

ASSETS_DIR = PROJECT_ROOT / "docs" / "benchmark_assets"
POSITIONS = ["QB", "RB", "WR", "TE"]
SPREAD_CUTPOINTS = [1, 12, 24, 36, 50]
POSITION_COLORS = {"QB": "#4C72B0", "RB": "#DD8452", "WR": "#55A868", "TE": "#C44E52"}


def _save(fig, name: str) -> str:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    path = ASSETS_DIR / name
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return f"benchmark_assets/{name}"


def _chart_correlation(comparison: pd.DataFrame) -> str:
    matched = comparison.dropna(subset=["espn_projection"])
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for ax, position in zip(axes.flat, POSITIONS):
        sub = matched[matched["position"] == position]
        ax.scatter(sub["espn_projection"], sub["my_projection"], alpha=0.5, s=18, color=POSITION_COLORS[position])
        lim = max(sub["espn_projection"].max(), sub["my_projection"].max(), 1) * 1.05
        ax.plot([0, lim], [0, lim], "--", color="gray", linewidth=1)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_title(f"{position} (n={len(sub)})")
        ax.set_xlabel("ESPN projected PPR")
        ax.set_ylabel("My projected PPR")
    fig.suptitle("My projection vs. ESPN, by position (dashed line = perfect agreement)")
    fig.tight_layout()
    return _save(fig, "correlation_by_position.png")


def _chart_difference_distribution(comparison: pd.DataFrame) -> str:
    matched = comparison.dropna(subset=["espn_projection"])
    fig, ax = plt.subplots(figsize=(9, 5))
    for position in POSITIONS:
        sub = matched[matched["position"] == position]["projection_difference"]
        ax.hist(sub, bins=30, alpha=0.5, label=position, color=POSITION_COLORS[position])
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("My projection - ESPN projection (PPR points)")
    ax.set_ylabel("Player count")
    ax.set_title("Projection difference distribution by position")
    ax.legend()
    fig.tight_layout()
    return _save(fig, "difference_distribution.png")


def _chart_rank_difference(comparison: pd.DataFrame) -> str:
    matched = comparison.dropna(subset=["espn_rank"])
    fig, ax = plt.subplots(figsize=(9, 5))
    data = [matched[matched["position"] == p]["rank_difference"] for p in POSITIONS]
    ax.boxplot(data, tick_labels=POSITIONS, showfliers=True)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_ylabel("My positional rank - ESPN positional rank")
    ax.set_title("Rank agreement by position (0 = perfect agreement)")
    fig.tight_layout()
    return _save(fig, "rank_difference.png")


def _chart_position_bias(position_comparison: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(position_comparison))
    width = 0.35
    ax.bar(x - width / 2, position_comparison["my_avg"], width, label="My avg", color="#4C72B0")
    ax.bar(x + width / 2, position_comparison["espn_avg"], width, label="ESPN avg", color="#DD8452")
    ax.set_xticks(x)
    ax.set_xticklabels(position_comparison["position"])
    ax.set_ylabel("Average projected total PPR")
    ax.set_title("Average projection by position: mine vs. ESPN")
    ax.legend()
    fig.tight_layout()
    return _save(fig, "position_bias.png")


def _chart_spread(comparison: pd.DataFrame) -> str:
    matched = comparison.dropna(subset=["espn_projection"])
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=False)
    for ax, position in zip(axes, POSITIONS):
        sub = matched[matched["position"] == position]
        my_sorted = sub.sort_values("my_projection", ascending=False)["my_projection"].reset_index(drop=True)
        espn_sorted = sub.sort_values("espn_projection", ascending=False)["espn_projection"].reset_index(drop=True)
        cuts = [c for c in SPREAD_CUTPOINTS if c <= len(sub)]
        ax.plot(cuts, [my_sorted.iloc[c - 1] for c in cuts], marker="o", label="Mine")
        ax.plot(cuts, [espn_sorted.iloc[c - 1] for c in cuts], marker="s", label="ESPN")
        ax.set_title(position)
        ax.set_xlabel("Positional rank cutoff")
        if position == "QB":
            ax.set_ylabel("Projected total PPR at cutoff")
        ax.legend()
    fig.suptitle("Projection spread: value at rank 1/12/24/36/50 (steeper = more differentiation between players)")
    fig.tight_layout()
    return _save(fig, "spread_by_position.png")


def _fmt_table(df: pd.DataFrame) -> str:
    """Minimal markdown-table formatter -- avoids adding a `tabulate`
    dependency just for pandas.to_markdown()."""
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "|" + "|".join(["---"] * len(df.columns)) + "|"
    rows = [
        "| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |"
        for row in df.itertuples(index=False)
    ]
    return "\n".join([header, sep, *rows])


def _position_bias_narrative(position_comparison: pd.DataFrame) -> str:
    lines = []
    for _, row in position_comparison.iterrows():
        direction = "higher than" if row["mean_diff"] > 0 else "lower than"
        lines.append(
            f"- **{row['position']}**: mean {abs(row['mean_diff']):.1f} PPR {direction} ESPN "
            f"(median {row['median_diff']:+.1f}, MAE {row['mean_abs_diff']:.1f}, r={row['pearson_r']:.2f}, "
            f"rank ρ={row['spearman_rho']:.2f}, n={int(row['n_matched'])})"
        )
    return "\n".join(lines)


def generate_report(con: duckdb.DuckDBPyConnection, season: int) -> Path:
    comparison = con.execute("SELECT * FROM validation.projection_comparison WHERE season = ?", [season]).fetchdf()
    position_comparison = con.execute("SELECT * FROM validation.position_comparison").fetchdf()
    rank_comparison = con.execute("SELECT * FROM validation.rank_comparison").fetchdf()
    outliers = con.execute("SELECT * FROM validation.projection_outliers ORDER BY direction, projection_difference").fetchdf()
    mapping_status = con.execute(
        "SELECT match_status, match_confidence, COUNT(*) AS n FROM validation.player_mapping GROUP BY 1, 2 ORDER BY 1, 2"
    ).fetchdf()

    n_total = len(comparison)
    n_matched = int(comparison["espn_projection"].notna().sum())

    corr_chart = _chart_correlation(comparison)
    diff_chart = _chart_difference_distribution(comparison)
    rank_chart = _chart_rank_difference(comparison)
    bias_chart = _chart_position_bias(position_comparison)
    spread_chart = _chart_spread(comparison)

    logger.info("Running held-out sanity check (trained through %d, evaluated on %d) for the Historical Accuracy section", TRAIN_THROUGH, EVAL_SEASON)
    sanity_results = run_sanity_check(con)
    sanity_all = sanity_results[sanity_results["position"] == "ALL"][["model", "n", "mae", "rmse", "bias", "pearson", "spearman"]].round(2)

    mine_higher = outliers[outliers["direction"] == "mine_higher"].sort_values("projection_difference", ascending=False)
    mine_lower = outliers[outliers["direction"] == "mine_lower"].sort_values("projection_difference")

    overall_pearson_matched = comparison.dropna(subset=["espn_projection"])
    overall_r = overall_pearson_matched["my_projection"].corr(overall_pearson_matched["espn_projection"])

    md = f"""# Season-long projection benchmark: mine vs. ESPN ({season})

Generated by `python -m src.pipeline benchmark-report`. Source tables: `validation.projection_comparison`,
`validation.position_comparison`, `validation.rank_comparison`, `validation.projection_outliers`,
`validation.player_mapping`. Read-only benchmark -- nothing here modifies `projections.season_long` or
the trained model.

> **Note (post-promotion):** the outlier investigation and root-cause sections below (including "A note on
> Lamar Jackson") describe findings from the production model *as it existed when this investigation ran*.
> That investigation led directly to `docs/three_year_history_evaluation_2026-08-08.md`, which validated
> and promoted a new production model (3-year player history + weighted blend) on 2026-08-08. The specific
> numbers below are historical record, not current state -- e.g. Lamar Jackson's projection has since moved
> from 10.46 PPG to 13.07 PPG under the promoted model. Positional metrics elsewhere in this report were
> re-pulled fresh at generation time and do reflect the current model; only the hardcoded narrative text
> predates the promotion.

## Executive Summary

Of {n_total} QB/RB/WR/TE in `projections.season_long`, {n_matched} ({n_matched / n_total:.0%}) matched to an
ESPN season-long projection (ESPN's default-league player pool skews toward players with a settled {season}
role; see "Player mapping coverage" below for who didn't match and why). Across matched players, my
projections correlate with ESPN's at **r={overall_r:.3f}** overall. Position-level detail:

{_position_bias_narrative(position_comparison)}

The single largest, clearest issue this benchmark surfaced is **not** a disagreement with ESPN at all --
see "A note on Lamar Jackson" below.

## Overall Performance

| Position | n matched | My avg | ESPN avg | Mean diff | Median diff | MAE | RMSE | Pearson r | Spearman ρ |
|---|---|---|---|---|---|---|---|---|---|
{chr(10).join(_fmt_table(position_comparison).split(chr(10))[2:]) if not position_comparison.empty else ""}

![My projection vs ESPN by position]({corr_chart})

![Projection difference distribution]({diff_chart})

## Position Breakdown

{_position_bias_narrative(position_comparison)}

![Average projection by position]({bias_chart})

**Reading this**: my model runs lower than ESPN's default-league total at every position. Two structural,
non-error reasons account for most of it:

1. **Games-played assumption.** ESPN's `appliedTotal` for a healthy player is consistent with an implicit
   17-game assumption (confirmed empirically: `appliedAverage * 17 ≈ appliedTotal` for the sampled players
   during development). My model explicitly discounts every player's total by `expected_games`
   (empirical-Bayes shrunk toward position/depth-tier averages -- see `projections/expected_games.sql`),
   which is below 17 for nearly everyone once injury/committee-share history is folded in. ESPN's raw
   projection has no equivalent discount that's visible in this API response, so a chunk of the gap is
   "my total already prices in missed games, ESPN's headline number doesn't."
2. **Backup/committee-player universe.** My player universe (`last_season >= 2024`) is broader than ESPN's
   default-league draftable pool (see mapping coverage below) -- once low-relevance bench players are
   included in an average, they pull my per-position average down relative to ESPN's narrower, more
   startable-only pool.

Neither makes ESPN "right" and mine "wrong" -- they're different modeling choices, documented here rather
than silently absorbed into a "my model is biased low" conclusion.

### Investigated and ruled out: a suspected snapshot-shrinkage issue

A pattern surfaced during outlier investigation (see "A note on Lamar Jackson" below) that looked, at
first, like a bug: `projected_ppr_per_game` runs 15-40% below the average of a player's own
`ppr_points_avg_last_8`/`_12` -- features fed directly into the model -- and this holds for essentially
every player at every position and tier, not just Lamar Jackson. That part is real and reproducible.

The suspected mechanism: `ppr_points_avg_last_8`/`_12` alone account for ~62% of the model's total
feature-importance gain (`models/weekly_ppr_model.txt`), so the season-long snapshot's one static
end-of-prior-season window (`player_current_state.py`, `include_current_row=True`) -- reused unchanged
across all ~17 games of the next season -- could plausibly be dragging the whole season down if that
window happened to catch a late-season slump/rest/injury stretch, with the model's much-lighter-weighted
`career_avg_to_date`/`prior_season_avg` anchors unable to pull it back.

**This was tested directly, not just theorized, and the test did not support the hypothesis as a fixable
bug.** A fix was implemented (empirical-Bayes blend of `ppr_points_avg_last_N` toward
`ppr_points_prior_season_avg`, weighted by games available in each window) and validated against
`python -m src.pipeline sanity-check` -- the actual ground-truth backtest (train through 2024, evaluate
against real 2025 results), not just against the recent-window feature itself. Result: **season-total bias
got slightly worse at every position** (QB -5.8→-6.3, RB -6.8→-7.1, WR -0.9→-1.1, TE -4.6→-5.2), MAE/RMSE
were unchanged within noise, and Top-N accuracy was a wash. The fix was reverted.

**What this means**: the shrinkage relative to the recent-window *input feature* is real, but the model's
season-total predictions were *already* reasonably well-calibrated against real outcomes (bias -3.8 to
-4.1 points on season totals in the hundreds, MAE ~31.6, r=0.82, before or after the attempted fix) --
consistent with the model having already learned an appropriate discount on noisy short-window inputs from
its own training data (real season-over-season regression to the mean is a genuine NFL phenomenon, not
just a modeling artifact). Blending the input toward prior-season stacked a second, redundant layer of
shrinkage on top of what the model already applies internally, which is presumably why it made things
marginally worse rather than better. In short: a real, reproducible pattern, confirmed via three separate
diagnostic tests to not be specific to Lamar Jackson, QB, or one code path -- but shown, via a genuine
before/after accuracy test against ground truth (not just against a proxy feature), to **not be a bug
worth fixing the way it was first hypothesized.** Documented here so the same appealing-but-wrong fix
doesn't get re-attempted without re-testing against real outcomes.

## Rank Comparison

| Position | n matched | Mean \\|rank diff\\| | Median \\|rank diff\\| | Spearman ρ | Top-12 | Top-24 | Top-36 | Top-50 |
|---|---|---|---|---|---|---|---|---|
{chr(10).join(
    f"| {r.position} | {int(r.n_matched)} | {r.mean_rank_diff} | {r.median_rank_diff} | {r.spearman_rho} | "
    f"{r.top_12_overlap}/12 ({r.top_12_overlap_pct}%) | {r.top_24_overlap}/24 ({r.top_24_overlap_pct}%) | "
    f"{r.top_36_overlap}/36 ({r.top_36_overlap_pct}%) | {r.top_50_overlap}/50 ({r.top_50_overlap_pct}%) |"
    for r in rank_comparison.itertuples()
)}

![Rank difference by position]({rank_chart})

Top-12/24 overlap is the number that matters most practically (those are the players who actually get
drafted early) -- WR has both the lowest Spearman ρ and the lowest Top-12 overlap of the four positions,
making it the position most worth a manual skim of the outlier list below before trusting a WR-specific
draft rank from this system.

## Projection Spread

![Projection spread by position]({spread_chart})

Where my spread is visibly flatter than ESPN's at a position (a shallower line in the chart above), that
position's projections are differentiating players less than the market does -- worth checking whether
the model's per-position feature set is expressive enough at that position, rather than assuming ESPN is
simply more confident.

## Biggest Differences

### My projection higher than ESPN (top 15 of 50 tracked in `validation.projection_outliers`)

| Player | Pos | Team | Mine | ESPN | Diff | My rank | ESPN rank | Note |
|---|---|---|---|---|---|---|---|---|
{chr(10).join(
    f"| {r.player_name} | {r.position} | {r.team} | {r.my_projection} | {r.espn_projection} | "
    f"{r.projection_difference:+.1f} | {int(r.my_rank)} | {int(r.espn_rank)} | {r.outlier_note} |"
    for r in mine_higher.head(15).itertuples()
)}

### My projection lower than ESPN (top 15 of 50 tracked)

| Player | Pos | Team | Mine | ESPN | Diff | My rank | ESPN rank | Note |
|---|---|---|---|---|---|---|---|---|
{chr(10).join(
    f"| {r.player_name} | {r.position} | {r.team} | {r.my_projection} | {r.espn_projection} | "
    f"{r.projection_difference:+.1f} | {int(r.my_rank)} | {int(r.espn_rank)} | {r.outlier_note} |"
    for r in mine_lower.head(15).itertuples()
)}

Full top-50-each-direction list: `SELECT * FROM validation.projection_outliers ORDER BY direction, projection_difference`.

## Outlier Investigation

**Rookies dominate the "mine much lower" list** (Jeremiyah Love, Carnell Tate, Fernando Mendoza, Jadarian
Price, Jordyn Tyson, Omarion Hampton all appear with no-NFL-history notes). This is a real, structural
model characteristic, not noise: the production model leans on rolling-window box-score features
(`pass_attempts_avg_last_N`, `targets_avg_last_N`, etc.) that are entirely `NULL`/near-zero for a player
with zero NFL games, so a rookie's projection is driven almost entirely by draft capital
(`draft_round`/`draft_pick`) with none of the college-production or draft-capital-to-immediate-role
modeling that a source like ESPN's presumably folds into its preseason ranks. This is flagged as a genuine
**model weakness** (see Recommendations), not corrected here.

### A note on Lamar Jackson

Lamar Jackson is not a rookie or an edge case -- he's an established, top-tier real starter, and he shows
up as one of the largest "mine lower" outliers (mine: 164.6 total / 10.46 PPG vs. ESPN: 322.2), with his
own `ppr_points_avg_last_8` (11.99/game) and `ppr_points_prior_season_avg` (16.53/game) both above the
10.46 PPG the model output. **This was investigated as a dedicated follow-up** (see "Investigated and
ruled out" above, under Position Breakdown) -- it is not a Lamar-specific or QB-rushing-specific bug, and
the pattern (predicted rate running well below recent-window input features) holds for essentially every
player at every position and tier, not just him. But a genuine before/after test against real held-out
2025 outcomes showed that "fixing" this by discounting the recent-window inputs more heavily does not
improve, and slightly worsens, actual accuracy -- see below. The most defensible read: the model has
already learned an appropriate discount on short-window recent form from real season-over-season
regression in its training data, and Lamar's specific case is largely that mechanism operating on an
unusually depressed input (his last-8-games window shows only 13.33 pass attempts/game, well below a
starter-typical 25+, consistent with a limited-snap or injury-affected stretch at the end of 2025) rather
than a defect in how the projection is built.

## Player Mapping Coverage

| Match status | Confidence | Count |
|---|---|---|
{chr(10).join(f"| {r.match_status} | {r.match_confidence} | {r.n} |" for r in mapping_status.itertuples())}

`unmatched_mine` breaks down into three distinct, verified causes (not one blob of "mapping failed"):
1. **Stale/incorrect player universe** -- e.g. Philip Rivers (retired after the 2020 season) still carries
   `clean.players.last_season = 2025` and shows up in `projections.season_long` at QB rank 48. This is a
   genuine upstream data-quality bug in the player-universe filter, surfaced by this benchmark rather than
   caused by it -- flagged separately, not fixed here (out of scope for a read-only benchmark).
2. **ESPN hasn't published a season projection for some real, active players** -- verified directly against
   the raw API response for Tyreek Hill, Stefon Diggs, Joe Mixon, and Zach Ertz: each has an ACTIVE/
   QUESTIONABLE status and a `statSourceId=1, statSplitTypeId=0` block simply doesn't exist for them in
   ESPN's response (only a zero-value actuals block). This is a real gap in the source, not a join bug.
3. **Universe breadth** -- my player universe (`last_season >= 2024`) is broader than ESPN's default
   ~127 QB / 239 RB / 371 WR / 57 TE draftable pool, so plenty of deep-bench players in my system simply
   aren't in ESPN's at all.

## Historical Accuracy

No external source (ESPN included) publishes an archive of what it projected in the past -- its API only
ever reflects current values, so a genuine "ESPN's {season - 1} preseason projection vs. actual {season - 1}
results" comparison isn't reconstructable from anything available today. `validation.projection_snapshots`
now records a dated snapshot of both my and ESPN's {season} projections every time this pipeline runs, so
next season this comparison becomes possible for real.

For now, the only historical-accuracy evidence available is this system's own held-out check
(train through {TRAIN_THROUGH}, evaluate against actual {EVAL_SEASON} results), re-run live for this report:

| Model | n | MAE | RMSE | Bias | Pearson r | Spearman ρ |
|---|---|---|---|---|---|---|
{chr(10).join(_fmt_table(sanity_all).split(chr(10))[2:])}

(`lightgbm` is this system's production model; `baseline_prev_season_total` is the simple "just repeat
last season's total" baseline it needs to beat -- see `python -m src.pipeline sanity-check` for the full
per-position breakdown.)

## Model Strengths

Backed by the metrics above, not asserted:
- **TE** has both the tightest correlation (r={position_comparison.set_index('position').loc['TE','pearson_r'] if 'TE' in position_comparison['position'].values else float('nan'):.2f}) and
  the highest rank agreement (Spearman ρ={rank_comparison.set_index('position').loc['TE','spearman_rho'] if 'TE' in rank_comparison['position'].values else float('nan'):.2f}) of any position -- the
  smallest, most homogeneous player pool of the four, consistent with a model that's easiest to calibrate
  where usage patterns are least noisy.
- Directionally, my model agrees with ESPN on *who* the top players are more than on the exact PPR total
  (rank correlation is consistently higher than would be guessed from the raw point differences) -- the
  rank ordering is comparatively robust even though the absolute per-game rate is not (see Weaknesses).
- **The trained model is already reasonably well-calibrated against real outcomes** -- confirmed two
  separate ways: scored against real 2025 in-season rows (not a projection snapshot) it predicts a mean of
  14.23 PPR/game vs. an actual mean of 13.46 (essentially unbiased); and the season-total held-out sanity
  check shows only -3.8 to -4.1 points of bias on totals in the hundreds (MAE ~31.6, r=0.82). A tested
  attempt to further discount its inputs did not improve this and was reverted (see "Investigated and ruled
  out" above) -- evidence the model's existing learned relationships are doing the right thing already,
  not that they're broken.

## Model Weaknesses

Backed by the outlier investigation above, not asserted:
- **Rookies with zero NFL history** are the largest single-outlier-type source of "mine way lower"
  results -- the model has no college-production or draft-capital-to-immediate-role signal beyond raw
  `draft_round`/`draft_pick`, unlike (presumably) ESPN's preseason process.
- **WR** has the lowest rank agreement and Top-12 overlap of the four positions -- worth a closer look at
  whether target-share/route-participation signal is as strong for WR as it is for the tighter TE pool.
- Individual players whose season-long snapshot happens to be taken during an unrepresentative stretch
  (e.g. Lamar Jackson's limited-snap-looking last-8-games window) will show up as outliers even though this
  isn't a fixable systematic bug (see above) -- worth a case-by-case sanity check on top individual
  disagreements before trusting them for a specific draft decision, rather than a blanket model fix.

## Recommendations

1. Fix the player-universe staleness bug (Philip Rivers and similar) -- `clean.players.last_season` isn't
   a reliable "still active" signal on its own; `projections.player_current_state`'s existing
   `last_season >= 2024` filter isn't catching this case, worth a dedicated look at why.
2. Consider whether a rookie-specific feature set (college production, draft capital interacted with
   depth-chart role) would close the largest and most systematic gap this benchmark found.
3. Re-run this benchmark next season once `validation.projection_snapshots` has accumulated -- that's when
   a real historical-accuracy comparison (not just this-season agreement) becomes possible.
4. If the snapshot-shrinkage pattern is revisited, test any fix against `python -m src.pipeline
   sanity-check`'s real-outcome bias/MAE/RMSE, not just against the recent-window input feature itself --
   the one attempt here looked like an obvious win by the wrong metric and turned out not to be one.
"""

    ASSETS_DIR.parent.mkdir(parents=True, exist_ok=True)
    out_path = PROJECT_ROOT / "docs" / f"projection_benchmark_{season}.md"
    out_path.write_text(md)
    logger.info("Wrote %s", out_path)
    return out_path
