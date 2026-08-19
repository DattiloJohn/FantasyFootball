# Three-year player history: evaluation report

Evaluates whether giving the weekly PPR model access to a player's previous three completed seasons
(usage, efficiency, trend, recency-weighted blend, team context) materially improves season-long
projection accuracy, following the brief's own instruction: "The goal is not simply to create more
features. The goal is to determine whether three years of player history materially improves season-long
PPR projections."

## Existing model (Model A / control)

**148 features**, one row per player-game, LightGBM (`max_depth=4, n_estimators=300, learning_rate=0.05`),
trained on `model.training_dataset` (2010-2025), predicting `actual_ppr_points`. Built entirely from 11
player-level rolling-window stats (`pass_attempts, passing_yards, carries, rushing_yards, targets,
receptions, receiving_yards, snap_pct, target_share, carry_share, ppr_points`, each × trailing 3/5/8/12-game
windows) plus season/career cumulative `ppr_points` aggregates, team/opponent context, and game
environment. No season-grain (full-completed-season) history of any kind existed anywhere in the pipeline
before this work — confirmed by inspection (`docs/` session record) before writing a single line of new
code, per the brief's explicit "do not modify blindly" instruction.

## New features added

**Phase 1 — 14 new per-game stats** (real columns already sitting unused in `clean.player_game_stats`, or
trivially-derived ratios computed the same way the existing `carry_share` already is):
`completions, passing_tds, passing_interceptions, rushing_tds, receiving_tds, air_yards_share, wopr, racr,
fumbles_lost, yards_per_carry, yards_per_target, catch_rate, yards_per_attempt, completion_pct`. Each gets
the same trailing 3/5/8/12-game rolling treatment as the original 11 — **+56 rolling-window columns**.

**Phase 2 — season-grain 3-year history** (`features.player_season_totals` → `features.player_history_3yr`,
new tables, no precedent existed): for all 39 season-grain stats (14 counting stats × total+per-game, 11
ratio stats), a `{stat}_y1/_y2/_y3` value (the 1st/2nd/3rd completed season strictly before the reference
season) — **117 columns** — plus `has_y1/has_y2/has_y3` flags (missingness, not zero-fill), trend deltas and
a recency-weighted blend for 6 primary usage/production stats (`ppr_points_per_game, targets_per_game,
carries_per_game, target_share, carry_share, snap_pct`) — **18 trend + 6 weighted columns**. Dynamically
parameterized by `reference_season`, verified leakage-safe by direct recomputation
(`tests/test_player_history_3yr.py`, 7 tests, all passing).

**Feature count**:

| | Count |
|---|---|
| Existing (Model A) | 148 |
| + new per-game stats (Phase 1) | 56 |
| + raw 3-year history + has/games-played flags | 123 |
| + recency-weighted blend | 6 |
| + trend deltas | 18 |
| + usage×team-context interactions | 2 |
| **Total (fullest variant, Model E)** | **353** |

## Weighting scheme (brief §7)

Tested equal (33/33/33), recent (50/30/20), and highly-recent (60/25/15) weighting via the same 6-fold
walk-forward backtest used for the model comparison below. **Result: the choice barely matters** — MAE
differed only in the third decimal place across all three schemes (35.088 / 35.091 / 35.089). The LightGBM
model already has direct access to the raw `y1/y2/y3` values alongside the weighted blend, so it can learn
its own effective weighting through splits — a hand-picked blend weight adds little independent
information. **Equal-weighting (33/33/33) wins marginally** and is used going forward as the simplest,
least-overfit choice (not because it's dramatically better).

## Model comparison

6-fold walk-forward backtest (train strictly before each season, evaluate against real results for
2020, 2021, 2022, 2023, 2024, 2025 — reusing the exact "as-of snapshot → weekly model → season aggregation"
methodology already validated by the existing `sanity-check` command). Aggregate MAE here (~35) is higher
than the single-season 2025-only sanity-check number reported elsewhere in this project (~31.6) because
this includes harder seasons (2020-2022) in the average — not a regression, a broader and more honest
sample.

Each variant is a strict superset of the previous (A ⊂ A′ ⊂ B ⊂ C ⊂ D ⊂ E), isolating each addition's
marginal effect — not just "does a bigger model do better":

| Variant | Features | What it adds | MAE | RMSE | Bias | Pearson r | Spearman ρ |
|---|---|---|---|---|---|---|---|
| **A** (control) | 148 | — (today's production) | 35.678 | 59.248 | -15.585 | 0.778 | 0.688 |
| A′ | 204 | new per-game stats only | 35.706 | 59.142 | -15.065 | 0.777 | 0.687 |
| **B** | 327 | + raw 3-year history | 35.120 | 58.141 | -13.919 | 0.777 | 0.685 |
| **C** | 333 | + recency-weighted blend | 35.088 | 58.096 | -13.993 | 0.777 | 0.685 |
| D | 351 | + trend deltas | 35.135 | 58.230 | -13.924 | 0.776 | 0.684 |
| E | 353 | + team-context interactions | 35.079 | 57.998 | -13.472 | 0.777 | 0.684 |

Per-position MAE (same 6 folds):

| Variant | QB | RB | WR | TE |
|---|---|---|---|---|
| A | 50.449 | 41.343 | 34.214 | 23.843 |
| A′ | 50.337 | 41.301 | 34.210 | 24.082 |
| B | 49.327 | 40.672 | 33.585 | 23.862 |
| C | 49.245 | 40.755 | 33.549 | 23.751 |
| D | 49.368 | 40.795 | 33.573 | 23.797 |
| E | 49.274 | 40.822 | 33.464 | 23.781 |

**Reading this**: A′ (new per-game stats alone, no history) is a wash vs. A — essentially noise. The real,
consistent jump is A/A′ → B: adding raw 3-year history improves MAE by ~1.6% and cuts bias magnitude by
~10% in one step, and it's the *largest* single jump in the whole table. Every refinement after B (C, D, E)
moves the aggregate numbers by amounts smaller than the gap between individual backtest folds — plausibly
real, but not clearly distinguishable from noise with only 6 folds.

## Feature importance (brief §19 — real model output, not invented)

All-position model (Model E, trained through 2024), gain-based importance grouped by source:

| Source | Share of total gain |
|---|---|
| Existing `ppr_points` rolling/season/career (unchanged) | ~84% |
| New per-game stats (Phase 1) | 1.94% |
| Raw 3-year history (`y1/y2/y3`) | 2.80% |
| Recency-weighted blend | 0.62% |
| Trend deltas | 0.35% |
| Team-context interactions | **0.05%** |

The team-context interaction features that define Model E contribute almost nothing despite Model E
posting the best raw aggregate numbers above — strong evidence that D→E's small aggregate improvement is
backtest noise, not a real effect. `ppr_points_total_y1` alone accounts for 0.65% of gain (rank #12
overall) and `ppr_points_per_game_weighted` accounts for 0.50% (rank #13) — both genuinely used by the
model, not dead weight.

**Per-position top features (Model C, trained through 2024)** — the standout finding is at TE:

| QB | RB | WR | TE |
|---|---|---|---|
| ppr_points_avg_last_12 (18.7%) | ppr_points_avg_last_5 (34.7%) | ppr_points_avg_last_12 (31.0%) | ppr_points_avg_last_12 (24.6%) |
| ppr_points_season_to_date_avg (8.3%) | ppr_points_avg_last_12 (12.8%) | ppr_points_avg_last_8 (15.2%) | **wopr_avg_last_5 (13.2%)** |
| ppr_points_avg_last_8 (8.2%) | ppr_points_avg_last_3 (7.5%) | receiving_yards_avg_last_12 (7.4%) | targets_season_to_date_avg (8.4%) |
| ppr_points_avg_last_3 (7.5%) | ppr_points_season_to_date_avg (5.9%) | target_share_avg_last_8 (5.5%) | receiving_yards_avg_last_5 (3.7%) |
| team_implied_total (6.9%) | carry_share_avg_last_3 (5.8%) | target_share_avg_last_3 (2.8%) | receiving_yards_avg_last_12 (3.6%) |

No 3-year-history feature cracks the top 12 for *any* individual position — the raw-history signal that
shows up in the all-position aggregate is spread thin once positions are modeled separately, consistent
with it being a real-but-modest contributor rather than a dominant one. **`wopr` (Weighted Opportunity
Rating — a Phase 1 "new per-game stat," not a 3-year-history feature) is the single most valuable new
addition found in this whole exercise**, specifically for TE: `wopr_avg_last_3/5/8` combine for ~17% of
that position's model gain. This is a genuine, concrete win independent of whether 3-year history itself
pans out.

## Verdict

**Three-year history provides a real, validated, but modest improvement** — not a transformative one.
Model B/C (raw history + a light recency-weighted blend) consistently beats production across QB/RB/WR (TE
roughly flat) with no position getting worse, a materially different outcome from the earlier
snapshot-shrinkage experiment this session correctly rejected. The additional richness in D (trend) and E
(context interactions) does **not** clear the bar for inclusion: their feature-importance contribution is
within noise (<0.4% combined gain) despite superficially the best backtest numbers.

## Recommendation: promote Model C, not Model E

Model C (raw 3-year history + recency-weighted blend of primary usage stats, 333 features) is the most
defensible promotion candidate — it captures essentially all of the validated improvement from B while
adding a demonstrably-used weighted-blend feature, without carrying D/E's complexity that the evidence
doesn't support. Picking E simply because it has the numerically-best backtest row would repeat exactly the
mistake this session already corrected once (chasing a plausible-looking number instead of validating
against real, sufficient evidence) — six folds isn't enough to distinguish D/E's tiny aggregate edge from
noise, and their own feature importances confirm they aren't earning it.

## Strengths / weaknesses (brief §24)

**Strengths of the new feature set**: raw 3-year history is a real, if modest, contributor across QB/RB/WR;
`wopr` is an unambiguous, position-specific win for TE; the weighted blend earns a top-15 feature-importance
rank on its own merits, not just as a proxy for the raw years.

**Weaknesses**: no individual 3-year-history feature ranks highly for any single position when modeled
separately — the aggregate benefit is real but diffuse; trend deltas and team-context interactions were
tested honestly and don't currently pull their weight, consistent with only a modest overall lift rather
than the "player development / breakout / decline" step-change described in the original brief's
motivating examples (a rookie breakout is still driven almost entirely by draft capital + limited recent
data, same as before this work, since rookies by definition have no `y1/y2/y3` to weight in the first
place).
