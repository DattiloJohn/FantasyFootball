# Fantasy Football Projection System

Historical NFL data pipeline and PPR fantasy projection system, built on DuckDB.

Data source → Python → DuckDB → Python → Features → DuckDB → Model. No CSV files
in the production path.

## Status

Raw, clean, features, and baseline-model layers are built and validated for
2010–2025 (2026's schedule/depth-charts are ingested too, ahead of that
season starting). `model.training_dataset` includes draft capital
(`draft_round`/`draft_pick`) specifically so rookies with no NFL history
aren't indistinguishable to the model, plus (as of 2026-08-08) each
player's previous three completed seasons — see "Three-year player
history" below — plus (as of 2026-08-09) continuous player `age` at each
game (`DATE_DIFF('day', birth_date, game_date) / 365.25`, trivially
leakage-safe since both dates are known well ahead of kickoff). A
production LightGBM model is trained and persisted
(`models/weekly_ppr_model.txt`) and used to generate full-season 2026
projections and QB/RB/WR/TE rankings in the `projections` schema — see
"Season-long projections" below.

Validated against a held-out season (trained through 2024, evaluated
against actual 2025 results) and beats a simple "last season's total"
baseline on every metric and every position (`python -m src.pipeline
sanity-check`). Also validated via a genuine 6-fold walk-forward backtest
(2020–2025, `src/models/walk_forward_backtest.py`) comparing six candidate
feature sets before the current production model was chosen — see
`docs/three_year_history_evaluation_2026-08-08.md`. `age` was added the
same way: backtested before promotion (consistent improvement across every
position and metric, real feature importance at rank 17/334 -- not the
near-zero contribution that sank the earlier context-interaction variant),
not added on the assumption that more features automatically help.

As of 2026-08-12, the model also includes PFF Premium Stats (`src/pff/` --
manually-exported CSVs, since PFF+ doesn't offer a free API; QB passing
grades, passing-pressure situational splits, and receiving/rushing advanced
stats, 2010-2025). Same season-grain 3-year-history integration point as
everything else in `features.player_season_totals` (never
`features._player_game_base` -- PFF's export is a season total, so using
it within the season it describes would leak that season's own outcome;
only usable as *prior*-season history, exactly like every other stat in
that table). Backtested before promotion (feature count roughly tripled,
334→1,060; consistent RMSE/bias improvement across every position, real
combined feature importance at 2.87% of total gain spread across all three
new categories -- a small, diffuse, non-position-concentrated dip in
Spearman rank correlation was investigated and found not fixable by
trimming the weakest-looking category, and judged an acceptable trade-off
against the consistent accuracy gains).

**Deferred to a follow-up phase** (see
`/Users/john/.claude/plans/luminous-weaving-peacock.md` for the full
architecture plan): full Monte Carlo simulation (the current
floor/median/ceiling is an interim analytical approximation, not a real
simulated distribution), position-specific model architecture, and
week-specific (non-uniform) play probability from real-time injury reports.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[modeling,notebook,dev]"
python -m ipykernel install --user --name fantasy-football --display-name "Python (FantasyFootball)"
```

## Database

Single DuckDB file at `fantasy_football.duckdb` (gitignored, generated), five
schemas: `raw`, `clean`, `features`, `model`, `projections`. Schema DDL lives
in `sql/<schema>/`.

## Data sources

All raw data comes from [nflverse](https://github.com/nflverse) via the
`nflreadpy` package (successor to the now-deprecated `nfl_data_py`) — free,
no API key, updated automatically after games. Per-table historical coverage
floors are documented in `src/ingestion/sources.py`.

Two things the brief asked for are intentionally not sourced: moneyline odds
and precipitation. No free, reliable, 2010+ source exists for either without
scraping a betting site or paying for a weather archive API — see the plan
doc for details rather than guessing at fabricated values.

## Running the pipeline

Backfill raw layer for a season range:

```bash
python -m src.pipeline ingest --start-season 2010 --end-season 2025
```

Incremental update for a single season (or season/week):

```bash
python -m src.pipeline ingest --season 2026
```

Re-running a season is idempotent — it deletes and re-inserts only that
season's rows in each raw table, so incremental updates never require a full
rebuild. Every run is logged to `raw._ingest_log`.

Rebuild the clean layer from whatever's currently in raw (always a full
rebuild — cheap relative to the network fetch ingestion does):

```bash
python -m src.pipeline clean
```

Run data-quality checks against the clean layer (uniqueness, completeness,
referential integrity, logical bounds, PPR-scoring reconciliation). Results
are logged to `clean._dq_results`; exits non-zero if any check FAILs:

```bash
python -m src.pipeline validate
```

Rebuild the features layer (rolling windows, season-to-date/career
cumulative averages, team/defense allowed stats, game environment):

```bash
python -m src.pipeline features
```

Run the leakage test suite (independently recomputes rolling/cumulative
features from scratch in Python and checks they match what's stored —
doesn't reuse `src/features/rolling.py`, so it can catch a bug in that
module rather than just agreeing with it):

```bash
pytest tests/
```

Build each player's three-year historical profile (`features.player_history_3yr` —
y1/y2/y3 completed-season totals/rates for every stat, trend deltas, and a
recency-weighted blend; dynamically parameterized by reference season, so
the same table serves both the live 2026 snapshot and every historical
training row's own season — see "Three-year player history" below):

```bash
python -m src.pipeline player-history-3yr
```

Assemble the leakage-safe model dataset (one row per player-game, every
`features.*` table joined against the actual PPR outcome as the label;
`temp`/`wind` are deliberately excluded — see
`src/models/build_training_dataset.py` docstring for why):

```bash
python -m src.pipeline train-dataset
```

Build naive baseline projections (last-5/last-8/season-avg/weighted-recent/
position-adjusted-shrinkage — brief §29's required baselines-before-ML step):

```bash
python -m src.pipeline baselines
```

Walk-forward evaluation of the baselines (chronological only, never a random
split; MAE/RMSE/bias/Pearson/Spearman, broken out by position):

```bash
python -m src.pipeline evaluate-baselines
```

Full rebuild in order: `ingest` → `clean` → `validate` → `features` →
`player-history-3yr` → `train-dataset` → `baselines` → `evaluate-baselines`
→ `pytest tests/`.

## Three-year player history

`features.player_season_totals` (one row per player-season, completed-season aggregate — new; no
precedent existed before this) → `features.player_history_3yr` (one row per (reference_season, player_id):
`{stat}_y1/_y2/_y3` for every stat, `has_y1/has_y2/has_y3` missingness flags — never zero-filled, a real
zero-production season is distinct from no data — trend deltas and a recency-weighted blend for the primary
usage/production stats). Leakage-safe by construction (`season < reference_season`), verified by
independent recomputation in `tests/test_player_history_3yr.py`.

The production model (`models/weekly_ppr_model.txt`, promoted 2026-08-08) uses this history plus 14
additional per-game stats that were already sitting unused in `clean.player_game_stats`
(`completions, passing_tds, passing_interceptions, rushing_tds, receiving_tds, air_yards_share, wopr, racr,
fumbles_lost`, plus derived efficiency ratios) — see `src/models/model_variants.py` for the exact feature
lists and `docs/three_year_history_evaluation_2026-08-08.md` for the full evaluation: a genuine 6-fold
walk-forward backtest (not a single held-out season) comparing six candidate feature sets, which is what
determined the promoted feature set rather than assuming more history helps. To reproduce or re-run that
comparison against future data:

```python
from src.database.connection import get_connection
from src.models.model_variants import VARIANT_BUILDERS, VARIANTS_NEEDING_CONTEXT_INTERACTIONS
from src.models.walk_forward_backtest import run_walk_forward_backtest

con = get_connection(read_only=True)
cols = VARIANT_BUILDERS["C"](con)
result = run_walk_forward_backtest(con, [2021, 2022, 2023, 2024, 2025, 2026], cols)
```

Promoting a new winner: `train_production_model(con, feature_cols=<winning variant's cols>)` (see
`src/models/train_production_model.py`) — never overwrites `models/weekly_ppr_model.txt` blindly; only run
after a walk-forward comparison shows a consistent win across folds and positions, the same bar the current
promotion was held to (a prior snapshot-shrinkage experiment earlier in this project's history was tested
the same way, found *not* to help, and correctly reverted rather than shipped).

## Season-long projections

Builds on the weekly model above — doesn't duplicate it. Reuses the weekly model's exact feature
contract (`src/models/feature_prep.py`) for both training and prediction, and its exact leakage-safe
rolling-window machinery (`src/features/rolling.py`, extended with an `include_current_row` option) for
building "as of right now" snapshots. See
`/Users/john/.claude/plans/luminous-weaving-peacock.md` for the full design rationale.

Train and persist the production model (all data through the most recent completed season — this is
the model actually used for live projections, distinct from the walk-forward models the notebook trains
purely for evaluation):

```bash
python -m src.pipeline train-production-model
```

Generate this season's projections — chains `player-current-state` → `team-current-state` →
`expected-games` → `season-weekly` → `season-long` in order:

```bash
python -m src.pipeline generate-season-projections
```

Populates:
- `projections.player_current_state` / `projections.team_current_state` — "as of right now" feature
  snapshots (one row per active QB/RB/WR/TE, one row per team), reused across every week of the season
  rather than recomputed per week.
- `projections.expected_games` — empirical-Bayes shrinkage toward a position's *starter-tier or
  reserve-tier* average games-played (segmented by current depth-chart rank — see "Known
  characteristics" below for why a flat position average doesn't work), the same shrinkage pattern used
  for `baseline_position_adjusted`.
- `projections.season_weekly` — one row per player per scheduled game (bye weeks excluded by
  construction, never zero-filled), `projected_ppr` from the persisted model, `expected_ppr` discounted
  by `probability_playing`.
- `projections.season_long` / `projections.rankings` (a view) — season totals, ranked by **total** PPR
  (not per-game rate — brief §14/§15's explicit point: a lower-PPG player who plays a full season can
  outproduce an injury-prone star), with an interim analytical floor/median/ceiling sized from real
  backtested per-game residual std (not an arbitrary fixed percentage). Also carries `projected_{stat}`
  season totals for the 9 trackable box-score stats behind PPR scoring (passing/rushing/receiving
  yards & TDs, interceptions, receptions, fumbles lost) — as of 2026-08-15 these come from the **same
  modeling process** as `projected_total_ppr`: 9 stat-specific models (`src/models/train_stat_models.py`)
  trained on the exact same frozen feature list as the production PPR model, applied per-game in
  `build_season_weekly.py` and summed here the same way `projected_total_ppr` is. They still aren't a
  literal decomposition of it (9 independently-trained models vs. the 10th, so they won't generally sum
  via `calculate_ppr_points` to exactly match) — supporting context alongside the headline number, not a
  breakdown of it; see `src/projections/season_long.py`'s module docstring for the held-out validation
  that motivated replacing the old rate-based heuristic, and why `two_point_conversions`/
  `fumble_recovery_tds` aren't included (not tracked anywhere in the features layer).

Held-out-season sanity check — trains through 2024, projects the real 2025 schedule, compares to actual
2025 results, and reports the same numbers for a simple "last season's total" baseline for comparison
(brief §18):

```bash
python -m src.pipeline sanity-check
```

## Projection benchmarking

Benchmarks `projections.season_long` against ESPN's public, unauthenticated season-long default-league
projections (no signup needed — the same endpoint the open-source fantasy community has used for years).
Read-only: never modifies `projections.season_long`, the trained model, or its inputs. Findings (data
errors, mapping gaps, real biases) are surfaced in a generated report, never auto-applied.

```bash
python -m src.pipeline benchmark-projections
```

Runs, in order (each is also its own subcommand — `fetch-espn-projections`, `build-player-mapping`,
`build-projection-comparison`, `benchmark-report`, all accepting `--season`, default the current
`PROJECTION_SEASON`):

- `validation.external_projections` — ESPN's raw projected stats, with PPR **recomputed from scratch**
  using `config/scoring.py` (never ESPN's own point total) so the comparison is guaranteed apples-to-apples
  scoring.
- `validation.player_mapping` — canonical `player_id` <-> ESPN player ID crosswalk. Primary match is the
  `clean.players.espn_id` column (populated for 99%+ of active players); a normalized-name+position fallback
  covers the gap. Ambiguous matches are excluded outright rather than guessed at.
- `validation.projection_comparison` / `position_comparison` / `rank_comparison` / `projection_outliers` —
  per-player and per-position agreement metrics (correlation, rank agreement, Top-N overlap, gap-based
  tiers), plus the 50 largest differences each direction with supporting usage context for manual review.
- `validation.projection_snapshots` — append-only dated snapshot of both projections. No external source
  publishes an archive of what it projected in the past, so this starts accumulating now; a real
  season-over-season historical accuracy comparison becomes possible once it has a few seasons in it.
- `docs/projection_benchmark_<season>.md` — the final report (executive summary, position breakdown,
  outlier investigation, bias analysis, rank comparison, strengths/weaknesses, recommendations), with
  charts under `docs/benchmark_assets/`.

Only ESPN is wired up today (FantasyPros requires requesting a free API key manually; Yahoo/NFL.com don't
expose season-long projections publicly at all) — `external_projections.source` makes adding another
source additive, not a schema rework.

## Running the models in Jupyter

`FantasyFootballModels.ipynb` trains and compares XGBoost, LightGBM, and CatBoost against the CLI's
baseline projections, walk-forward validated (never a random split). Launch it with:

```bash
jupyter lab FantasyFootballModels.ipynb
```

Select the **Python (FantasyFootball)** kernel (registered by the `ipykernel install` command above — if
it's missing from the kernel list, re-run that command). The notebook reads directly from
`fantasy_football.duckdb`; run `train-dataset` and `baselines` from the CLI first if those tables are
stale. It doesn't persist trained models or write back to the database — it's for experimentation, not
part of the pipeline itself.

## Known data characteristics (not bugs — documented during validation)

- `depth_charts`: the current season is published as dated snapshots
  (`dt`) rather than week-keyed; historical seasons use disjoint column
  names for the same concepts (`formation`/`pos_grp`,
  `depth_position`/`pos_abb`, `depth_team`/`pos_rank`) — unified in
  `sql/clean/depth_charts.sql`.
- `snap_counts` keys players by Pro Football Reference ID, not `gsis_id` —
  resolved via `players.pfr_id` (99.93% match rate).
- `player_team_week`: ~1.8% of rows have a `player_id` not present in
  nflverse's own player master table (mostly brief practice-squad/`CUT`
  stints) — a genuine upstream gap, not something this pipeline fabricates
  around.
- `fantasy_game_stats.ppr_discrepancy`: ~0.14% of rows differ from the
  source's own PPR total by more than 0.5 points, traced to special-teams
  and fumble-recovery TDs the source attributes inconsistently. Flagged,
  not silently corrected.
- 2022's schedule has 284 games, not the expected 285 — the Bills–Bengals
  Week 17 game (Jan 2, 2023) was suspended and never resumed; it's
  legitimately absent from the source.
- `temp`/`wind` are collected in `clean.games`/`features.game_environment`
  but deliberately excluded from `model.training_dataset`'s leakage-safe
  feature set: nflverse's field dictionary doesn't state whether these are
  a pre-game forecast or the actual conditions recorded at game time, and
  sources like this are typically the latter. `roof`/`surface` are included
  since those are fixed well before kickoff, not an observed outcome.
- `clean.players.status='ACT'` is **not** a "currently on a roster" signal —
  verified against the source: 11,528 players with `rookie_season < 2015`
  (some going back to 1974) still show `status='ACT'`. It's essentially
  universal and useless for identifying active players.
  `projections.player_current_state`'s player universe uses
  `last_season >= 2024` instead.
- `rosters_weekly`/`injuries`/`snap_counts`/`player_stats`/`team_stats`
  can't be fetched yet for a season that hasn't started (nflreadpy either
  hard-validates `season <= current_season` or the file simply doesn't
  exist upstream yet) — `raw._ingest_log` logs these as `not_yet_available`
  and ingestion continues rather than aborting. Resolves itself once the
  season starts; `depth_charts` and `schedules` are available well ahead of
  kickoff and aren't affected.
- `spread_line`/`total_line` are populated in 100% of historical
  `model.training_dataset` rows (a real game's line is always posted by
  kickoff), so the model never saw `NULL` for them in training. Most future
  weeks *don't* have a posted line yet — feeding raw `NULL` there produced
  an ~8-point artificial PPR swing for the same player/opponent matchup
  between a week with a line and one without, unrelated to anything
  football-relevant. `build_season_weekly.py` imputes a neutral prior
  (pick 'em spread, this season's own average posted total so far) for
  weeks without a line yet, rather than leaving the model in genuinely
  untrained territory.
- Games-played-per-position averages are strongly bimodal (a cluster of
  full-season starters and a long tail of 1-8-game emergency/practice-squad
  call-ups), so a single flat "position average" games-played prior would
  give a Round-1 rookie starter and a Round-7 camp arm the identical,
  badly-diluted expectation. `projections.expected_games` segments the
  prior by current depth-chart rank (starter vs. reserve tier) instead.
