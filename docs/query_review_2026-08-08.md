# Query Review: FantasyFootball pipeline (all queries)

**Reviewer:** Claude (query-validation skill)
**Date:** 2026-08-08
**Engine:** DuckDB 1.5.5 (not covered by this skill's engine-specific guide, which targets
Snowflake/BigQuery/Postgres/Redshift — general SQL correctness/performance principles applied instead,
with DuckDB-specific notes called out where relevant)
**Scope:** All 24 real queries in the project — 17 static files under `sql/`, plus 7 queries generated
dynamically in Python (`src/cleaning/fantasy_scoring.py`, `src/features/rolling.py`,
`src/models/build_training_dataset.py`, `src/models/build_baselines.py`, `src/validation/checks.py`)

**Method:** sqlglot-based syntax/style lint (dialect=duckdb) on every query; manual review against
`references/sql_anti_patterns.md`; live `information_schema` check of every cross-table join key's type;
real timing against the populated database (not synthetic estimates); fan-out analysis cross-checked
against row-count proofs already established during this project's own validation work.

---

## Overall verdict

**No correctness bugs found.** One real, worth-fixing robustness gap (non-deterministic tie-breaking in
window function ordering — see Finding 1). Two low-severity maintainability nits. Two items flagged by the
automated linter that are false positives / expected-by-design, explained below rather than "fixed" away.

---

## Finding 1 — MEDIUM — No secondary sort key in rolling/cumulative window functions

**Location:** `src/features/rolling.py::build_rolling_table_sql` (feeds `player_rolling_stats`,
`team_rolling_stats`, `defense_rolling_stats`) and `sql/features/player_season_to_date.sql`.

Every rolling/cumulative feature is computed with:
```sql
... OVER (PARTITION BY player_id ORDER BY game_date ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING)
```
`game_date` alone determines row order within the window frame. This is correct **today** — verified
empirically that no player has two games on the same `game_date` and no team does either
(`SELECT player_id, game_date, COUNT(*) ... HAVING COUNT(*)>1` → 0 rows, same for team). But nothing in
the schema *enforces* that uniqueness, and DuckDB (like most engines) does not guarantee a stable order
for ties in a window frame unless the `ORDER BY` fully disambiguates them. If a future data refresh ever
introduced a same-date duplicate (a data-source quirk, a doubleheader-shaped edge case, a bug elsewhere),
window ordering among the tied rows would become engine-dependent — which for a leakage-safety-critical
calculation is exactly the kind of latent risk worth closing off now rather than after it silently changes
a rolling average.

**Recommendation:** Add `game_id` (already available in every one of these tables, and unique) as a
secondary `ORDER BY` key: `ORDER BY game_date, game_id`. Zero behavior change today (ties don't currently
exist), pure defense-in-depth. One-line change in `build_rolling_table_sql`'s `frame` construction plus
each `ORDER BY b.game_date` in `player_season_to_date.sql`.

**Estimated impact of leaving as-is:** low probability, but if it ever triggers, the failure mode is a
silent, hard-to-detect change in feature values rather than a loud error — worth the trivial fix.

---

## Finding 2 — LOW — Unexplained priority values in `player_team_week.sql`'s dedup

**Location:** `sql/clean/player_team_week.sql`, lines 25-38.

```sql
ORDER BY CASE status
    WHEN 'ACT' THEN 1
    WHEN 'INA' THEN 2
    WHEN 'DEV' THEN 3
    ...
    ELSE 9
END
```
Matches anti-pattern #14 (magic numbers in CASE) loosely — the status *codes* are self-documenting to
someone who knows NFL roster terminology, but the specific priority integers (why does `DEV` outrank
`RES`? why do four different statuses all tie at `5`?) aren't explained inline. A maintainer six months
from now has to reverse-engineer the tiering logic.

**Recommendation:** A one-line comment above the `CASE` grouping the tiers by rationale (e.g. "1-2 = active
game-week status, 3-5 = rostered but not active, 6 = departing via trade, 9 = default/unlisted") would
remove the need to reverse-engineer it. Not a correctness issue — purely a maintainability one.

---

## Finding 3 — LOW — `SELECT *` inside a subquery in `injuries.sql`

**Location:** `sql/clean/injuries.sql`, line 23.

```sql
SELECT
    *,
    gsis_id AS player_id,
    ROW_NUMBER() OVER (...) AS rn
FROM raw.injuries
```
This is a much lower-risk use of `SELECT *` than a terminal result set — the outer query projects an
explicit column list, so today's output is fully deterministic and stable. The residual risk: if
`raw.injuries` ever gains a column upstream literally named `player_id` or `rn`, this subquery breaks with
a duplicate-column error at ingestion-refresh time (caught immediately by the pipeline failing loudly, not
a silent corruption — so the blast radius is small). Still matches anti-pattern #7 in spirit.

**Recommendation:** Optional — enumerate the columns explicitly, or leave as-is given the low risk and the
fact that a schema collision would fail loudly rather than silently.

---

## Non-issues the automated linter flagged (explained, not "fixed")

### "DISTINCT in use" on `depth_charts.sql`
False positive. The word "DISTINCT" appears only inside a `--` comment describing the file's own history
(*"DISTINCT removes exact-duplicate rows..."*) — the actual query uses `ROW_NUMBER() ... WHERE rn = 1`,
not a `DISTINCT` clause. The lint script does a raw substring match across the whole file text, comments
included, which produces this false positive. Worth knowing as a limitation of that specific check, not a
project issue.

### "No WHERE or LIMIT clause — full table scan likely" (fires on ~15 of the 24 queries)
Expected and correct for this project. Every one of these is a `CREATE TABLE AS SELECT` full-layer
rebuild (raw→clean, clean→features, features→model) — a full scan *is* the intended behavior, not an
accidental missing filter. Confirmed this isn't a latent performance problem either: timed the two heaviest
queries in the project directly against the live database —

| Query | Rows produced | Wall time |
|---|---|---|
| `depth_charts` dedup (ROW_NUMBER over 1.07M raw rows) | 1,062,367 | 160ms |
| `defense_game_base` (3 CTEs, self-join + 2 aggregations) | 8,726 | 29ms |
| `fantasy_game_stats` PPR calc (see Finding 5) | 286,843 | 6ms |

At this data scale (a decade-plus of NFL history, ~250K-1M rows per table), full-table rebuilds complete
in well under a second. Not a concern now or at any scale this project is likely to reach — NFL data
grows by roughly one season's worth of rows per year, not orders of magnitude.

---

## Checked and clear (no findings)

- **Implicit type conversion (anti-pattern #1):** pulled the actual column type for every cross-table join
  key from `information_schema` rather than assuming — `player_id`/`gsis_id`/`pfr_id`/`pfr_player_id` are
  VARCHAR everywhere, `game_id` is VARCHAR everywhere, `team`/`opponent_team`/`home_team` are VARCHAR
  everywhere, `game_date` is DATE everywhere. Zero implicit casts anywhere in the join graph.
- **`NULL` comparison bugs (`= NULL`, anti-pattern #2):** none found; every null check uses `IS NULL`/
  `IS NOT NULL`.
- **Fan-out from many-to-many joins (anti-pattern #4):** every JOIN in the project was checked against a
  known-unique key on at least one side. The most complex case, `defense_game_base.sql`'s self-join of
  `clean.team_game_stats` to itself, pins both `game_id` and `team` exactly (via `opponent_team`), which is
  a guaranteed 1:1 match given `team_game_stats`'s `(team, game_id)` uniqueness (independently verified
  earlier in this project's own DQ suite). `model.training_dataset`'s 7-way join (2 inner + 5 left) was
  checked the same way — every joined table is unique on the join key used. This isn't just a design
  review — the resulting row counts were already independently verified to match exactly
  (`clean.player_game_stats` = `model.training_dataset` = `model.baseline_projections` = 286,843 rows) in
  this project's own test suite, which is a stronger correctness signal than a static review can provide
  on its own.
- **`NOT IN` with a nullable subquery (anti-pattern #5):** not used anywhere. The validation suite
  consistently uses `NOT EXISTS`, the safe pattern.
- **Unbounded `CROSS JOIN` (anti-pattern #10):** none present.
- **Correlated subquery in `SELECT` (anti-pattern #9):** none — all per-group aggregation uses `JOIN` +
  `GROUP BY` or window functions, never a subquery re-executed per row.
- **`ORDER BY` inside a CTE being silently dropped (anti-pattern #11):** the only `ORDER BY` usages in the
  project are inside window function `OVER(...)` clauses, which is the required, correct place for them —
  not the bare-CTE-`ORDER BY` anti-pattern the reference doc warns about.
- **SQL injection:** no user input reaches any query string anywhere in the pipeline. Every interpolated
  identifier (table names, column names) is sourced from a hardcoded internal registry (`SOURCES` in
  `src/ingestion/sources.py`, `DQCheck` definitions, or `DESCRIBE`-introspected column lists) — never from
  a request parameter, CLI argument, or external data value.

---

## Minor style notes (no action needed — flagged for completeness only)

- **Finding 5 — `fantasy_game_stats` calc duplicates its PPR-formula expression string** (once for
  `calculated_ppr_points`, again inline inside `ppr_discrepancy`'s `ABS(...)`) rather than computing it
  once and referencing it. This is intentional — both come from the same Python-generated string
  (`build_calculated_ppr_sql()`), so there's no drift risk between the two — and measured at 6ms for the
  full 287K-row table, so there's no real performance cost to the duplication either. A CTE would be
  marginally more elegant; not worth the churn given zero measured cost.
- **`build_training_dataset.py`'s `_aliased_cols` helper always emits `alias.col AS col`**, even when
  `prefix=""` makes the alias a no-op (~60 of the query's 137 output columns). Cosmetically verbose,
  functionally and performance-wise irrelevant (self-aliasing is a no-op for DuckDB's planner).
