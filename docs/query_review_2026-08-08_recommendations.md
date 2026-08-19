# Optimization / Robustness Recommendations

**Query set:** FantasyFootball pipeline (all 24 queries)
**Date:** 2026-08-08

Only one item rises to "worth changing" — everything else in the full review is either a non-issue
(explained in the main report) or a pure style nit not worth the churn.

---

## Recommendation 1 (MEDIUM priority) — ✅ APPLIED 2026-08-08

**Problem:** Rolling/cumulative window functions order by `game_date` alone, with no secondary tiebreaker.
Safe today (verified zero same-date duplicates per player/team) but not schema-enforced, so it's a latent
non-determinism risk in a leakage-safety-critical calculation.

**Fix applied:** Added `game_id` as a secondary sort key everywhere a rolling/cumulative window orders by
`game_date`.

**Files changed:**
- `src/features/rolling.py` — `build_rolling_table_sql` gained a `tiebreaker_col: str = "game_id"`
  parameter; `ORDER BY {order_col}` became `ORDER BY {order_col}, {tiebreaker_col}` everywhere the
  function builds a window frame. Applies automatically to `player_rolling_stats`,
  `team_rolling_stats`, and `defense_rolling_stats`, which all share this generator.
- `sql/features/player_season_to_date.sql` — all 7 occurrences of `ORDER BY b.game_date` changed to
  `ORDER BY b.game_date, b.game_id`.

**Verification:** Rebuilt the full pipeline (`clean` → `features` → `train-dataset` → `baselines` →
`validate`) — identical result, 37 PASS / 1 WARN / 0 FAIL, same as before the change. All 10 tests in
`tests/test_leakage.py` still pass, including the ones that independently recompute rolling/cumulative
values from scratch in plain Python. Confirms this was a true no-op on current output, as predicted —
pure defense-in-depth, no behavior change.

---

## Recommendation 2 (LOW priority, optional) — ✅ APPLIED 2026-08-08

Added a comment above `player_team_week.sql`'s status-priority `CASE` explaining the tiering rationale
(active > rostered-but-inactive > reserve > departing). Pure documentation, no behavior change.

---

## Explicitly not recommended

- Rewriting `fantasy_game_stats`'s duplicated PPR-formula expression into a CTE: measured at 6ms for the
  full table — no performance case for the change, and the current form guarantees the two expressions
  can never drift (same generated string used both places).
- De-duplicating the self-aliasing in `build_training_dataset.py`: cosmetic only, no functional or
  performance effect.
- Enumerating columns in `injuries.sql`'s subquery `SELECT *`: low risk (would fail loudly, not silently,
  if it ever broke), and the current form is easier to keep in sync if `raw.injuries` ever gains a column.
