# Data Quality Scorecard: features.player_season_totals + features.player_history_3yr

**Assessed by:** Claude (data-quality-audit skill)
**Date:** 2026-08-08
**Table / dataset:** `features.player_season_totals` (30,511 rows) + `features.player_history_3yr` (131,733 rows), `fantasy_football.duckdb`
**Pipeline / source:** Built via `python -m src.pipeline features` → `player-history-3yr`; sourced from `clean.player_game_stats` (nflverse via `nflreadpy`); rebuilt on demand, not on a schedule
**Assessment scope:** Full tables (100% of rows), thresholds calibrated to this project's own documented conventions rather than generic defaults

---

## Quality Dimension Scores

| Dimension | Weight | Score (0–10) | Weighted | Key Issues |
|---|---|---|---|---|
| Completeness | 20% | 9.0 | 1.80 | High null rates on efficiency-ratio columns (73-95%) are structurally correct (position-conditional), not a gap — see below |
| Accuracy | 20% | 10 | 2.00 | 2 apparent range violations, both confirmed false positives on investigation (rule miscalibration, not data errors); independently cross-validated against 7/7 passing recomputation tests |
| Consistency | 20% | 8.0 | 1.60 | Referential integrity 100% clean; docked for the inherited "unfiltered, all-positions" table convention (real, pre-existing, not a defect, but worth documenting) |
| Timeliness | 15% | 10 | 1.50 | Data current as of today's session (max season = latest completed season, max reference_season = current projection year) |
| Uniqueness | 15% | 10 | 1.50 | 0 full-row and 0 key-level duplicates on both tables |
| Validity | 10% | 10 | 1.00 | All ratio/share columns correctly bounded on both tables, including the new weighted-blend columns |
| **Overall** | **100%** | | **9.40/10** | |

**Overall verdict:** **PASS** (≥ 7.0)

---

## Critical Findings (must fix before production use)

None.

## High Severity (fix within 5 business days)

None.

## Medium / Low (document and monitor)

| # | Dimension | Finding | Notes |
|---|---|---|---|
| 1 | Consistency | Only 29.9% of `player_season_totals` rows are skill-position (QB/RB/WR/TE); rest is OL/DL/DB/K/P/etc. | Inherited from the pre-existing `features.player_rolling_stats` convention (32.2% skill-position there too) — not introduced this session. Not a correctness bug (every model-training query filters explicitly), but costs ~2.4x storage/compute and makes ad-hoc analysis misleading without knowing the convention. |
| 2 | Completeness | Efficiency-ratio columns (completion_pct, yards_per_carry, catch_rate, yards_per_target, racr, yards_per_attempt) show 73-95% null under generic thresholds | Confirmed structural (undefined when the denominator is 0 for that position — e.g. a CB never attempts a pass), not missing data. Real QB-only completion_pct null rate is 3.9%. Worth a one-line comment in the SQL for future readers. |
| 3 | Timeliness | Neither table has a build/updated_at timestamp column | Freshness assessed via proxy (max season present, DB file mtime) instead of `freshness_check.py` directly. Only worth adding if these tables get automated freshness monitoring later. |

---

## Checks Performed

| Check | Script | Result | Details |
|---|---|---|---|
| Null audit | `null_counter.py` | PASS (with context) | 6 columns exceed generic 20% threshold, all confirmed structural/expected on investigation; 1 column (snap_pct) matches the already-documented `min_season=2013` source coverage floor |
| Duplicate detection | `duplicate_finder.py` | PASS | 0 duplicate rows on either table (full-row or key-level) |
| Referential integrity | `referential_integrity.py` | PASS | 0 orphan records, both tables → `clean.players.player_id` |
| Value range validation | `value_range_validator.py` | PASS (with context) | 2 apparent violations, both confirmed false positives from my own rule calibration (games_played max should be 21 not 20; small negative passing-yardage totals are legitimate trick-play data) |
| Freshness | proxy check (no timestamp column exists) | PASS | max season = 2025 (latest completed), max reference_season = 2026 (current projection year), DB modified same session |

Also cross-checked against `tests/test_player_history_3yr.py` (7 tests, all passing) — independent from-scratch recomputation against `clean.player_game_stats`, a stronger accuracy guarantee than range validation alone.

---

## Sign-off

**Approved for use in:** ML features (already in production — promoted to `models/weekly_ppr_model.txt` earlier this session), season-long projections, backtesting

**Approver:** _pending user review_
**Review date:** Re-audit recommended after the next full season's data lands (~February 2027, once the 2026 season completes) or if the `features.*` table conventions change

**Action items:**

| Action | Owner | Due date | Status |
|---|---|---|---|
| Document "features.* tables are unfiltered by design" convention | Data Eng | Optional, low priority | Open |
| Add null-rate expectation comment to `sql/features/player_season_totals.sql` | Data Eng | Optional, low priority | Open |
