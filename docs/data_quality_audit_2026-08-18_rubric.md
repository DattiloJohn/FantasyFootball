# Data Quality Scorecard: fantasy_football.duckdb

**Assessed by:** Claude (data-quality-audit skill)
**Date:** 2026-08-18
**Table / dataset:** 18 assets across `clean.*`, `features.*`, `model.*`, `projections.*`
**Pipeline / source:** nflverse (seasonal, via `src/ingestion`) + PFF Premium Stats CSV exports (manual, seasonal)
**Assessment scope:** Full tables, no sampling — except `model.training_dataset`, scoped to its actual
modelling population (`position IN ('QB','RB','WR','TE')`, 92,338 of 286,843 rows)

---

## Quality Dimension Scores

> **Remediation update — 2026-08-18 (post-audit).** Findings 1, 3 and 4 were fixed the same day and
> the pipeline rebuilt and re-verified. Scores below are shown as **at-audit → post-fix**. The
> post-fix overall is **9.15 / 10**. See "Remediation" at the foot of this document.

| Dimension | Weight | Score (0–10) | Weighted | Key Issues |
|---|---|---|---|---|
| Completeness | 20% | 8.0 → **10.0** | 1.60 → **2.00** | ~~One 100%-null PFF column propagating into 3 columns of the training dataset~~ **fixed**; remaining high-null columns are structurally conditional (position-scoped or activity-scoped). Zero all-null columns remain. |
| Accuracy | 20% | 9.0 | 1.80 | PPR target reproduces exactly (0/286,843 mismatches); 2 point anomalies (71 mph wind, 1 lb weight) outside the modelling population |
| Consistency | 20% | 6.0 → **9.5** | 1.20 → **1.90** | ~~Three coexisting team-abbreviation vocabularies with a proven silent-drop failure mode~~ **fixed** — all 12 team columns now canonical, 0 players dropped in any season. 1.83% orphan `player_id` rate remains (upstream nflverse gap, zero production impact). |
| Timeliness | 15% | 9.0 | 1.35 | 2025 complete, 2026 schedule loaded, unavailable sources logged gracefully; last ingest 10 days stale in a fast-moving preseason |
| Uniqueness | 15% | 8.0 → **10.0** | 1.20 → **1.50** | ~~`player_team_week` violates its documented grain (26 rows, 1 player)~~ **fixed** — all 9 keyed assets now perfectly unique on their documented keys. |
| Validity | 10% | 9.0 | 0.90 | All enums valid; negative `air_yards_share`/`wopr` are legitimate but undocumented, so they re-flag on every run |
| **Overall** | **100%** | | **8.05 → 9.15 /10** | |

**Overall verdict:** **PASS** (≥ 7.0) — at audit and after remediation.

---

## Critical Findings (must fix before production use)

_None._ No finding blocks production use of the projections.

---

## High Severity (fix within 5 business days)

| # | Dimension | Finding | Rows affected | Impact |
|---|---|---|---|---|
| 1 | Consistency | Three team-abbreviation vocabularies coexist: `player_team_week` uses PFR codes (ARZ/BLT/CLV/HST/SL) for 2010–2015, `games` is era-correct (STL/SD/OAK), `player_game_stats` is franchise-normalized (LA/LAC/LV). Joins across this boundary fail silently. | 73–83 of ~490 players per backtest fold, eval seasons ≤2015; 0 from 2016 on | Backtest coverage gap. Also manufactures ~24 false "team switchers" at the ≥100 PPR cut if franchise normalization is omitted. Contained today by restricting folds to 2016+ and by an assertion guard. |

---

## Medium / Low (document and monitor)

| # | Dimension | Finding | Notes |
|---|---|---|---|
| 2 | Consistency | 1,478 orphan `player_id`s (11,876 rows, 1.83%) in `clean.player_team_week`, incl. one empty string; concentrated 2017–2019 | Upstream nflverse gap — all 1,478 absent from `raw.players` too; `clean.players` faithfully mirrors `raw.players` (25,038 = 25,038). **Materiality verified nil:** all 494 affected week-1 skill players recorded zero games and zero PPR. **ACCEPTED AS EXPECTED 2026-08-18 — no remediation.** Documented in `sql/clean/player_team_week.sql` and in the referential check's note in `src/validation/checks.py`, whose thresholds (warn 2.5% / fail 4%) deliberately catch a *rise* in the rate rather than demand zero. |
| 3 | Completeness | `pff_pp_no_pressure_pressure_to_sack_rate` is 100% NULL at source and propagates as `_y1/_y2/_y3` into `player_history_3yr` and `training_dataset` | Three columns carrying zero information across three layers. Independently confirmed zero-variance by the same-day feature-selection audit. Already excluded from the reduced 75-feature model. Fix: drop at ingest or fail on wholly-null incoming columns. |
| 4 | Uniqueness | `clean.player_team_week` duplicates on its documented key (season, week, player_id): 26 rows / 13 entities | Dedup partitions by team as well, so a player on two teams in one week survives twice. Root cause is a single player (Quinnen Williams, DT, 2019, listed NYJ **and** NYG). 0 in week 1, 0 skill positions → no pipeline impact. Fix the partition or amend the docstring. |
| 5 | Validity | `air_yards_share` negative in 9,810 rows (min −0.96) and >1 in 5; `wopr` negative in 26 | Legitimate — passes caught behind the line of scrimmage carry negative air yards, and the count matches `receiving_air_yards < 0` exactly (9,810). Undocumented, so every validator re-flags it. `air_yards_share_avg_last_12` is a top-20 model feature, so the domain should be stated explicitly. |
| 6 | Accuracy | `wind` = 71 mph (2016 wk13 NYG@PIT); `weight` = 1 lb (Gerry Raymond) | Two point anomalies. A third apparent outlier, Desmond Watson at 449 lb, was verified genuine. Neither bad value reaches the modelling population. |
| 7 | Timeliness | Last ingest 2026-08-08, 10 days before audit | `clean.depth_charts` drives the 2026 universe and current-team resolution; preseason depth charts move through August. Re-run ingest before 2026-09-09. |

---

## Checks Performed

| Check | Script | Result | Details |
|---|---|---|---|
| Null audit | `null_counter.py` | CONDITIONAL PASS | 18 assets profiled. Every mandatory field (PK, FK, date, projection output) is 0% null. High-null columns traced to structural causes; 1 genuine all-null column found (Finding 3). |
| Duplicate detection | `duplicate_finder.py` | 8/9 PASS | 0 full-row duplicates anywhere. 1 key-grain violation (Finding 4). |
| Referential integrity | `referential_integrity.py` | 15/16 PASS | 15 relationships at exactly 0 orphans. 1 at 1.83% (Finding 2). |
| Value range validation | `value_range_validator.py` | PASS | 60+ column rules across 5 assets. All box-score, enum, rank, probability and projection ranges valid. Violations found were rule errors (pre-1994 draft rounds) or legitimate domain values (negative air-yards share), not data defects — except 2 point anomalies (Finding 6). |
| Freshness | `freshness_check.py` + domain check | PASS | Generic hour-based SLA does not fit a seasonal pipeline; assessed instead against "latest completed season fully loaded + upcoming schedule present". Both hold. |
| Cross-field consistency | custom (6 checks) | PASS | PPR target reproduces from the raw box score with **0 mismatches in 286,843 rows**; floor ≤ median ≤ ceiling 0 violations; `expected = projected × probability` 0 violations. |

---

## Sign-off

**Approved for use in:** dashboards, reports, and ML features — all uses. The four
stakeholder-facing projection tables (`season_long`, `season_weekly`, `expected_games`, `rankings`)
have zero nulls, zero duplicates, zero orphans, and zero range or cross-field violations.

**Approver:** pending (John)
**Review date:** re-audit after the next ingest run, and before the 2026-09-09 season opener

**Action items:**

| Action | Owner | Due date | Status |
|---|---|---|---|
| Normalize franchise codes across `player_team_week` / `games` / `player_game_stats`, or add a `franchise_id` dimension (Finding 1) | Data Eng | before next backtest extending below 2016 | **DONE 2026-08-18** |
| Drop wholly-null PFF columns at ingest; fail the ingest when an incoming column is 100% null (Finding 3) | Data Eng | next PFF refresh | **DONE 2026-08-18** |
| Fix `player_team_week` dedup partition or correct its docstring to the true grain (Finding 4) | Data Eng | next clean-layer change | **DONE 2026-08-18** |
| ~~Add orphan-`player_id` rate as a monitored validation metric; reject empty-string ids at ingest~~ (Finding 2) | Data Eng | — | **ACCEPTED as expected 2026-08-18** — documented, no remediation |
| Document `air_yards_share` / `wopr` as unbounded and encode that in the ruleset (Finding 5) | Analytics | next doc pass | Open |
| Add weather/biometric sanity bounds at ingest (Finding 6) | Data Eng | low priority | Open |
| Re-run `ingest` to refresh 2026 depth charts (Finding 7) | Analytics | before 2026-09-09 | Open |

---

## Remediation (2026-08-18, same day)

**Finding 1 — team-abbreviation vocabularies.** New `src/cleaning/franchises.py` defines one canonical
vocabulary (32 franchises, 9 aliases). `src/cleaning/build_clean.py::_normalize_franchise_codes`
applies it to 12 columns across 8 clean tables as a post-build pass — centralized rather than inlined
into six SQL files so the map cannot drift — and raises if any code fails to resolve. `clean.teams`
deduplicates 36 → 32 rows, since normalization merges LA/LAR/STL. `src/analysis/team_switch.py` now
imports the shared map instead of carrying a copy.
*Verified:* every team column canonical; **0 players dropped by the roster↔schedule join in any
season 2011–2025** (previously 73–83 per fold for ≤2015).

**Finding 3 — 100%-null PFF column.** `src/pff/ingest.py::ingest_pff_export` now detects any stat
column that is NULL in every row, logs a warning naming it, and excludes it from the merge into
`features.player_season_totals`; it raises if *every* column is empty so a real ingestion failure is
never swallowed. Generic, not a hardcoded column name.
*Verified:* warning fired for `no_pressure_pressure_to_sack_rate`; `model.training_dataset`
1,078 → 1,075 columns, `player_history_3yr` 875 → 872, **0 all-null columns remain**.

**Finding 4 — `player_team_week` grain.** The dedup now partitions by `(season, week, gsis_id)`
instead of `(season, week, team, gsis_id)`, with `team` as a final deterministic tie-break. The
existing roster-status priority resolves every contested week correctly (NYJ:ACT beats NYG:RES/SUS in
all 13). `src/validation/checks.py` uniqueness check updated to the corrected key.
*Verified:* 647,311 → 647,298 rows; **0 player-weeks resolve to more than one team**; pipeline
uniqueness check PASSes on the new grain.
*Residual, tracked not silently fixed:* 2019 wk 4 still resolves to NYG because the source provides
**only** that row with no NYJ row to outrank it — an upstream error deduplication cannot repair.
Asserted in `tests/test_franchises.py` so a future nflverse correction surfaces instead of passing
unnoticed.

**Regression cover:** new `tests/test_franchises.py` (14 tests) asserts the invariants against the
live database — SQL and Python normalization agree, every clean team column is canonical, every
roster team appears in that season's schedule, and the player-week grain holds. Two pre-existing
team-switch tests were rewritten: they had been asserting the *broken* behaviour and failed once the
fix landed. Suite: **55 passed**. Pipeline validation: **37 PASS, 1 WARN, 0 FAIL**.

**Downstream re-verification:** clean → features → PFF ×4 → history → training dataset rebuilt; PPR
and 9 stat models retrained; projections and benchmark regenerated. Held-out sanity check
essentially unchanged (MAE 31.733 vs 31.696, R² 0.664, ρ 0.716) — the small shift comes from team
rolling stats now being continuous across relocations rather than split into two series.
