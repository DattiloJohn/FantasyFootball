-- clean.player_team_week: the authoritative player+week->team resolver.
-- Every other clean/features table joins through this rather than assuming
-- a static player->team mapping (players change teams; this is season+week
-- keyed, not just season-keyed).
--
-- Source can carry multiple roster-status snapshots for the same
-- (season, week, team, player) when a transaction happens mid-week (e.g.
-- traded in and activated the same week: status TRD then ACT) -- verified
-- during validation. Deduped to the most roster-representative status per
-- week via an explicit priority order, not an arbitrary pick.
--
-- GRAIN: exactly one row per (season, week, player_id). The dedup
-- deliberately does NOT partition by team -- a player can appear on two
-- teams in the same source week, and this table's entire purpose is to
-- answer "which team was this player on in this week" with a single
-- answer. Partitioning by team returned both, which silently contradicted
-- the "authoritative resolver" contract above (found 2026-08-18: 26 rows /
-- 13 player-weeks, all Quinnen Williams 2019, listed NYJ *and* NYG).
--
-- The status priority below resolves those: NYJ:ACT outranks NYG:RES/SUS
-- in every affected week, which is the factually correct team. `team` is
-- the final ORDER BY key purely for determinism if two teams ever tie on
-- status tier -- no such case exists in 2010-2025, but engine row order
-- must never decide it.
--
-- EXPECTED ORPHAN RATE: ~1.83% of rows reference a player_id that is not in
-- clean.players (11,876 rows / 1,478 ids, concentrated 2017-2019, plus 11
-- empty-string ids). This is an upstream nflverse coverage gap, not a
-- cleaning defect -- all 1,478 are missing from raw.players too, and
-- clean.players mirrors raw.players exactly. It is harmless in practice:
-- the affected players are brief practice-squad/camp stints, and all 494
-- week-1 skill players it drops from the backtest universe across
-- 2016-2025 recorded zero games and zero PPR. Tracked by the referential
-- check in src/validation/checks.py, which is thresholded to flag a RISE in
-- the rate rather than to demand zero.
--
-- Team codes are franchise-normalized after this file runs, by
-- src/cleaning/build_clean.py::_normalize_franchise_codes -- raw.rosters_weekly
-- ships PFR-style codes (ARZ/BLT/CLV/HST/SL) that do not match
-- clean.games, and joining the two used to drop players silently. See
-- src/cleaning/franchises.py.
CREATE OR REPLACE TABLE clean.player_team_week AS
SELECT
    season, week, team, player_id, position, status, game_type
FROM (
    SELECT
        season,
        week,
        team,
        gsis_id AS player_id,
        position,
        status,
        game_type,
        ROW_NUMBER() OVER (
            PARTITION BY season, week, gsis_id
            -- Priority tiers, low number wins: 1-2 = active on the game-week
            -- roster (ACT/INA), 3-5 = rostered but not active (practice
            -- squad/reserve variants), 6 = mid-trade transitional status,
            -- 9 = default for anything else unlisted.
            ORDER BY CASE status
                WHEN 'ACT' THEN 1
                WHEN 'INA' THEN 2
                WHEN 'DEV' THEN 3
                WHEN 'RES' THEN 4
                WHEN 'PUP' THEN 5
                WHEN 'NWT' THEN 5
                WHEN 'SUS' THEN 5
                WHEN 'RSN' THEN 5
                WHEN 'TRC' THEN 6
                WHEN 'TRD' THEN 6
                WHEN 'TRT' THEN 6
                ELSE 9
            END,
            team
        ) AS rn
    FROM raw.rosters_weekly
    WHERE gsis_id IS NOT NULL
)
WHERE rn = 1;
