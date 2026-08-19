-- clean.depth_charts: one row per player-team-week-position_slot for
-- finalized seasons; one row per player-team-slot-per-snapshot-date (dt) for
-- the current season, which is published as dated snapshots (week IS NULL)
-- rather than week-keyed -- see _inferred_season notes in
-- src/ingestion/raw_loader.py.
--
-- The two eras use entirely disjoint column pairs for the same concepts
-- (verified 100%-populated in one era, 100%-null in the other): formation /
-- pos_grp (personnel group), depth_position / pos_abb (slot abbreviation),
-- depth_team / pos_rank (rank within the slot, string vs int). Coalescing
-- them is required, not optional -- selecting only the historical-era names
-- silently nulls out all slot detail for the current season's ~512k rows.
--
-- DISTINCT removes exact-duplicate rows present in the source itself
-- (verified during raw-layer validation, not introduced by ingestion). A
-- small residual (~0.17% of historical rows) lists the same player at two
-- different depth_rank values for the same (season,week,game_type,team,
-- formation,depth_position) with no timestamp to disambiguate -- kept the
-- lower (more senior) rank deterministically rather than keeping both and
-- breaking the one-row-per-slot grain.
CREATE OR REPLACE TABLE clean.depth_charts AS
SELECT season, week, team, game_type, player_id, formation, depth_position, depth_rank, dt
FROM (
    SELECT
        _inferred_season AS season,
        week,
        club_code AS team,
        game_type,
        gsis_id AS player_id,
        COALESCE(formation, pos_grp) AS formation,
        COALESCE(depth_position, pos_abb) AS depth_position,
        COALESCE(TRY_CAST(depth_team AS INTEGER), pos_rank) AS depth_rank,
        dt,
        ROW_NUMBER() OVER (
            -- dt is NULL for every historical (week-keyed) row, so adding it
            -- here doesn't change that era's grouping -- but it's essential
            -- for the current season, where week is NULL for every row and
            -- dt is the only thing distinguishing one daily snapshot from
            -- the next. Omitting it collapses the whole season to one row
            -- per slot (caught during clean-layer validation).
            PARTITION BY _inferred_season, week, club_code, game_type, gsis_id,
                         COALESCE(formation, pos_grp), COALESCE(depth_position, pos_abb), dt
            ORDER BY COALESCE(TRY_CAST(depth_team AS INTEGER), pos_rank) ASC
        ) AS rn
    FROM raw.depth_charts
    WHERE gsis_id IS NOT NULL
)
WHERE rn = 1;
