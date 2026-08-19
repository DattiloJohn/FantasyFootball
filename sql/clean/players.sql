-- clean.players: one row per player. Canonical player_id = gsis_id (the id
-- used to join against player_stats, rosters_weekly, injuries, depth_charts).
CREATE OR REPLACE TABLE clean.players AS
SELECT
    gsis_id AS player_id,
    display_name,
    first_name,
    last_name,
    position,
    position_group,
    birth_date,
    college_name,
    height,
    weight,
    rookie_season,
    last_season,
    status,
    latest_team,
    draft_year,
    draft_round,
    draft_pick,
    draft_team,
    pfr_id,
    espn_id,
    pff_id
FROM raw.players
WHERE gsis_id IS NOT NULL;
