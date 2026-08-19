-- clean.injuries: one row per player-team-week, deduped to the latest
-- report of the week (source publishes multiple reports per week -- e.g.
-- Wed/Thu/Fri practice status -- distinguished only by date_modified).
CREATE OR REPLACE TABLE clean.injuries AS
SELECT
    season,
    game_type,
    team,
    week,
    player_id,
    position,
    full_name,
    report_primary_injury,
    report_secondary_injury,
    report_status,
    practice_primary_injury,
    practice_secondary_injury,
    practice_status,
    date_modified,
    season_type
FROM (
    SELECT
        *,
        gsis_id AS player_id,
        ROW_NUMBER() OVER (
            PARTITION BY season, week, team, gsis_id
            ORDER BY date_modified DESC
        ) AS rn
    FROM raw.injuries
    WHERE gsis_id IS NOT NULL
)
WHERE rn = 1;
