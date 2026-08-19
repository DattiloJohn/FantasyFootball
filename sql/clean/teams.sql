-- clean.teams: one row per team, current branding/metadata (not season-keyed
-- -- raw.teams has no historical relocation entries; player_stats/schedules
-- already use each franchise's current abbreviation across all history, so
-- no relocation remapping is needed here -- verified during raw validation).
CREATE OR REPLACE TABLE clean.teams AS
SELECT
    team_abbr AS team,
    team_name,
    team_nick,
    team_conf AS conference,
    team_division AS division
FROM raw.teams;
