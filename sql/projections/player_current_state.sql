-- projections.player_current_state: one row per active QB/RB/WR/TE, the
-- "as of right now" feature snapshot used to build every future-week
-- projection this preseason run generates. Not a template to be re-run
-- per game like features.player_rolling_stats -- one snapshot, reused for
-- every week of the upcoming season, since nothing about a player's own
-- history changes between now and their next game.
--
-- Player universe: everyone appearing on a team's 2026 depth chart, plus
-- anyone in clean.players with status='ACT' not yet reflected there (a
-- thin safety net -- depth_charts(2026) already covers QB=124/RB=210/
-- WR=414/TE=212 players, verified comprehensive during development).
--
-- season_to_date_avg / games_played_season_to_date are NULL here, not a
-- gap -- a new season genuinely has zero games played so far, which is
-- exactly what these columns mean for any player's Week 1 in the
-- historical training data too (ROWS BETWEEN UNBOUNDED PRECEDING AND 1
-- PRECEDING is empty for the first row of a season). NULL is the
-- consistent, correct value, not a missing one.
CREATE OR REPLACE TABLE projections._depth_chart_current_team AS
SELECT player_id, team
FROM (
    SELECT player_id, team, ROW_NUMBER() OVER (PARTITION BY player_id ORDER BY dt DESC) AS rn
    FROM clean.depth_charts
    WHERE season = 2026 AND player_id IS NOT NULL
)
WHERE rn = 1;

-- IMPORTANT: clean.players.status='ACT' is NOT a "currently rostered"
-- signal -- verified against the source: 11,528 players with
-- rookie_season < 2015 (going back to 1974) still show status='ACT' in
-- nflverse's player master table. It's essentially universal and useless
-- for this purpose. last_season is the reliable field instead -- a player
-- who last appeared in 2024 or later is a real fallback candidate for
-- "currently relevant but momentarily missing from the depth chart
-- snapshot"; anyone older than that is not.
CREATE OR REPLACE TABLE projections._player_universe AS
SELECT DISTINCT
    p.player_id,
    p.display_name,
    p.position,
    COALESCE(dct.team, p.latest_team) AS team,
    p.draft_round,
    p.draft_pick,
    p.birth_date
FROM clean.players p
LEFT JOIN projections._depth_chart_current_team dct ON dct.player_id = p.player_id
WHERE p.position IN ('QB', 'RB', 'WR', 'TE')
  AND (dct.player_id IS NOT NULL OR p.last_season >= 2024)
  AND COALESCE(dct.team, p.latest_team) IS NOT NULL;

-- Career-through-now and prior-season aggregates, inclusive (legitimately
-- safe -- by the time a new season starts, all prior seasons are fully in
-- the past).
CREATE OR REPLACE TABLE projections._player_career_state AS
WITH per_player AS (
    SELECT
        player_id,
        AVG(ppr_points) AS ppr_points_career_avg_to_date,
        COUNT(*) AS games_played_career_to_date
    FROM features._player_game_base
    GROUP BY player_id
),
prior_season AS (
    SELECT player_id, AVG(ppr_points) AS ppr_points_prior_season_avg, COUNT(*) AS games_played_prior_season
    FROM features._player_game_base
    WHERE season = (SELECT MAX(season) FROM features._player_game_base)
    GROUP BY player_id
)
SELECT
    pp.player_id,
    pp.ppr_points_career_avg_to_date,
    pp.games_played_career_to_date,
    ps.ppr_points_prior_season_avg,
    ps.games_played_prior_season
FROM per_player pp
LEFT JOIN prior_season ps ON ps.player_id = pp.player_id;
