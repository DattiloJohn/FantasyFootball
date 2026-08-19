-- features._team_game_base: one row per team-game, offensive pace/rate
-- inputs for features.team_rolling_stats. Red-zone rate is intentionally
-- not included -- it requires play-by-play (yardline per play), which
-- hasn't been ingested yet (deferred per the architecture plan); adding it
-- here would mean fabricating a proxy, which the project rules forbid.
CREATE OR REPLACE TABLE features._team_game_base AS
SELECT
    tgs.team,
    tgs.game_id,
    tgs.season,
    tgs.week,
    g.game_date,
    tgs.attempts + tgs.carries AS plays,
    CASE WHEN (tgs.attempts + tgs.carries) > 0
         THEN tgs.attempts::DOUBLE / (tgs.attempts + tgs.carries)
         ELSE NULL END AS pass_rate,
    CASE WHEN tgs.team = g.home_team THEN g.home_score ELSE g.away_score END AS points_scored,
    tgs.passing_yards + tgs.rushing_yards AS total_yards
FROM clean.team_game_stats tgs
JOIN clean.games g ON g.game_id = tgs.game_id;
