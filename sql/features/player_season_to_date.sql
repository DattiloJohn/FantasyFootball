-- features.player_season_to_date: one row per player-game. Season-to-date
-- and career cumulative averages, plus the immediately preceding season's
-- full-season average (safe to use in full -- by the time season N starts,
-- season N-1 is entirely in the past, so no partial-season leakage risk
-- the way an in-progress season would have).
--
-- ORDER BY game_date, game_id: game_id is a secondary tiebreaker. No
-- player currently has two games on the same game_date (verified), so this
-- doesn't change output today, but ROWS BETWEEN's frame depends on row
-- order and an ORDER BY that doesn't fully disambiguate leaves tie-breaking
-- engine-defined -- not a risk worth carrying in a leakage-safety-critical
-- calculation. Caught during query review (see query-validation skill
-- output); same fix applied to src/features/rolling.py.
CREATE OR REPLACE TABLE features.player_season_to_date AS
WITH season_summary AS (
    SELECT player_id, season, AVG(ppr_points) AS avg_ppr, COUNT(*) AS games_played
    FROM features._player_game_base
    GROUP BY player_id, season
)
SELECT
    b.player_id,
    b.game_id,
    b.season,
    b.week,
    b.game_date,
    AVG(b.ppr_points) OVER (
        PARTITION BY b.player_id, b.season ORDER BY b.game_date, b.game_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    ) AS ppr_points_season_to_date_avg,
    COUNT(b.ppr_points) OVER (
        PARTITION BY b.player_id, b.season ORDER BY b.game_date, b.game_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    ) AS games_played_season_to_date,
    AVG(b.targets) OVER (
        PARTITION BY b.player_id, b.season ORDER BY b.game_date, b.game_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    ) AS targets_season_to_date_avg,
    AVG(b.carries) OVER (
        PARTITION BY b.player_id, b.season ORDER BY b.game_date, b.game_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    ) AS carries_season_to_date_avg,
    AVG(b.snap_pct) OVER (
        PARTITION BY b.player_id, b.season ORDER BY b.game_date, b.game_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    ) AS snap_pct_season_to_date_avg,
    AVG(b.ppr_points) OVER (
        PARTITION BY b.player_id ORDER BY b.game_date, b.game_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    ) AS ppr_points_career_avg_to_date,
    COUNT(b.ppr_points) OVER (
        PARTITION BY b.player_id ORDER BY b.game_date, b.game_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
    ) AS games_played_career_to_date,
    prior.avg_ppr AS ppr_points_prior_season_avg,
    prior.games_played AS games_played_prior_season
FROM features._player_game_base b
LEFT JOIN season_summary prior
    ON prior.player_id = b.player_id AND prior.season = b.season - 1;
