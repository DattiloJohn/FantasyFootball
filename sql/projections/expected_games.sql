-- projections.expected_games: one row per player in projections.player_current_state.
-- Empirical-Bayes shrinkage -- the same pattern already used and validated
-- for model.baseline_projections.baseline_position_adjusted (see
-- src/models/build_baselines.py) -- applied to games-played instead of PPR
-- points: a player's own average games-played over their most recent up-to
-- 2 completed seasons, shrunk toward their position's average games-played
-- rate that same period, weighted by how many of those seasons they
-- actually have data for. A rookie (0 seasons) gets pure position average;
-- a two-full-healthy-season veteran gets ~100% their own rate.
--
-- Deliberately NOT overfit to injury history (brief §6's explicit warning):
-- a single down season is blended with the prior one, not taken at face
-- value, and there's no separate "injury history" lookback beyond these
-- two seasons.
CREATE OR REPLACE TABLE projections._recent_seasons AS
SELECT MAX(season) AS most_recent_season, MAX(season) - 1 AS prior_season
FROM clean.games
WHERE home_score IS NOT NULL;

CREATE OR REPLACE TABLE projections._player_recent_games_played AS
SELECT
    player_id,
    SUM(CASE WHEN season = (SELECT most_recent_season FROM projections._recent_seasons) THEN 1 ELSE 0 END) AS games_most_recent,
    SUM(CASE WHEN season = (SELECT prior_season FROM projections._recent_seasons) THEN 1 ELSE 0 END) AS games_prior,
    SUM(CASE WHEN season = (SELECT most_recent_season FROM projections._recent_seasons) THEN 1 ELSE 0 END
        + CASE WHEN season = (SELECT prior_season FROM projections._recent_seasons) THEN 1 ELSE 0 END) AS games_both_seasons,
    (CASE WHEN COUNT(DISTINCT CASE WHEN season = (SELECT most_recent_season FROM projections._recent_seasons) THEN 1 END) > 0 THEN 1 ELSE 0 END
     + CASE WHEN COUNT(DISTINCT CASE WHEN season = (SELECT prior_season FROM projections._recent_seasons) THEN 1 END) > 0 THEN 1 ELSE 0 END) AS n_seasons_present
FROM features._player_game_base
WHERE season IN (SELECT most_recent_season FROM projections._recent_seasons UNION SELECT prior_season FROM projections._recent_seasons)
GROUP BY player_id;

-- One row per player who played in the most-recent season, not one row per
-- game -- joining the raw (multi-row-per-game) player_game_base directly
-- would weight the average toward players who played more games (each of
-- their games repeats the same games_most_recent value), inflating the
-- position average upward. DISTINCT here is load-bearing, not decorative.
--
-- Tiered by starter/reserve (games_most_recent >= 10 vs < 10), not a single
-- flat position average -- verified empirically that the flat average is
-- badly bimodal (a cluster of full-season starters around 15-21 games and
-- a long tail of 1-8-game emergency/practice-squad call-ups drags a QB's
-- flat average down to ~8.5). Without this split, a Round-1 rookie
-- presumptive starter and a Round-7 camp arm would get the identical
-- "average QB" prior, which defeats the point of differentiating rookies
-- by expected role at all. 10 is a round half-season threshold, not tuned.
CREATE OR REPLACE TABLE projections._position_tier_avg_games_played AS
SELECT
    player_position.position,
    CASE WHEN rgp.games_most_recent >= 10 THEN 'starter' ELSE 'reserve' END AS tier,
    AVG(rgp.games_most_recent) AS avg_games_played
FROM (
    SELECT DISTINCT player_id, position
    FROM features._player_game_base
    WHERE season = (SELECT most_recent_season FROM projections._recent_seasons)
) player_position
JOIN projections._player_recent_games_played rgp ON rgp.player_id = player_position.player_id
GROUP BY player_position.position, CASE WHEN rgp.games_most_recent >= 10 THEN 'starter' ELSE 'reserve' END;

-- Current-depth-chart-based starter flag, used to decide which tier's
-- average applies as the shrinkage prior for a low-history/rookie player.
-- rank<=2 (not just 1) for RB/WR/TE since committees/2-way splits are
-- common at those positions; QB stays rank<=1 (a clear starter/backup
-- split is the norm there).
CREATE OR REPLACE TABLE projections._player_depth_tier AS
SELECT
    u.player_id,
    CASE
        WHEN u.position = 'QB' AND dc.depth_rank <= 1 THEN 'starter'
        WHEN u.position != 'QB' AND dc.depth_rank <= 2 THEN 'starter'
        ELSE 'reserve'
    END AS depth_tier
FROM projections._player_universe u
LEFT JOIN (
    SELECT player_id, MIN(depth_rank) AS depth_rank
    FROM clean.depth_charts
    WHERE season = 2026
    GROUP BY player_id
) dc ON dc.player_id = u.player_id;
