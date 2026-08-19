-- features._player_game_base: one row per player-game, combining box score +
-- fantasy points + snap share + opportunity share into one place so the
-- rolling-window builders (and any future consumer) don't each re-derive
-- the same joins. Internal table (leading underscore), not part of the
-- public features.* surface.
--
-- completions/passing_tds/passing_interceptions/rushing_tds/receiving_tds/
-- wopr/racr/fumbles_lost and the derived per-game efficiency ratios
-- (yards_per_carry/yards_per_target/catch_rate/yards_per_attempt/
-- completion_pct) were added for the three-year-history feature layer
-- (docs/three_year_history_evaluation_*.md) -- real columns already sitting
-- unused in clean.player_game_stats (raw counts/nflverse-precomputed
-- ratios) or trivially derived the same way carry_share already is
-- (CASE WHEN denominator > 0 ... ELSE NULL, never a fabricated 0/0).
CREATE OR REPLACE TABLE features._player_game_base AS
SELECT
    pgs.player_id,
    pgs.game_id,
    pgs.season,
    pgs.week,
    pgs.season_type,
    g.game_type,
    g.game_date,
    pgs.team,
    pgs.opponent_team,
    pgs.position,
    pgs.completions,
    pgs.attempts AS pass_attempts,
    pgs.passing_yards,
    pgs.passing_tds,
    pgs.passing_interceptions,
    pgs.carries,
    pgs.rushing_yards,
    pgs.rushing_tds,
    pgs.targets,
    pgs.receptions,
    pgs.receiving_yards,
    pgs.receiving_tds,
    pgs.target_share,
    pgs.air_yards_share,
    pgs.wopr,
    pgs.racr,
    pgs.fumbles_lost,
    CASE WHEN tgs.carries > 0 THEN pgs.carries::DOUBLE / tgs.carries ELSE NULL END AS carry_share,
    sc.offense_pct AS snap_pct,
    fgs.calculated_ppr_points AS ppr_points,
    CASE WHEN pgs.carries > 0 THEN pgs.rushing_yards::DOUBLE / pgs.carries ELSE NULL END AS yards_per_carry,
    CASE WHEN pgs.targets > 0 THEN pgs.receiving_yards::DOUBLE / pgs.targets ELSE NULL END AS yards_per_target,
    CASE WHEN pgs.targets > 0 THEN pgs.receptions::DOUBLE / pgs.targets ELSE NULL END AS catch_rate,
    CASE WHEN pgs.attempts > 0 THEN pgs.passing_yards::DOUBLE / pgs.attempts ELSE NULL END AS yards_per_attempt,
    CASE WHEN pgs.attempts > 0 THEN pgs.completions::DOUBLE / pgs.attempts ELSE NULL END AS completion_pct
FROM clean.player_game_stats pgs
JOIN clean.games g ON g.game_id = pgs.game_id
LEFT JOIN clean.team_game_stats tgs ON tgs.game_id = pgs.game_id AND tgs.team = pgs.team
LEFT JOIN clean.snap_counts sc ON sc.player_id = pgs.player_id AND sc.game_id = pgs.game_id
LEFT JOIN clean.fantasy_game_stats fgs ON fgs.player_id = pgs.player_id AND fgs.game_id = pgs.game_id;
