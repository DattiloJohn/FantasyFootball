-- features.player_season_totals: one row per (player_id, season) -- a
-- COMPLETED-season aggregate (unlike features.player_season_to_date, which
-- is within-season-so-far). Foundation for the three-year historical
-- feature layer (features.player_history_3yr) -- see
-- docs/three_year_history_evaluation_*.md.
--
-- Counting stats get both a season TOTAL (SUM) and a PER-GAME rate
-- (SUM / games_played) -- brief §4's explicit "do not replace raw
-- statistics with rates" instruction. Stats that are already a per-game
-- ratio in _player_game_base (snap_pct, target_share, carry_share,
-- air_yards_share, wopr, racr, yards_per_carry, yards_per_target,
-- catch_rate, yards_per_attempt, completion_pct) get a season-long AVERAGE
-- of the per-game ratio -- the same statistical convention the existing
-- rolling-window features already use (an average of per-game ratios, not
-- a fresh ratio-of-season-sums), so a season-grain value stays comparable
-- to what the model already learned from last_N-game rolling averages.
--
-- Not season_type-filtered, matching every other table in this pipeline
-- (features.player_season_to_date, features.player_rolling_stats,
-- model.training_dataset) -- regular + postseason games are already
-- pooled indiscriminately everywhere else, so this doesn't introduce a new
-- filtering inconsistency.
CREATE OR REPLACE TABLE features.player_season_totals AS
SELECT
    player_id,
    season,
    -- most-frequent position/team that season -- handles the rare
    -- in-season position switch or team change without either silently
    -- picking the first or crashing on ties (ties broken by team/position
    -- name for determinism, not engine-dependent row order).
    (ARRAY_AGG(position ORDER BY cnt_pos DESC, position ASC))[1] AS position,
    (ARRAY_AGG(team ORDER BY cnt_team DESC, team ASC))[1] AS team,
    COUNT(*) AS games_played,

    SUM(pass_attempts) AS pass_attempts_total,
    SUM(pass_attempts)::DOUBLE / COUNT(*) AS pass_attempts_per_game,
    SUM(completions) AS completions_total,
    SUM(completions)::DOUBLE / COUNT(*) AS completions_per_game,
    SUM(passing_yards) AS passing_yards_total,
    SUM(passing_yards)::DOUBLE / COUNT(*) AS passing_yards_per_game,
    SUM(passing_tds) AS passing_tds_total,
    SUM(passing_tds)::DOUBLE / COUNT(*) AS passing_tds_per_game,
    SUM(passing_interceptions) AS passing_interceptions_total,
    SUM(passing_interceptions)::DOUBLE / COUNT(*) AS passing_interceptions_per_game,
    SUM(carries) AS carries_total,
    SUM(carries)::DOUBLE / COUNT(*) AS carries_per_game,
    SUM(rushing_yards) AS rushing_yards_total,
    SUM(rushing_yards)::DOUBLE / COUNT(*) AS rushing_yards_per_game,
    SUM(rushing_tds) AS rushing_tds_total,
    SUM(rushing_tds)::DOUBLE / COUNT(*) AS rushing_tds_per_game,
    SUM(targets) AS targets_total,
    SUM(targets)::DOUBLE / COUNT(*) AS targets_per_game,
    SUM(receptions) AS receptions_total,
    SUM(receptions)::DOUBLE / COUNT(*) AS receptions_per_game,
    SUM(receiving_yards) AS receiving_yards_total,
    SUM(receiving_yards)::DOUBLE / COUNT(*) AS receiving_yards_per_game,
    SUM(receiving_tds) AS receiving_tds_total,
    SUM(receiving_tds)::DOUBLE / COUNT(*) AS receiving_tds_per_game,
    SUM(fumbles_lost) AS fumbles_lost_total,
    SUM(fumbles_lost)::DOUBLE / COUNT(*) AS fumbles_lost_per_game,
    SUM(ppr_points) AS ppr_points_total,
    SUM(ppr_points)::DOUBLE / COUNT(*) AS ppr_points_per_game,

    AVG(snap_pct) AS snap_pct,
    AVG(target_share) AS target_share,
    AVG(carry_share) AS carry_share,
    AVG(air_yards_share) AS air_yards_share,
    AVG(wopr) AS wopr,
    AVG(racr) AS racr,
    AVG(yards_per_carry) AS yards_per_carry,
    AVG(yards_per_target) AS yards_per_target,
    AVG(catch_rate) AS catch_rate,
    AVG(yards_per_attempt) AS yards_per_attempt,
    AVG(completion_pct) AS completion_pct
FROM (
    SELECT
        *,
        COUNT(*) OVER (PARTITION BY player_id, season, position) AS cnt_pos,
        COUNT(*) OVER (PARTITION BY player_id, season, team) AS cnt_team
    FROM features._player_game_base
) g
GROUP BY player_id, season;
