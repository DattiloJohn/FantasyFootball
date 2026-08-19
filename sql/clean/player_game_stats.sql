-- clean.player_game_stats: one row per player-game, traditional box score.
-- Excludes raw.player_stats rows with player_id IS NULL (~0.12% of rows --
-- team-level aggregate placeholders and a handful of unresolved player-name
-- rows from early seasons; see validation notes). Fantasy points live in
-- clean.fantasy_game_stats, not here, so the scoring calculation/versioning
-- concern stays separate from box-score preservation.
CREATE OR REPLACE TABLE clean.player_game_stats AS
SELECT
    player_id,
    player_display_name AS player_name,
    position,
    position_group,
    team,
    opponent_team,
    season,
    week,
    season_type,
    game_id,
    completions,
    attempts,
    passing_yards,
    passing_tds,
    passing_interceptions,
    passing_air_yards,
    passing_yards_after_catch,
    passing_first_downs,
    passing_epa,
    passing_cpoe,
    carries,
    rushing_yards,
    rushing_tds,
    rushing_first_downs,
    rushing_epa,
    receptions,
    targets,
    receiving_yards,
    receiving_tds,
    receiving_air_yards,
    receiving_yards_after_catch,
    receiving_first_downs,
    receiving_epa,
    target_share,
    air_yards_share,
    wopr,
    racr,
    COALESCE(sack_fumbles_lost, 0) + COALESCE(rushing_fumbles_lost, 0) + COALESCE(receiving_fumbles_lost, 0) AS fumbles_lost,
    COALESCE(passing_2pt_conversions, 0) + COALESCE(rushing_2pt_conversions, 0) + COALESCE(receiving_2pt_conversions, 0) AS two_point_conversions,
    special_teams_tds,
    fumble_recovery_tds
FROM raw.player_stats
WHERE player_id IS NOT NULL;
