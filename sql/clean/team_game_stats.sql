-- clean.team_game_stats: one row per team-game, traditional team box score.
-- Derived pace/rate metrics (plays, pass rate, yards/play) belong in the
-- features layer, not here -- this stays a near-passthrough of the source.
CREATE OR REPLACE TABLE clean.team_game_stats AS
SELECT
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
    carries,
    rushing_yards,
    rushing_tds,
    receptions,
    targets,
    receiving_yards,
    receiving_tds,
    def_tackles_solo,
    def_sacks,
    def_interceptions,
    def_tds,
    def_fumbles,
    penalties,
    penalty_yards
FROM raw.team_stats;
