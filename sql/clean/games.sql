-- clean.games: one row per game. Note 2022 has 284 rows not 285 -- the
-- BUF@CIN Week 17 game (Jan 2 2023, Damar Hamlin) was suspended and never
-- resumed/replayed; it is legitimately absent from the source, not a gap.
CREATE OR REPLACE TABLE clean.games AS
SELECT
    game_id,
    season,
    game_type,
    week,
    CAST(gameday AS DATE) AS game_date,
    weekday,
    gametime,
    home_team,
    away_team,
    home_score,
    away_score,
    result,
    total,
    overtime,
    roof,
    surface,
    temp,
    wind,
    div_game,
    spread_line,
    total_line,
    home_moneyline,
    away_moneyline,
    home_rest,
    away_rest,
    referee,
    stadium
FROM raw.schedules;
