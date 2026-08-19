-- features.game_environment: one row per game. Implied team totals derived
-- from spread_line/total_line -- verified empirically against actual
-- results that spread_line is positive when the home team is favored
-- (corr(spread_line, home_score - away_score) = 0.43 on this dataset), so:
--   home_score ~= (total_line + spread_line) / 2
--   away_score ~= (total_line - spread_line) / 2
-- Using the game's own pre-kickoff betting line is the one documented
-- exception to "only prior games" in the leakage-prevention design -- lines
-- are set before kickoff, so this is legitimately pre-game information.
CREATE OR REPLACE TABLE features.game_environment AS
SELECT
    game_id,
    season,
    week,
    game_date,
    home_team,
    away_team,
    spread_line,
    total_line,
    (total_line + spread_line) / 2 AS home_implied_total,
    (total_line - spread_line) / 2 AS away_implied_total,
    home_rest,
    away_rest,
    roof,
    surface,
    temp,
    wind,
    div_game
FROM clean.games;
