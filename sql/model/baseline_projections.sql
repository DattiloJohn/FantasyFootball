-- model.baseline_projections: one row per player-game. Naive baselines per
-- brief §29, built ONLY from leakage-safe columns already in
-- model.training_dataset (which are themselves independently leakage-tested
-- -- see tests/test_leakage.py). No new leakage surface is introduced here.
--
-- Every baseline falls back gracefully for players with little/no history
-- (rookies, first games of a season): last5/last8/season/weighted-recent
-- fall back to season-to-date, then prior-season, then the player's
-- position's prior-season league average, then the training set's overall
-- average -- always strictly prior information, never same-game or
-- future data.
--
-- baseline_position_adjusted uses empirical-Bayes shrinkage toward the
-- position's prior-season average, weighted by how many games of the
-- player's own history are available -- a rookie's projection is ~100%
-- position average; an established player's is ~100% their own
-- season-to-date average. K (games worth of "trust" given to the position
-- prior) is set in build_baselines.py.
CREATE OR REPLACE TABLE model._position_season_avg AS
SELECT position, season, AVG(actual_ppr_points) AS avg_ppr
FROM model.training_dataset
GROUP BY position, season;
