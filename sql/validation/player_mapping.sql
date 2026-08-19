-- validation._player_mapping_candidates: candidate canonical_player_id <->
-- espn source_player_id matches, from two independent join strategies.
--
-- Primary: clean.players.espn_id, populated for 99.2% of active
-- (last_season >= 2024) players -- a direct ID join, not fuzzy matching.
--
-- Fallback (for the ~0.8% gap, plus rookies not yet in clean.players):
-- normalized full name + position. Ambiguous either direction (two
-- canonical players normalizing to the same name+position, or one ESPN
-- player name-matching more than one canonical player) is excluded outright
-- rather than guessed at with a tiebreaker -- a wrong silent match would
-- corrupt every downstream comparison metric for both players involved.
CREATE OR REPLACE TABLE validation._player_mapping_espn_norm AS
SELECT
    source_player_id,
    source_player_name,
    source_position,
    source_team,
    lower(trim(regexp_replace(regexp_replace(source_player_name, '\s+(Jr\.?|Sr\.?|III|II|IV|V)$', '', 'i'), '[^a-zA-Z0-9 ]', '', 'g'))) AS name_norm
FROM validation.external_projections;

CREATE OR REPLACE TABLE validation._player_mapping_mine_norm AS
SELECT
    sl.player_id,
    sl.display_name,
    sl.position,
    sl.team,
    p.espn_id,
    lower(trim(regexp_replace(regexp_replace(sl.display_name, '\s+(Jr\.?|Sr\.?|III|II|IV|V)$', '', 'i'), '[^a-zA-Z0-9 ]', '', 'g'))) AS name_norm
FROM projections.season_long sl
LEFT JOIN clean.players p ON p.player_id = sl.player_id;

CREATE OR REPLACE TABLE validation._player_mapping_id_matched AS
SELECT m.player_id, e.source_player_id, 'exact_id' AS match_confidence
FROM validation._player_mapping_mine_norm m
JOIN validation._player_mapping_espn_norm e ON e.source_player_id = m.espn_id;

CREATE OR REPLACE TABLE validation._player_mapping_name_matched AS
WITH mine_unmatched AS (
    SELECT * FROM validation._player_mapping_mine_norm
    WHERE player_id NOT IN (SELECT player_id FROM validation._player_mapping_id_matched)
),
mine_unique AS (
    SELECT name_norm, position, MIN(player_id) AS player_id, COUNT(*) AS n
    FROM mine_unmatched GROUP BY name_norm, position HAVING COUNT(*) = 1
),
espn_unique AS (
    SELECT name_norm, source_position, MIN(source_player_id) AS source_player_id, COUNT(*) AS n
    FROM validation._player_mapping_espn_norm GROUP BY name_norm, source_position HAVING COUNT(*) = 1
)
SELECT mu.player_id, eu.source_player_id, 'name_position' AS match_confidence
FROM mine_unique mu
JOIN espn_unique eu ON eu.name_norm = mu.name_norm AND eu.source_position = mu.position;

CREATE OR REPLACE TABLE validation._player_mapping_candidates AS
SELECT player_id, source_player_id, match_confidence FROM validation._player_mapping_id_matched
UNION ALL
SELECT player_id, source_player_id, match_confidence FROM validation._player_mapping_name_matched;
