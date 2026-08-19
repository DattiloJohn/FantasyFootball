-- clean.snap_counts: one row per player-game. Source keys players by PFR id,
-- not gsis_id, so this resolves through raw.players.pfr_id (99.93% match
-- rate verified during validation; unresolved rows are kept with a NULL
-- player_id rather than dropped -- LEFT JOIN, not INNER).
CREATE OR REPLACE TABLE clean.snap_counts AS
SELECT
    p.gsis_id AS player_id,
    sc.player AS player_name,
    sc.position,
    sc.team,
    sc.opponent,
    sc.season,
    sc.week,
    sc.game_type,
    sc.game_id,
    sc.offense_snaps,
    sc.offense_pct,
    sc.defense_snaps,
    sc.defense_pct,
    sc.st_snaps,
    sc.st_pct
FROM raw.snap_counts sc
LEFT JOIN raw.players p ON p.pfr_id = sc.pfr_player_id;
