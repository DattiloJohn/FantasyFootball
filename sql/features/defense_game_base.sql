-- features._defense_game_base: one row per team-game, from that team's
-- defense's perspective -- what the opponent did against them. Internal
-- table feeding features.defense_rolling_stats.
CREATE OR REPLACE TABLE features._defense_game_base AS
WITH allowed AS (
    SELECT
        def_team.team,
        def_team.game_id,
        def_team.season,
        def_team.week,
        g.game_date,
        off_team.passing_yards AS passing_yards_allowed,
        off_team.rushing_yards AS rushing_yards_allowed,
        off_team.passing_tds AS passing_tds_allowed,
        off_team.rushing_tds AS rushing_tds_allowed,
        CASE WHEN def_team.team = g.home_team THEN g.away_score ELSE g.home_score END AS points_allowed
    FROM clean.team_game_stats def_team
    JOIN clean.team_game_stats off_team
        ON off_team.game_id = def_team.game_id AND off_team.team = def_team.opponent_team
    JOIN clean.games g ON g.game_id = def_team.game_id
),
position_allowed AS (
    SELECT
        pgs.opponent_team AS team,
        pgs.game_id,
        pgs.position,
        SUM(fgs.calculated_ppr_points) AS points_allowed_to_position
    FROM clean.player_game_stats pgs
    JOIN clean.fantasy_game_stats fgs ON fgs.player_id = pgs.player_id AND fgs.game_id = pgs.game_id
    WHERE pgs.position IN ('QB', 'RB', 'WR', 'TE')
    GROUP BY 1, 2, 3
),
pivoted AS (
    SELECT
        team,
        game_id,
        SUM(CASE WHEN position = 'QB' THEN points_allowed_to_position ELSE 0 END) AS fantasy_pts_allowed_qb,
        SUM(CASE WHEN position = 'RB' THEN points_allowed_to_position ELSE 0 END) AS fantasy_pts_allowed_rb,
        SUM(CASE WHEN position = 'WR' THEN points_allowed_to_position ELSE 0 END) AS fantasy_pts_allowed_wr,
        SUM(CASE WHEN position = 'TE' THEN points_allowed_to_position ELSE 0 END) AS fantasy_pts_allowed_te
    FROM position_allowed
    GROUP BY 1, 2
)
SELECT
    a.team, a.game_id, a.season, a.week, a.game_date,
    a.points_allowed, a.passing_yards_allowed, a.rushing_yards_allowed,
    a.passing_tds_allowed, a.rushing_tds_allowed,
    p.fantasy_pts_allowed_qb, p.fantasy_pts_allowed_rb,
    p.fantasy_pts_allowed_wr, p.fantasy_pts_allowed_te
FROM allowed a
LEFT JOIN pivoted p ON p.team = a.team AND p.game_id = a.game_id;
