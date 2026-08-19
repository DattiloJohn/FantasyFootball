"""Centralized, versioned PPR scoring configuration.

Any change to PPR_SCORING must bump SCORING_VERSION so historically calculated
points stay reproducible (old rows keep the scoring_version they were computed
under; re-running calculate_ppr_points under a new version produces new rows,
it never silently rewrites history under the old version's label).
"""

SCORING_VERSION = "ppr_v2"

PPR_SCORING = {
    "pass_yard": 0.04,
    "pass_td": 4.0,
    "interception": -2.0,
    "rush_yard": 0.1,
    "rush_td": 6.0,
    "reception": 1.0,
    "rec_yard": 0.1,
    "rec_td": 6.0,
    "fumble_lost": -2.0,
    "two_point": 2.0,
    "fumble_recovery_td": 6.0,
}


def calculate_ppr_points(stats: dict, scoring: dict = PPR_SCORING) -> float:
    """Calculate fantasy points from underlying box-score stats.

    `stats` keys are expected to match PPR_SCORING keys where applicable:
    passing_yards, passing_tds, interceptions, rushing_yards, rushing_tds,
    receptions, receiving_yards, receiving_tds, fumbles_lost,
    two_point_conversions, fumble_recovery_tds. Missing keys are treated as 0.

    fumble_recovery_tds is an offensive-player stat category (a player
    recovering a fumble -- typically their own team's -- and running it in).
    The source column of the same name is NOT position-scoped -- it's
    predominantly defensive players (scoop-and-score off a strip sack), who
    this scoring config doesn't apply to. Only pass stats already filtered
    to an offensive skill player here; the SQL equivalent
    (src/cleaning/fantasy_scoring.py) enforces this with an explicit
    position check since it runs over the full unfiltered player_stats table.
    """
    return (
        stats.get("passing_yards", 0) * scoring["pass_yard"]
        + stats.get("passing_tds", 0) * scoring["pass_td"]
        + stats.get("interceptions", 0) * scoring["interception"]
        + stats.get("rushing_yards", 0) * scoring["rush_yard"]
        + stats.get("rushing_tds", 0) * scoring["rush_td"]
        + stats.get("receptions", 0) * scoring["reception"]
        + stats.get("receiving_yards", 0) * scoring["rec_yard"]
        + stats.get("receiving_tds", 0) * scoring["rec_td"]
        + stats.get("fumbles_lost", 0) * scoring["fumble_lost"]
        + stats.get("two_point_conversions", 0) * scoring["two_point"]
        + stats.get("fumble_recovery_tds", 0) * scoring["fumble_recovery_td"]
    )
