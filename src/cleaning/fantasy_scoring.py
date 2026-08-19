"""Builds the calculated_ppr_points SQL expression directly from
config/scoring.py's PPR_SCORING dict, so the DB calculation and the Python
calculate_ppr_points() function can never drift out of sync -- there is one
source of truth for the scoring rules, not two.
"""

from config.scoring import PPR_SCORING

# Maps each PPR_SCORING key to the raw.player_stats column(s) it applies to.
# fumble_lost and two_point sum across passing/rushing/receiving sub-columns
# because raw.player_stats tracks those per-phase rather than as one column
# (verified during raw-layer validation).
STAT_SQL_EXPR = {
    "pass_yard": "passing_yards",
    "pass_td": "passing_tds",
    "interception": "passing_interceptions",
    "rush_yard": "rushing_yards",
    "rush_td": "rushing_tds",
    "reception": "receptions",
    "rec_yard": "receiving_yards",
    "rec_td": "receiving_tds",
    "fumble_lost": (
        "(COALESCE(sack_fumbles_lost, 0) + COALESCE(rushing_fumbles_lost, 0)"
        " + COALESCE(receiving_fumbles_lost, 0))"
    ),
    "two_point": (
        "(COALESCE(passing_2pt_conversions, 0) + COALESCE(rushing_2pt_conversions, 0)"
        " + COALESCE(receiving_2pt_conversions, 0))"
    ),
    # fumble_recovery_tds in the source is NOT position-scoped -- verified
    # against the data: the large majority of nonzero rows are defensive
    # players (DE/CB/LB/DT scoop-and-score off a strip sack), which this
    # "Offensive Players" scoring rule doesn't apply to. nflverse's own
    # fantasy_points_ppr gives those rows 0 credit too (confirmed
    # empirically), so crediting them here would introduce a new
    # discrepancy, not fix one. Scoped to skill positions explicitly, since
    # this SQL runs over the full unfiltered player_stats table.
    "fumble_recovery_td": "CASE WHEN position IN ('QB','RB','WR','TE') THEN COALESCE(fumble_recovery_tds, 0) ELSE 0 END",
}


def build_calculated_ppr_sql() -> str:
    missing = set(PPR_SCORING) - set(STAT_SQL_EXPR)
    if missing:
        raise ValueError(f"PPR_SCORING has keys with no SQL mapping: {missing}")
    terms = [f"COALESCE({STAT_SQL_EXPR[key]}, 0) * {weight}" for key, weight in PPR_SCORING.items()]
    return " + ".join(terms)
