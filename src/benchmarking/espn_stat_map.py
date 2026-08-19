"""ESPN's fantasy player-stats API keys raw stat categories by opaque numeric
ID rather than name. This mapping is not published by ESPN -- it's reverse
engineered by the open-source fantasy community (cwendt94/espn-api's
constant.py) and was independently verified here against a live 2026
leaguedefaults/3 response for a known player (Jahmyr Gibbs): recomputing PPR
from these raw stat IDs via config.scoring.calculate_ppr_points produced
365.42, matching ESPN's own appliedTotal of 365.49 for the same player/season
to within rounding -- confirming both that leaguedefaults/3 is genuinely
full-PPR scoring and that these IDs are correct.

Only offense skill-position stats relevant to QB/RB/WR/TE PPR scoring are
mapped -- kicking/defense stat IDs exist in the same ID space but are unused
here.
"""

STAT_ID_NAME = {
    0: "passingAttempts",
    1: "passingCompletions",
    3: "passingYards",
    4: "passingTouchdowns",
    19: "passing2PtConversions",
    20: "passingInterceptions",
    23: "rushingAttempts",
    24: "rushingYards",
    25: "rushingTouchdowns",
    26: "rushing2PtConversions",
    42: "receivingYards",
    43: "receivingTouchdowns",
    44: "receiving2PtConversions",
    53: "receivingReceptions",
    58: "receivingTargets",
    68: "fumbles",
    72: "lostFumbles",
}

# config.scoring.calculate_ppr_points expects these exact keys.
STAT_NAME_TO_SCORING_KEY = {
    "passingYards": "passing_yards",
    "passingTouchdowns": "passing_tds",
    "passingInterceptions": "interceptions",
    "rushingYards": "rushing_yards",
    "rushingTouchdowns": "rushing_tds",
    "receivingReceptions": "receptions",
    "receivingYards": "receiving_yards",
    "receivingTouchdowns": "receiving_tds",
    "lostFumbles": "fumbles_lost",
}

# passing2PtConversions + rushing2PtConversions + receiving2PtConversions all
# score identically (config/scoring.py's "two_point" rate) -- summed into one
# scoring-config key rather than three, since calculate_ppr_points only knows
# a single two_point_conversions input.
TWO_POINT_STAT_NAMES = ("passing2PtConversions", "rushing2PtConversions", "receiving2PtConversions")

# NOTE: leaguedefaults/3's player.defaultPositionId uses ESPN's "core sports
# API" position scheme (1/2/3/4/5/16), NOT the older fantasy-roster scheme
# (0/2/4/6) that cwendt94/espn-api's POSITION_MAP documents -- verified
# empirically against known players (Josh Allen=1, Puka Nacua=3, Brock
# Bowers=4). 5=K and 16=D/ST exist in the response but are excluded; this
# pipeline only benchmarks QB/RB/WR/TE.
POSITION_ID_NAME = {1: "QB", 2: "RB", 3: "WR", 4: "TE"}

PRO_TEAM_ID_ABBR = {
    0: None, 1: "ATL", 2: "BUF", 3: "CHI", 4: "CIN", 5: "CLE", 6: "DAL", 7: "DEN",
    8: "DET", 9: "GB", 10: "TEN", 11: "IND", 12: "KC", 13: "LV", 14: "LAR",
    15: "MIA", 16: "MIN", 17: "NE", 18: "NO", 19: "NYG", 20: "NYJ", 21: "PHI",
    22: "ARI", 23: "PIT", 24: "LAC", 25: "SF", 26: "SEA", 27: "TB", 28: "WSH",
    29: "CAR", 30: "JAX", 33: "BAL", 34: "HOU",
}

# ESPN's PRO_TEAM_MAP uses the pre-2020s abbreviations for a couple of teams
# (LAR not LA, WSH not WAS) -- clean.players.latest_team uses the modern
# nflverse convention. Normalize ESPN's abbreviation to nflverse's here so
# player_mapping's fallback name+team join actually lines up.
PRO_TEAM_ABBR_TO_NFLVERSE = {"LAR": "LA", "WSH": "WAS"}


def stats_dict_to_scoring_stats(raw_stats: dict) -> dict:
    """Convert an ESPN {stat_id: value} dict into the kwargs shape
    config.scoring.calculate_ppr_points expects."""
    named = {STAT_ID_NAME[int(k)]: v for k, v in raw_stats.items() if int(k) in STAT_ID_NAME}
    scoring_stats = {
        STAT_NAME_TO_SCORING_KEY[name]: value
        for name, value in named.items()
        if name in STAT_NAME_TO_SCORING_KEY
    }
    scoring_stats["two_point_conversions"] = sum(named.get(n, 0) for n in TWO_POINT_STAT_NAMES)
    return scoring_stats
