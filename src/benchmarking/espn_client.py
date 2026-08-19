"""Thin client for ESPN's public, unauthenticated fantasy football
leaguedefaults endpoint -- returns default-league (no login, no league ID)
player pool with season-long projected stats. Used by the whole open-source
fantasy community (espn_api, ffscrapr) for exactly this purpose; no API key
exists or is needed.

leaguedefaults/3 specifically is full-PPR scoring -- confirmed empirically
(see espn_stat_map.py docstring) by recomputing a known player's PPR total
from raw projected stats and matching ESPN's own appliedTotal.
"""

import logging

import requests

logger = logging.getLogger(__name__)

_BASE_URL = "https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl/seasons/{season}/segments/0/leaguedefaults/3"
_LEAGUE_WIDE_PPR_SPLIT = 3  # leaguedefaults/{N}: 3 = full PPR default scoring profile


def fetch_season_projections(season: int, limit: int = 3000, timeout: int = 30) -> list[dict]:
    """Returns the raw `players` array from ESPN's leaguedefaults response --
    every player ESPN publishes a default draft rank / projection for
    (offense, kickers, D/ST). Filtering to QB/RB/WR/TE happens downstream."""
    url = _BASE_URL.format(season=season)
    headers = {
        "x-fantasy-filter": (
            '{"players":{"limit":%d,"sortDraftRanks":'
            '{"sortPriority":1,"sortAsc":true,"value":"PPR"}}}' % limit
        ),
        "x-fantasy-source": "kona",
    }
    params = {"view": "kona_player_info"}

    resp = requests.get(url, headers=headers, params=params, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    players = data.get("players", [])
    logger.info("ESPN leaguedefaults/%d season=%d: %d players returned", _LEAGUE_WIDE_PPR_SPLIT, season, len(players))
    return players
