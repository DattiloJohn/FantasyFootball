"""One canonical franchise vocabulary for the whole pipeline.

The raw sources disagree with each other, and nothing upstream reconciles
them -- verified against raw.*, so this is a clean-layer gap, not an
ingestion bug:

    raw.rosters_weekly   PFR-style codes    ARZ BLT CLV HST SL  + OAK SD
    raw.schedules        era-correct        OAK SD STL
    raw.player_stats     franchise-normal   LA LAC LV in every season

That mismatch fails SILENTLY wherever the three are joined. The measured
case: walk_forward_backtest joins the week-1 roster (rosters_weekly
vocabulary) to the schedule (schedules vocabulary) to build its player
universe, so every player on ARZ/BLT/CLV/HST/SL simply produced no feature
rows and vanished -- 73-83 of ~490 players per fold for eval seasons <=2015,
and exactly 0 from 2016 on. Nothing errored; the folds just quietly
evaluated a smaller universe. It also manufactures false "team switchers"
(a 2016 Charger reads prior LAC vs eval SD) -- 24 of them at the >=100 PPR
cut in the team-switch analysis.

The canonical vocabulary is the 32 FRANCHISE codes the fact tables
(player_game_stats, fantasy_game_stats, team_game_stats, players) already
use. Everything else is normalized onto it.

This is franchise identity, not venue history: a 2015 Rams row reads LA, not
STL. That is the choice the fact tables already made, and it is the useful
one for modelling -- a franchise's rolling team stats stay continuous across
a relocation instead of splitting into two unrelated series. Where the game
was actually played is still recoverable from clean.games.stadium and from
game_id, which keep their era codes.
"""

# alias -> canonical franchise code
FRANCHISE_ALIASES = {
    "ARZ": "ARI",   # PFR spelling
    "BLT": "BAL",   # PFR spelling
    "CLV": "CLE",   # PFR spelling
    "HST": "HOU",   # PFR spelling
    "SL": "LA",     # PFR spelling of St. Louis Rams
    "STL": "LA",    # St. Louis Rams -> Los Angeles Rams (2016)
    "LAR": "LA",    # alternate spelling of the LA Rams
    "SD": "LAC",    # San Diego Chargers -> Los Angeles Chargers (2017)
    "OAK": "LV",    # Oakland Raiders -> Las Vegas Raiders (2020)
}

CANONICAL_TEAMS = {
    "ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE", "DAL", "DEN", "DET", "GB",
    "HOU", "IND", "JAX", "KC", "LA", "LAC", "LV", "MIA", "MIN", "NE", "NO", "NYG",
    "NYJ", "PHI", "PIT", "SEA", "SF", "TB", "TEN", "WAS",
}


def franchise_norm_sql(col: str) -> str:
    """SQL CASE mapping any known alias onto its canonical franchise code.

    NULL-safe: a NULL input falls through the ELSE and stays NULL.
    """
    whens = " ".join(f"WHEN '{alias}' THEN '{canon}'" for alias, canon in FRANCHISE_ALIASES.items())
    return f"CASE {col} {whens} ELSE {col} END"


def normalize_franchise(code: str | None) -> str | None:
    """Python equivalent of franchise_norm_sql, for non-SQL callers."""
    if code is None:
        return None
    return FRANCHISE_ALIASES.get(code, code)
