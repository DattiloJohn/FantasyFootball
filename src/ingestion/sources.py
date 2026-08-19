"""Registry of core nflverse sources ingested into the raw layer.

Coverage floors below were verified by reading the nflreadpy source directly
(github.com/nflverse/nflreadpy), not assumed from documentation/marketing.
Sources not season-keyed (players, teams) are full-refresh snapshots.

Deferred to a later increment (large and/or short history): pbp,
participation, nextgen_stats, pfr_advstats, ftn_charting, combine,
draft_picks, officials, trades, contracts.
"""

from dataclasses import dataclass
from typing import Callable, Optional

import nflreadpy as nfl
import polars as pl


@dataclass(frozen=True)
class SourceDef:
    name: str  # raw table name -> raw.<name>
    grain: str  # human-readable grain, documented alongside the table
    min_season: Optional[int]  # None => full-refresh, not season-keyed
    loader: Callable[..., pl.DataFrame]  # loader(seasons=[...]) or loader()


SOURCES: list[SourceDef] = [
    SourceDef(
        name="players",
        grain="one row per player",
        min_season=None,
        loader=lambda: nfl.load_players(),
    ),
    SourceDef(
        name="teams",
        grain="one row per team (current branding/metadata, not season-keyed)",
        min_season=None,
        loader=lambda: nfl.load_teams(),
    ),
    SourceDef(
        name="schedules",
        grain="one row per game",
        min_season=1999,
        loader=lambda seasons: nfl.load_schedules(seasons=seasons),
    ),
    SourceDef(
        name="rosters_weekly",
        grain="one row per player-team-week",
        min_season=2002,
        loader=lambda seasons: nfl.load_rosters_weekly(seasons=seasons),
    ),
    SourceDef(
        name="player_stats",
        grain="one row per player-game (weekly box score)",
        min_season=1999,
        loader=lambda seasons: nfl.load_player_stats(seasons=seasons, summary_level="week"),
    ),
    SourceDef(
        name="team_stats",
        grain="one row per team-game (weekly box score)",
        min_season=1999,
        loader=lambda seasons: nfl.load_team_stats(seasons=seasons, summary_level="week"),
    ),
    SourceDef(
        name="snap_counts",
        grain="one row per player-game",
        # nflreadpy's docstring says 2012+, but the 2012 file is empirically
        # empty (verified directly against the source) - real floor is 2013.
        min_season=2013,
        loader=lambda seasons: nfl.load_snap_counts(seasons=seasons),
    ),
    SourceDef(
        name="injuries",
        grain="one row per player-team-week injury report",
        min_season=2009,
        loader=lambda seasons: nfl.load_injuries(seasons=seasons),
    ),
    SourceDef(
        name="depth_charts",
        grain="one row per player-team-week-position_slot",
        min_season=2001,
        loader=lambda seasons: nfl.load_depth_charts(seasons=seasons),
    ),
]

SOURCES_BY_NAME = {s.name: s for s in SOURCES}
