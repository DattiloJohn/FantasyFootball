"""Data-quality check registry for the clean layer (brief §15).

Each check reports a violation_count / total_count pair rather than a bare
pass/fail. Most checks require exactly 0 violations to PASS. A few encode a
*known, already-investigated* upstream gap (documented inline, with the rate
found during manual validation) as a WARN band -- e.g. nflverse's own player
master table doesn't cover every player who ever appeared on a weekly
roster. WARN means "known and small, but re-verify if the rate moves"; FAIL
means "bigger than what was ever verified as OK." Nothing gets a nonzero
WARN/FAIL band without a documented reason -- an unexplained nonzero rate is
a FAIL, not a shrug.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class DQCheck:
    name: str
    category: str  # uniqueness | completeness | referential | logical_bounds | fantasy_reconciliation
    table: str
    violation_sql: str  # must return a single BIGINT: count of violating rows
    total_sql: str  # must return a single BIGINT: denominator for the rate
    warn_rate: float = 0.0  # violation_rate <= warn_rate -> PASS
    fail_rate: float = 0.0  # violation_rate <= fail_rate -> WARN, else FAIL
    detail: str = ""


def _uniqueness(table: str, key: str) -> DQCheck:
    return DQCheck(
        name=f"uniqueness:{table}",
        category="uniqueness",
        table=table,
        violation_sql=f"""
            SELECT COUNT(*) - COUNT(DISTINCT ({key})) FROM clean.{table}
        """,
        total_sql=f"SELECT COUNT(*) FROM clean.{table}",
        detail=f"key=({key})",
    )


def _not_null(table: str, col: str) -> DQCheck:
    return DQCheck(
        name=f"completeness:{table}.{col}",
        category="completeness",
        table=table,
        violation_sql=f"SELECT COUNT(*) FROM clean.{table} WHERE {col} IS NULL",
        total_sql=f"SELECT COUNT(*) FROM clean.{table}",
        detail=f"column={col}",
    )


def _referential(table: str, col: str, ref_table: str, ref_col: str, warn_rate=0.0, fail_rate=0.0, note="") -> DQCheck:
    return DQCheck(
        name=f"referential:{table}.{col}->{ref_table}.{ref_col}",
        category="referential",
        table=table,
        violation_sql=f"""
            SELECT COUNT(*) FROM clean.{table} t
            WHERE t.{col} IS NOT NULL
              AND NOT EXISTS (SELECT 1 FROM clean.{ref_table} r WHERE r.{ref_col} = t.{col})
        """,
        total_sql=f"SELECT COUNT(*) FROM clean.{table} WHERE {col} IS NOT NULL",
        warn_rate=warn_rate,
        fail_rate=fail_rate,
        detail=note,
    )


CHECKS: list[DQCheck] = [
    # --- Uniqueness -----------------------------------------------------
    _uniqueness("players", "player_id"),
    _uniqueness("games", "game_id"),
    _uniqueness("player_game_stats", "player_id, game_id"),
    _uniqueness("fantasy_game_stats", "player_id, game_id"),
    _uniqueness("team_game_stats", "team, game_id"),
    # One row per player-week, NOT per player-team-week: this table is the
    # authoritative "which team was this player on" resolver, so a player
    # listed on two teams in one source week must collapse to one answer.
    _uniqueness("player_team_week", "season, week, player_id"),
    _uniqueness("injuries", "season, week, team, player_id"),
    _uniqueness("depth_charts", "season, week, team, game_type, player_id, formation, depth_position, dt"),

    # --- Completeness -----------------------------------------------------
    _not_null("players", "player_id"),
    _not_null("players", "display_name"),
    _not_null("games", "game_id"),
    _not_null("games", "season"),
    _not_null("games", "week"),
    _not_null("games", "home_team"),
    _not_null("games", "away_team"),
    _not_null("games", "game_date"),
    _not_null("player_game_stats", "player_id"),
    _not_null("player_game_stats", "game_id"),
    _not_null("player_game_stats", "season"),
    _not_null("player_game_stats", "week"),
    _not_null("player_game_stats", "team"),
    _not_null("team_game_stats", "team"),
    _not_null("team_game_stats", "game_id"),

    # --- Referential integrity -----------------------------------------
    _referential("player_game_stats", "player_id", "players", "player_id"),
    _referential("player_game_stats", "game_id", "games", "game_id"),
    _referential("fantasy_game_stats", "player_id", "players", "player_id"),
    _referential("fantasy_game_stats", "game_id", "games", "game_id"),
    _referential("team_game_stats", "game_id", "games", "game_id"),
    _referential(
        "player_team_week", "player_id", "players", "player_id",
        warn_rate=0.025, fail_rate=0.04,
        note=(
            "EXPECTED, not a defect. nflverse's player master table doesn't cover every brief "
            "practice-squad/CUT roster stint, so ~1.83% of roster rows (11,876 rows / 1,478 ids, "
            "concentrated 2017-2019) have no clean.players match. Confirmed upstream, not a "
            "cleaning bug: all 1,478 ids are absent from raw.players too, and clean.players "
            "mirrors raw.players exactly. Materiality verified 2026-08-18: these orphans drop "
            "47-83 week-1 skill players per season from the backtest universe, but all 494 such "
            "players across 2016-2025 recorded ZERO games and ZERO PPR -- none could have entered "
            "a projection. Thresholds are set to catch a rise in the rate, not to drive it to zero."
        ),
    ),
    _referential(
        "depth_charts", "player_id", "players", "player_id",
        warn_rate=0.06, fail_rate=0.10,
        note="depth charts include players who never accrued a trackable stat or long roster stint; some gap vs the player master table is expected",
    ),
    _referential(
        "snap_counts", "player_id", "players", "player_id",
        warn_rate=0.001, fail_rate=0.01,
        note="clean.snap_counts.player_id is resolved via players.pfr_id at build time, so it should already be ~100% present",
    ),

    # --- Logical bounds ---------------------------------------------------
    DQCheck(
        name="logical_bounds:player_game_stats.receptions_le_targets",
        category="logical_bounds",
        table="player_game_stats",
        violation_sql="SELECT COUNT(*) FROM clean.player_game_stats WHERE receptions > targets",
        total_sql="SELECT COUNT(*) FROM clean.player_game_stats",
    ),
    DQCheck(
        name="logical_bounds:player_game_stats.completions_le_attempts",
        category="logical_bounds",
        table="player_game_stats",
        violation_sql="SELECT COUNT(*) FROM clean.player_game_stats WHERE completions > attempts",
        total_sql="SELECT COUNT(*) FROM clean.player_game_stats",
    ),
    DQCheck(
        name="logical_bounds:player_game_stats.no_absurd_negative_yards",
        category="logical_bounds",
        table="player_game_stats",
        violation_sql="SELECT COUNT(*) FROM clean.player_game_stats WHERE passing_yards < -50 OR rushing_yards < -50 OR receiving_yards < -50",
        total_sql="SELECT COUNT(*) FROM clean.player_game_stats",
    ),
    DQCheck(
        name="logical_bounds:player_game_stats.nonnegative_counts",
        category="logical_bounds",
        table="player_game_stats",
        violation_sql="SELECT COUNT(*) FROM clean.player_game_stats WHERE fumbles_lost < 0 OR two_point_conversions < 0 OR receptions < 0 OR targets < 0 OR carries < 0",
        total_sql="SELECT COUNT(*) FROM clean.player_game_stats",
    ),
    DQCheck(
        name="logical_bounds:snap_counts.pct_in_range",
        category="logical_bounds",
        table="snap_counts",
        violation_sql="SELECT COUNT(*) FROM clean.snap_counts WHERE offense_pct NOT BETWEEN 0 AND 1.01 OR defense_pct NOT BETWEEN 0 AND 1.01 OR st_pct NOT BETWEEN 0 AND 1.01",
        total_sql="SELECT COUNT(*) FROM clean.snap_counts",
    ),

    # --- Fantasy reconciliation --------------------------------------------
    DQCheck(
        name="fantasy_reconciliation:ppr_discrepancy_gt_0.5",
        category="fantasy_reconciliation",
        table="fantasy_game_stats",
        violation_sql="SELECT COUNT(*) FROM clean.fantasy_game_stats WHERE ppr_discrepancy > 0.5",
        total_sql="SELECT COUNT(*) FROM clean.fantasy_game_stats",
        warn_rate=0.006,
        fail_rate=0.02,
        detail=(
            "known baseline ~0.15%: (a) nflverse's own fantasy_points_ppr never credits fumble_recovery_tds "
            "for anyone, offensive or defensive -- verified 100% consistent across every historical instance -- "
            "so our fumble-recovery-TD scoring rule (config/scoring.py) intentionally diverges from source for "
            "offensive players who scored one; (b) source attributes special-teams return TDs inconsistently. "
            "Both are understood, expected divergences from the source column, not bugs -- see config/scoring.py"
        ),
    ),
    DQCheck(
        name="fantasy_reconciliation:ppr_discrepancy_gt_5",
        category="fantasy_reconciliation",
        table="fantasy_game_stats",
        violation_sql="SELECT COUNT(*) FROM clean.fantasy_game_stats WHERE ppr_discrepancy > 5",
        total_sql="SELECT COUNT(*) FROM clean.fantasy_game_stats",
        warn_rate=0.001,
        fail_rate=0.01,
        detail="large discrepancies (>5 pts) should be rare -- worth spot-checking individually if this rate rises",
    ),
]
