"""Generic trailing-window SQL builder, shared by every rolling features
table (player, team, defense) so the ROWS BETWEEN framing -- the thing that
actually makes these leakage-safe -- is written once and reused, not
hand-duplicated per table where a copy-paste slip could silently include
the current game.

ROWS BETWEEN n PRECEDING AND 1 PRECEDING always excludes the current row by
construction: row 0 (the current game) is never in its own window.
"""

from config.settings import ROLLING_WINDOWS


def build_rolling_select_sql(
    source_table: str,
    partition_cols: list[str],
    order_col: str,
    passthrough_cols: list[str],
    stats: dict[str, str],
    availability_col: str,
    windows: list[int] = ROLLING_WINDOWS,
    tiebreaker_col: str = "game_id",
    include_current_row: bool = False,
) -> str:
    """
    stats: {feature_name: source_column_expr} -- each becomes
        <feature_name>_avg_last_<w> = AVG(source_column_expr) over the
        trailing w games.
    availability_col: a column that's non-null exactly when the player/team
        actually played that game, used to count how many of the w prior
        games are real (vs a short career/history).
    tiebreaker_col: secondary ORDER BY key after order_col. There are no
        same-order_col-value ties today (verified: no player/team has two
        games on the same game_date) so this doesn't change current output,
        but ROWS BETWEEN's frame depends on row order, and an ORDER BY that
        doesn't fully disambiguate leaves tie-breaking engine-defined --
        exactly the kind of latent risk not worth carrying in a
        leakage-safety-critical calculation. game_id is unique per row in
        every table this is used against, so it always fully disambiguates.
    include_current_row: False (default) excludes the current row --
        ROWS BETWEEN w PRECEDING AND 1 PRECEDING -- the leakage-safe framing
        used for every historical per-game feature table. True includes it
        -- ROWS BETWEEN (w-1) PRECEDING AND CURRENT ROW -- for building an
        "as of right now" snapshot from a player/team's most recent game,
        which is legitimate precisely because that game is already in the
        past by the time you're using the snapshot to project a future one
        (see projections/player_current_state.py).
    """
    partition = ", ".join(partition_cols)
    order_by = f"{order_col}, {tiebreaker_col}"
    exprs = []
    for w in windows:
        frame = (
            f"ROWS BETWEEN {w - 1} PRECEDING AND CURRENT ROW"
            if include_current_row
            else f"ROWS BETWEEN {w} PRECEDING AND 1 PRECEDING"
        )
        for feature_name, col in stats.items():
            exprs.append(
                f"AVG({col}) OVER (PARTITION BY {partition} ORDER BY {order_by} {frame}) "
                f"AS {feature_name}_avg_last_{w}"
            )
        exprs.append(
            f"COUNT({availability_col}) OVER (PARTITION BY {partition} ORDER BY {order_by} {frame}) "
            f"AS games_available_last_{w}"
        )
    all_cols = passthrough_cols + exprs
    cols_sql = ",\n    ".join(all_cols)
    return f"SELECT\n    {cols_sql}\nFROM {source_table}"


def build_rolling_table_sql(
    target_table: str,
    source_table: str,
    partition_cols: list[str],
    order_col: str,
    passthrough_cols: list[str],
    stats: dict[str, str],
    availability_col: str,
    windows: list[int] = ROLLING_WINDOWS,
    tiebreaker_col: str = "game_id",
) -> str:
    """CREATE OR REPLACE TABLE wrapper around build_rolling_select_sql, for
    the persisted leakage-safe historical feature tables (player/team/
    defense rolling stats)."""
    select_sql = build_rolling_select_sql(
        source_table, partition_cols, order_col, passthrough_cols, stats,
        availability_col, windows, tiebreaker_col, include_current_row=False,
    )
    return f"CREATE OR REPLACE TABLE {target_table} AS\n{select_sql}"
