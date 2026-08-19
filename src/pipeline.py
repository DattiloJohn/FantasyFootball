"""CLI entrypoint for the fantasy football data pipeline.

Usage:
    python -m src.pipeline ingest --start-season 2010 --end-season 2025
    python -m src.pipeline ingest --season 2026
"""

import argparse
import logging
import sys

from config.settings import EARLIEST_SEASON
from src.benchmarking.comparison import build_all_comparisons
from src.benchmarking.ingest_external import build_external_projections
from src.benchmarking.player_mapping import build_player_mapping
from src.benchmarking.report import generate_report
from src.cleaning.build_clean import build_clean_layer
from src.database.connection import get_connection
from src.features.build_features import build_features_layer
from src.features.player_history_3yr import DEFAULT_WEIGHTS, build_player_history_3yr
from src.ingestion.raw_loader import ingest_sources
from src.models.build_baselines import build_baselines
from src.models.build_training_dataset import build_training_dataset
from src.models.evaluate import evaluate_baselines
from src.models.train_production_model import train_production_model
from src.projections.build_season_weekly import PROJECTION_SEASON, build_season_weekly
from src.projections.expected_games import build_expected_games
from src.projections.held_out_sanity_check import run_sanity_check
from src.projections.player_current_state import build_player_current_state
from src.projections.season_long import build_season_long
from src.projections.team_current_state import build_team_current_state
from src.validation.run_validation import run_validation


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fantasy-football-pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="Ingest raw-layer data into DuckDB")
    ingest.add_argument("--season", type=int, help="Single season to ingest")
    ingest.add_argument("--start-season", type=int, help="First season of a range to backfill")
    ingest.add_argument("--end-season", type=int, help="Last season of a range to backfill")
    ingest.add_argument(
        "--week",
        type=int,
        default=None,
        help="Reserved for future week-level filtering; season-level sources ignore this for now",
    )

    subparsers.add_parser("clean", help="Rebuild the clean layer from the raw layer")
    subparsers.add_parser("validate", help="Run data-quality checks against the clean layer")
    subparsers.add_parser("features", help="Rebuild the features layer from the clean layer")

    history_3yr = subparsers.add_parser(
        "player-history-3yr",
        help="Build features.player_history_3yr (3-year historical player profile, reference_season EARLIEST_SEASON..--latest-season)",
    )
    history_3yr.add_argument("--latest-season", type=int, default=PROJECTION_SEASON)
    history_3yr.add_argument(
        "--weights", type=float, nargs=3, default=list(DEFAULT_WEIGHTS), metavar=("W1", "W2", "W3"),
        help="Weights applied to y1/y2/y3 in the weighted-blend columns (default: equal-weighted)",
    )

    subparsers.add_parser("train-dataset", help="Assemble model.training_dataset from the features layer")
    subparsers.add_parser("baselines", help="Build naive baseline projections (brief §29)")
    subparsers.add_parser("evaluate-baselines", help="Walk-forward evaluation of baseline projections")

    train_model = subparsers.add_parser("train-production-model", help="Train and persist the production weekly PPR model")
    train_model.add_argument(
        "--through-season", type=int, default=None,
        help="Train only on seasons <= this (default: all available). Used for the held-out-season sanity check.",
    )

    subparsers.add_parser("player-current-state", help="Build projections.player_current_state (as-of-now feature snapshot)")
    subparsers.add_parser("expected-games", help="Build projections.expected_games (availability model)")
    subparsers.add_parser("team-current-state", help="Build projections.team_current_state (as-of-now team offense/defense snapshot)")
    subparsers.add_parser("season-weekly", help="Generate projections.season_weekly for the upcoming season")
    subparsers.add_parser("season-long", help="Aggregate projections.season_weekly into projections.season_long + rankings")
    subparsers.add_parser("sanity-check", help="Held-out-season sanity check: train through 2024, evaluate against actual 2025")

    subparsers.add_parser(
        "generate-season-projections",
        help="Run player-current-state -> team-current-state -> expected-games -> season-weekly -> season-long in order",
    )

    fetch_espn = subparsers.add_parser("fetch-espn-projections", help="Fetch ESPN's public season-long projections into validation.external_projections")
    fetch_espn.add_argument("--season", type=int, default=PROJECTION_SEASON)

    subparsers.add_parser("build-player-mapping", help="Build validation.player_mapping (canonical player_id <-> ESPN player id)")

    build_comparison = subparsers.add_parser("build-projection-comparison", help="Build validation.projection_comparison/position_comparison/rank_comparison/projection_outliers")
    build_comparison.add_argument("--season", type=int, default=PROJECTION_SEASON)

    bench_report = subparsers.add_parser("benchmark-report", help="Generate docs/projection_benchmark_<season>.md from the validation.* tables")
    bench_report.add_argument("--season", type=int, default=PROJECTION_SEASON)

    bench_all = subparsers.add_parser(
        "benchmark-projections",
        help="Run fetch-espn-projections -> build-player-mapping -> build-projection-comparison -> benchmark-report in order",
    )
    bench_all.add_argument("--season", type=int, default=PROJECTION_SEASON)

    return parser


def _resolve_seasons(args: argparse.Namespace) -> list[int]:
    if args.season is not None:
        return [args.season]
    if args.start_season is not None and args.end_season is not None:
        if args.start_season < EARLIEST_SEASON:
            raise SystemExit(
                f"--start-season {args.start_season} is before EARLIEST_SEASON "
                f"({EARLIEST_SEASON}); pass an explicit range if this is intentional."
            )
        return list(range(args.start_season, args.end_season + 1))
    raise SystemExit("Provide either --season, or both --start-season and --end-season")


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "ingest":
        seasons = _resolve_seasons(args)
        con = get_connection()
        run_id = ingest_sources(con, seasons)
        logging.info("Ingestion run %s complete for seasons %s", run_id, seasons)
        con.close()
        return 0

    if args.command == "clean":
        con = get_connection()
        build_clean_layer(con)
        logging.info("Clean layer rebuild complete")
        con.close()
        return 0

    if args.command == "validate":
        con = get_connection()
        ok = run_validation(con)
        con.close()
        return 0 if ok else 1

    if args.command == "features":
        con = get_connection()
        build_features_layer(con)
        logging.info("Features layer rebuild complete")
        con.close()
        return 0

    if args.command == "player-history-3yr":
        con = get_connection()
        build_player_history_3yr(con, EARLIEST_SEASON, args.latest_season, weights=tuple(args.weights))
        con.close()
        return 0

    if args.command == "train-dataset":
        con = get_connection()
        build_training_dataset(con)
        logging.info("model.training_dataset rebuild complete")
        con.close()
        return 0

    if args.command == "baselines":
        con = get_connection()
        build_baselines(con)
        logging.info("model.baseline_projections rebuild complete")
        con.close()
        return 0

    if args.command == "evaluate-baselines":
        con = get_connection()
        evaluate_baselines(con)
        con.close()
        return 0

    if args.command == "train-production-model":
        con = get_connection(read_only=True)
        result = train_production_model(con, through_season=args.through_season)
        logging.info("Production model trained: %s", result)
        con.close()
        return 0

    if args.command == "player-current-state":
        con = get_connection()
        build_player_current_state(con)
        con.close()
        return 0

    if args.command == "expected-games":
        con = get_connection()
        build_expected_games(con)
        con.close()
        return 0

    if args.command == "team-current-state":
        con = get_connection()
        build_team_current_state(con)
        con.close()
        return 0

    if args.command == "season-weekly":
        con = get_connection()
        build_season_weekly(con)
        con.close()
        return 0

    if args.command == "season-long":
        con = get_connection()
        build_season_long(con)
        con.close()
        return 0

    if args.command == "sanity-check":
        con = get_connection()
        run_sanity_check(con)
        con.close()
        return 0

    if args.command == "generate-season-projections":
        con = get_connection()
        build_player_current_state(con)
        build_team_current_state(con)
        build_expected_games(con)
        build_season_weekly(con)
        build_season_long(con)
        logging.info("Season projections regenerated: projections.season_long / projections.rankings")
        con.close()
        return 0

    if args.command == "fetch-espn-projections":
        con = get_connection()
        build_external_projections(con, args.season)
        con.close()
        return 0

    if args.command == "build-player-mapping":
        con = get_connection()
        build_player_mapping(con)
        con.close()
        return 0

    if args.command == "build-projection-comparison":
        con = get_connection()
        build_all_comparisons(con, args.season)
        con.close()
        return 0

    if args.command == "benchmark-report":
        con = get_connection()
        path = generate_report(con, args.season)
        logging.info("Wrote %s", path)
        con.close()
        return 0

    if args.command == "benchmark-projections":
        con = get_connection()
        build_external_projections(con, args.season)
        build_player_mapping(con)
        build_all_comparisons(con, args.season)
        path = generate_report(con, args.season)
        logging.info("Benchmark complete: %s", path)
        con.close()
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
