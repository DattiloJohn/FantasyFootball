"""Runs the DQCheck registry against the clean layer, logs every result to
clean._dq_results (append-only, one row per check per run), and prints a
report. Returns False if any check FAILs so the pipeline CLI can exit
non-zero.
"""

import logging
import uuid
from datetime import datetime, timezone

import duckdb

from config.settings import SQL_DIR
from src.validation.checks import CHECKS, DQCheck

logger = logging.getLogger(__name__)


def _status(violation_rate: float, check: DQCheck) -> str:
    if violation_rate <= check.warn_rate:
        return "PASS"
    if violation_rate <= check.fail_rate:
        return "WARN"
    return "FAIL"


def run_validation(con: duckdb.DuckDBPyConnection) -> bool:
    con.execute((SQL_DIR / "clean" / "dq_results.sql").read_text())

    run_id = str(uuid.uuid4())
    run_at = datetime.now(timezone.utc)
    results = []

    for check in CHECKS:
        violations = con.execute(check.violation_sql).fetchone()[0]
        total = con.execute(check.total_sql).fetchone()[0]
        rate = violations / total if total else 0.0
        status = _status(rate, check)
        results.append((check, violations, total, rate, status))
        con.execute(
            """
            INSERT INTO clean._dq_results
            (run_id, run_at, check_name, category, table_name, violation_count, total_count, violation_rate, status, detail)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [run_id, run_at, check.name, check.category, check.table, violations, total, rate, status, check.detail],
        )

    _print_report(results)
    return not any(status == "FAIL" for _, _, _, _, status in results)


def _print_report(results) -> None:
    width = max(len(c.name) for c, *_ in results)
    print(f"\n{'CHECK':{width}}  {'STATUS':6}  {'VIOLATIONS':>12}  {'TOTAL':>10}  {'RATE':>8}")
    print("-" * (width + 46))
    counts = {"PASS": 0, "WARN": 0, "FAIL": 0}
    for check, violations, total, rate, status in results:
        counts[status] += 1
        print(f"{check.name:{width}}  {status:6}  {violations:12d}  {total:10d}  {rate:7.3%}")
        if status != "PASS" and check.detail:
            print(f"{'':{width}}    -> {check.detail}")
    print("-" * (width + 46))
    print(f"{counts['PASS']} PASS, {counts['WARN']} WARN, {counts['FAIL']} FAIL\n")
