"""Command-line entry point: ``python -m anomaly_detection <command>``."""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

from . import db, report
from .config import Settings
from .pipeline import detect, populate_database

logger = logging.getLogger("anomaly_detection")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="anomaly-detection",
        description="Detect anomalous user activity in file-access logs.",
    )
    parser.add_argument("--db", type=Path, help="path to the SQLite database")
    parser.add_argument("--report-dir", type=Path, help="directory for JSON/CSV reports")
    parser.add_argument("--top", type=int, help="how many users to print")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("generate", help="regenerate the synthetic dataset")

    detect_parser = sub.add_parser("detect", help="run detection over the stored dataset")
    detect_parser.add_argument("--no-report", action="store_true", help="console output only")

    run_parser = sub.add_parser("run", help="generate, then detect (default demo flow)")
    run_parser.add_argument("--no-report", action="store_true", help="console output only")
    return parser


def _settings_from_args(args: argparse.Namespace) -> Settings:
    settings = Settings.from_env()
    overrides = {}
    if args.db:
        overrides["db_path"] = args.db
    if args.report_dir:
        overrides["report_dir"] = args.report_dir
    if args.top:
        overrides["top_n"] = args.top
    return replace(settings, **overrides) if overrides else settings


def _generate(settings: Settings) -> None:
    counts = populate_database(settings)
    print(
        f"Generated {counts['events']:,} events for {counts['users']} users -> {settings.db_path}"
    )


def _detect(settings: Settings, write_reports: bool) -> None:
    with db.connect(settings.db_path) as conn:
        if db.count_events(conn) == 0:
            raise SystemExit(
                f"No events in {settings.db_path}. Run 'generate' first, or point --db elsewhere."
            )

    result = detect(settings)
    print(report.render_console(result))

    if write_reports:
        json_path = report.write_json(result, settings.report_dir)
        csv_path = report.write_csv(result, settings.report_dir)
        print(f"\nReports: {json_path}, {csv_path}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    settings = _settings_from_args(args)
    write_reports = not getattr(args, "no_report", False)

    if args.command == "generate":
        _generate(settings)
    elif args.command == "detect":
        _detect(settings, write_reports)
    elif args.command == "run":
        _generate(settings)
        _detect(settings, write_reports)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
