"""Command-line interface: ``megarisk run <project.json>``."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from . import __version__
from .model import load_project
from .report import format_report
from .simulate import run_simulation

__all__ = ["build_parser", "main"]


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the ``megarisk`` command."""
    parser = argparse.ArgumentParser(
        prog="megarisk",
        description="Monte Carlo cost and schedule risk assessment for mega real estate projects.",
    )
    parser.add_argument("--version", action="version", version=f"megarisk {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a simulation and print a text report")
    run.add_argument("project", help="path to a JSON project file")
    run.add_argument("--iterations", "-n", type=int, default=10000, help="Monte Carlo iterations (default: 10000)")
    run.add_argument("--seed", type=int, default=None, help="random seed for reproducible results")
    run.add_argument(
        "--confidence", type=float, default=0.80,
        help="confidence level in (0, 1) for the contingency calculation (default: 0.80)",
    )
    run.add_argument("--json", metavar="PATH", dest="json_path", help="also write summary results to a JSON file")
    run.add_argument("--csv", metavar="PATH", dest="csv_path", help="also write per-iteration samples to a CSV file")
    run.add_argument("--quiet", "-q", action="store_true", help="do not print the text report")

    validate = sub.add_parser("validate", help="check a project file without running a simulation")
    validate.add_argument("project", help="path to a JSON project file")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns a process exit code."""
    args = build_parser().parse_args(argv)
    try:
        project = load_project(args.project)
        if args.command == "validate":
            print(
                f"OK: '{project.name}' - {len(project.cost_items)} cost items, "
                f"{len(project.activities)} activities, {len(project.risk_events)} risk events"
            )
            return 0
        result = run_simulation(
            project, iterations=args.iterations, seed=args.seed, confidence=args.confidence
        )
        if not args.quiet:
            print(format_report(result))
        if args.json_path:
            with open(args.json_path, "w", encoding="utf-8") as handle:
                json.dump(result.to_dict(), handle, indent=2)
                handle.write("\n")
            print(f"Summary written to {args.json_path}")
        if args.csv_path:
            result.write_csv(args.csv_path)
            print(f"Samples written to {args.csv_path}")
    except (ValueError, OSError) as exc:
        print(f"megarisk: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
