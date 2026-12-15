"""Managed paired trials and read-only station checks."""

import asyncio
import json
from pathlib import Path

from ...core.jsonio import read_json


def register(commands):
    live = commands.add_parser("live", help="Observe two episodes on an existing CAP session")
    live.add_argument("--config", type=Path, required=True)
    live.add_argument("--output", type=Path, required=True)
    live.set_defaults(handler=observe)
    matrix = commands.add_parser("matrix", help="Run paired Franka development cases")
    matrix.add_argument("--output", type=Path, required=True)
    matrix.add_argument("--config", type=Path, help="V3 Task and Trial schedule, optionally with a budget sequence")
    matrix.add_argument("--groups")
    matrix.add_argument("--dry-run", action="store_true")
    matrix.set_defaults(handler=run)
    summary = commands.add_parser("matrix-report", help="Verify paired episode bundles across independent batches")
    summary.add_argument("directories", type=Path, nargs="+")
    summary.add_argument("--output", type=Path, required=True)
    summary.set_defaults(handler=summarize)


def observe(args):
    from ...app.station import observe_station

    result = asyncio.run(observe_station(read_json(args.config), output=args.output, doctor=args.command == "doctor"))
    print(json.dumps(result, indent=2))
    return int(result["status"] != "OBSERVE_READY")


def run(args):
    from ...app.matrix import run_matrix

    if args.config:
        from .run import run_v3

        if args.groups:
            raise ValueError("Use V3 evaluation.budgets to specify the matrix")
        return run_v3(args)
    result = run_matrix(args.output, args.local, groups=args.groups or "ABCD", dry_run=args.dry_run)
    print(json.dumps(result, indent=2))
    return int(
        result["status"] not in {"planned", "verified", "partial"}
        or any(v["status"] == "blocked" for v in result["groups"].values())
    )


def summarize(args):
    from ...app.evidence import paired_report
    from ...core.jsonio import write_new_json

    result = paired_report(args.directories)
    write_new_json(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != "groups"}, indent=2))
    return int(not result["verified"])
