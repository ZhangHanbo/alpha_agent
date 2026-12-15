"""CLI binding for an attached external agent."""

import json
from pathlib import Path
import sys

from ...app.config import load_config
from ...app.evaluation import EVALUATION_PARTITIONS, select_cases
from ...app.external import run_external
from ...app.launch import LaunchCatalog
from ...app.plugins.tasks import resolve_task
from .diagnostics import print_diagnostics


def register(commands):
    external = commands.add_parser("external")
    external.add_argument("driver", choices=("codex", "claude"))
    external.add_argument("--config", required=True, type=Path)
    external.add_argument("--case-id", required=True)
    external.add_argument("--output", required=True, type=Path)
    external.add_argument("--split", default="development", choices=EVALUATION_PARTITIONS)
    external.add_argument("--model")
    external.add_argument("--record", choices=("turns", "video", "full", "off"))
    external.add_argument("--timeout", type=float, default=900)
    external.set_defaults(handler=run)


def run(args):
    config = load_config(args.config, local=args.local).execution_dict()
    if config.get("extensions"):
        presets = LaunchCatalog(local_config=args.local)
        config = resolve_task(config, presets.packages(), presets, preset=args.config.stem)
    if args.record is not None:
        config["recording"] = args.record
    (case,) = select_cases(config, args.split, False, [args.case_id])
    result = run_external(
        config,
        case,
        args.output.expanduser().absolute(),
        driver=args.driver,
        partition=args.split,
        model=args.model,
        timeout=args.timeout,
        argv=sys.argv,
        diagnose=print_diagnostics if args.debug else None,
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(result["status"] != "completed")
