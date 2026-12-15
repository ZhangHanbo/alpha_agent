"""Run a training-free harness with an injected agent and Rigo tools."""

import argparse
import json
from pathlib import Path
import sys

from .runner import HarnessWrapper


def main(argv=None):
    parser = argparse.ArgumentParser(prog="alpha-agent harness", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Evaluate a hosted method")
    run.add_argument("--config", type=Path, required=True, help="Harness configuration JSON")
    run.add_argument("--agent", type=Path, help="Replace the agent block with this JSON file")
    run.add_argument("--tools", type=Path, help="Replace the tool profile and library list with this JSON file")
    run.add_argument("--split", help="Override the evaluation partition")
    run.add_argument("--case-id", action="append", help="Run only this case ID, repeatable")
    run.add_argument("--smoke", action="store_true", default=None, help="Use the Rigo smoke population")
    run.add_argument("--output", type=Path, required=True, help="New directory for the run")
    args = parser.parse_args(argv)
    overrides = {"agent": args.agent.expanduser().resolve() if args.agent else None,
                 "tools": args.tools.expanduser().resolve() if args.tools else None, "partition": args.split,
                 "case_ids": args.case_id, "smoke": args.smoke}
    summary = HarnessWrapper().run(args.config, output=args.output,
                                   overrides={key: value for key, value in overrides.items() if value is not None})
    print(json.dumps(summary, indent=2, allow_nan=False))
    for outcome in summary["method_cases"]:
        if outcome.get("error"):
            print(f"harness: {outcome['case_id']}: {outcome['error']}", file=sys.stderr)
    return int(not summary["complete"])
