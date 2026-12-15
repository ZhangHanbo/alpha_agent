"""CLI bindings for reading and replaying episode evidence."""

import json
from pathlib import Path

from ...app.bundles import export_html, inspect_bundle, resimulate, validate_bundle


def register(commands):
    for command in ("inspect", "validate-bundle", "resimulate", "export"):
        sub = commands.add_parser(command)
        sub.add_argument("bundle", type=Path)
        if command in {"resimulate", "export"}:
            sub.add_argument("--output", type=Path)
        if command == "resimulate":
            sub.add_argument("--record", choices=("full",), default="full")
        if command == "export":
            sub.add_argument("--html", action="store_true", required=True)
        sub.set_defaults(handler=run)


def run(args):
    if args.command == "validate-bundle":
        result = validate_bundle(args.bundle)
    elif args.command == "inspect":
        result = inspect_bundle(args.bundle)
    elif args.command == "export":
        output = args.output or args.bundle.with_suffix(".html")
        export_html(args.bundle, output)
        result = {"output": str(output)}
    else:
        result = resimulate(args.bundle, record=args.record, output=args.output)
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(result.get("valid") is False or result.get("deterministic") is False)
