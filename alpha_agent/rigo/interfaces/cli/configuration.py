"""Inspect the resolved difference before changing an existing experiment."""

import json
from pathlib import Path


def register(commands):
    actions = commands.add_parser("config").add_subparsers(dest="action", required=True)
    migrate = actions.add_parser("migrate")
    migrate.add_argument("source", type=Path)
    migrate.add_argument("--output", type=Path, required=True)
    compare = actions.add_parser("diff")
    compare.add_argument("source", type=Path)
    compare.add_argument("target", type=Path)
    for sub in (migrate, compare):
        sub.set_defaults(handler=run)


def run(args):
    from ..sdk.migration import migrate, diff

    if args.action == "diff":
        changes = diff(args.source, args.target, args.local)
        print(json.dumps(changes, indent=2, allow_nan=False))
        return int(bool(changes))
    data = migrate(args.source, args.local)
    if args.output.suffix in (".yaml", ".yml"):
        import yaml

        text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    else:
        text = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8") as out:
        out.write(text)
    print(json.dumps(data["agent"], indent=2))
    return 0
