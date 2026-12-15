"""Controller-side package operations, readiness reporting and the Linux worker entry point."""

import json
import os
from pathlib import Path

from ...app.launch import LaunchCatalog
from ...app.plugins.catalog import PluginCatalog, inspect_wheel
from ...app.plugins.transport import sandbox_command
from ...app.remote_models import ModelProfiles


def register(commands):
    doctor = commands.add_parser(
        "doctor", help="Check a simulation profile offline or observe an existing real.yam attachment"
    )
    doctor.add_argument("--config", type=Path, help="Check a single simulator preset")
    doctor.add_argument("--output", type=Path, help="Save a station doctor report")
    doctor.set_defaults(handler=diagnose)
    plugins = commands.add_parser("plugins", help="Manage versioned extension packages")
    actions = plugins.add_subparsers(dest="operation", required=True)
    actions.add_parser("list")
    for action in ("validate", "install"):
        actions.add_parser(action).add_argument("wheel", type=Path)
    for action in ("enable", "disable"):
        sub = actions.add_parser(action)
        sub.add_argument("id")
        sub.add_argument("digest")
    plugins.set_defaults(handler=manage)
    worker = commands.add_parser("plugin-worker", help="Serve an isolated extension on a configured Linux host")
    worker.set_defaults(handler=serve)


def manage(args):
    if args.operation == "validate":
        package = inspect_wheel(args.wheel.expanduser())
        result = {**package.identity, "manifest": package.spec.model_dump(mode="json")}
    else:
        catalog = PluginCatalog(args.local)
        if args.operation == "list":
            result = catalog.inventory()
        elif args.operation == "install":
            result = catalog.install(args.wheel.expanduser())
        else:
            result = catalog.set_enabled({"id": args.id, "digest": args.digest, "enabled": args.operation == "enable"})
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(bool(result.get("errors")))


def diagnose(args):
    if args.config and json.loads(args.config.expanduser().read_text()).get("backend") == "real.yam":
        from .deployment import observe

        return observe(args)
    with ModelProfiles(args.local) as models:
        catalog = LaunchCatalog([args.config] if args.config else (), args.local, models=models)
        if args.config:
            catalog.configs = {args.config.stem: args.config.expanduser().absolute()}
            catalog.load(catalog.configs[args.config.stem])
        data = catalog.catalog()
        tasks = [row for env in data["environments"] for row in env["tasks"]]
        packages = catalog.packages().inventory()
        issues = [row["id"] for row in tasks if row["status"] != "ready"]
        issues.extend(p["id"] for p in packages["plugins"] if p["enabled"] and not p["available"])
        ready = bool(tasks) and not (issues or packages["errors"])
        print(json.dumps({"ready": ready, "tasks": tasks, "models": data["models"], **packages}, indent=2))
        return int(not ready)


def serve(_args):
    command = sandbox_command()
    os.execvp(command[0], command)
