"""Rigo v1 simulation, evaluation, and bound MCP entry points."""

import argparse
from pathlib import Path

from . import bundle, console, deployment, external, household, ops, play, plugins, run, train


def main(argv=None, *, debug=False, prog="alpha-agent rigo"):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--local", type=Path, help="Resolve simulator paths using this local Rigo config")
    commands = parser.add_subparsers(dest="command", required=True)
    from . import model_serve, configuration

    for module in (
        configuration,
        run,
        ops,
        train,
        deployment,
        external,
        console,
        bundle,
        play,
        model_serve,
        household,
        plugins,
    ):
        module.register(commands)
    args = parser.parse_args(argv)
    args.debug = debug
    return args.handler(args)


def standalone():
    try:
        return main(prog="rigo")
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        import sys

        print(f"rigo: {error}", file=sys.stderr)
        return 2
