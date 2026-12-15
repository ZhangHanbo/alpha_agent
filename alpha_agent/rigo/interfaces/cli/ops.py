"""CLI bindings for provisioning and qualification."""

from pathlib import Path

from ...app.operations import provision, qualify


def register(commands):
    provision = commands.add_parser("provision")
    provision.add_argument("name", choices=("libero",))
    qualify = commands.add_parser("qualify")
    qualify.add_argument("--samples", required=True, type=Path)
    qualify.add_argument("--output", required=True, type=Path)
    provision.set_defaults(handler=run_provision)
    qualify.set_defaults(handler=run_qualify)


def run_provision(args):
    return provision(args.name)


def run_qualify(args):
    qualify(args.samples, args.output)
    return 0
