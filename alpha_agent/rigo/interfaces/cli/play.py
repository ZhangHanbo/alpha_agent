"""Run one open-tabletop episode from a copied model launch configuration."""

import json
from pathlib import Path
import sys

from ...app.config import load_config
from ...app.play import play
from ...app.remote_models import ModelProfiles


def register(commands):
    command = commands.add_parser("play", help="Run one unscored Open Tabletop episode")
    command.add_argument("--config", required=True, type=Path)
    command.add_argument("--output", required=True, type=Path)
    command.set_defaults(handler=run)


def run(args):
    config = load_config(args.config, local=args.local).execution_dict()
    with ModelProfiles(args.local) as profiles:
        result = play(config, args.output.expanduser().absolute(), model_profiles=profiles, argv=sys.argv)
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(result["status"] != "completed")
