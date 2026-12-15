"""CLI binding for the local Rigo console."""

from pathlib import Path


def register(commands):
    console = commands.add_parser("console")
    console.add_argument("--runs", type=Path, default=Path("outputs"))
    console.add_argument("--port", type=int, default=8765)
    console.add_argument("--no-browser", action="store_true")
    console.add_argument("--config", type=Path, action="append", default=[])
    console.set_defaults(handler=run)


def run(args):
    from ..console import serve_console

    return serve_console(
        args.runs, port=args.port, config_paths=args.config, open_browser=not args.no_browser, local_config=args.local
    )
