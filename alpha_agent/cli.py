"""Run robot agent training and evaluation."""

import argparse
import sys
import traceback

from .integrations.rlinf import evaluate, launch


def _run_agent(argv):
    from .rigo.app import legacy

    parser = argparse.ArgumentParser(prog="alpha-agent agent", description=legacy.__doc__)
    legacy.add_arguments(parser)
    return legacy.run(parser.parse_args(argv))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--debug", action="store_true", help="Show full tracebacks for failures")
    commands = parser.add_subparsers(dest="command", required=True)

    post_train = commands.add_parser("post-train", help="Run the RLinf LIBERO PPO pilot")
    launch.add_arguments(post_train)
    post_train.set_defaults(run=launch.run)

    paired_eval = commands.add_parser("evaluate", help="Compare the pilot checkpoints in HIVE")
    evaluate.add_arguments(paired_eval)
    paired_eval.set_defaults(run=evaluate.run)

    commands.add_parser("agent", help="Train and evaluate tool-using robot agents", add_help=False)
    commands.add_parser("rigo", help="Run Rigo v1 robot-agent episodes", add_help=False)
    commands.add_parser("harness", help="Run training-free workflows on Rigo", add_help=False)

    argv = sys.argv[1:] if argv is None else list(argv)
    debug = bool(argv and argv[0] == "--debug")
    if debug:
        argv = argv[1:]
    try:
        if argv[:1] == ["agent"]:
            return _run_agent(argv[1:])
        if argv[:1] == ["rigo"]:
            from .rigo.interfaces.cli import main as rigo_main

            return rigo_main(argv[1:], debug=debug)
        if argv[:1] == ["harness"]:
            from .harness.cli import main as harness_main

            return harness_main(argv[1:])
        args = parser.parse_args(argv)
        return args.run(args)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        if debug:
            from .rigo.core.errors import RemoteError

            traceback.print_exception(error)
            if isinstance(error, RemoteError):
                print(error.remote_traceback, file=sys.stderr, end="")
        parser.exit(2, f"alpha-agent: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
