"""Run robot agent training and evaluation."""

import argparse
import sys

from .integrations.rlinf import evaluate, launch


def _run_agent(argv):
    from .agent import cli

    parser = argparse.ArgumentParser(prog="alpha-agent agent", description=cli.__doc__)
    cli.add_arguments(parser)
    return cli.run(parser.parse_args(argv))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    post_train = commands.add_parser("post-train", help="Run the RLinf LIBERO PPO pilot")
    launch.add_arguments(post_train)
    post_train.set_defaults(run=launch.run)

    paired_eval = commands.add_parser("evaluate", help="Compare the pilot checkpoints in HIVE")
    evaluate.add_arguments(paired_eval)
    paired_eval.set_defaults(run=evaluate.run)

    commands.add_parser("agent", help="Train and evaluate tool-using robot agents", add_help=False)

    argv = sys.argv[1:] if argv is None else list(argv)
    try:
        if argv[:1] == ["agent"]:
            return _run_agent(argv[1:])
        args = parser.parse_args(argv)
        return args.run(args)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"alpha-agent: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
