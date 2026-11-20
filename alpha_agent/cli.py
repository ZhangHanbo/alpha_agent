"""Run robot agent training and evaluation."""

import argparse

from .integrations.rlinf import evaluate, launch


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    post_train = commands.add_parser("post-train", help="Run the RLinf LIBERO PPO pilot")
    launch.add_arguments(post_train)
    post_train.set_defaults(run=launch.run)

    paired_eval = commands.add_parser("evaluate", help="Compare the pilot checkpoints in HIVE")
    evaluate.add_arguments(paired_eval)
    paired_eval.set_defaults(run=evaluate.run)

    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"alpha-agent: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
