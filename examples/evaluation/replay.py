"""Read a sealed episode and export HTML without a simulator."""

import argparse

from alpha_agent_sdk import Rigo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    host = Rigo()
    checks = host.validate(args.episode)
    if not checks.valid or not checks.complete:
        raise SystemExit(checks.errors or "Incomplete episode")
    print(host.inspect(args.episode).reason)
    print(host.replay(args.episode, output=args.output).output)


if __name__ == "__main__":
    main()
