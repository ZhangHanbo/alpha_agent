"""Step a single simulated Franka case. A model profile is unnecessary."""

import argparse

from alpha_agent_sdk import Rigo, RunConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--local")
    args = parser.parse_args()
    rigo = Rigo(local=args.local)
    case = "relay-10005-left_to_right-nominal"
    with rigo.episode(RunConfig(), case_id=case, output=args.output) as episode:
        view = episode.observe()
        turn = episode.call(
            "project_target", {"camera": "base_0_rgb", "pixel": [144, 100]}, observation_id=view.observation.id
        )
        print(turn.receipt.status, turn.receipt.verification.verdict)
        result = episode.finish(reason="operator_stop")
        print(result.termination_reason, result.task_success)


if __name__ == "__main__":
    main()
