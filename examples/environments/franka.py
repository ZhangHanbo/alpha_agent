"""Inspect and run one native Alpha Gym dual-Franka simulation step."""

import json

from alpha_gym.simulations.pybullet.action import hold_action
from alpha_agent_sdk import environments


def main():
    name, task = "playground.franka", "block_transfer"
    check = environments.preflight(name, task=task)
    with environments.make(name, task=task, control_mode="cartesian") as env:
        observation, _ = env.reset(seed=0)
        command = hold_action()
        if env.action_spec.contract != command.contract:
            raise RuntimeError("Unexpected action contract")
        _, reward, terminated, truncated, info = env.step(command.values)
        print(
            json.dumps(
                {
                    "env_id": name,
                    "checked": check.checked,
                    "instruction": observation["instruction"],
                    "reward": reward,
                    "terminated": terminated,
                    "truncated": truncated,
                    "success": info["success"],
                }
            )
        )


if __name__ == "__main__":
    main()
