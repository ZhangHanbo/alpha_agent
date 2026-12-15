"""Run a real HIVE protocol exchange on an ephemeral port, using only synthetic data."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from alpha_agent_sdk import policies


def main():
    with TemporaryDirectory() as directory:
        path = Path(directory) / "metadata.json"
        with policies.diagnostic_server(metadata=path) as server:
            with policies.connect(endpoint=server.endpoint, metadata=path) as policy:
                spec = policy.describe()
                if not spec.diagnostic or spec.predict_horizon != 10 or spec.execute_horizon != 5:
                    raise RuntimeError("Unexpected diagnostic metadata")
                policy.open("simulation", "example")
                observation = {
                    "image": np.zeros((256, 256, 3), dtype=np.uint8),
                    "wrist_image": np.zeros((256, 256, 3), dtype=np.uint8),
                    "state": np.zeros(8, dtype=np.float32),
                    "prompt": "Open the gripper",
                }
                proposal = policy.infer(observation, control_step=0)
                expected = np.zeros((10, 7), dtype=np.float32)
                expected[:, 6] = -1
                np.testing.assert_array_equal(proposal.actions, expected)
                print(
                    json.dumps(
                        {
                            "policy_id": spec.policy_id,
                            "diagnostic": True,
                            "predict_horizon": spec.predict_horizon,
                            "executed_controls": 0,
                        }
                    )
                )


if __name__ == "__main__":
    main()
