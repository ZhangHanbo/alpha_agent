"""Replay one synthetic ContactDiffusion record entirely offline."""

import json

import numpy as np

from alpha_agent_sdk import policies


def main():
    record = {"pred_grasps_cam": [np.eye(4)], "scores": [0.8], "contact_pts": [[[-0.01, 0, 0], [0.01, 0, 0]]]}
    policy = policies.replay("contactdiffusion.fetch", record)
    points = np.array([[0.01, 0, 0.5], [-0.01, 0, 0.5]])
    policy.open("fixture", "grasp")
    try:
        proposal = policy.infer(
            {"full_pc": points, "segment_pc": points, "base_from_camera": np.eye(4)}, control_step=0
        )
        print(
            json.dumps(
                {
                    "availability": policy.describe().availability,
                    "frame": proposal.frame,
                    "candidate_ids": proposal.candidate_ids,
                    "status": proposal.status,
                }
            )
        )
    finally:
        policy.close()


if __name__ == "__main__":
    main()
