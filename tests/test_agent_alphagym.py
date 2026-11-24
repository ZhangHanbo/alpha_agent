import os

import pytest

np = pytest.importorskip("numpy")

from alpha_agent.agent.alphagym import AlphaGym, OVERHEAD, _pixel


def test_overhead_optical_projection_round_trip():
    intrinsic = np.array([[300, 0, 192], [0, 300, 144], [0, 0, 1]])
    transform = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 1], [0, 0, 0, 1]])
    camera = {"intrinsics": intrinsic, "camera_to_world": transform}
    assert _pixel(camera, [0.10, -0.15, 0.25]) == [232.0, 204.0]
    assert AlphaGym.capabilities == {"ee_move", "gripper_set", "grasp", "place"}


@pytest.mark.skipif(not os.getenv("ALPHA_AGENT_ALPHA_GYM_ROOT"), reason="needs pinned AlphaGym checkout")
def test_native_alpha_gym_masks_task_contact_and_counts_control_steps():
    from alpha_agent.agent.runtime import open_worker
    from alpha_agent.agent.tools import Dispatcher

    config = {"source_root": os.environ["ALPHA_AGENT_ALPHA_GYM_ROOT"],
              "runtime_python": os.environ["ALPHA_AGENT_ALPHA_GYM_PYTHON"]}
    receipts = []
    with open_worker("alphagym", config) as adapter:
        for direction in ("left_to_right", "right_to_left"):
            dispatcher = Dispatcher(adapter, max_controls=4, max_controls_per_call=4)
            observation = dispatcher.reset({"id": "probe", "seed": 10000, "direction": direction})
            assert "objects" not in observation and "task" not in observation
            assert {"rgb", "depth", "intrinsics", "camera_to_world"} <= set(observation["cameras"][OVERHEAD])
            call = {"id": "probe", "tool": "grasp", "args": {"arm": "right", "target": {
                "camera": OVERHEAD, "pixel": [244, 118],
            }}}
            receipt = dispatcher.dispatch(call)
            assert receipt["controls"] == adapter.score()["control_steps"] == 4
            assert receipt["observation_id"] != observation["id"]
            assert dispatcher.dispatch(call) == receipt
            assert adapter.score()["control_steps"] == 4
            receipts.append(receipt)
    assert receipts[0] == receipts[1]


@pytest.mark.skipif(not os.getenv("ALPHA_AGENT_ALPHA_GYM_ROOT"), reason="needs pinned AlphaGym checkout")
def test_native_low_level_contact_has_no_task_target_dependency():
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    source = os.environ["ALPHA_AGENT_ALPHA_GYM_ROOT"]
    program = """
import numpy as np
from alpha_agent.agent.alphagym import build, OVERHEAD
from alpha_gym.simulations.pybullet.action import quat_to_rotvec_wxyz

adapter = build({'low_level_contact': True})
receipts = []
try:
    for direction in ('left_to_right', 'right_to_left'):
        adapter.reset({'seed': 10000, 'direction': direction, 'id': 'low-level'})
        def run(name, arm, **args):
            receipt = adapter.execute(name, {'arm': arm, **args}, max_controls=180)
            assert receipt['status'] == 'ok', receipt
            return receipt

        run('ee_move', 'left', position=[-.46, -.04, .39])
        camera = adapter.observe()['cameras'][OVERHEAD]
        u, v = 244, 118
        ray = np.linalg.solve(camera['intrinsics'], [u, v, 1])
        observed = (camera['camera_to_world'] @ [*(ray * camera['depth'][v, u]), 1])[:3]
        point, yaw, _, height = adapter._block_geometry(camera, u, v, observed)
        point[2] = height / 2 + np.clip(height / 2, .025, .032)
        approach = point.copy()
        approach[2] = .28
        rotation = quat_to_rotvec_wxyz(adapter._orientation('right', yaw, (approach, point))).tolist()
        run('ee_move', 'right', position=approach.tolist(), rotation=rotation)
        run('ee_move', 'right', position=point.tolist(), rotation=rotation)
        receipts.append(run('gripper_set', 'right', width_m=0.0))
        run('ee_move', 'right', position=(point + [0, 0, .15]).tolist(), rotation=rotation)
        assert adapter.env.entity_state('block_0').pose_wxyz[2] > 0.12
        assert not adapter.score()['safety_violation']
    assert receipts[0] == receipts[1]
finally:
    adapter.close()
"""
    subprocess.run(
        [os.environ["ALPHA_AGENT_ALPHA_GYM_PYTHON"], "-c", program],
        cwd=root, env={**os.environ, "PYTHONPATH": os.pathsep.join((str(root), source))},
        check=True, timeout=60,
    )
