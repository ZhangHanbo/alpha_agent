"""Plan the known Franka block relay from native train-only geometry."""

import json
from math import atan2, isfinite
import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from ..core.digest import file_sha256, fingerprint


_DOMAIN = """
(define (domain block-transfer)
  (:requirements :strips)
  (:predicates (free) (at ?site) (holding ?arm ?source)
    (pick-option ?arm ?site) (place-option ?arm ?source ?site)
    (pick-reachable ?arm ?site ?certificate)
    (place-reachable ?arm ?source ?site ?certificate))
  (:action pick
    :parameters (?arm ?site ?certificate)
    :precondition (and (free) (at ?site) (pick-option ?arm ?site)
      (pick-reachable ?arm ?site ?certificate))
    :effect (and (holding ?arm ?site) (not (free)) (not (at ?site))))
  (:action place
    :parameters (?arm ?source ?site ?certificate)
    :precondition (and (holding ?arm ?source) (place-option ?arm ?source ?site)
      (place-reachable ?arm ?source ?site ?certificate))
    :effect (and (at ?site) (free) (not (holding ?arm ?source)))))
"""
_STREAMS = """
(define (stream block-transfer)
  (:stream checked-pick
    :inputs (?arm ?site)
    :domain (pick-option ?arm ?site)
    :outputs (?certificate)
    :certified (pick-reachable ?arm ?site ?certificate))
  (:stream checked-place
    :inputs (?arm ?source ?site)
    :domain (place-option ?arm ?source ?site)
    :outputs (?certificate)
    :certified (place-reachable ?arm ?source ?site ?certificate)))
"""
_HANDOFF = ((0.0, -0.08), (0.0, -0.12), (0.0, -0.04))
_RESULT = "RIGO_BLOCK_TRANSFER_PLAN="
_PLANNER_SEED = 0


def solver_lock():
    """Read AlphaGym's solver lock and identify this task domain."""
    return _locked_solver()[0]


def _locked_solver():
    from alpha_gym.benchmarks.flexiv_rearrange import tamp

    lock_file = Path(tamp.__file__).with_name("pddl") / "pddlstream.lock.json"
    lock = json.loads(lock_file.read_text())
    checkout = _solver_checkout(lock)
    executable = checkout / "downward/builds/release/bin/downward"
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise ValueError("The locked Fast Downward release executable is missing")
    return {
        **lock,
        "domain_sha256": fingerprint([_DOMAIN, _STREAMS]),
        "solver_binary_sha256": file_sha256(executable),
        "seed": _PLANNER_SEED,
    }, checkout


def _solver_checkout(lock):
    from alpha_gym.benchmarks.flexiv_rearrange.tamp import _pddlstream_checkout

    checkout = _pddlstream_checkout()
    for path, revision in ((checkout, lock["commit"]), (checkout / "downward", lock["downward"]["commit"])):
        actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True, timeout=5).strip()
        if actual != revision:
            raise ValueError("The block-transfer PDDLStream checkout differs from AlphaGym's solver lock")
    return checkout


def _move(arm, position, rotation):
    return {
        "tool": "ee_move",
        "args": {
            "arm": arm,
            "position": list(position),
            "rotation": list(rotation),
            "frame": "world",
        },
    }


def _gripper(arm, width):
    return {"tool": "gripper_set", "args": {"arm": arm, "width_m": width}}


def _check_path(env, arm, position, orientation, start, other, deadline):
    if monotonic() >= deadline:
        raise TimeoutError("Block-transfer feasibility exhausted its wall budget")
    check = env.check_pose_path(arm, position, orientation, start_pose_wxyz=start, other_pose_wxyz=other)
    return isinstance(check, dict) and check.get("feasible") is True


def _parking(env, arms, deadline):
    from alpha_gym.simulations.pybullet.action import quat_to_rotvec_wxyz

    homes = {arm: np.asarray(env.robot_state(arm)["ee_pose_wxyz"], dtype=float) for arm in arms}
    parked, calls = {}, []
    for arm, other in (arms, arms[::-1]):
        home = homes[arm]
        direction = -1 if arm == "left" else 1
        for distance, y, z in ((0.46, -0.04, 0.39), (0.39, -0.04, 0.35), (0.34, -0.10, 0.32)):
            pose = np.array([direction * distance, y, z])
            if _check_path(env, arm, pose, home[3:], home, parked.get(other), deadline):
                parked[arm] = np.r_[pose, home[3:]]
                calls.append(_move(arm, pose, quat_to_rotvec_wxyz(home[3:])))
                break
        else:
            return {}, []
    return parked, calls


def _site_skill(env, arm, start, goal, quaternion, homes, width, deadline):
    from alpha_gym.simulations.pybullet.action import quat_to_rotvec_wxyz

    home = homes[arm]
    other = homes["right" if arm == "left" else "left"]
    overhead = np.array([*goal[:2], max(goal[2] + 0.13, 0.23)])
    lift = np.array([0, 0, 0.035])
    grasp = width < 0.08
    approach = [(overhead, quaternion), (goal, quaternion)]
    retreat = (
        [(goal + lift, quaternion), (overhead, quaternion)]
        if grasp
        else ([(overhead, quaternion), (home[:3], home[3:])])
    )
    for position, orientation in [*approach, *retreat]:
        if not _check_path(env, arm, position, orientation, start, other, deadline):
            return None
        start = np.r_[position, orientation]
    rotvec = quat_to_rotvec_wxyz(quaternion)
    home_rotation = quat_to_rotvec_wxyz(home[3:])
    calls = [_move(arm, overhead, rotvec), _move(arm, goal, rotvec), _gripper(arm, width)]
    if grasp:
        # Lift from the measured contact pose before correcting lateral or angular error.
        calls.append(
            {
                "tool": "ee_move",
                "args": {
                    "arm": arm,
                    "position": lift.tolist(),
                    "mode": "delta",
                    "frame": "world",
                },
            }
        )
    calls.append(_move(arm, overhead, rotvec))
    if not grasp:
        calls.append(_move(arm, home[:3], home_rotation))
    return calls, np.r_[overhead, quaternion] if grasp else home


def _geometry(env):
    details = env.reset_task_geometry()
    giver, receiver = details["giver"], details["receiver"]
    if {giver, receiver} != {"left", "right"}:
        raise ValueError("Block transfer needs opposite Franka arms")
    pose = np.asarray(details["object_pose_wxyz"], dtype=float)
    target = np.asarray(details["target_position"], dtype=float)
    size = np.broadcast_to(np.asarray(details["object_size_m"], dtype=float), (3,))
    if (
        pose.shape != (7,)
        or target.shape != (3,)
        or not np.isfinite(np.r_[pose, target, size]).all()
        or np.any(size <= 0)
        or np.max(size) >= 0.08
    ):
        raise ValueError("Invalid native block transfer geometry")
    return giver, receiver, pose, target, size


def _options(env, deadline):
    from alpha_gym.simulations.pybullet.action import quat_multiply_wxyz, rotvec_to_quat_wxyz

    giver, receiver, pose, target, size = _geometry(env)
    # The Franka tool frame is above its finger pads. Align the pads with the
    # block center, using the same offset as the native transfer expert.
    pad_offset = float(np.clip(size[2] / 4, 0.010, 0.017))
    approach_z = pose[2] + pad_offset
    source = np.r_[pose[:2], approach_z]
    goal = np.r_[target[:2], target[2] + pad_offset + 0.012]
    homes, parking = _parking(env, (receiver, giver), deadline)
    if not homes:
        return [], {}
    w, x, y, z = pose[3:]
    yaw = atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    down = np.array([0, 1, 0, 0])
    orientations = [
        quat_multiply_wxyz(rotvec_to_quat_wxyz(np.array([0, 0, yaw + offset])), down)
        for offset in (0, np.pi / 2, np.pi, -np.pi / 2)
    ]
    width = max(0, min(size[0], size[1]) - 0.005)
    result = {}
    for rotation in orientations:
        initial = _site_skill(env, giver, homes[giver], source, rotation, homes, width, deadline)
        if initial is None:
            continue
        handoffs = _handoff_options(
            env,
            giver,
            receiver,
            initial[1],
            rotation,
            orientations,
            width,
            homes,
            approach_z,
            goal,
            deadline,
        )
        if handoffs:
            result[("pick", giver, "source", "source")] = initial[0]
            result.update(handoffs)
            break
    return parking, result


def _handoff_options(env, giver, receiver, held, rotation, orientations, width, homes, approach_z, goal, deadline):
    routes = {}
    for number, position in enumerate(_HANDOFF):
        site = f"staging-{number}"
        stage = _site_skill(env, giver, held, np.r_[position, approach_z + 0.012], rotation, homes, 0.08, deadline)
        if stage is None:
            continue
        for received_rotation in orientations:
            receive = _site_skill(
                env,
                receiver,
                homes[receiver],
                np.r_[position, approach_z],
                received_rotation,
                homes,
                width,
                deadline,
            )
            if receive is None:
                continue
            finish = _site_skill(env, receiver, receive[1], goal, received_rotation, homes, 0.08, deadline)
            if finish is not None:
                routes[("place", giver, "source", site)] = stage[0]
                routes[("pick", receiver, site, site)] = receive[0]
                routes[("place", receiver, site, "goal")] = finish[0]
                break
    return routes


def _read_solution(output):
    for line in reversed(output.splitlines()):
        if line.startswith(_RESULT):
            return json.loads(line.removeprefix(_RESULT))
    raise RuntimeError("The isolated block-transfer solver returned no plan record")


def plan_task(env, *, timeout):
    """Solve only over paths certified by the measured native reset."""
    if not isfinite(timeout) or timeout <= 0:
        raise ValueError("PDDLStream needs a positive bounded planning time")
    start = monotonic()
    _, checkout = _locked_solver()
    parking, options = _options(env, start + timeout)
    if not options:
        return {"feasible": False, "reason": "no_verified_block_transfer_route"}
    remaining = timeout - (monotonic() - start)
    if remaining <= 0:
        raise TimeoutError("PDDLStream feasibility exhausted its wall budget")
    command = [sys.executable, "-m", __name__, str(checkout), str(remaining)]
    completed = subprocess.run(
        command,
        input=json.dumps(list(options)),
        text=True,
        capture_output=True,
        timeout=remaining,
        env={**os.environ, "PYTHONHASHSEED": str(_PLANNER_SEED)},
    )
    if completed.returncode:
        raise RuntimeError(f"Isolated block-transfer PDDLStream solver exited with status {completed.returncode}")
    route = _read_solution(completed.stdout)
    if not route:
        return {"feasible": False, "reason": "no_verified_block_transfer_route"}
    return {
        "feasible": True,
        "planner": "pddlstream-adaptive/lmcut-astar",
        "calls": [*parking, *(call for edge in route for call in options[tuple(edge)])],
    }


def _solve(checkout, timeout, candidates):
    sys.path[:0] = [str(checkout / "downward/builds/release/bin/translate"), str(checkout)]
    from pddlstream.algorithms.meta import solve
    from pddlstream.language.constants import PDDLProblem
    from pddlstream.language.generator import from_fn

    random.seed(_PLANNER_SEED)
    np.random.seed(_PLANNER_SEED)
    allowed = {tuple(option) for option in candidates}
    facts = [("free",), ("at", "source")]
    for action, arm, source, site in candidates:
        facts.append(("pick-option", arm, site) if action == "pick" else ("place-option", arm, source, site))

    def pick(arm, site):
        return (f"pick/{arm}/{site}",) if ("pick", arm, site, site) in allowed else None

    def place(arm, source, site):
        return (f"place/{arm}/{source}/{site}",) if ("place", arm, source, site) in allowed else None

    streams = {"checked-pick": from_fn(pick), "checked-place": from_fn(place)}
    problem = PDDLProblem(_DOMAIN, {}, _STREAMS, streams, facts, ("at", "goal"))
    with TemporaryDirectory(prefix="rigo-block-pddl-") as temporary:
        plan, _, _ = solve(
            problem,
            algorithm="adaptive",
            planner="lmcut-astar",
            max_time=timeout,
            unit_costs=True,
            temp_dir=temporary,
            verbose=False,
        )
    return [
        [action.name, action.args[0], action.args[1], action.args[1] if action.name == "pick" else action.args[2]]
        for action in plan or ()
    ]


if __name__ == "__main__":
    print(_RESULT + json.dumps(_solve(Path(sys.argv[1]), float(sys.argv[2]), json.load(sys.stdin))))
