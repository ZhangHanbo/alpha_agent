"""Exercise the opt-in tools through Rigo's real grounding, admission, and evidence flow."""

import numpy as np
import pytest

from alpha_agent.rigo.runtime.session import EpisodeSession
from alpha_agent.rigo.runtime.worker.host import WorkerHost
from alpha_agent.rigo.runtime.tools.definitions import resolve


PROFILE = {"profile": "mobile-household", "providers": {"sam3": {}}}
MOBILE = frozenset({"navigate", "place_at", "actuate", "grasp"})


class MobileBackend:
    capabilities = MOBILE | {"base_move", "place"}

    def reset(self, case):
        self.calls = []
        self.base_pose = {"position": [0.0, 0.0, 0.0], "frame": "world", "yaw_rad": 0.0}
        self.held = None
        self.results = True
        self.objects = {}
        self.fixtures = {}
        return self.observe()

    def observe(self):
        return {
            "instruction": "Carry the item to the cupboard",
            "proprio": [],
            "base_pose": self.base_pose,
            "robot": {
                "arm": {"held_ref": self.held, "in_contact": self.held is not None, "gripper_open": self.held is None}
            },
            "objects": self.objects,
            "fixtures": self.fixtures,
            "ground_truth": {"private_id": "hidden"},
            "cameras": {
                "front": {
                    "frame": "world",
                    "rgb": np.zeros((5, 5, 3), dtype=np.uint8),
                    "depth": np.full((5, 5), 0.5),
                    "intrinsics": np.diag([10.0, 10.0, 1.0]),
                    "camera_to_world": np.eye(4),
                },
            },
        }

    def execute_bounded(self, name, args, *, max_controls, envelope, lease):
        self.calls.append((name, args, max_controls, envelope, lease))
        if name == "navigate":
            x, y, _ = args["target"]["position"]
            self.base_pose["position"] = [x - args["standoff_m"], y, 0.0]
        if name == "grasp":
            self.held = args["target"]["ref"]
        if name == "place_at":
            self.held, payload = None, self.held
            if self.results:
                self.objects[payload] = {
                    "relations": {args["relation"]: {args["target"]["ref"]: True}},
                    "private_state": "excluded",
                }
        if name == "actuate" and self.results:
            self.fixtures[args["target"]["ref"]] = {"state": "open", "evaluator_label": "excluded"}
        return {"status": "ok", "controls": 2, "evidence": {"planner_completed": True}}

    def score(self):
        return {"success": False, "terminated": False, "truncated": False}


def _session(backend=None):
    backend = backend or MobileBackend()
    session = EpisodeSession(
        backend,
        {"id": "mobile-dev"},
        tools=PROFILE,
        max_controls=12,
        max_controls_per_call=4,
        safety={"workspace": {"frame": "world", "lower_m": [-2, -2, -0.05], "upper_m": [2, 2, 2]}},
    )
    return backend, session


def _call(session, tool, **args):
    return session.dispatch(
        {
            "request_id": f"call-{len(session.history)}",
            "observation_id": session.observation["id"],
            "tool": tool,
            "args": args,
        }
    )


def _project(session, pixel=(2, 2)):
    receipt = _call(session, "project_target", camera="front", pixel=list(pixel))
    return receipt["execution"]["evidence"]["target"]


def test_mobile_profile_requires_qualified_actions_and_leaves_existing_profile_unchanged():
    names = {schema["name"] for schema in resolve(PROFILE, MobileBackend.capabilities).schemas}
    assert names == MOBILE | {"focus_view", "project_target", "segment"}
    with pytest.raises(ValueError, match="segment.*unavailable"):
        resolve("mobile-household", MobileBackend.capabilities)
    with pytest.raises(ValueError, match="place_at.*unavailable"):
        resolve(PROFILE, MobileBackend.capabilities - {"place_at"})
    old = resolve("manipulation", MobileBackend.capabilities)
    assert {schema["name"] for schema in old.schemas} & MOBILE == {"grasp"}


def test_navigation_is_grounded_bounded_measured_and_expires_references():
    backend, session = _session()
    landmark = _project(session)
    result = _call(session, "navigate", landmark_ref=landmark)
    assert result["verification"]["verdict"] == "met"
    assert "base_near" in session.context()["belief"]
    assert "ground_truth" not in session.observation
    name, native, maximum, envelope, lease = backend.calls[0]
    assert (name, maximum, envelope["max_controls"]) == ("navigate", 4, 4)
    assert native["target"]["ref"] == landmark
    assert native["standoff_m"] == 0.55
    assert lease["workspace"]["frame"] == "world"
    assert lease["require_native_bounded"] is True
    stale = _call(session, "navigate", landmark_ref=landmark)
    assert stale["reason"] == "stale_or_unknown_target"
    assert len(backend.calls) == 1


def test_placement_requires_holding_and_independent_relation_evidence():
    backend, session = _session()
    payload = _project(session, (0, 0))
    destination = _project(session)
    assert _call(session, "place_at", arm="arm", destination_ref=destination, relation="in")["status"] == "rejected"
    assert not backend.calls
    assert _call(session, "grasp", arm="arm", target=payload)["verification"]["verdict"] == "met"
    destination = _project(session)
    placed = _call(session, "place_at", arm="arm", destination_ref=destination, relation="in")
    assert placed["verification"]["verdict"] == "met"
    assert session.observation["objects"][payload] == {"relations": {"in": {destination: True}}}
    assert "placement" in session.context()["belief"]

    payload = _project(session, (0, 0))
    _call(session, "grasp", arm="arm", target=payload)
    backend.results = False
    destination = _project(session)
    unknown = _call(session, "place_at", arm="arm", destination_ref=destination, relation="on")
    assert unknown["status"] == "ok"
    assert {check["predicate"]: check["result"] for check in unknown["verification"]["checks"]} == {
        "released": "met",
        "placement": "inconclusive",
    }


def test_actuation_geometry_is_validated_and_fixture_effect_is_observation_based():
    backend, session = _session()
    fixture = _project(session, (0, 0))
    pivot = _project(session, (2, 0))
    args = {
        "fixture_ref": fixture,
        "arm": "arm",
        "operation": "open",
        "mechanism": "hinge",
        "direction": [0, 1, 0],
        "distance_m": 0.1,
    }
    assert _call(session, "actuate", **args)["reason"] == "hinge_requires_grounded_pivot"
    invalid = _call(session, "actuate", **{**args, "direction": [0, 0, 0]}, pivot_ref=pivot)
    assert invalid["reason"] == "invalid_actuation_direction"
    assert not backend.calls
    effect = _call(session, "actuate", **args, pivot_ref=pivot)
    assert effect["verification"]["verdict"] == "met"
    assert backend.calls[0][1]["pivot"]["ref"] == pivot
    assert session.observation["fixtures"][fixture] == {"state": "open"}


def test_mobile_profile_denies_actions_without_bounded_native_execution():
    backend = MobileBackend()
    backend.execute_bounded = None
    _, session = _session(backend)
    landmark = _project(session)
    refused = _call(session, "navigate", landmark_ref=landmark)
    assert refused["reason"] == "mobile_tool_requires_bounded_simulation"
    assert not backend.calls


def test_agent_cannot_replace_native_mobile_postconditions():
    class WithoutBaseMeasurement(MobileBackend):
        def observe(self):
            return {key: value for key, value in super().observe().items() if key != "base_pose"}

    _, session = _session(WithoutBaseMeasurement())
    landmark = _project(session)
    receipt = session.dispatch(
        {
            "request_id": "override",
            "observation_id": session.observation["id"],
            "tool": "navigate",
            "args": {"landmark_ref": landmark},
            "intent": {"decision": "execute", "expectation": [{"predicate": "gripper_open", "args": {"arm": "arm"}}]},
        }
    )
    assert receipt["status"] == "ok"
    assert receipt["verification"]["verdict"] == "inconclusive"
    assert receipt["verification"]["checks"][0]["predicate"] == "base_near"


def test_blocked_navigation_is_outside_working_distance():
    class BlockedBackend(MobileBackend):
        def execute_bounded(self, name, args, *, max_controls, envelope, lease):
            x, y, _ = args["target"]["position"]
            self.base_pose["position"] = [x - args["standoff_m"] - 0.11, y, 0.0]
            return {"status": "failed", "controls": 0, "reason": "route_blocked"}

    _, session = _session(BlockedBackend())
    landmark = _project(session)
    outcome = _call(session, "navigate", landmark_ref=landmark)
    assert outcome["reason"] == "route_blocked"
    assert outcome["verification"]["verdict"] == "violated"


def test_worker_host_never_uses_legacy_execution_for_mobile_lease():
    backend = MobileBackend()
    backend.execute_bounded = None
    backend.execute = lambda *_, **__: pytest.fail("legacy dispatch must remain unreachable")
    host = WorkerHost("stub", builder=lambda *_: backend)
    host.build({})
    outcome = host.execute_bounded("navigate", {}, max_controls=4, envelope={}, lease={"require_native_bounded": True})
    assert outcome == {"status": "failed", "controls": 0, "reason": "unsupported_envelope"}
