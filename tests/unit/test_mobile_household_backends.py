import time

import numpy as np
import pytest

from alpha_agent.rigo.backends import behavior, household, household_vision, robocasa
from alpha_agent.rigo.core.errors import ControlAbort


def test_patch_measurement_uses_new_depth_not_predicted_point():
    rng = np.random.default_rng(7)
    pattern = rng.integers(0, 255, size=(7, 7, 3), dtype=np.uint8)
    before = np.full((40, 40, 3), 32, dtype=np.uint8)
    after = before.copy()
    before[10:17, 9:16] = pattern
    after[19:26, 20:27] = pattern
    calibration = {"intrinsics": np.array([[100, 0, 20], [0, 100, 20], [0, 0, 1]]), "camera_to_world": np.eye(4)}
    depth = np.ones((40, 40))
    patch = household_vision.TrackedPatch.capture({"front": {"rgb": before}}, {"camera": "front", "pixel": [12, 13]})
    depth[22, 23] = 1.10
    cameras = {"front": {**calibration, "rgb": after, "depth": depth}}
    assert patch.measure(cameras, [0.03, 0.02, 1.0]) == pytest.approx([0.033, 0.022, 1.10])
    depth[22, 23] = np.nan
    assert patch.measure(cameras, [0.03, 0.02, 1.0]) is None


def test_navigation_corridor_rejects_obstacles_and_unknown_depth(monkeypatch):
    axes = np.meshgrid(np.arange(0.30, 0.66, 0.025), np.arange(-0.32, 0.34, 0.025))
    floor = np.column_stack([axis.reshape(-1) for axis in axes] + [np.zeros(axes[0].size)])
    view = {"front": {"frame": "world"}}
    args = (view, np.zeros(3), 0, np.array([0.25, 0]))
    monkeypatch.setattr(household_vision, "_cloud", lambda *_: floor)
    assert household_vision.corridor_status(*args) is None
    obstacles = np.array([[0.49, 0, 0.31], [0.49, 0.01, 0.31], [0.49, -0.01, 0.31]])
    monkeypatch.setattr(household_vision, "_cloud", lambda *_: np.concatenate((floor, obstacles)))
    assert household_vision.corridor_status(*args) == "route_blocked"
    monkeypatch.setattr(household_vision, "_cloud", lambda *_: np.empty((0, 3)))
    assert household_vision.corridor_status(*args) == "route_unobserved"


def test_container_opening_needs_measured_lower_interior(monkeypatch):
    low, high = np.array([-0.12, -0.12, 0.4]), np.array([0.12, 0.12, 0.55])
    target = {"camera": "front", "region": {"lower_m": low, "upper_m": high, "frame": "world"}}
    rim = np.array(
        [(x, y, 0.55) for d in np.linspace(-0.1, 0.1, 8) for x, y in ((-0.12, d), (0.12, d), (d, -0.12), (d, 0.12))]
    )
    bottom = np.array([(x, y, 0.43) for x in (-0.025, 0, 0.025) for y in (-0.025, 0, 0.025)])
    cameras = {"front": {}}
    monkeypatch.setattr(household_vision, "_cloud", lambda *_: rim)
    assert household_vision.visible_opening(cameras, target) is None
    monkeypatch.setattr(household_vision, "_cloud", lambda *_: np.concatenate((rim, bottom)))
    assert np.array(household_vision.visible_opening(cameras, target)) == pytest.approx(np.array([low, high]))


def test_injected_grasp_skips_one_actual_close(monkeypatch):
    class Patch:
        def measure(self, _cameras, predicted):
            return predicted

    monkeypatch.setattr(household.TrackedObject, "capture", lambda *_, **__: Patch())
    state = {"position": np.zeros(3), "width": 0.08, "gripper_commands": []}

    def move_arm(args, _limit):
        state["position"] = args["position"]
        return True

    def set_gripper(args, _limit):
        command = args["width_m"]
        state["gripper_commands"].append(command)
        state["width"] = command if command > 0 else 0.028
        return True

    skills = household.MobileHousehold(
        observe=lambda: {"cameras": {}},
        base_pose=lambda: (np.zeros(3), 0),
        end_effector=lambda _: state["position"],
        grip_width=lambda _: state["width"],
        move_arm=move_arm,
        move_base=lambda *_: True,
        gripper=set_gripper,
        arm_name=lambda args: args["arm"],
        open_width=0.08,
        check_waypoint=lambda *_, **__: None,
    )
    args = {"arm": "right", "target": {"position": [0.4, 0, 0.6], "frame": "world", "ref": "cup"}}
    assert skills.inject_grasp_miss()
    assert not skills.inject_grasp_miss()
    reason, _ = skills.execute("grasp", args, 50)
    assert reason == "forced_grasp_miss"
    assert state["gripper_commands"] == [0.08]
    assert skills.held_ref("right") is None
    reason, evidence = skills.execute("grasp", args, 50)
    assert reason is None
    assert evidence["observed_lift_m"] == pytest.approx(0.12)
    assert skills.held_ref("right") == "cup"
    assert state["gripper_commands"] == [0.08, 0.08, 0]
    state["width"] = 0.002
    assert skills.held_ref("right") is None


def test_uncertain_payload_requires_both_empty_aperture_and_visual_reacquisition():
    class Patch:
        observed = None

        def measure(self, _cameras, _predicted):
            return self.observed

    point = np.array([0.4, 0.0, 0.6])
    state = {"width": 0.028, "eef": point + [0, 0, 0.12]}
    patch = Patch()
    skills = household.MobileHousehold(
        observe=lambda: {"cameras": {}},
        base_pose=lambda: (np.zeros(3), 0),
        end_effector=lambda _: state["eef"],
        grip_width=lambda _: state["width"],
        move_arm=lambda *_: pytest.fail("recovery admission must not move the end effector"),
        move_base=lambda *_: False,
        gripper=lambda *_: pytest.fail("recovery admission must not open the gripper"),
        arm_name=lambda args: args["arm"],
        open_width=0.08,
        check_waypoint=lambda *_, **__: None,
    )
    original = household.Payload("cup", "right", patch, point, np.zeros(3), 0.028)
    skills.payload = original
    patch.observed = point
    assert not skills._clear_failed_payload()
    state["width"] = 0.002
    patch.observed = None
    assert not skills._clear_failed_payload()
    patch.observed = point + [0.1, 0, 0]
    assert not skills._clear_failed_payload()
    patch.observed = point
    assert skills._clear_failed_payload()
    assert skills.payload is None


def test_hinge_waypoints_follow_the_observed_pivot_radius():
    pivot, point = np.array([0.20, -0.1, 0.55]), np.array([0.55, -0.1, 0.70])
    path = household.MobileHousehold._fixture_path(point, np.array([0, 1, 0]), 0.28, "hinge", pivot)
    assert [np.linalg.norm((location - pivot)[:2]) for location in path] == pytest.approx([0.35] * 6)
    assert path[-1][1] > point[1]
    assert all(location[2] == pytest.approx(point[2]) for location in path)


def test_tick_lease_checks_zero_tick_expiry_and_stop():
    ticks = household.TickControl()

    def execute(*_args, **_kwargs):
        pytest.fail("Expired lease sent a command")

    assert (
        ticks.bounded(
            execute, "navigate", {}, max_controls=4, envelope={}, lease={"expires_monotonic": time.monotonic() - 1}
        )["reason"]
        == "motion_lease_expired"
    )

    def stop():
        raise ControlAbort("operator_stop")

    ticks.guard = stop
    with pytest.raises(ControlAbort, match="operator_stop"):
        ticks.before_tick()

    with ticks.lease(time.monotonic() + 30, (np.zeros(3), np.ones(3))):
        ticks.check_waypoint(np.array([0.5, 0.5, 0.5]))
        with pytest.raises(ControlAbort, match="envelope_abort"):
            ticks.check_waypoint(np.array([1.1, 0.5, 0.5]))


def test_native_reset_digest_uses_realized_arrays():
    initial = np.array([[0.0, 0.1], [0.3, 0.4]])
    assert household.state_digest(initial) == household.state_digest(initial.copy())
    assert household.state_digest(initial) != household.state_digest(initial.reshape(-1))
    assert household.state_digest(initial) != household.state_digest(initial + 0.1)
    with pytest.raises(ValueError, match="invalid native state"):
        household.state_digest([np.nan])


def test_backends_advertise_household_tools_only_when_enabled():
    casa_options = dict(gym=None, codec=None, camera_utils=None, registry=None)
    behavior_options = dict(og=None, torch=None, evaluator=None, utils=None, omegaconf=None)
    for adapter, options in ((robocasa.RoboCasaAdapter, casa_options), (behavior.BehaviorAdapter, behavior_options)):
        regular = adapter({}, **options)
        mobile = adapter({"mobile_household": True}, **options)
        assert not regular.capabilities & household.HOUSEHOLD_TOOLS
        assert mobile.capabilities >= household.HOUSEHOLD_TOOLS
        assert not regular.inject_grasp_miss()
        assert mobile.inject_grasp_miss()
