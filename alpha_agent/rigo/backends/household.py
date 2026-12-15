"""Sensor-grounded operations composed with native mobile-manipulator controls."""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
from math import atan2, isfinite
from time import monotonic

import numpy as np

from ..contracts.backend import BackendFeatures
from ..core.errors import ControlAbort
from .common import finite_vector, format_result
from .household_vision import TrackedObject, TrackedPatch, corridor_status, visible_opening, yaw_matrix


HOUSEHOLD_TOOLS = frozenset({"navigate", "grasp", "place_at", "actuate"})


def state_digest(*arrays):
    """Hash realized physics state locally, without serializing it into policy data."""
    result = hashlib.sha256()
    for value in arrays:
        array = np.asarray(value, dtype="<f8")
        if array.size == 0 or not np.isfinite(array).all():
            raise ValueError("Simulator reset produced invalid native state")
        result.update(np.asarray((array.ndim, *array.shape), dtype="<u8").tobytes())
        result.update(array.tobytes())
    return result.hexdigest()


class TickControl:
    def __init__(self):
        self.guard = None
        self.recorder = None
        self.deadline = float("inf")
        self.workspace = None
        self.arm = None
        self.check_base = False

    @staticmethod
    def features(enabled):
        return BackendFeatures(
            bounded=enabled,
            stop=False,
            planner=False,
            faults=enabled,
            truth=False,
            oracle=False,
            recording=enabled,
            stop_requests=False,
        )

    def before_tick(self):
        if self.guard is not None:
            self.guard()
        if monotonic() >= self.deadline:
            raise ControlAbort("motion_lease_expired")

    @contextmanager
    def lease(self, expiry, workspace, *, arm=None, check_base=False):
        old = self.deadline, self.workspace, self.arm, self.check_base
        self.deadline = expiry
        self.workspace = workspace
        self.arm = arm
        self.check_base = check_base
        try:
            yield
        finally:
            self.deadline, self.workspace, self.arm, self.check_base = old

    def check_waypoint(self, position, *, dimensions=3):
        if self.workspace is not None:
            low, high = self.workspace
            if np.any(position[:dimensions] < low[:dimensions]) or np.any(position[:dimensions] > high[:dimensions]):
                raise ControlAbort("envelope_abort")

    def check_measured(self, household):
        if self.workspace is None or household is None:
            return
        if self.check_base:
            self.check_waypoint(household.base_pose()[0], dimensions=2)
        if self.arm is not None:
            arm = household.arm_name({"arm": self.arm})
            self.check_waypoint(household.end_effector(arm))
        elif household.payload is not None:
            self.check_waypoint(household.end_effector(household.payload.arm))

    def bounded(self, execute, name, args, *, max_controls, envelope, lease):
        if (
            {"max_speed_mps", "max_force_n"} & envelope.keys()
            or envelope.get("abort_conditions")
            or lease.get("stop_mode", "hold") != "hold"
        ):
            return format_result("failed", 0, "unsupported_envelope")
        if monotonic() >= lease["expires_monotonic"]:
            return format_result("failed", 0, "motion_lease_expired")
        workspace = None
        if "workspace" in lease:
            raw = lease["workspace"]
            if raw.get("frame") != "world":
                return format_result("failed", 0, "unsupported_envelope")
            workspace = finite_vector(raw["lower_m"], 3), finite_vector(raw["upper_m"], 3)
        with self.lease(
            lease["expires_monotonic"], workspace, arm=args.get("arm"), check_base=name in {"navigate", "base_move"}
        ):
            return execute(name, args, max_controls=min(max_controls, envelope.get("max_controls", max_controls)))


@dataclass(frozen=True)
class Payload:
    reference: str
    arm: str
    patch: TrackedObject
    initial_point: np.ndarray
    offset: np.ndarray
    closed_width: float


class MobileHousehold:
    """Use backend robot sensors and actuators, with no scene-state access."""

    def __init__(
        self,
        *,
        observe,
        base_pose,
        end_effector,
        grip_width,
        move_arm,
        move_base,
        gripper,
        arm_name,
        open_width,
        check_waypoint,
        navigation_observe=None,
    ):
        self.observe = observe
        self.navigation_observe = observe if navigation_observe is None else navigation_observe
        self.base_pose = base_pose
        self.end_effector = end_effector
        self.grip_width = grip_width
        self.move_arm = move_arm
        self.move_base = move_base
        self.gripper = gripper
        self.arm_name = arm_name
        self.open_width = open_width if callable(open_width) else lambda _arm: open_width
        self.check_waypoint = check_waypoint
        self.reset()

    def reset(self):
        self.payload = None
        self.invalidate_contact_evidence()
        self._miss_grasp = False

    def invalidate_contact_evidence(self):
        self._held_verified = False
        self._empty_verified_arm = None
        self.relations = {}

    def inject_grasp_miss(self):
        if self._miss_grasp:
            return False
        self._miss_grasp = True
        return True

    def held_ref(self, arm):
        payload = self.payload
        if payload is not None and payload.arm == arm and self._held_verified and self._aperture_supports(payload):
            return payload.reference
        return None

    def verified_empty(self, arm):
        return self._empty_verified_arm == arm and self.grip_width(arm) >= self.open_width(arm) * 0.80

    def _aperture_supports(self, payload):
        width = self.grip_width(payload.arm)
        return 0.006 < width < self.open_width(payload.arm) - 0.009 and abs(width - payload.closed_width) <= 0.022

    def _move(self, arm, position, limit, *, contact=False):
        self.check_waypoint(position)
        self._held_verified = False
        args = {"arm": arm, "position": position, "frame": "world"}
        if contact:
            args["position_tolerance_m"] = 0.025
        return self.move_arm(args, limit)

    def _grip(self, arm, width, limit):
        return self.gripper({"arm": arm, "width_m": width}, limit)

    def _cameras(self):
        return self.observe()["cameras"]

    @staticmethod
    def _position(target):
        if target.get("frame") != "world" or not isinstance(target.get("ref"), str) or not target["ref"]:
            raise ValueError("Household tools require a fresh grounded world-frame reference")
        return finite_vector(target.get("position"), 3)

    def execute(self, name, args, limit):
        target = args["target"]
        point = self._position(target)
        if name == "navigate":
            # A fresh geometric relation remains a useful historical result through base-only motion.
            return self._navigate(point, float(args.get("standoff_m", 0.55)), limit)
        self.relations = {}
        arm = self.arm_name(args)
        self._empty_verified_arm = None
        if name == "grasp":
            return self._grasp(arm, target, point, limit)
        if name == "place_at":
            return self._place(arm, target, point, args["relation"], limit)
        return self._actuate(arm, target, point, args, limit)

    def _track_payload(self):
        payload = self.payload
        if payload is None:
            return None
        if not self._aperture_supports(payload):
            self._held_verified = False
            return None
        expected = self.end_effector(payload.arm) + payload.offset
        observed = payload.patch.measure(self._cameras(), expected)
        self._held_verified = observed is not None and np.linalg.norm(observed - expected) <= 0.06
        return observed if self._held_verified else None

    def _clear_failed_payload(self):
        """Allow another grasp only after reacquiring the unlifted object and an empty aperture."""
        payload = self.payload
        if payload is None or self.held_ref(payload.arm) is not None or self.grip_width(payload.arm) > 0.006:
            return False
        observed = payload.patch.measure(self._cameras(), payload.initial_point)
        expected_in_hand = self.end_effector(payload.arm) + payload.offset
        if (
            observed is None
            or np.linalg.norm(observed - payload.initial_point) > 0.040
            or np.linalg.norm(observed - expected_in_hand) < 0.085
        ):
            return False
        self.payload = None
        self._held_verified = False
        return True

    def _navigate(self, point, standoff, limit):
        if not isfinite(standoff) or not 0.30 <= standoff <= 1.20:
            raise ValueError("Requested standoff must be in [0.30, 1.20] metres")
        if self.payload is not None and self._track_payload() is None:
            return "payload_unverified", {}
        # Re-observe each short segment. Unknown space is never treated as clear floor.
        attempts = 0
        while attempts < 16:
            base, yaw = self.base_pose()
            local = (point - base) @ yaw_matrix(yaw)
            distance = float(np.linalg.norm(local[:2]))
            remaining = distance - standoff
            evidence = {"base_position_m": base.tolist(), "frame": "world", "standoff_m": distance}
            if abs(remaining) <= 0.07:
                return None, evidence
            if distance < 0.05 or distance > 4.0:
                return "landmark_outside_navigation_range", evidence
            travel = local[:2] / distance * np.clip(remaining, -0.25, 0.25)
            self.check_waypoint(base + yaw_matrix(yaw) @ np.r_[travel, 0.0], dimensions=2)
            cameras = self.navigation_observe()["cameras"]
            if reason := corridor_status(cameras, base, yaw, travel):
                return reason, {**evidence, "navigation_sensor_frames": sorted(cameras)}
            heading = np.clip(atan2(local[1], local[0]), -0.20, 0.20) if remaining > 0 else 0.0
            self._held_verified = False
            moved = self.move_base({"forward_m": travel[0], "lateral_m": travel[1], "yaw_rad": heading}, limit)
            if self.payload is not None and self._track_payload() is None:
                return "payload_unverified_after_navigation", {}
            if not moved:
                next_base, _ = self.base_pose()
                return "navigation_motion_unverified", {"base_position_m": next_base.tolist(), "frame": "world"}
            attempts += 1
        return "navigation_segment_budget", evidence

    def _grasp(self, arm, target, point, limit):
        if self.payload is not None and not self._clear_failed_payload():
            return "gripper_may_already_hold_payload", {}
        patch = TrackedObject.capture(self._cameras(), target, point)
        if patch is None:
            return "target_patch_unavailable", {}
        above = point + [0, 0, 0.12]
        if not self._grip(arm, self.open_width(arm), limit):
            return "gripper_open_unverified", {}
        opened = self.grip_width(arm)
        if not (self._move(arm, above, limit) and self._move(arm, point, limit, contact=True)):
            return "grasp_approach_unverified", {}
        if self._miss_grasp:
            self._miss_grasp = False
            # Skip close, then observe the actual empty open gripper after withdrawing.
            if self._move(arm, above, limit):
                observed = patch.measure(self._cameras(), point)
                if observed is not None and np.linalg.norm(observed - point) <= 0.04:
                    self._empty_verified_arm = arm
            return "forced_grasp_miss", {"measured_gripper_width_m": self.grip_width(arm)}
        self._grip(arm, 0.0, limit)  # A successful hold can stop short of requested closure.
        width = self.grip_width(arm)
        if not 0.006 < width < opened - 0.009:
            if self._grip(arm, self.open_width(arm), limit):
                self._move(arm, above, limit)
            return "grasp_unverified", {"measured_gripper_width_m": width}
        self.payload = Payload(target["ref"], arm, patch, point, point - self.end_effector(arm), width)
        if not self._move(arm, above, limit):
            return "payload_state_unverified_after_lift", {"measured_gripper_width_m": self.grip_width(arm)}
        if not self._aperture_supports(self.payload):
            return "payload_state_unverified_after_lift", {"measured_gripper_width_m": self.grip_width(arm)}
        measured = patch.measure(self._cameras(), above)
        if measured is None or measured[2] - point[2] < 0.065 or np.linalg.norm(measured - above) > 0.065:
            return "payload_state_unverified_after_lift", {"measured_gripper_width_m": self.grip_width(arm)}
        width = self.grip_width(arm)
        self.payload = Payload(target["ref"], arm, patch, point, measured - self.end_effector(arm), width)
        self._held_verified = True
        return None, {"observed_lift_m": float(measured[2] - point[2]), "measured_gripper_width_m": width}

    def _place(self, arm, target, point, relation, limit):
        payload = self.payload
        if payload is None or payload.arm != arm or self._track_payload() is None:
            return "payload_unverified", {}
        if relation not in {"on", "in", "next_to"}:
            raise ValueError("Unknown placement relation")
        destination = point.copy()
        opening = None
        if relation == "in":
            opening = visible_opening(self._cameras(), target)
            if opening is None:
                return "destination_opening_unobserved", {}
            low, high = opening
            destination = np.r_[(low[:2] + high[:2]) / 2, high[2] + 0.035]
        elif relation == "next_to":
            # Continue from the near side of the destination, using measured base position.
            lateral = (self.base_pose()[0] - point)[:2]
            if np.linalg.norm(lateral) <= 0.03:
                return "adjacent_placement_direction_unobserved", {}
            destination[:2] += lateral / np.linalg.norm(lateral) * 0.12
        release = destination + [0, 0, 0.035] - payload.offset
        above = release + [0, 0, 0.13]
        if not (self._move(arm, above, limit) and self._move(arm, release, limit)):
            self._held_verified = False
            return "placement_approach_unverified", {}
        if not self._grip(arm, self.open_width(arm), limit):
            self._held_verified = False
            return "release_unverified", {}
        self.payload = None
        self._held_verified = False
        self._move(arm, above, limit)
        predicted = destination + [0, 0, 0.035]
        if opening is not None:
            predicted[2] = (low[2] + high[2]) / 2
        measured = payload.patch.measure(self._cameras(), predicted)
        if measured is None or np.linalg.norm(measured - self.end_effector(arm) - payload.offset) < 0.06:
            return "release_position_unobserved", {}
        self._empty_verified_arm = arm
        evidence = {"observed_released_position_m": measured.tolist(), "frame": "world"}
        error = np.abs(measured - destination)
        inside = (
            np.all(measured >= low + [0.025, 0.025, -0.025]) and np.all(measured <= high - [0.025, 0.025, 0.02])
            if opening is not None
            else np.linalg.norm(error[:2]) <= 0.07 and -0.025 <= measured[2] - point[2] <= 0.12
        )
        if not inside:
            return "placement_relation_unverified", evidence
        self.relations = {payload.reference: {"relations": {relation: {target["ref"]: True}}}}
        return None, evidence

    @staticmethod
    def _fixture_path(point, direction, distance, mechanism, pivot):
        if mechanism == "hinge":
            radial = point - pivot
            radius = np.linalg.norm(radial[:2])
            tangent = np.array([-radial[1], radial[0], 0])
            signed = float(tangent @ direction)
            if not 0.08 <= radius <= 0.90 or abs(signed) < 0.25 * radius:
                raise ValueError("A hinge requires an observed radius and tangent direction")
            angle = np.copysign(min(distance / radius, 1.05), signed)
            return [pivot + yaw_matrix(turn) @ radial for turn in np.linspace(0, angle, 7)[1:]]
        return [point + delta * direction for delta in np.linspace(0, distance, 5)[1:]]

    def _fixture_standoff(self, point):
        horizontal = self.base_pose()[0][:2] - point[:2]
        distance = np.linalg.norm(horizontal)
        return np.r_[horizontal / distance * 0.08, 0.0] if distance >= 0.06 else None

    def _fixture_measurement(self, arm, patch, before, goal, mechanism, limit):
        if mechanism == "button":
            measured = patch.measure(self._cameras(), goal, search=9)
            self._move(arm, before, limit)
            return measured, None
        if not self._grip(arm, self.open_width(arm), limit):
            return None, "fixture_release_unverified"
        standoff = self._fixture_standoff(goal)
        if standoff is not None:
            self._move(arm, goal + standoff, limit)
        return patch.measure(self._cameras(), goal), None

    def _actuate(self, arm, target, point, args, limit):
        if self.payload is not None:
            return "gripper_may_already_hold_payload", {}
        patch = TrackedPatch.capture(self._cameras(), target)
        if patch is None:
            return "fixture_patch_unavailable", {}
        operation, mechanism = args["operation"], args["mechanism"]
        direction, distance = finite_vector(args["direction"], 3), float(args["distance_m"])
        norm = np.linalg.norm(direction)
        if (
            mechanism not in {"slider", "hinge", "button"}
            or operation not in {"open", "close", "press"}
            or (mechanism == "button") != (operation == "press")
            or norm < 1e-6
            or not 0 < distance <= 0.35
        ):
            raise ValueError("Unsupported fixture motion")
        direction /= norm
        pivot = self._position(args["pivot"]) if mechanism == "hinge" else None
        path = self._fixture_path(point, direction, distance, mechanism, pivot)
        if mechanism == "button":
            if distance > 0.06:
                raise ValueError("Button depression exceeds the bounded travel")
            before = point - direction * 0.08
        else:
            standoff = self._fixture_standoff(point)
            if standoff is None:
                return "fixture_approach_direction_unobserved", {}
            before = point + standoff
        if not (
            self._grip(arm, 0.0 if mechanism == "button" else self.open_width(arm), limit)
            and self._move(arm, before, limit)
            and self._move(arm, point, limit, contact=True)
        ):
            return "fixture_approach_unverified", {}
        if mechanism != "button":
            opened = self.grip_width(arm)
            self._grip(arm, 0.0, limit)
            if not 0.004 < self.grip_width(arm) < opened - 0.007:
                self._grip(arm, self.open_width(arm), limit)
                return "fixture_handle_grasp_unverified", {}
        for waypoint in path:
            if not self._move(arm, waypoint, limit):
                return "fixture_motion_unverified", {}
        displacement = path[-1] - point
        measured, reason = self._fixture_measurement(arm, patch, before, path[-1], mechanism, limit)
        if reason:
            return reason, {}
        if measured is None:
            return "fixture_displacement_unobserved", {}
        attained = measured - point
        length = np.linalg.norm(displacement)
        tolerance = min(0.055, length * 0.42)
        if np.linalg.norm(attained - displacement) > tolerance:
            return "fixture_displacement_unverified", {"observed_handle_delta_m": attained.tolist()}
        # Relative motion is observed. A requested open/close label is not an absolute fixture state.
        return None, {"observed_handle_delta_m": attained.tolist(), "frame": "world"}
