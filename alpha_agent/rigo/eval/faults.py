"""Deterministic faults applied at the simulator boundary."""

from collections import Counter
from copy import deepcopy

import numpy as np

from ..contracts.faults import FAULT_FAMILIES, SENSOR_FAULTS, as_mapping, normalize_fault
from ..contracts.faults import fault_schedule_digest as fault_schedule_digest
from ..core.validate import finite_builtin
from ..runtime.decorator import BackendDecorator
from ..runtime.execution import run_bounded
from .benchmarks import cases_for


_CAUSES = {
    "depth_holes": "perception",
    "tool_timeout": "execution",
    "actuator_scale": "execution",
    "grasp_miss": "physics",
    "tracking_stall": "execution",
    "gripper_width_noise": "perception",
}
_DEFAULT_FAULTS = (
    {"kind": "depth_holes", "trigger": {"observation": 1}, "params": {"radius_px": 24}},
    {"kind": "gripper_width_noise", "trigger": {"tool": "grasp", "nth": 1}, "params": {"offset_m": -0.015}},
    {"kind": "tool_timeout", "trigger": {"tool": "grasp", "nth": 1}, "params": {}},
    {"kind": "actuator_scale", "trigger": {"tool": "ee_move", "nth": 1}, "params": {"factor": 0.5}},
    {"kind": "tracking_stall", "trigger": {"tool": "ee_move", "nth": 1}, "params": {}},
    {"kind": "grasp_miss", "trigger": {"tool": "grasp", "nth": 1}, "params": {}},
)
_MOBILE_FAULTS = frozenset({"grasp_miss", "tool_timeout", "depth_holes"})


def fault_cases_for(split, *, smoke=False, cases=None):
    """Expand each nominal AlphaGym reset into matched single-fault cases."""
    result = []
    for case in cases if cases is not None else cases_for("alphagym", split, smoke=smoke):
        if case.get("condition", "nominal") != "nominal":
            continue
        nominal = {**case, "suite": "alphagym", "faults": []}
        result.append(nominal)
        for fault in _DEFAULT_FAULTS:
            kind = fault["kind"]
            fault = deepcopy(fault)
            if kind == "gripper_width_noise":
                fault["params"]["arm"] = (
                    "left" if case.get("direction", "left_to_right") == "left_to_right" else "right"
                )
            result.append(
                {
                    **nominal,
                    "id": f"{case['id'].removesuffix('-nominal')}-{kind}",
                    "group": kind,
                    "faults": [fault],
                }
            )
    return result


class FaultAdapter(BackendDecorator):
    """Trigger frozen simulator faults on native calls or fresh observations."""

    def __init__(self, adapter, case=None, *, backend="alphagym"):
        super().__init__(adapter)
        self._backend_name = backend
        self._case = case
        self._events = []
        self._native_observation = None
        self._observation = None

    def reset(self, case=None):
        case = as_mapping(self._case if case is None else case)
        alpha = self._backend_name == "alphagym"
        if alpha and case.get("suite", "alphagym") != "alphagym":
            raise ValueError("Fault schedules require an AlphaGym simulation case")
        if case.get("task_id") in {"left_to_right", "right_to_left"}:
            case.setdefault("direction", case["task_id"])
        self._events.clear()
        self._tool_counts = Counter()
        self._observation_count = 0
        self._pending = []
        self._mobile_miss = None
        self._faults = [normalize_fault(fault) for fault in case.pop("faults", ())]
        if not alpha:
            self._validate_mobile_faults()
        if alpha and any(fault["kind"] == "grasp_miss" for fault in self._faults):
            case["condition"] = "forced_miss"
        self._native_miss = alpha and case.get("condition") == "forced_miss"
        self._miss_reported = False
        for fault in self._faults:
            tool = fault["trigger"].get("tool")
            if tool is not None and tool not in self.capabilities:
                raise ValueError(f"Fault trigger {tool!r} must name an admitted native capability")
        self._native_observation = self.backend.reset(case)
        self._observation = self._sensor_view(self._native_observation)
        return self._observation

    def _validate_mobile_faults(self):
        kinds = {fault["kind"] for fault in self._faults}
        if self._backend_name not in {"robocasa", "behavior"} or kinds - _MOBILE_FAULTS:
            raise ValueError("Unsupported frozen mobile simulator fault")
        if "grasp_miss" in kinds and "inject_grasp_miss" not in self.binding.optional:
            raise ValueError("The simulator lacks a native grasp-miss hook")

    def observe(self):
        if self._observation is None:
            self._native_observation = self.backend.observe()
            self._observation = self._sensor_view(self._native_observation)
        return self._observation

    def execute(self, name, args, *, max_controls, **options):
        self._tool_counts[name] += 1
        trigger = {"tool": name, "nth": self._tool_counts[name]}
        matched = [fault for fault in self._faults if fault["trigger"] == trigger]
        self._pending.extend(fault for fault in matched if fault["kind"] in SENSOR_FAULTS)
        self._observation = None
        for fault in matched:
            kind = fault["kind"]
            if kind in {"tool_timeout", "tracking_stall"}:
                self._record(fault, {"native_command_sent": False})
                return {"status": "failed", "controls": 0, "reason": kind}

        original = args
        for fault in matched:
            if fault["kind"] == "actuator_scale":
                args = self._scaled_move(args, fault)
        self._arm_mobile_miss(matched)
        if options:
            result = run_bounded(
                self.backend,
                self.binding.optional.get("execute_bounded"),
                name,
                args,
                max_controls=max_controls,
                check_deadline=False,
                **options,
            )
        else:
            result = self.backend.execute(name, args, max_controls=max_controls)
        if self._mobile_miss and result.get("reason") == "forced_grasp_miss":
            self._record(self._mobile_miss, {"native_miss_injected": True, "observed_trigger": trigger})
            self._mobile_miss = None
        if args is not original:
            for fault in matched:
                if fault["kind"] == "actuator_scale":
                    self._record(
                        fault,
                        {
                            "requested_position_m": list(original["position"]),
                            "effective_position_m": list(args["position"]),
                            "native_controls": result["controls"],
                        },
                    )
        if (
            self._native_miss
            and not self._miss_reported
            and name == "grasp"
            and self.score().get("forced_miss") is True
        ):
            matching_fault = next((fault for fault in self._faults if fault["kind"] == "grasp_miss"), None)
            fault = matching_fault or {"kind": "grasp_miss", "trigger": trigger, "params": {}}
            self._record(
                fault,
                {
                    "native_miss_injected": True,
                    "native_controls": result["controls"],
                    "observed_trigger": trigger,
                },
            )
            self._miss_reported = True
        return result

    def _arm_mobile_miss(self, matched):
        if self._backend_name == "alphagym":
            return
        fault = next((fault for fault in matched if fault["kind"] == "grasp_miss"), None)
        if fault and not self.binding.optional["inject_grasp_miss"]():
            raise RuntimeError("The simulator refused a frozen grasp-miss injection")
        if fault:
            self._mobile_miss = fault

    def execute_bounded(self, name, args, *, max_controls, envelope, lease):
        if lease.get("require_native_bounded") and "execute_bounded" not in self.binding.optional:
            return {"status": "failed", "controls": 0, "reason": "unsupported_envelope"}
        options = {"envelope": envelope, "lease": lease} if "execute_bounded" in self.binding.optional else {}
        return self.execute(name, args, max_controls=max_controls, **options)

    def inject_fault(self, value):
        if self._backend_name != "alphagym":
            raise ValueError("Mobile simulator faults must be frozen in the episode case")
        fault = normalize_fault(value)
        trigger = fault["trigger"]
        if "tool" in trigger:
            tool = trigger["tool"]
            if tool not in self.capabilities or trigger["nth"] <= self._tool_counts[tool]:
                raise ValueError("Fault trigger must refer to a future call to an available tool")
        elif trigger["observation"] <= self._observation_count:
            raise ValueError("Fault trigger must refer to a future observation")
        if fault["kind"] == "grasp_miss":
            inject = self.binding.optional.get("inject_grasp_miss")
            if self._native_miss or inject is None or not inject():
                raise ValueError("This episode cannot schedule an additional native grasp miss")
            self._native_miss = True
        self._faults.append(fault)
        return fault

    def evaluator_label(self, call, expectations, faults):
        from ..runtime.verify.post import evaluate_predicate

        if self._native_observation is None or call.get("phase") == "preview":
            return None
        predicates = []
        for expected in expectations:
            result = evaluate_predicate(expected, self._native_observation).result.value
            if result in {"met", "violated"}:
                predicates.append({**expected, "result": result == "met"})
        label = {"predicates": predicates}
        native = self.binding.optional.get("evaluator_truth")
        if native is not None:
            label["state"] = native()
        if predicates and not faults:
            label["next_decision"] = "execute" if all(item["result"] for item in predicates) else "recover"
        return label

    def _scaled_move(self, args, fault):
        if args.get("frame", "world") != "world":
            return args
        target = np.asarray(args["position"], dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            return args
        mode = args.get("mode", "absolute")
        if mode == "absolute":
            robot = self._native_observation.get("robot", {}).get(args["arm"], {})
            origin = np.asarray(robot.get("ee_pose_wxyz", ()), dtype=float)[:3]
        elif mode == "delta":
            origin = np.zeros(3)
        else:
            return args
        if origin.shape != (3,) or not np.isfinite(origin).all():
            return args
        effective = origin + fault["params"]["factor"] * (target - origin)
        if np.array_equal(target, effective):
            return args
        return {**args, "position": effective.tolist()}

    def _sensor_view(self, raw):
        self._observation_count += 1
        trigger = {"observation": self._observation_count}
        faults, self._pending = self._pending, []
        faults.extend(fault for fault in self._faults if fault["trigger"] == trigger)
        view = raw
        for fault in faults:
            if fault["kind"] == "depth_holes":
                view = self._depth_holes(view, fault)
            else:
                view = self._gripper_noise(view, fault)
        return view

    def _depth_holes(self, view, fault):
        cameras = view.get("cameras", {})
        params = fault["params"]
        name = params.get("camera") or next((name for name, camera in cameras.items() if "depth" in camera), None)
        camera = cameras.get(name, {})
        depth = np.asarray(camera.get("depth"))
        if depth.ndim != 2:
            return view
        height, width = depth.shape
        u, v = params.get("center_px") or (width // 2, height // 2)
        if not (0 <= u < width and 0 <= v < height):
            return view
        radius = params["radius_px"]
        column = slice(max(0, u - radius), min(width, u + radius + 1))
        row = slice(max(0, v - radius), min(height, v + radius + 1))
        patch = depth[row, column]
        removed = int(np.count_nonzero(np.isfinite(patch) & (patch > 0)))
        if removed == 0:
            return view
        modified = depth.copy()
        modified[row, column] = 0
        self._record(fault, {"camera": name, "valid_depth_pixels_removed": removed})
        return {**view, "cameras": {**cameras, name: {**camera, "depth": modified}}}

    def _gripper_noise(self, view, fault):
        arm, offset = (fault["params"][key] for key in ("arm", "offset_m"))
        robot = view.get("robot", {})
        measured = robot.get(arm, {}).get("gripper_width_m")
        if not finite_builtin(measured):
            return view
        simulated = min(0.08, max(0.0, measured + offset))
        if simulated == measured:
            return view
        self._record(fault, {"arm": arm, "true_width_m": measured, "reported_width_m": simulated})
        result = {**view, "robot": {**robot, arm: {**robot[arm], "gripper_width_m": simulated}}}
        proprio = np.asarray(view.get("proprio"))
        if proprio.shape == (16,):
            proprio = proprio.copy()
            proprio[7 if arm == "left" else 15] = simulated
            result["proprio"] = proprio
        return result

    def _record(self, fault, effect):
        kind = fault["kind"]
        self._events.append(
            {
                **deepcopy(fault),
                "family": FAULT_FAMILIES[kind],
                "cause": _CAUSES[kind],
                "effect": effect,
            }
        )

    def events_since_last_turn(self):
        events, self._events = self._events, []
        return events

    def score(self):
        return self.backend.score()

    def close(self):
        return self.backend.close()
