"""Deterministic motion admission and optional shadow risk telemetry."""

from copy import deepcopy
from math import isfinite
from ...core.validate import finite_real, real_coordinates
from ..tools.definitions import definition_for


def _vector(values, length):
    return None if isinstance(values, dict) else real_coordinates(values, length)


class SafetyPolicy:
    """Check motion admission before handing control to the native adapter."""

    def __init__(self, config=None, *, predictor=None):
        config = {} if config is None else config
        if not isinstance(config, dict) or config.keys() - {
            "version",
            "motion_enabled",
            "workspace",
            "shadow_predictor",
        }:
            raise ValueError("Safety config accepts version, motion_enabled, workspace, and shadow_predictor")
        version = config.get("version", 1)
        if type(version) is not int or version != 1:
            raise ValueError("Safety config only supports version 1")
        self.motion_enabled = config.get("motion_enabled", True)
        if type(self.motion_enabled) is not bool:
            raise ValueError("Safety motion_enabled must be Boolean")
        self.workspace = None
        if "workspace" in config:
            workspace = config["workspace"]
            if not isinstance(workspace, dict) or workspace.keys() != {"frame", "lower_m", "upper_m"}:
                raise ValueError("Safety workspace requires frame, lower_m, and upper_m")
            frame = workspace["frame"]
            lower, upper = _vector(workspace["lower_m"], 3), _vector(workspace["upper_m"], 3)
            if (
                frame not in ("world", "base")
                or lower is None
                or upper is None
                or any(not (low < high and isfinite(high - low)) for low, high in zip(lower, upper, strict=True))
            ):
                raise ValueError("Safety workspace requires a supported frame and finite, increasing bounds")
            self.workspace = (frame, lower, upper)
        if predictor is not None and not callable(predictor):
            raise ValueError("Safety predictor must be callable")
        self.shadow_predictor = config.get("shadow_predictor")
        if "shadow_predictor" in config:
            if self.shadow_predictor != "workspace_margin" or self.workspace is None:
                raise ValueError("The workspace_margin shadow predictor requires a workspace")
            if predictor is not None:
                raise ValueError("Configure one shadow predictor")
        self.predictor = predictor

    @staticmethod
    def _cartesian_target(name, args, robot):
        definition = definition_for(name)
        if definition is not None and definition.default_frame is not None:
            target_frame = args["frame"]
            position = _vector(args["position"], 3)
            if args.get("mode") == "delta":
                measured = robot.get(args["arm"], {}) if isinstance(robot, dict) else {}
                if not isinstance(measured, dict):
                    return target_frame, None
                pose = _vector(measured.get("ee_pose_wxyz"), 7)
                if position is None or pose is None or measured.get("frame", "world") != target_frame:
                    return target_frame, None
                position = tuple(delta + coordinate for delta, coordinate in zip(position, pose[:3], strict=True))
            return target_frame, position
        elif "target" in args:
            target = args["target"]
            return target["frame"], _vector(target["position"], 3)
        return None

    def _admission_reason(self, candidate):
        if not self.motion_enabled:
            return "motion_disabled"
        if candidate is None:
            return None
        frame, lower, upper = self.workspace
        target_frame, position = candidate
        if target_frame != frame or position is None:
            return "workspace_unverified"
        if any(not low <= coordinate <= high for low, coordinate, high in zip(lower, position, upper, strict=True)):
            return "outside_workspace"
        return None

    def _workspace_risk(self, candidate):
        if candidate is None:
            return None
        frame, lower, upper = self.workspace
        target_frame, position = candidate
        if target_frame != frame or position is None:
            return None
        margin = min(
            min(coordinate - low, high - coordinate) / (high - low)
            for low, coordinate, high in zip(lower, position, upper, strict=True)
        )
        return 1.0 - 2.0 * max(0.0, min(0.5, margin))

    def assess(self, name, args, observation, robot=None):
        candidate = self._cartesian_target(name, args, robot) if self.workspace is not None else None
        reason = self._admission_reason(candidate)
        result = (
            {"decision": "allow", "reason": "checks_passed"}
            if reason is None
            else {
                "decision": "deny",
                "reason": reason,
            }
        )
        if self.shadow_predictor == "workspace_margin":
            risk = self._workspace_risk(candidate)
            result["shadow"] = {"status": "unavailable"} if risk is None else {"status": "ok", "risk": risk}
        elif self.predictor is not None:
            try:
                risk = self.predictor(name, deepcopy(args), deepcopy(observation))
                if not finite_real(risk) or not 0 <= risk <= 1:
                    raise ValueError("Risk must be between zero and one")
                result["shadow"] = {"status": "ok", "risk": float(risk)}
            except Exception:
                result["shadow"] = {"status": "unavailable"}
        return result
