"""Bound the HIVE/OpenPI LIBERO action schema before handing off a native tick."""

import asyncio
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from time import monotonic
from urllib.parse import urlsplit

import numpy as np

from ....contracts import ActionEnvelope


_IMAGE_FIELDS = ("image", "wrist_image")
_MAX_HORIZON = 256
_MAX_PREFIX = 5


def _positive(value):
    try:
        return type(value) in {int, float} and isfinite(value) and value > 0
    except OverflowError:
        return False


def _numeric(value):
    array = np.asarray(value)
    if array.dtype.kind not in "fiu":
        raise ValueError("Expected a real numeric array")
    array = array.astype(float, copy=False)
    if not np.isfinite(array).all():
        raise ValueError("Expected finite numeric values")
    return array


def _vector(value, dimension):
    vector = _numeric(value)
    if vector.shape != (dimension,):
        raise ValueError(f"Expected a vector with {dimension} entries")
    return vector


@dataclass(frozen=True)
class LiberoActionLimits:
    """Calibrated world bounds and per-native-tick Cartesian delta scaling.

    A supplied native force limit is an independently enforced controller
    bound, expressed in newtons. A normalized gripper output carries no
    physical force guarantee on its own.
    """

    lower_m: tuple[float, float, float]
    upper_m: tuple[float, float, float]
    translation_scale_m: tuple[float, float, float]
    control_hz: float
    max_speed_mps: float
    native_force_limit_n: float | None = None

    def __post_init__(self):
        lower = _vector(self.lower_m, 3)
        upper = _vector(self.upper_m, 3)
        scale = _vector(self.translation_scale_m, 3)
        if not (lower < upper).all() or not (scale > 0).all() or (
            not _positive(self.control_hz) or not _positive(self.max_speed_mps)
        ):
            raise ValueError("Invalid LIBERO position, scale, or speed calibration")
        if self.native_force_limit_n is not None and not _positive(self.native_force_limit_n):
            raise ValueError("Native force calibration must be a positive force bound")
        for name, vector in (("lower_m", lower), ("upper_m", upper), ("translation_scale_m", scale)):
            object.__setattr__(self, name, tuple(vector.tolist()))


def wire_request(request, metadata):
    """Scope infer/cancel/close identically on HIVE peers predating Trial IDs."""
    if "trial_id" not in request:
        return request
    trial = request["trial_id"]
    skill = request.get("skill_call_id")
    if any(not isinstance(v, str) or not v.strip() or len(v) > 256 for v in (trial, skill)):
        raise ValueError("Expected valid Trial and skill identifiers")
    if metadata.get("supports_trial_id") is True:
        return request
    # Preserve episode_id for accounting. Length-bounded aliases are unambiguous
    # even when client IDs contain the separator, Unicode, or long common prefixes.
    digest = sha256(json.dumps([trial, skill], separators=(",", ":")).encode()).hexdigest()
    legacy = dict(request)
    del legacy["trial_id"]
    legacy["skill_call_id"] = f"trial:{trial[:180]}:{digest}"
    return legacy


class LocalWebsocketPolicy:
    """Speak the pinned OpenPI MsgPack handshake over a bounded loopback request."""

    def __init__(self, endpoint, *, expected_metadata=None):
        address = urlsplit(endpoint)
        if (
            address.scheme != "ws" or address.hostname not in {"127.0.0.1", "::1", "localhost"}
            or not address.port or address.username is not None or address.password is not None
            or address.path not in {"", "/"} or address.query or address.fragment
        ):
            raise ValueError("Choose an explicit loopback ws:// policy endpoint and port")
        if expected_metadata is not None and not isinstance(expected_metadata, Mapping):
            raise ValueError("Expected policy server metadata must be a mapping")
        self.endpoint = endpoint
        self._host = "127.0.0.1" if address.hostname == "localhost" else address.hostname
        self._port = address.port
        self.expected_metadata = deepcopy(dict(expected_metadata or {}))

    def infer(self, observation, *, timeout_s):
        if not _positive(timeout_s):
            raise TimeoutError("Policy deadline expired")
        try:
            from openpi_client import msgpack_numpy
            from websockets.asyncio.client import connect
        except ImportError as error:
            raise RuntimeError("Local HIVE policy needs the pinned openpi-client and websockets>=15") from error

        async def exchange():
            async with asyncio.timeout(timeout_s):
                async with connect(
                    self.endpoint, proxy=None, compression=None, max_size=262144,
                    host=self._host, port=self._port,
                    open_timeout=timeout_s, close_timeout=min(timeout_s, 0.25),
                ) as connection:
                    metadata = msgpack_numpy.unpackb(_binary(await connection.recv()))
                    if not isinstance(metadata, dict) or any(
                        key not in metadata or metadata[key] != expected
                        for key, expected in self.expected_metadata.items()
                    ):
                        raise ValueError("Policy server metadata does not match")
                    if metadata.get("diagnostic") and self.expected_metadata.get("diagnostic") is not True:
                        raise ValueError("Synthetic policy requires explicit diagnostic mode")
                    raw = metadata.get("output_mode") == "raw_chunk"
                    if raw and (
                        metadata.get("schema") != "hive.learned/v1"
                        or metadata.get("action_contract") != "libero.normalized_delta7/v1"
                        or metadata.get("control_hz") != 20
                        or metadata.get("predict_horizon") != 10
                        or type(metadata.get("execute_horizon")) is not int
                        or not 1 <= metadata["execute_horizon"] <= _MAX_PREFIX
                    ):
                        raise ValueError("Unsupported raw LIBERO policy contract")
                    payload = msgpack_numpy.packb(wire_request(observation, metadata))
                    if not isinstance(payload, bytes):
                        raise ValueError("Policy requests require binary MsgPack")
                    await connection.send(payload)
                    prediction = msgpack_numpy.unpackb(_binary(await connection.recv()))
                    if raw:
                        if not isinstance(prediction, dict) or np.shape(prediction.get("actions", ())) != (10, 7):
                            raise ValueError("Raw LIBERO prediction must contain ten controls")
                        prediction["execute_horizon"] = metadata["execute_horizon"]
                    return prediction

        return asyncio.run(exchange())


def _binary(frame):
    if not isinstance(frame, bytes):
        raise ValueError("Policy server returned an invalid binary message")
    return frame


def _input(observation, subgoal, protocol):
    if not isinstance(subgoal, str) or not subgoal.strip() or len(subgoal) > 2048:
        raise ValueError("The learned tool requires a subgoal")
    if not isinstance(observation, Mapping):
        raise ValueError("Invalid learned policy observation")
    fields: dict = {"state": _vector(observation.get("state"), 8).astype(np.float32)}
    if not np.isfinite(fields["state"]).all():
        raise ValueError("Policy state must be representable as float32")
    for name in _IMAGE_FIELDS:
        image = np.asarray(observation.get(name))
        if (
            image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3
            or not all(0 < dimension <= 1024 for dimension in image.shape[:2])
        ):
            raise ValueError("Learned policy images require bounded RGB uint8 arrays")
        fields[name] = image.copy(order="C")
    if protocol == "openpi":
        fields = {
            "observation/state": fields["state"], "observation/image": fields["image"],
            "observation/wrist_image": fields["wrist_image"],
        }
    else:
        for key in ("episode_id", "trial_id", "skill_call_id", "observation_id", "request_id"):
            if key in observation:
                value = observation[key]
                if not isinstance(value, str) or not value.strip() or len(value) > 256:
                    raise ValueError(f"Invalid learned policy {key}")
                fields[key] = value
        if "control_step" in observation:
            value = observation["control_step"]
            if type(value) is not int or not 0 <= value <= 2**63 - 1:
                raise ValueError("Invalid learned policy control step")
            fields["control_step"] = value
    return {**fields, "prompt": subgoal}


def _actions(value):
    actions = _numeric(value)
    if actions.shape == (7,):
        actions = actions[None, :]
    if (
        actions.ndim != 2 or actions.shape[1] != 7 or not 1 <= len(actions) <= _MAX_HORIZON
        or (np.abs(actions) > 1).any()
    ):
        raise ValueError("Expected a bounded chunk of normalized LIBERO 7D actions")
    return actions.copy()


def _failed(reason, *, controls=0, detail=None):
    result = {"status": "failed", "controls": controls, "reason": reason}
    if detail is not None:
        result["evidence"] = {"envelope_violation": detail}
    return result


class HivePiActuator:
    """Admit a complete normalized proposal before running a bounded prefix in simulation.

    The adapter provides fresh world-frame position and performs each native
    tick. It remains the owner of the controller guard and terminal checks.
    """

    def __init__(self, policy, limits, *, protocol="hive", max_chunk_controls=5, clock=monotonic):
        if protocol not in {"hive", "openpi"} or not isinstance(limits, LiberoActionLimits):
            raise ValueError("Choose a supported LIBERO policy protocol and calibrated limits")
        if type(max_chunk_controls) is not int or not 1 <= max_chunk_controls <= _MAX_PREFIX:
            raise ValueError("Invalid learned policy chunk control budget")
        if not callable(getattr(policy, "infer", None)):
            raise ValueError("Learned policy must expose deadline-bounded infer")
        self.policy = policy
        self.limits = limits
        self.protocol = protocol
        self.max_chunk_controls = max_chunk_controls
        self._clock = clock

    def _inside_workspace(self, positions):
        return bool(((positions >= self.limits.lower_m) & (positions <= self.limits.upper_m)).all())

    def execute(self, observation, subgoal, *, max_controls, envelope, lease, step, current_position):
        """Run zero or more admitted ticks, returning a legacy native receipt.

        `step(action, deadline)` sends one guarded command, and returns whether
        the episode ended. Callback errors propagate as ambiguous execution.
        """
        started = self._clock()
        try:
            if not isinstance(envelope, ActionEnvelope):
                envelope = ActionEnvelope.from_dict(envelope)
            deadline = lease["expires_monotonic"]
            if not _positive(deadline) or lease.get("stop_mode", "hold") != "hold":
                raise ValueError("Unsupported motion lease")
        except (TypeError, KeyError, ValueError):
            return _failed("unsupported_envelope")
        if type(max_controls) is not int or max_controls < 1:
            return _failed("control_budget")
        if envelope.abort_conditions or envelope.stop != "hold":
            return _failed("unsupported_envelope")
        if envelope.max_force_n is not None:
            force = self.limits.native_force_limit_n
            if force is None:
                return _failed("unsupported_envelope")
            if force > envelope.max_force_n:
                return _failed("envelope_abort", detail="force_limit")
        if envelope.max_duration_s is not None:
            deadline = min(deadline, started + envelope.max_duration_s)
        period = 1.0 / self.limits.control_hz
        if deadline - started < period:
            return _failed("motion_lease_expired")
        try:
            request = _input(observation, subgoal, self.protocol)
        except (TypeError, ValueError, OverflowError):
            return _failed("invalid_policy_observation")
        remaining = deadline - self._clock() - period
        if remaining <= 0:
            return _failed("motion_lease_expired")
        infer_started = self._clock()
        try:
            prediction = self.policy.infer(request, timeout_s=remaining)
            inference_s = self._clock() - infer_started
        except TimeoutError:
            return _failed("motion_lease_expired")
        except Exception:
            return _failed("policy_unavailable")
        if self._clock() + period > deadline:
            return _failed("motion_lease_expired")
        try:
            if not isinstance(prediction, Mapping):
                raise ValueError("Expected a policy result mapping")
            actions = _actions(prediction["actions"])
            prefix = prediction.get("execute_horizon", _MAX_PREFIX)
            if type(prefix) is not int or not 1 <= prefix <= _MAX_PREFIX:
                raise ValueError("Invalid execution horizon")
            if "raw_actions" in prediction and not np.array_equal(actions, _actions(prediction["raw_actions"])):
                raise ValueError("Policy server changed the requested action")
        except (TypeError, KeyError, ValueError, OverflowError):
            return _failed("envelope_abort", detail="invalid_policy_action")
        start = self._position(current_position)
        if start is None:
            return _failed("envelope_abort", detail="workspace_unverified")
        deltas = actions[:, :3] * self.limits.translation_scale_m
        speed = min(self.limits.max_speed_mps, envelope.max_speed_mps or self.limits.max_speed_mps)
        if (np.linalg.norm(deltas, axis=1) > speed * period).any():
            return _failed("envelope_abort", detail="speed_limit")
        if not self._inside_workspace(start) or not self._inside_workspace(start + deltas.cumsum(axis=0)):
            return _failed("envelope_abort", detail="workspace_limit")
        budget = min(max_controls, prefix, self.max_chunk_controls, envelope.max_controls or max_controls)
        controls = 0
        for action, delta in zip(actions[:budget], deltas[:budget], strict=True):
            position = self._position(current_position)
            if position is None or not self._inside_workspace(position) or not self._inside_workspace(position + delta):
                return _failed("envelope_abort", controls=controls, detail="workspace_unverified")
            if self._clock() + period > deadline:
                return _failed("motion_lease_expired", controls=controls)
            terminal = step(action.copy(), deadline)
            controls += 1
            if type(terminal) is not bool:
                raise RuntimeError("Native learned policy callback returned an invalid terminal state")
            if self._clock() > deadline:
                return _failed("motion_lease_expired", controls=controls)
            if terminal:
                break
        evidence = {"prediction_controls": len(actions)}
        if "skill_call_id" in observation:
            evidence.update(inference_s=inference_s, executed_controls=controls, discarded_controls=len(actions) - controls)
        return {"status": "ok", "controls": controls, "evidence": evidence}

    @staticmethod
    def _position(read):
        try:
            return _vector(read(), 3)
        except (TypeError, ValueError, OverflowError):
            return None
