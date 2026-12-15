"""Loopback HIVE inference and explicitly offline adapters. No API here dispatches motion."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
import json
from math import isfinite
from os import PathLike
from pathlib import Path
from threading import Lock, Thread
from typing import Any, Self

from .contracts import (
    LIBERO_ACTION,
    ActionChunk,
    ContractError,
    GraspCandidates,
    LearnedPolicySpec,
    MissingDependencyError,
    PolicyError,
    PolicyPrediction,
    TargetPose,
)

__all__ = ["PolicyConnection", "ReplayPolicy", "connect", "diagnostic_server", "replay"]
_Metadata = str | PathLike[str] | Mapping[str, Any]


def _require(module: str):
    try:
        return import_module(module)
    except ModuleNotFoundError as exc:
        raise MissingDependencyError(
            f"Install the Alpha Agent SDK host dependencies for policy support (missing {exc.name})"
        ) from exc


def _metadata(source: _Metadata) -> dict:
    data = (
        json.loads(json.dumps(dict(source), allow_nan=False))
        if isinstance(source, Mapping)
        else json.loads(Path(source).read_text(encoding="utf-8"))
    )
    if not isinstance(data, dict) or "checkpoint_sha256" not in data:
        raise ContractError("Pin the expected checkpoint SHA-256 before connecting")
    try:
        _require("alpha_agent.rigo.runtime.tools.providers.hive_wire").check_raw_metadata(data)
    except ValueError as error:
        raise ContractError(str(error)) from error
    return data


def _id(value: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 256:
        raise ContractError("Expected a non-empty identifier of at most 256 characters")
    return value


def _stream_id(episode_id: str, skill_call_id: str, trial_id: str | None) -> dict[str, str]:
    stream = {"episode_id": _id(episode_id), "skill_call_id": _id(skill_call_id)}
    if trial_id is not None:
        stream["trial_id"] = _id(trial_id)
    return stream


def _context(
    active: dict[str, str] | None,
    observation: Mapping[str, Any],
    control_step: int,
    episode_id: str | None,
    skill_call_id: str | None,
    request_id: str | None,
    observation_id: str | None,
    trial_id: str | None,
) -> dict[str, Any]:
    if active is None:
        raise PolicyError("Open a skill before inference")
    if type(control_step) is not int or not 0 <= control_step < 2**63:
        raise ContractError("Invalid control step")
    for identifier, value in (("episode_id", episode_id), ("trial_id", trial_id), ("skill_call_id", skill_call_id)):
        if value is not None and _id(value) != active.get(identifier):
            raise ContractError(f"{identifier} does not match the open skill")
    if "trial_id" in observation and _id(observation["trial_id"]) != active.get("trial_id"):
        raise ContractError("Observation trial_id does not match the open skill")
    key = sha256(json.dumps([*active.values(), control_step]).encode()).hexdigest()
    context = {
        **active,
        "control_step": control_step,
        "request_id": _id(observation.get("request_id", key) if request_id is None else request_id),
        "observation_id": _id(observation.get("observation_id", key) if observation_id is None else observation_id),
    }
    if any(k in observation and observation[k] != v for k, v in context.items()):
        raise ContractError("Observation belongs to a different policy request")
    return context


class PolicyConnection:
    """One skill at a time. Every exchange must match independently pinned metadata."""

    def __init__(self, *, endpoint: str, metadata: _Metadata, timeout_s: float = 10):
        if type(timeout_s) not in (int, float) or not isfinite(timeout_s) or timeout_s <= 0:
            raise ContractError("Choose a positive finite timeout")
        self._expected = _metadata(metadata)
        self._timeout = timeout_s
        provider = _require("alpha_agent.rigo.runtime.tools.providers.hive_wire")
        self._wire = provider.LocalWebsocketPolicy(endpoint, expected_metadata=self._expected)
        self._stream: dict[str, str] | None = None

    def _exchange(self, command: dict | None = None) -> dict:
        try:
            metadata, reply = self._wire.exchange(command, timeout_s=self._timeout)
        except ValueError as error:
            raise ContractError(str(error)) from error
        if command is not None and (not isinstance(reply, dict) or reply.get("status") != "closed"):
            raise PolicyError("Missing policy close acknowledgement")
        return metadata

    def describe(self) -> LearnedPolicySpec:
        return LearnedPolicySpec.from_dict(self._exchange())

    def open(self, episode_id: str, skill_call_id: str, *, trial_id: str | None = None) -> None:
        stream = _stream_id(episode_id, skill_call_id, trial_id)
        if self._stream is not None and stream != self._stream:
            raise PolicyError("Close the active skill before opening another one")
        self._stream = stream

    def infer(
        self,
        observation: Mapping[str, Any],
        *,
        control_step: int,
        episode_id: str | None = None,
        trial_id: str | None = None,
        skill_call_id: str | None = None,
        request_id: str | None = None,
        observation_id: str | None = None,
    ) -> ActionChunk:
        stream = self._stream
        context = _context(
            stream, observation, control_step, episode_id, skill_call_id, request_id, observation_id, trial_id
        )
        np = _require("numpy")
        _require("hive.data.spec").LIBERO.validate_observation(dict(observation))
        request = {
            **context,
            "image": np.asarray(observation["image"]),
            "wrist_image": np.asarray(observation["wrist_image"]),
            "state": np.asarray(observation["state"], dtype=np.float32),
            "prompt": observation["prompt"],
        }
        if not np.isfinite(request["state"]).all() or not request["prompt"].strip():
            raise ContractError("Supply a finite float32 state and a non-empty prompt")
        try:
            prediction = self._wire.infer(request, timeout_s=self._timeout)
        except ValueError as error:
            raise ContractError(str(error)) from error
        if self._stream is not stream:
            raise PolicyError("Skill closed or cancelled during inference")
        return ActionChunk(actions=np.asarray(prediction["actions"]), action_contract=LIBERO_ACTION)

    def _end(self, op: str) -> None:
        if self._stream is not None:
            stream, self._stream = self._stream, None
            self._exchange({**stream, "op": op})

    def close(self) -> None:
        self._end("close")

    def cancel(self) -> None:
        self._end("cancel")

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.close()
        else:
            try:
                self.cancel()
            except Exception as error:
                exc.add_note(f"Policy cancellation failed: {type(error).__name__}")


def connect(*, endpoint: str, metadata: _Metadata, timeout_s: float = 10) -> PolicyConnection:
    """Create a loopback client. describe() checks the live server before any image is sent."""
    return PolicyConnection(endpoint=endpoint, metadata=metadata, timeout_s=timeout_s)


class ReplayPolicy:
    """Adapt a recorded specialist or generalist response via HIVE's original checks."""

    def __init__(self, policy_id: str, recorded_response: Mapping):
        adapters = _require("hive.learned_adapters")
        specs = {s.policy_id: s for s in (adapters.CONTACT, adapters.UMI_FIELD, adapters.NMX_UMI)}
        if policy_id not in specs:
            raise ContractError(f"No replay binding for {policy_id!r}")
        self._policy = adapters.replay(specs[policy_id], dict(recorded_response))
        self._stream: dict[str, str] | None = None

    def describe(self) -> LearnedPolicySpec:
        return LearnedPolicySpec.from_dict(self._policy.describe().to_dict())

    def open(self, episode_id: str, skill_call_id: str, *, trial_id: str | None = None) -> None:
        stream = _stream_id(episode_id, skill_call_id, trial_id)
        if self._stream is not None and stream != self._stream:
            raise PolicyError("Close the active skill before opening another one")
        binding = stream
        if trial_id is not None and not getattr(self._policy, "supports_trial_id", False):
            binding = _require("alpha_agent.rigo.runtime.tools.providers.hive_wire").wire_request(stream, {})
        self._policy.open(**binding)
        self._stream, self._binding = stream, binding

    def infer(
        self,
        observation: Mapping[str, Any],
        *,
        control_step: int,
        episode_id: str | None = None,
        trial_id: str | None = None,
        skill_call_id: str | None = None,
        request_id: str | None = None,
        observation_id: str | None = None,
    ) -> PolicyPrediction:
        context = _context(
            self._stream, observation, control_step, episode_id, skill_call_id, request_id, observation_id, trial_id
        )
        payload = {**observation, **context, **self._binding}
        if "trial_id" not in self._binding:
            payload.pop("trial_id", None)
        proposal = self._policy.infer(payload, **self._binding, control_step=control_step)
        kind = self.describe().output
        if kind == "GraspCandidates":
            return GraspCandidates(status=proposal.status, **vars(proposal))
        if kind == "TargetPose":
            return TargetPose.from_dict(vars(proposal))
        return ActionChunk.from_dict(vars(proposal))

    def close(self) -> None:
        self._policy.close()
        self._stream = None

    def cancel(self) -> None:
        self.close()


def replay(policy_id: str, recorded_response: Mapping) -> ReplayPolicy:
    return ReplayPolicy(policy_id, recorded_response)


@dataclass(frozen=True)
class _Diagnostic:
    endpoint: str
    metadata: dict


def _diagnostic_request(frame: bytes, codec: Any) -> dict:
    # Check the exact array representation before OpenPI constructs an ndarray.
    # A raw client must never select arbitrary dtypes or shapes in this process.
    request = _require("msgpack").unpackb(frame)
    if not isinstance(request, dict):
        raise ContractError("Expected a policy request")
    if request.get("op") in {"cancel", "close"}:
        return request
    for name in ("image", "wrist_image", "state"):
        item = request[name]
        image = name != "state"
        if (
            not isinstance(item, dict)
            or item.get(b"__ndarray__") is not True
            or item.get(b"shape") != ([256, 256, 3] if image else [8])
            or item.get(b"dtype") not in (("|u1",) if image else ("<f4", ">f4"))
            or not isinstance(item.get(b"data"), bytes)
            or len(item[b"data"]) != (256 * 256 * 3 if image else 32)
        ):
            raise ContractError(f"Invalid {name} array")
        request[name] = codec.unpack_array(item)
    return request


@contextmanager
def diagnostic_server(*, port: int = 0, metadata: str | PathLike[str] | None = None) -> Iterator[_Diagnostic]:
    """Start a loopback-only synthetic policy and stop it on context exit."""
    np = _require("numpy")
    serving = _require("hive.serving")
    codec = _require("openpi_client.msgpack_numpy")
    server = _require("websockets.sync.server")
    spec = _require("hive.learned").LearnedPolicySpec(
        "diagnostic.open_gripper",
        "synthetic/v1",
        sha256(Path(__file__).read_bytes()).hexdigest(),
        "openpi.libero.rgb256.state8/v1",
        ("simulation_diagnostic_only",),
        ("image", "wrist_image", "state"),
        ("prompt",),
        "ActionChunk",
        LIBERO_ACTION,
        "normalized world OSC delta + gripper",
        20,
        10,
        5,
        5,
    )

    class OpenGripper:
        def infer(self, observation):
            actions = np.zeros((10, 7), dtype=np.float32)
            actions[:, 6] = -1
            return {"actions": actions}

    router = serving.RawLiberoRequests(spec, serving.LiberoPredictor(OpenGripper()))
    handshake = serving.handshake(spec, True)
    lock = Lock()

    def handler(socket):
        socket.send(codec.packb(handshake))
        for frame in socket:
            if not isinstance(frame, bytes):
                socket.close(1003, "Expected binary MsgPack")
                return
            try:
                request = _diagnostic_request(frame, codec)
                with lock:
                    response = router.infer(request)
            except (ValueError, KeyError, TypeError, AttributeError):
                socket.close(1007, "Invalid policy request")
                return
            socket.send(codec.packb(response))

    with server.serve(handler, "127.0.0.1", port, compression=None, max_size=1024 * 1024, origins=[None]) as listener:
        address = f"ws://127.0.0.1:{listener.socket.getsockname()[1]}"
        thread = Thread(target=listener.serve_forever, name="hive-diagnostic", daemon=True)
        thread.start()
        try:
            if metadata is not None:
                with Path(metadata).open("x", encoding="utf-8") as stream:
                    json.dump(handshake, stream, indent=2)
            yield _Diagnostic(address, handshake)
        finally:
            listener.shutdown()
            thread.join(timeout=2)


def _main() -> None:
    import argparse
    from threading import Event

    parser = argparse.ArgumentParser(description="Start a synthetic HIVE test endpoint on loopback")
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    with diagnostic_server(port=args.port, metadata=args.metadata) as service:
        print(service.endpoint, flush=True)
        try:
            Event().wait()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    _main()
