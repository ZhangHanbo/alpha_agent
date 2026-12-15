"""Public values and structural boundaries for Rigo's paired evaluation host."""

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, is_dataclass
import hashlib
import json
import math
from typing import Any, Protocol, overload

from alpha_agent_sdk.contracts.harness import require_active_harness

from ..core.digest import fingerprint
from ..recording.bundle import PRIVATE_FIELDS


class Simulator(Protocol):
    """A private, single-reset worker. Never passed to a method."""

    reset_digest: str
    controls: int
    remaining_budget: dict

    def reset(self, case: dict) -> None: ...
    def observe(self) -> dict: ...
    def call(self, tool: str, args: dict, *, observation_id: str) -> dict: ...
    def preflight(self, artifact: dict) -> list | None: ...
    def run_policy(self, artifact: dict, *, on_start: Callable[[], None]) -> dict: ...
    def score(self) -> dict: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class Limits:
    max_revisions_per_episode: int = 2
    max_wall_s: float = 900
    max_controls: int = 1000
    max_calls: int = 64

    @classmethod
    def resolve(cls, config, limit, case):
        controls = config.get("max_controls", 1000)
        if horizon := case.get("horizon"):
            controls = min(controls, horizon)
        return cls(limit, config.get("max_wall_s", 900), controls, config.get("max_calls", 64))

    def __post_init__(self):
        if type(self.max_revisions_per_episode) is not int or self.max_revisions_per_episode < 0:
            raise ValueError("Revision limit must be a nonnegative integer")
        if any(type(v) is not int or v < 1 for v in (self.max_controls, self.max_calls)):
            raise ValueError("The control and call budgets must be positive integers")
        if type(self.max_wall_s) not in (int, float) or not math.isfinite(self.max_wall_s) or self.max_wall_s <= 0:
            raise ValueError("The online deadline must be finite and positive")


def harness_spec(harness) -> dict[str, Any]:
    spec = harness.describe()
    if isinstance(spec, Mapping):
        result = dict(spec)
    elif is_dataclass(spec) and not isinstance(spec, type):
        result = asdict(spec)
    else:
        raise ValueError("Expected a harness description object")
    if not result.get("name") or not result.get("version"):
        raise ValueError("Harness identity requires a name and version")
    require_active_harness(result["name"])
    return result


def code(artifact):
    """Identity follows executable content and entrypoint, never a submitted ID or prose."""
    if not isinstance(artifact, dict):
        raise ValueError("Expected a program or tool sequence")
    if ("program" in artifact) == ("skill_program" in artifact):
        raise ValueError("Provide one executable body")
    if "skill_program" in artifact:
        body = artifact["skill_program"]
        text = json.dumps(body, sort_keys=True, indent=2, allow_nan=False)
        return text, fingerprint({"skill_program": body})
    text = artifact["program"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty program")
    digest = hashlib.sha256(text.encode()).hexdigest()
    entry = artifact.get("entrypoint", "script")
    return text, digest if entry == "script" else fingerprint([digest, entry])


_PRIVATE = PRIVATE_FIELDS | frozenset(
    {
        "score",
        "native_score",
        "task_success",
        "reward",
        "evaluator",
        "evaluator_truth",
        "hidden",
        "operator_verification",
        "operator_goal_success",
        "private",
        "termination_reason",
        "verification_truth",
        "videos",
        "files",
        "path",
    }
)


@overload
def public(value: Mapping) -> dict: ...


@overload
def public(value: Any) -> Any: ...


def public(value: Any) -> Any:
    """Filter nested evidence before serialization, preserving camera arrays and tool verification."""
    if isinstance(value, Mapping):
        return {k: public(v) for k, v in value.items() if k not in _PRIVATE}
    if isinstance(value, list | tuple):
        return [public(v) for v in value]
    return value


class Halt(Exception):
    """A host stop is terminal across all trials and policy revisions."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason
