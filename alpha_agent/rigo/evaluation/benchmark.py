"""Route benchmark experiments to Alpha Gym's qualified native evaluators."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

_WORKERS = "ALPHA_GYM_BEHAVIOR_WORKERS"


def _selection(environment: dict) -> tuple[str, dict[str, str]]:
    try:
        from alpha_gym.catalog import PROTOCOLS
        from alpha_gym.evaluation import cohorts  # noqa: F401
    except ImportError as exc:
        raise ValueError("Benchmark mode requires Alpha Gym with evaluation.cohorts installed") from exc
    if not isinstance(environment, dict):
        raise ValueError("Expected a benchmark environment mapping")
    protocol = environment.get("protocol")
    if not isinstance(protocol, str) or protocol not in PROTOCOLS:
        raise ValueError("Select a supported Alpha Gym benchmark protocol")
    if environment.get("name") != PROTOCOLS[protocol]:
        raise ValueError("The environment name does not match the benchmark protocol")
    filters = {k: v for k, v in environment.items() if k not in {"name", "protocol"}}
    if filters.keys() - {"split", "suite", "perturbation", "task_set"}:
        raise ValueError("Only native cohort filters are allowed in benchmark mode")
    return protocol, filters


def plan(environment: dict) -> dict:
    """Resolve the complete native selection offline, including stable case IDs."""
    protocol, filters = _selection(environment)
    from alpha_gym.evaluation import cohorts

    return cohorts.plan(protocol, **filters)


def verify(environment: dict, output: Path) -> dict:
    """Verify the complete native evidence offline, independently of report.json."""
    protocol, filters = _selection(environment)
    from alpha_gym.evaluation import cohorts

    return cohorts.verify(protocol, filters=filters, output=output)


def _worker_provider(cases: list[dict]):
    """Resolve trusted local deployment data without recording any addresses."""
    path = os.environ.get(_WORKERS)
    if not path:
        raise ValueError(f"Set {_WORKERS} to a trusted local worker map")
    try:
        workers = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise ValueError(f"Cannot read {_WORKERS} as a JSON object") from exc
    keys = {f"{c['task_id']}/{c['split']}/{c['instance']}" for c in cases}
    if not isinstance(workers, dict) or any(
        not isinstance(workers.get(key), str) or not workers[key].strip() for key in keys
    ):
        raise ValueError(f"{_WORKERS} must map each task/split/instance to a worker endpoint")

    def provide(case: Any) -> str:
        return workers[f"{case.task_id}/{case.split}/{case.instance}"]

    return provide


def preflight(environment: dict) -> None:
    """Validate selection and local dependencies without opening a simulator."""
    try:
        resolved = plan(environment)
        from alpha_gym import preflight as check
        from alpha_gym.catalog import COMPOSE

        if resolved["protocol"] == COMPOSE:
            from alpha_gym.evaluation import qualification

            if qualification.verify()["engine"] != qualification.engine_identity():
                raise ValueError("Franka engine differs from the qualified reference")
        elif resolved["name"] == "behavior_1k":
            _worker_provider(resolved["cases"])
        else:
            # Probe each distinct native task once. The authoritative reset
            # checks still run per instance, inside the frozen evaluator.
            checked = set()
            for case in resolved["cases"]:
                if case["task_id"] not in checked:
                    check(
                        resolved["protocol"],
                        task=case["task_id"],
                        instance=case["instance"],
                        split=case["split"],
                    )
                    checked.add(case["task_id"])
    except (ImportError, OSError, RuntimeError, TypeError, KeyError) as exc:
        raise ValueError(f"Benchmark preflight failed: {exc}") from exc


class _Cancelled(BaseException):
    """Cross the native per-attempt Exception handler without consuming another case."""


class _CancellablePolicy:
    def __init__(self, policy: Any, cancelled: Callable[[], bool]):
        self.policy = policy
        self.cancelled = cancelled

    def _check(self) -> None:
        if self.cancelled():
            raise _Cancelled

    def reset(self) -> None:
        self._check()
        reset = getattr(self.policy, "reset", None)
        if reset is not None:
            reset()
        self._check()

    def __call__(self, sensors, info, spec):
        self._check()
        action = self.policy(sensors, info, spec)
        self._check()  # Discard in-flight predictions if cancellation arrived during inference.
        return action


def _matches(row: dict, index: int, case: dict) -> bool:
    if "episode_id" in case:
        return all(row.get(k) == case[k] for k in ("episode_id", "task_id", "split", "instance", "seed", "env_id"))
    if row.get("index") != index:
        return False
    return row["type"] != "start" or row.get("case") == {k: v for k, v in case.items() if k != "case_id"}


def _cancelled_prefix(path: Path, planned: dict) -> dict:
    """Read the fsynced native prefix. A start without a result has no outcome."""
    trials = []
    digest = "manifest_sha256" if "manifest_sha256" in planned else "population_sha256"
    with path.open(encoding="utf-8") as stream:
        header = json.loads(stream.readline())
        if (
            header.get("type") != "run"
            or header.get("protocol_id") != planned["protocol"]
            or header.get(digest) != planned[digest]
        ):
            raise ValueError("Interrupted native journal does not match its plan")
        for index, case in enumerate(planned["cases"]):
            start = json.loads(stream.readline())
            if start.get("type") != "start" or not _matches(start, index, case):
                raise ValueError(f"Invalid native start at case {index}")
            line = stream.readline()
            if not line:
                trials.append(
                    dict(case_id=case["case_id"], completed=False, success=None, controls=None, status="cancelled")
                )
                return {"status": "cancelled", "trials": trials, "native_summary": {}}
            result = json.loads(line)
            if (
                result.get("type") != "result"
                or not _matches(result, index, case)
                or type(result.get("success")) is not bool
            ):
                raise ValueError(f"Invalid native result at case {index}")
            trials.append(
                {
                    "case_id": case["case_id"],
                    "success": result["success"],
                    "completed": "error" not in result and (result["terminated"] or result["truncated"]),
                    "controls": result["control_steps"],
                    **{k: result[k] for k in ("error_phase", "error") if k in result},
                }
            )
    raise ValueError("Cancellation did not leave a pending native attempt")


def run(
    environment: dict,
    policy: Any,
    *,
    output: Path,
    name: str,
    version: str,
    cancelled: Callable[[], bool] | None = None,
) -> dict:
    """Keep raw native artifacts even when an attempt fails or is interrupted."""
    protocol, filters = _selection(environment)
    from alpha_gym.evaluation import cohorts

    if cancelled is not None:
        if cancelled():
            return {"status": "cancelled", "trials": [], "native_summary": {}}
        if not callable(policy):
            raise ValueError("Expected a callable benchmark policy")
        policy = _CancellablePolicy(policy, cancelled)
    provider = None
    if environment["name"] == "behavior_1k":
        provider = _worker_provider(plan(environment)["cases"])
    try:
        return cohorts.evaluate(
            protocol,
            filters=filters,
            policy=policy,
            policy_name=name,
            policy_version=version,
            output=output,
            endpoint_provider=provider,
        )
    except _Cancelled:
        return _cancelled_prefix(output / "results.jsonl", cohorts.plan(protocol, **filters))
