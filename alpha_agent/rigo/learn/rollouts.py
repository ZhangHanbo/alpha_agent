"""Run same-reset rollout groups with independent hosted simulator episodes."""

from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
from hashlib import sha256
from pathlib import Path
import re
from threading import Lock
from time import monotonic

from ..recording.artifacts import read_json
from ..recording.bundle import json_value, wall_time, write_json
from ..recording.sample_store import TraceStore
from ..runtime.drive import ActorDriver, run_driver
from ..runtime.tools.profiles import fingerprint


_VERSION = "rigo.rollout-group/v1"
_MAX_ATTEMPTS = 2
_TRACE_PATH = re.compile(r"(?:images/[a-f0-9]{64}\.png|inputs/[a-f0-9]{64}\.safetensors)")
_PROVENANCE = (
    "case_identity_sha256",
    "tool_profile_sha256",
    "embodiment_sha256",
    "backend_identity_sha256",
    "prompt_sha256",
    "reliability_sha256",
)


class _PolicyFailure(RuntimeError):
    """An actor exception cannot be repaired by resetting the simulator."""


class _EpisodeActor:
    """Share weights and preprocessing, with a private generator and sample list."""

    def __init__(self, policy, store, lock):
        self.policy = copy(policy)
        self.policy.identity = deepcopy(policy.identity)
        self.policy.samples = []
        self.policy.store = store
        self.lock = lock

    @property
    def samples(self):
        return self.policy.samples

    def reset(self, seed):
        try:
            with self.lock:
                self.policy.reset(seed)
        except Exception as error:
            raise _PolicyFailure(f"{type(error).__name__}: {error}") from error

    def prompt(self, *args):
        with self.lock:
            return self.policy.prompt(*args)

    def act(self, observation, tools, history):
        try:
            # VisionPolicy.generate forks Torch's process-wide RNG state. A
            # model call, including preprocessing, owns it until it returns.
            with self.lock:
                return self.policy.act(observation, tools, history)
        except Exception as error:
            raise _PolicyFailure(f"{type(error).__name__}: {error}") from error


def _load_json(path):
    return read_json(path) if path.is_file() else None


def _restore_samples(outcome, source, store):
    paths = set()
    for sample in outcome["samples"]:
        paths.add(sample["inputs"])
        paths.update(image["path"] for image in sample["images"])
    for relative in sorted(paths):
        if not _TRACE_PATH.fullmatch(relative):
            raise ValueError(f"Invalid stored rollout trace path {relative!r}")
        path = Path(relative)
        data = (source / path).read_bytes()
        if sha256(data).hexdigest() != path.stem:
            raise ValueError(f"Stored rollout trace checksum failed for {relative}")
        store._write(path.parent.as_posix(), path.suffix, data)


def _reuse_outcome(outcome, source, store):
    if outcome["status"] != "completed" or source.absolute() == store.root.absolute():
        return outcome
    try:
        _restore_samples(outcome, source, store)
    except (OSError, ValueError, KeyError) as error:
        # Preserve a sealed member but prevent corrupt artifacts from authorizing an update.
        return {
            **outcome,
            "status": "infrastructure_error",
            "score": None,
            "reason": "rollout_trace_unavailable",
            "error": str(error),
        }
    return outcome


def _outcome(result, *, samples, bundle, run_root, seed, attempts):
    return json_value(
        {
            "seed": seed,
            "status": result["status"],
            "score": result.get("score"),
            "reason": result.get("reason"),
            "error": result.get("error"),
            "elapsed_s": result.get("elapsed_s"),
            "controls": result.get("controls"),
            "samples": samples,
            "attempts": attempts,
            "bundle": bundle,
            "bundle_run": str(run_root),
            "history": [
                {"observation": {"id": row["observation"].get("id")}, "call": row["call"], "receipt": row["receipt"]}
                for row in result.get("history", ())
            ],
            **{key: result.get(key) for key in _PROVENANCE},
        }
    )


def _samples_aligned(history, samples):
    recorded = [turn.get("sample") for turn in history]
    if not samples:
        return all(sample is None for sample in recorded)
    return len(recorded) == len(samples) and all(
        saved is sample for saved, sample in zip(recorded, samples, strict=True)
    )


class ParallelRollouts:
    """Collect a frozen actor's members in deterministic order with durable attempts."""

    def __init__(self, config, *, host, workers=1, resume_root=None, expected_identity=None):
        if type(workers) is not int or workers < 1:
            raise ValueError("Rollout workers must be a positive integer")
        self.config = {**deepcopy(config), "recording": "turns"}
        self.workers = workers
        self.resume_root = Path(resume_root).absolute() if resume_root is not None else None
        self.expected_identity = json_value(expected_identity)
        self.host = host
        self._actor_lock = Lock()

    def __call__(self, group_id, case, policy, member_seeds, store: TraceStore):
        group_id = f"group-{group_id:06d}" if type(group_id) is int and group_id >= 0 else group_id
        if not isinstance(group_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", group_id):
            raise ValueError("Rollout group ID must be a nonnegative integer or safe name")
        seeds = tuple(member_seeds)
        if len(seeds) < 2 or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
            raise ValueError("Rollout groups require at least two distinct nonnegative integer member seeds")
        if getattr(policy.model, "training", False):
            raise ValueError("Rollout groups require a frozen actor in evaluation mode")

        run_root = store.root.absolute().parent
        group = run_root / "rollouts" / group_id
        group.mkdir(parents=True, exist_ok=True)
        spec = json_value(
            {
                "version": _VERSION,
                "group_id": group_id,
                "case": case,
                "member_seeds": seeds,
                "configuration_sha256": fingerprint(json_value(self.config)),
                "actor": policy.identity,
                "expected_backend_identity": self.expected_identity,
            }
        )
        spec_path = group / "group.json"
        existing = _load_json(spec_path)
        if existing is not None and existing != spec:
            raise ValueError(f"Rollout group {group_id} already has a different case or actor identity")
        if existing is None:
            write_json(spec_path, spec)

        prior = None
        if self.resume_root is not None and self.resume_root != run_root:
            origin = self.resume_root / "rollouts" / group_id
            if _load_json(origin / "group.json") == spec:
                prior = origin

        with ThreadPoolExecutor(max_workers=min(self.workers, len(seeds))) as pool:
            futures = [
                pool.submit(self._member, group, prior, case, policy, seed, store, index)
                for index, seed in enumerate(seeds)
            ]
            outcomes = [future.result() for future in futures]
        # Same-reset groups must share the native realization, embodiment and
        # resolved tool profile, even when members ran on different workers.
        completed = [member for member in outcomes if member["status"] == "completed"]
        if len({tuple(member[key] for key in _PROVENANCE) for member in completed}) > 1:
            error = "Rollout workers disagree on realized reset, embodiment, or tool profile"
            write_json(group / "integrity-error.json", {"error": error})
            return [
                {
                    **member,
                    "status": "infrastructure_error",
                    "score": None,
                    "reason": "inconsistent_rollout_provenance",
                    "error": error,
                }
                for member in outcomes
            ]
        return outcomes

    def _member(self, group, prior, case, policy, seed, store, index):
        path = group / f"member-{index:04d}.json"
        source = store.root
        ledger = _load_json(path)
        if ledger is None and prior is not None:
            ledger = _load_json(prior / path.name)
            source = self.resume_root / "trace"
        attempts = list(ledger["attempts"]) if ledger is not None else []
        saved = ledger.get("outcome") if ledger is not None else None
        if saved is not None and saved["status"] != "infrastructure_error":
            saved = _reuse_outcome(saved, source, store)
            write_json(path, {"member": index, "seed": seed, "attempts": attempts, "outcome": saved})
            return saved

        run_root = store.root.absolute().parent
        if attempts and attempts[-1]["status"] == "running":
            # The process exited before it wrote a terminal ledger row. Its
            # simulator state is unknown, so only a fresh reset can retry it.
            attempts[-1] = {
                **attempts[-1],
                "status": "infrastructure_error",
                "ended": wall_time(),
                "error": "Rollout process ended before sealing its attempt",
            }
            saved = _outcome(
                {"status": "infrastructure_error", "reason": "interrupted_attempt", "error": attempts[-1]["error"]},
                samples=[],
                bundle=attempts[-1]["bundle"],
                run_root=attempts[-1]["bundle_run"],
                seed=seed,
                attempts=attempts,
            )
            write_json(path, {"member": index, "seed": seed, "attempts": attempts, "outcome": saved})

        for attempt in range(len(attempts), _MAX_ATTEMPTS):
            directory = run_root / "episodes" / f"{group.name}-member-{index:04d}-attempt-{attempt + 1:02d}"
            bundle = directory.relative_to(run_root).as_posix()
            record = {
                "attempt": attempt + 1,
                "status": "running",
                "started": wall_time(),
                "bundle": bundle,
                "bundle_run": str(run_root),
            }
            attempts.append(record)
            write_json(path, {"member": index, "seed": seed, "attempts": attempts, "outcome": None})
            result, samples = self._execute_attempt(case, policy, seed, store, directory)
            record.update(
                status=result["status"], ended=wall_time(), error=result.get("error"), reason=result.get("reason")
            )
            saved = _outcome(result, samples=samples, bundle=bundle, run_root=run_root, seed=seed, attempts=attempts)
            write_json(path, {"member": index, "seed": seed, "attempts": attempts, "outcome": saved})
            if saved["status"] != "infrastructure_error":
                break
        return saved

    def _execute_attempt(self, case, policy, seed, store, directory):
        actor = _EpisodeActor(policy, store, self._actor_lock)
        started = monotonic()
        episode, result, identity = None, None, None
        try:
            with self.host(self.config, deepcopy(case), directory, driver="grpo") as episode:
                identity = json_value(getattr(getattr(episode, "adapter", None), "identity", None))
                if self.expected_identity is not None and identity != self.expected_identity:
                    raise RuntimeError("Rollout worker identity differs from training preflight")
                result = run_driver(episode.session, ActorDriver(actor), seed=seed)
                episode.save(result)
                if result["status"] == "completed" and not _samples_aligned(result["history"], actor.samples):
                    result = {
                        **result,
                        "status": "policy_error",
                        "score": None,
                        "reason": "unaligned_rollout_samples",
                        "error": "Actor samples do not match the recorded session turns",
                    }
        except _PolicyFailure as error:
            evidence = result or getattr(episode, "result", None) or {}
            result = {
                **evidence,
                "status": "policy_error",
                "score": None,
                "reason": "actor_error",
                "error": str(error),
            }
        except Exception as error:
            evidence = result or getattr(episode, "result", None) or {}
            result = {
                **evidence,
                "status": "infrastructure_error",
                "score": None,
                "reason": "host_error",
                "error": f"{type(error).__name__}: {error}",
            }
        if identity is not None:
            result = {**result, "backend_identity_sha256": fingerprint(identity)}
        result.setdefault("elapsed_s", monotonic() - started)
        return result, actor.samples
