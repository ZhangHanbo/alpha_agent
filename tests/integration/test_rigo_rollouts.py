from contextlib import contextmanager
import json
from pathlib import Path
from random import Random
from threading import Barrier, Lock
from types import SimpleNamespace

import pytest

from alpha_agent.rigo.recording.sample_store import TraceStore
from alpha_agent.rigo.interfaces.console.replay import runs
from alpha_agent.rigo.learn.rollouts import ParallelRollouts


CASE = {"id": "train-case", "seed": 17}
SEEDS = (21, 98)


class Policy:
    model = SimpleNamespace(training=False)

    def __init__(self, *, fail_seed=None):
        self.identity = {"checkpoint": "snapshot"}
        self.samples = ["parent"]
        self.fail_seed = fail_seed

    def reset(self, seed):
        self.seed, self.generator, self.samples = seed, Random(seed), []

    def act(self, observation, tools, history):
        if self.seed == self.fail_seed:
            raise ValueError("actor failed")
        token = self.generator.randrange(100_000)
        inputs = self.store._write("inputs", ".safetensors", str(token).encode())
        sample = {"seed": self.seed, "token": token, "inputs": inputs, "images": []}
        self.samples.append(sample)
        return {"tool": "observe", "args": {}}, sample


class Session:
    def __init__(self, success, *, identity="physical-reset", barrier=None):
        self.budgets = {"calls": 2, "controls": 10, "risk": 1.0, "wall_s": 30.0}
        self.history = []
        self.finished = False
        self.success, self.identity, self.barrier = success, identity, barrier

    @property
    def observation(self):
        return {"id": f"obs-{len(self.history)}"}

    def context(self):
        return {
            "observation": self.observation,
            "tools": [],
            "budgets": self.budgets,
            **dict.fromkeys(("contract", "mode", "state", "embodiment", "belief")),
        }

    def dispatch(self, request, *, sample, policy_observation):
        call = request if isinstance(request, dict) else request.to_dict()
        self.history.append(
            {
                "observation": policy_observation,
                "call": call,
                "receipt": {"status": "ok", "observation_id": policy_observation["id"]},
                "sample": sample,
            }
        )
        if len(self.history) == 1 and self.barrier is not None:
            self.barrier.wait(timeout=5)
        self.finished = len(self.history) == 2

    def finish(self, reason, *, sample=None, policy_observation=None):
        if sample is not None:
            self.history.append(
                {"observation": policy_observation, "call": None, "receipt": {"status": "ok"}, "sample": sample}
            )
        return {
            "status": "completed",
            "score": {"success": self.success},
            "controls": len(self.history),
            "reason": reason,
            "history": self.history,
            "case_identity_sha256": self.identity,
            "tool_profile_sha256": "tools",
            "embodiment_sha256": "robot",
        }


def test_parallel_members_keep_their_rng_state_and_return_in_index_order(tmp_path):
    active = maximum = 0
    lock = Lock()
    barrier = Barrier(2)

    @contextmanager
    def host(config, case, directory, *, driver):
        nonlocal active, maximum
        assert config["recording"] == "turns" and case == CASE and driver == "grpo"
        directory.mkdir(parents=True)
        with lock:
            active += 1
            maximum = max(maximum, active)
        try:
            yield SimpleNamespace(
                session=Session("member-0000" in directory.name, barrier=barrier), save=lambda _: None
            )
        finally:
            with lock:
                active -= 1

    store = TraceStore(tmp_path / "trace")
    actor = Policy()
    outcomes = ParallelRollouts({}, workers=2, host=host)(0, CASE, actor, SEEDS, store)
    assert maximum == 2 and active == 0 and actor.samples == ["parent"]
    assert [item["seed"] for item in outcomes] == list(SEEDS)
    assert [item["score"]["success"] for item in outcomes] == [True, False]
    assert [(run["run"], run["episodes"]) for run in runs(tmp_path)] == [(".", 2)]
    for seed, item in zip(SEEDS, outcomes, strict=True):
        rng = Random(seed)
        assert [sample["token"] for sample in item["samples"]] == [rng.randrange(100_000) for _ in range(2)]
        assert [row["observation"]["id"] for row in item["history"]] == ["obs-0", "obs-1"]
        assert [attempt["status"] for attempt in item["attempts"]] == ["completed"]


def test_retry_only_infrastructure_once_with_new_episode_paths(tmp_path):
    calls = []

    @contextmanager
    def host(_config, _case, directory, *, driver):
        calls.append(directory.name)
        if directory.name.endswith("01") and "member-0000" in directory.name:
            raise RuntimeError("no worker")
        if "member-0001" in directory.name:
            raise OSError("disconnected")
        yield SimpleNamespace(session=Session(False), save=lambda _: None)

    outcomes = ParallelRollouts({}, workers=2, host=host)(
        0, CASE, Policy(), (*SEEDS, 57), TraceStore(tmp_path / "trace")
    )
    assert [item["status"] for item in outcomes] == ["completed", "infrastructure_error", "completed"]
    assert outcomes[0]["score"]["success"] is False
    assert [len(item["attempts"]) for item in outcomes] == [2, 2, 1]
    assert len(calls) == len(set(calls)) == 5
    assert outcomes[1]["score"] is None and "disconnected" in outcomes[1]["error"]

    errors = ParallelRollouts({}, host=host)(1, CASE, Policy(fail_seed=SEEDS[0]), SEEDS, TraceStore(tmp_path / "trace"))
    assert errors[0]["status"] == "policy_error" and len(errors[0]["attempts"]) == 2
    assert [attempt["status"] for attempt in errors[0]["attempts"]] == ["infrastructure_error", "policy_error"]


def test_resume_reuses_sealed_members_and_starts_interrupted_member_from_reset(tmp_path):
    started = []

    @contextmanager
    def host(_config, _case, directory, *, driver):
        started.append(directory.name)
        yield SimpleNamespace(session=Session(True), save=lambda _: None)

    origin = tmp_path / "origin"
    actor = Policy()
    original = ParallelRollouts({}, host=host)(3, CASE, actor, SEEDS, TraceStore(origin / "trace"))
    old = origin / "rollouts/group-000003/member-0001.json"
    ledger = json.loads(old.read_text())
    ledger["attempts"][0]["status"] = "running"
    ledger["outcome"] = None
    old.write_text(json.dumps(ledger))
    started.clear()

    new_store = TraceStore(tmp_path / "continuation" / "trace")
    resumed = ParallelRollouts({}, workers=2, resume_root=origin, host=host)
    outcomes = resumed(3, CASE, actor, SEEDS, new_store)
    assert started == ["group-000003-member-0001-attempt-02"]
    assert outcomes[0] == original[0] and Path(outcomes[0]["bundle_run"]) == origin
    assert [attempt["status"] for attempt in outcomes[1]["attempts"]] == ["infrastructure_error", "completed"]
    assert (new_store.root / outcomes[0]["samples"][0]["inputs"]).is_file()
    assert resumed(3, CASE, actor, SEEDS, new_store) == outcomes
    assert started == ["group-000003-member-0001-attempt-02"]

    actor.identity["checkpoint"] = "updated"
    with pytest.raises(ValueError, match="different case or actor identity"):
        resumed(3, CASE, actor, SEEDS, new_store)


def test_second_interruption_is_sealed_without_a_third_attempt(tmp_path):
    started = []

    @contextmanager
    def host(_config, _case, directory, *, driver):
        started.append(directory.name)
        if "member-0001" in directory.name:
            raise OSError("no worker")
        yield SimpleNamespace(session=Session(True), save=lambda _: None)

    origin = tmp_path / "origin"
    ParallelRollouts({}, host=host)(3, CASE, Policy(), SEEDS, TraceStore(origin / "trace"))
    member = Path("rollouts/group-000003/member-0001.json")
    ledger = json.loads((origin / member).read_text())
    ledger["attempts"][-1]["status"] = "running"
    ledger["outcome"] = None
    (origin / member).write_text(json.dumps(ledger))
    started.clear()

    continuation = tmp_path / "continuation"
    outcomes = ParallelRollouts({}, resume_root=origin, host=host)(
        3,
        CASE,
        Policy(),
        SEEDS,
        TraceStore(continuation / "trace"),
    )
    assert started == []
    assert outcomes[1]["reason"] == "interrupted_attempt"
    sealed = json.loads((continuation / member).read_text())
    assert sealed["outcome"] == outcomes[1]
    assert [attempt["status"] for attempt in sealed["attempts"]] == ["infrastructure_error"] * 2


def test_inconsistent_native_resets_cannot_feed_an_optimizer_update(tmp_path):
    @contextmanager
    def host(_config, _case, directory, *, driver):
        yield SimpleNamespace(session=Session(True, identity=directory.name), save=lambda _: None)

    outcomes = ParallelRollouts({}, host=host)(0, CASE, Policy(), SEEDS, TraceStore(tmp_path / "trace"))
    assert {item["reason"] for item in outcomes} == {"inconsistent_rollout_provenance"}
    assert all(item["status"] == "infrastructure_error" and item["score"] is None for item in outcomes)
    assert (tmp_path / "rollouts/group-000000/integrity-error.json").is_file()


def test_preflight_backend_mismatch_is_retried_without_invoking_actor(tmp_path):
    started = []

    class UnusedPolicy(Policy):
        def reset(self, seed):
            pytest.fail(f"Unexpected actor invocation for {seed}")

    @contextmanager
    def host(_config, _case, directory, *, driver):
        started.append(directory.name)
        yield SimpleNamespace(adapter=SimpleNamespace(identity={"commit": "different"}))

    store = TraceStore(tmp_path / "trace")
    expected = {"commit": "pinned"}
    outcomes = ParallelRollouts({}, expected_identity=expected, host=host)(0, CASE, UnusedPolicy(), SEEDS, store)
    assert len(started) == 4
    assert all(item["status"] == "infrastructure_error" and "training preflight" in item["error"] for item in outcomes)
    assert all(item["backend_identity_sha256"] for item in outcomes)
    spec = json.loads((tmp_path / "rollouts/group-000000/group.json").read_text())
    assert spec["expected_backend_identity"] == expected


def test_malformed_and_finish_samples_follow_actual_session_turns(tmp_path):
    class TerminatingPolicy(Policy):
        def act(self, observation, tools, history):
            _, sample = super().act(observation, tools, history)
            return (None if history else "invalid json"), sample

    class DroppingSession(Session):
        def dispatch(self, request, *, sample, policy_observation):
            super().dispatch(request, sample=None, policy_observation=policy_observation)

    @contextmanager
    def host(_config, _case, directory, *, driver):
        session = Session(True) if "member-0000" in directory.name else DroppingSession(False)
        yield SimpleNamespace(session=session, save=lambda _: None)

    outcomes = ParallelRollouts({}, host=host)(0, CASE, TerminatingPolicy(), SEEDS, TraceStore(tmp_path / "trace"))
    recorded, dropped = outcomes
    assert recorded["status"] == "completed" and recorded["reason"] == "policy_stop"
    assert len(recorded["samples"]) == len(recorded["history"]) == 2
    assert recorded["history"][0]["call"]["tool"] == "invalid_model_call"
    assert recorded["history"][1]["call"] is None
    assert dropped["status"] == "policy_error" and dropped["reason"] == "unaligned_rollout_samples"
    assert dropped["score"] is None and len(dropped["attempts"]) == 1
