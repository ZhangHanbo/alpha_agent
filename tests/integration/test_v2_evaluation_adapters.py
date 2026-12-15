"""Drive v2 workflows through public episode, development, tool and model boundaries."""

from contextlib import contextmanager
import json
from types import SimpleNamespace

import pytest

from alpha_agent.rigo.evaluation import run_experiment
from alpha_agent.rigo.evaluation.adapters import make_harness, specs
from alpha_agent.rigo.evaluation.development import run_development

pytest_plugins = ["tests.integration.test_plugin_driver"]


class Backend:
    controls = 0
    control_contract = "calibrated"
    success = False

    def __init__(self, case):
        self.case = case

    def reset(self, case):
        self.reset_digest = f"scene:{case['seed']}"

    def observe(self):
        return {"observation": {"id": str(self.controls), "instruction": "Move", "cameras": ["wrist"]}}

    def call(self, name, args, *, observation_id):
        assert observation_id == str(self.controls)
        assert name == "move"
        self.controls += 1
        receipt = {"status": "ok", "verification": {"verdict": "met"}}
        return {**self.observe(), "receipt": receipt}

    def preflight(self, artifact):
        if "bad" in artifact["program"]:
            return ["incorrect signature"]
        if "sym_ex" in artifact and artifact["sym_ex"]["verdict"] != "APPROVE":
            return ["approval missing"]
        return []

    def run_policy(self, artifact, *, on_start):
        on_start()
        self.controls += 1
        self.success = "move(1)" in artifact["program"]
        return {"program_ok": True, "task_success": self.success, "stdout": "arrived" if self.success else "missed"}

    def score(self):
        return {"task_success": self.success}

    def close(self):
        pass


class Model:
    identity = {"name": "fixture"}

    def __init__(self, replies, history):
        self.replies = iter(replies)
        self.history = history

    def complete(self, messages, *, tools=None):
        self.history.append(json.dumps(messages))
        response = next(self.replies)
        text = response if isinstance(response, str) else ""
        calls = [] if text else [{"function": {"name": response[0], "arguments": json.dumps(response[1])}}]
        return SimpleNamespace(text=text, tool_calls=calls, usage={"input_tokens": 1, "cost_usd": 0.1})


class Tools:
    policy_reference = {"tools": {"move": "move(target: float)"}, "builtins": ["float"]}
    digest = "fixed"
    specs = [{"name": "move", "description": "move", "parameters": {"type": "object"}}]

    def resolve(self, name, args):
        assert name == "move"
        return name, args


def ports(name, replies=(), history=None):
    return {
        "harness_factory": lambda: make_harness(name),
        "model_factory": lambda: Model(replies, history if history is not None else []),
        "backend_factory": Backend,
        "tools": Tools(),
    }


ONE = {"cases": [{"seed": 1}], "revision_limits": [0]}


@pytest.mark.parametrize("name", ["aspire", "rax", "sym-ex", "cap", "capx"])
def test_frozen_program_runs_without_model(name):
    frozen = {"program": "move(1)"}
    if name == "sym-ex":
        frozen["sym_ex"] = {"verdict": "APPROVE"}
    result = run_experiment(ONE, **ports(name), artifact=frozen)
    (row,) = result["episodes"]
    assert row["status"] == "completed", row.get("error")
    assert row["task_success"] and row["model_calls"] == row["revisions"] == 0


def test_sym_ex_rejects_missing_or_stale_approval():
    result = run_experiment(ONE, **ports("sym-ex"), artifact={"program": "move(1)"})
    assert "APPROVE" in result["episodes"][0]["error"]
    stale = {"program": "move(1)", "sym_ex": {"verdict": "REJECT"}}
    result = run_experiment(ONE, **ports("sym-ex"), artifact=stale)
    assert not result["episodes"][0]["controls"]


def test_ca_p_uses_bound_reference_and_prior_experience():
    assert {s["id"] for s in specs()} == {
        "cap",
        "capx",
        "aspire",
        "rax",
        "sym-ex",
        "agentic_libero",
        "rpent",
        "rax-online",
    }
    history = []
    result = run_experiment(
        ONE,
        **ports("cap", ["move(1)"], history),
        experience={"example": "wrist aligned"},
    )
    (row,) = result["episodes"]
    assert row["status"] == "completed", row.get("error")
    assert row["task_success"] is True and row["model_calls"] == 1
    assert "move(target: float)" in history[0] and "wrist aligned" in history[0]


def test_capx_retains_the_scene_and_reacts_to_execution_feedback():
    history = []
    result = run_experiment(
        {"cases": [{"seed": 1}]},
        **ports("capx", ["move(0)", "REGENERATE\nbad()", "REGENERATE\nmove(1)"], history),
    )
    baseline, revised = result["episodes"]
    assert revised["status"] == "completed", revised.get("error")
    assert baseline["model_calls"] == 1 and baseline["task_success"] is False
    assert revised["revisions"] == 1 and revised["task_success"] and revised["debug_s"] > 0
    assert revised["model_calls"] == 3 and revised["controls"] == 2 and len(revised["trials"]) == 1
    assert "missed" in history[2] and "incorrect signature" in history[-1]
    assert not any("task_success" in message for message in history)


@pytest.mark.parametrize("name", ["aspire", "rax"])
def test_offline_controller_verified_with_disjoint_initializations(name):
    replies = ["move(1)"] if name == "aspire" else [("move", {}), "done", "def main(): move(1)\nmain()"]
    result = run_development({"cases": [{"seed": 51}, {"seed": 52}]}, **ports(name, replies))
    a, b = result["trials"]
    assert not a["verification"] and b["verification"]
    assert a["reset_digest"] != b["reset_digest"]
    assert result["metrics"]["model_calls"] == len(replies)
    assert result["metrics"]["cost_usd"] == pytest.approx(0.1 * len(replies))
    assert "move(1)" in result["artifact"]["program"]
    with pytest.raises(ValueError, match="independent"):
        run_development(ONE, **ports(name))
    with pytest.raises(ValueError, match="development cases"):
        run_development({"cases": [{"seed": 0, "partition": "heldout"}]}, **ports(name))


@pytest.mark.cross_repo
def test_agentic_libero_distinguishes_notes_drafts_and_launched_changes(monkeypatch):
    pytest.importorskip("cap_harness.hosted")
    from alpha_agent.rigo.evaluation import agentic

    monkeypatch.setattr(agentic, "_verify", lambda *args: True)
    actions = [
        ("move", {}),
        ("revise", {"experience_prompt": "Plan from wrist"}),
        ("revise", {"skill_program": [{"tool": "move", "args": {}}]}),
        ("run_skill", {}),
        ("finish", {}),
    ]
    result = run_experiment(
        {"cases": [{"seed": 1}], "continual": True},
        **ports("agentic_libero", actions),
    )
    a, b = result["episodes"]
    assert b["status"] == "completed", b.get("error")
    assert b["outcome"]["rsi_submissions"]["submitted"] == 2
    assert a["revisions"] == 0 and a["calls"] == 1
    assert b["revisions"] == 1 and b["calls"] == 2
    assert b["outcome"]["experience_update"]["working-notes.md"] == "Plan from wrist"


def test_native_worker_bridge_uses_existing_session_and_program_admission_barrier(monkeypatch, tmp_path):
    from alpha_agent.rigo.app import episodes
    from alpha_agent.rigo.evaluation import native
    from tests.fakes import FakeBackend, make_case

    config = {
        "backend": "alphagym",
        "simulator": {"env_id": "playground.franka", "env_task": "block_transfer"},
        "harness": {"kind": "cap"},
        "tools": "matched-arm",
        "recording": "off",
    }
    backend = FakeBackend(success_after=1)

    @contextmanager
    def worker(*args, **kwargs):
        yield backend

    monkeypatch.setattr(episodes, "open_registered_worker", worker)
    monkeypatch.setattr(native, "open_backend", worker)
    tools = native.native_tools(config)
    result = run_experiment(
        {"cases": [make_case()], "revision_limits": [0]},
        backend_factory=lambda case: native.NativeBackend(config, tools, tmp_path),
        harness_factory=lambda: make_harness("cap"),
        model_factory=lambda: None,
        tools=tools,
        artifact={"program": "ctx.call('ee_move', {'arm': 'arm', 'position': [0.1, 0, 1]})"},
    )
    (row,) = result["episodes"]
    assert row["status"] == "completed", row.get("error")
    assert row["program_ok"], row["outcome"]
    assert row["task_success"] and row["calls"] == len(backend.commands) == 1


def test_task_specific_preparation_cost_is_distinct_from_scored_revisions():
    workflows = {item["id"]: item for item in specs()}
    for name in ("aspire", "rax"):
        assert workflows[name]["target_task_debugging"] and workflows[name]["frozen_scoring"]
        assert not workflows[name]["supports_debugging"]
    result = run_development(
        {"cases": [{"seed": seed} for seed in range(51, 59)], "settings": {"max_attempts": 4}},
        **ports("aspire", ["bad()", "move(0)", "move(0)", "move(1)"]),
    )
    assert [r["preparation_revision"] for r in result["trials"]] == [None, 0, 0, 1, 1]
    metrics = result["metrics"]
    assert metrics["attempts"] == metrics["program_starts"] == metrics["controls"] == 4
    assert metrics["calls"] == 0 and metrics["elapsed_s"] > 0
    assert metrics["development_revisions"] == metrics["verifications"] == 1
    assert all(row["revisions"] == 0 for row in result["trials"])


def test_preparation_reports_failed_and_successful_repairs_to_host():
    seen = []
    options = {"cases": [{"seed": seed} for seed in range(51, 55)], "episode_role": "task_debugging"}
    with pytest.raises(ValueError, match="No aspire program"):
        run_development(
            options, **ports("aspire", ["move(0)", "bad()"]), emit=lambda event, row: seen.append((event, row))
        )
    kind, failure = seen[-1]
    assert kind == "development.completed" and failure["status"] == "failed"
    assert failure["metrics"]["program_starts"] == 1 and failure["metrics"]["development_revisions"] == 0
    assert failure["metrics"]["model_calls"] == 2
    assert failure["metrics"]["elapsed_s"] > failure["metrics"]["debug_s"] > 0
    assert failure["metrics"]["initial_generation_s"] > 0
    result = run_development(
        options,
        **ports("aspire", ["move(0)", "move(1)"]),
        emit=lambda event, row: seen.append((event, row)),
    )
    assert seen[-1][1]["metrics"] == result["metrics"]
    assert result["metrics"]["development_revisions"] == 1
    assert result["metrics"]["execution_s"] > 0 and result["metrics"]["debug_s"] > 0
    assert result["metrics"]["seeds"] == [51, 52, 53]
    assert [r["model_calls"] for r in result["trials"]] == [1, 1, 0]


def test_rax_exploration_and_single_compile_are_online_work_without_code_revisions():
    result = run_development(
        {"cases": [{"seed": seed} for seed in range(51, 54)], "episode_role": "task_debugging"},
        **ports("rax", [("move", {}), ("finish", {}), "def main(): move(1)\nmain()"]),
    )
    metrics = result["metrics"]
    assert metrics["debug_s"] == metrics["development_revisions"] == 0
    assert metrics["calls"] == metrics["attempts"] == metrics["verifications"] == 1
    assert metrics["elapsed_s"] > metrics["initial_generation_s"] > 0
    assert metrics["seeds"] == [51, 53]


def test_isolated_harness_preserves_existing_proposal_and_permission_boundary(example_worker):
    from alpha_agent.rigo.evaluation.plugins import IsolatedHarness

    local, _, package = example_worker("harness")

    class Camera(Backend):
        def observe(self):
            return {**super().observe(), "embodiment": {"cameras": ["wrist"]}}

        def call(self, name, args, *, observation_id):
            assert name == "focus_view" and args == {"camera": "wrist"}
            return super().call("move", args, observation_id=observation_id)

    result = run_experiment(
        ONE,
        backend_factory=Camera,
        model_factory=lambda: None,
        harness_factory=lambda: IsolatedHarness(
            package.spec.id,
            backend="alphagym",
            seed=1,
            local=local,
            digest=package.digest,
        ),
        tools=SimpleNamespace(specs=[{"name": "focus_view"}]),
    )
    (row,) = result["episodes"]
    assert row["status"] == "completed", row.get("error")
    assert row["revisions"] is None
    assert row["calls"] == 1 and row["outcome"]["extension"]["digest"] == package.digest


@pytest.mark.cross_repo
def test_cap_dynamic_references_validated_before_rehearsal_and_resolved_only_at_dispatch(monkeypatch):
    cap = pytest.importorskip("cap_harness.hosted.cap_backend")
    from alpha_agent.integrations.harnesses import agentic_libero

    tools = cap.CAPTools("libero-pro", "fixture")
    steps = [
        {"tool": "observation.capture", "args": {"camera": "wrist"}},
        {"tool": "sam3.segment_text", "args": {"capture_id": "$0.artifacts.0.id", "prompt": "bottle"}},
    ]
    malformed = [steps[0], {"tool": steps[1]["tool"], "args": {"capture_id": "$4.artifacts.0.id", "prompt": "bottle"}}]
    capture = "a" * 32
    executed = []

    class SequenceBackend(Backend):
        _steps = cap.CAPBackend._steps
        preflight = cap.CAPBackend.preflight
        run_policy = cap.CAPBackend.run_policy
        harness = "agentic_libero"
        observation_id = "0"
        finished = False

        def call(self, name, args, *, observation_id):
            assert observation_id == self.observation_id
            executed.append((name, args))
            return {"receipt": {"status": "ok", "verification": {"verdict": "met"}, "artifacts": [{"id": capture}]}}

    def backend(case):
        instance = SequenceBackend(case)
        instance.tools = tools
        return instance

    monkeypatch.setattr(agentic_libero, "verify_candidate", lambda *args: True)
    actions = [
        ("revise", {"skill_program": malformed}),
        ("revise", {"skill_program": steps}),
        ("run_skill", {}),
        ("finish", {}),
    ]
    options = {**ports("agentic_libero", actions), "backend_factory": backend, "tools": tools}
    (row,) = run_experiment(ONE, **options)["episodes"]
    assert row["status"] == "completed", row.get("error")
    assert row["revisions"] == 0 and row["calls"] == 2
    assert executed[1] == ("sam3.segment_text", {"capture_id": capture, "prompt": "bottle"})
    decisions = row["outcome"]["rsi_submissions"]["records"]
    assert [record["decision"] for record in decisions] == ["rejected", "activated"]


def test_rehearsal_must_use_distinct_actual_initial_state_before_dispatch():
    launched = []

    class Aliased(Backend):
        def reset(self, case):
            self.reset_digest = "identical"

        def run_policy(self, artifact, **kwargs):
            launched.append(self.case["seed"])
            return super().run_policy(artifact, **kwargs)

    bindings = {**ports("aspire", ["move(1)"]), "backend_factory": Aliased}
    with pytest.raises(ValueError, match="distinct realized reset"):
        run_development({"cases": [{"seed": 51}, {"seed": 52}]}, **bindings)
    assert launched == [51]


@pytest.mark.cross_repo
def test_agentic_public_prompt_keeps_current_artifact_ids_and_source_lineage():
    pytest.importorskip("cap_harness.hosted")
    entries = [{"id": f"capture-{n}", "kind": "capture"} for n in range(50)]
    entries.append({"id": "mask", "kind": "mask", "parents": ["capture-49"], "scene_revision": 5})

    class Indexed(Backend):
        def observe(self):
            view = super().observe()
            view["observation"].update(
                artifacts=entries,
                trial_id="current",
                scene_revision=5,
                cameras={"wrist": {"frame": "wrist"}},
            )
            return view

    history = []
    options = {**ports("agentic_libero", [("finish", {})], history), "backend_factory": Indexed}
    (row,) = run_experiment(ONE, **options)["episodes"]
    assert row["status"] == "completed", row.get("error")
    message = json.loads(history[0])[-1]
    observation = json.loads(message["content"])["observation"]
    assert observation["trial_id"] == "current" and observation["scene_revision"] == 5
    assert observation["artifacts"] == entries[-48:]


@pytest.mark.parametrize("name", ["aspire", "rax"])
def test_direct_sdk_preparation_carries_task_search_once_per_group(name):
    from alpha_agent_sdk.harness import HarnessRegistry
    from alpha_agent.rigo.evaluation.reports import report_for

    replies = ["move(1)"] if name == "aspire" else [("move", {}), ("finish", {}), "def main(): move(1)\nmain()"]
    bindings = ports(name, replies)
    registry = HarnessRegistry()
    registry.register(bindings.pop("harness_factory"))
    config = {"cases": [{"seed": 51}, {"seed": 52}]}
    events = []
    prepared = registry.develop(name, config, **bindings, emit=lambda kind, data: events.append((kind, data)))
    assert "episode_role" not in config and "id" not in config
    assert all(row["episode_role"] == "task_debugging" for row in prepared["trials"])
    assert all(event["episode_role"] == "task_debugging" for kind, event in events if kind.startswith("episode."))
    assert report_for(prepared["trials"], [0])["summary"][0]["episodes"] == 0
    bindings["model_factory"] = lambda: None
    result = registry.evaluate(
        name,
        {"cases": [{"seed": 1}, {"seed": 2}]},
        **bindings,
        prepared=json.loads(json.dumps(prepared)),
    )
    source = result["task_preparation"]
    assert source["source_id"] == prepared["trials"][0]["experiment_id"]
    assert source["episode_ids"] == [row["id"] for row in prepared["trials"]]
    assert source["artifact_digest"] == result["episodes"][0]["artifact_digest"]
    assert all(row["episode_role"] == "scoring" for row in result["episodes"])
    for group in result["summary"]:
        assert group["episodes"] == group["successes"] == 2
        assert group["preparation_status"] == "known"
        assert group["task_preparation_s"] == prepared["metrics"]["elapsed_s"]
        assert group["online_s"] == pytest.approx(group["episode_online_s"] + prepared["metrics"]["elapsed_s"] / 2)

    unlinked = registry.evaluate(name, ONE, **bindings, artifact=prepared["artifact"])
    (row,) = unlinked["summary"]
    assert row["preparation_status"] == "unknown" and row["episode_online_s"] > 0
    assert row["online_s"] is row["debug_s"] is row["cost_per_success_s"] is None


def test_generic_preparation_stays_offline_and_is_not_charged_as_target_task_search():
    from alpha_agent.rigo.evaluation import run_development

    prepared = run_development(
        {"cases": [{"task_id": "example", "seed": 1}], "episode_role": "development"},
        **ports("cap", ["move(1)"]),
    )
    assert prepared["trials"][0]["episode_role"] == "development"
    result = run_experiment({"cases": [{"task_id": "target", "seed": 1}]}, prepared=prepared, **ports("cap"))
    assert result["offline_preparation"]["metrics"] == prepared["metrics"]
    assert result["task_preparation"] is None
    assert result["summary"][0]["preparation_status"] == "none"


def test_preparation_rejects_invalid_roles_before_first_trial():
    with pytest.raises(ValueError, match="never scoring"):
        run_development({**ONE, "episode_role": "scoring"}, **ports("cap"))
    with pytest.raises(ValueError, match="requires task_debugging"):
        run_development({**ONE, "episode_role": "development"}, **ports("aspire"))


def test_reject_preparation_leak_and_accidental_substitution_before_dispatch():
    cases = [{"environment": "sim", "suite": "test", "task_id": 1, "seed": seed} for seed in [51, 52]]
    prepared = run_development({"cases": cases}, **ports("aspire", ["move(1)"]))
    scoring = {"cases": [{**cases[0], "seed": 5}]}
    bindings = {**ports("aspire"), "backend_factory": lambda case: pytest.fail("Must not open a simulator")}
    for case in cases:
        with pytest.raises(ValueError, match="disjoint"):
            run_experiment({"cases": [{**case, "id": "alias", "partition": "heldout"}]}, prepared=prepared, **bindings)
    with pytest.raises(ValueError, match="disjoint"):
        run_experiment(
            {"cases": cases, "task_preparation": {"scope": "target_task", "seeds": [51]}},
            artifact=prepared["artifact"],
            **bindings,
        )
    with pytest.raises(ValueError, match="digest"):
        run_experiment(scoring, prepared={**prepared, "artifact": {"program": "move(0)"}}, **bindings)
    with pytest.raises(ValueError, match="digest"):
        run_experiment(scoring, prepared={**prepared, "metrics": {"elapsed_s": 0}}, **bindings)
    with pytest.raises(ValueError, match="different harness"):
        run_experiment(scoring, prepared=prepared, **ports("rax"))
    with pytest.raises(ValueError, match="prepared alone"):
        run_experiment(scoring, prepared=prepared, artifact=prepared["artifact"], **bindings)


@pytest.mark.parametrize("digest", ["scene:51", "scene:52", None])
def test_new_scoring_seed_with_alias_or_unverifiable_reset_never_reaches_policy_or_judge(digest):
    prepared = run_development({"cases": [{"seed": 51}, {"seed": 52}]}, **ports("aspire", ["move(1)"]))
    closed = []

    class Aliased(Backend):
        def reset(self, case):
            self.reset_digest = digest

        def run_policy(self, artifact, **kwargs):
            pytest.fail("Reused preparation scene must never reach the scoring policy")

        def score(self):
            pytest.fail("Reused preparation scene must not be scored")

        def close(self):
            closed.append(True)

    options = {**ports("aspire"), "backend_factory": Aliased}
    report = run_experiment(ONE, **options, prepared=prepared)
    (row,) = report["episodes"]
    assert closed == [True] and row["status"] == "failed"
    assert "distinct realized reset" in row["error"] and row["task_success"] is None
    assert row["trials"][0]["reset_digest"] == digest
    assert report["summary"][0]["success_rate"] is None
