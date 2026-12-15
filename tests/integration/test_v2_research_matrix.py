"""Auditable offline v2 research schedule. Set RIGO_V12_RESEARCH_OUTPUT to keep the JSON."""

from hashlib import sha256
import json
import os
from pathlib import Path
import platform

import pytest

from alpha_agent.rigo.core.digest import fingerprint
from alpha_agent.rigo.evaluation import run_development, run_experiment
from alpha_agent.rigo.evaluation.reports import billing_for
from tests.integration.test_v2_evaluation_adapters import Backend, Model, ports


class _Scene(Backend):
    """One deterministic target shared by the existing program and direct-call doubles."""

    def call(self, name, args, *, observation_id):
        reply = super().call(name, args, observation_id=observation_id)
        self.success = args["target"] == 1
        reply["receipt"] = {
            "status": "ok" if self.success else "failed",
            "verification": {"effect_id": "reach-target", "verdict": "met" if self.success else "violated"},
        }
        return reply

    def run_policy(self, artifact, *, on_start):
        return {**super().run_policy(artifact, on_start=on_start), "tool_calls": 1}


class _Replay(Model):
    def complete(self, messages, *, tools=None):
        reply = super().complete(messages, tools=tools)
        assert "task_success" not in self.history[-1] and "native_score" not in self.history[-1]
        if reply.tool_calls:
            function = reply.tool_calls[0]["function"]
            if function["name"] == "revise" and "experience_prompt" in json.loads(function["arguments"]):
                # Learn from the public receipt only. The branches should diverge on the next case.
                status = json.loads(messages[-1]["content"])["last_receipt"]["status"]
                function["arguments"] = json.dumps({"experience_prompt": f"Previous target attempt was {status}."})
        return reply


FINISH = ("finish", {})
MISS = ("move", {"target": 0})
HIT = ("move", {"target": 1})
FIRST = ("move", {"args": MISS[1], "request_id": "first", "observation_id": "0"})
RETRY = ("move", {"args": HIT[1], "request_id": "retry", "observation_id": "1"})
SEARCH = {"aspire": ["move(0)", "move(1)"], "rax": [HIT, FINISH, "def main(): move(1)\nmain()"]}
SCRIPTS = {
    "cap": ["move(1)"],
    "capx": ["move(0)", "REGENERATE\nmove(1)", "FINISH"],
    "aspire": [],
    "rax": [],
    "rax-online": [MISS, HIT, FINISH],
    "sym-ex": [],
    "rpent": [FIRST, FIRST, RETRY, ("finish", {"status": "success", "summary": "Target reached."})],
    "agentic_libero": [
        ("revise", {"skill_program": [{"tool": "move", "args": MISS[1]}]}),
        ("run_skill", {}),
        ("revise", {"skill_program": [{"tool": "move", "args": HIT[1]}]}),
        ("run_skill", {"mode": "restart"}),
        ("revise", {"experience_prompt": "$last_receipt.status"}),
        FINISH,
    ],
}


def _cases(*seeds):
    return [{"task_id": "offline-move", "seed": seed} for seed in seeds]


def _run(name, continual=False):
    config = {"cases": _cases(1, 2), "protocol": "research", "revision_limits": [0, 2], "continual": continual}
    replies = SCRIPTS[name]
    history = []
    bindings = {**ports(name), "backend_factory": _Scene, "model_factory": lambda: _Replay(replies, history)}
    evidence = {"config": config, "script": replies}
    if not replies:
        bindings["model_factory"] = lambda: None
        if name == "sym-ex":
            bindings["artifact"] = evidence["artifact"] = {"program": "move(1)", "sym_ex": {"verdict": "APPROVE"}}
        else:
            development = {"cases": _cases(51, 52, 53, 54), "episode_role": "task_debugging"}
            prepared = run_development(development, **{**ports(name, SEARCH[name]), "backend_factory": _Scene})
            evidence.update(development_config=development, development_script=SEARCH[name], prepared=prepared)
            bindings["prepared"] = json.loads(json.dumps(prepared))
    result = run_experiment(config, **bindings)
    rows = result["episodes"]
    assert result["status"] == "completed", [(r["seed"], r.get("error")) for r in rows]
    assert len(rows) == result["expected"] == 4
    assert [(r["seed"], r["revision_limit"]) for r in rows] == [(1, 0), (1, 2), (2, 2), (2, 0)]
    assert all(r["episode_role"] == "scoring" and r["task_success"] is not None for r in rows)
    assert all(r["calls"] == r["controls"] and r["revisions"] <= r["revision_limit"] for r in rows)
    assert all(g["episodes"] == g["scored"] == 2 and not g["incomplete"] for g in result["summary"])
    assert result["billing"] == billing_for([result, result])
    revisable = name in {"capx", "agentic_libero"}
    assert result["comparison"] == ("revision_budget" if revisable else "repeatability")
    assert result["paired_count"] == (1 if continual else 2), result["pairs"]
    assert (result["paired_online_delta_s"] is not None) == revisable
    assert [r["revisions"] for r in rows] == ([0, 1, 1, 0] if revisable else [0] * 4)
    assert [r["task_success"] for r in rows] == ([False, True, True, False] if revisable else [True] * 4)
    if name in SEARCH:
        source = result["task_preparation"]
        assert source["source_id"] == prepared["provenance"]["source_id"]
        assert not {r["reset_digest"] for r in rows}.intersection(source["reset_digests"])
        assert source["metrics"]["development_revisions"] == int(name == "aspire")
        assert all(r["artifact_digest"] == source["artifact_digest"] and not r["model_calls"] for r in rows)
        for group in result["summary"]:
            assert group["task_preparation_s"] == source["metrics"]["elapsed_s"]
        assert result["billing"]["cost_usd"] == source["metrics"]["cost_usd"]
    elif name == "sym-ex":
        assert result["billing"]["cost_usd"] is None
        assert all(g["preparation_status"] == "unknown" and g["online_s"] is None for g in result["summary"])
    elif name in {"rpent", "rax-online"}:
        assert all(r["calls"] == 2 and r["recoveries"][0]["status"] == "recovered" for r in rows)
        if name == "rpent":
            assert all(r["model_calls"] == 4 and r["outcome"]["native_planner"] is False for r in rows)
    elif name == "agentic_libero":
        assert all(len(r["trials"]) == 1 + r["revisions"] for r in rows)
        assert all(r["outcome"]["rsi_submissions"]["submitted"] == 3 for r in rows)
    prompts = [json.loads(p)[0]["content"] for p in history]
    if continual:
        assert result["pairs"][1]["reasons"] == ["experience_digest"]
        for limit, branch in result["branches"].items():
            first, second = [r for r in rows if str(r["revision_limit"]) == limit]
            assert branch[1]["episode_id"] == first["id"] and branch[1]["digest"] == second["experience_digest"]
            assert branch[2]["parent_digest"] == branch[1]["digest"]
        assert any("Previous target attempt was failed." in p for p in prompts)
        assert any("Previous target attempt was ok." in p for p in prompts)
    else:
        assert not result["branches"]
        assert not any("Previous target attempt was" in p for p in prompts)
    return {**evidence, "result": result}


def _semantic_digest(evidence):
    # Worker IDs, monotonic timings and run identifiers are deliberately fresh.
    fields = (
        "case",
        "revision_limit",
        "controls",
        "calls",
        "revisions",
        "status",
        "termination_reason",
        "model_calls",
        "reset_digest",
        "model_digest",
        "tool_digest",
        "protocol_digest",
        "artifact_digest",
        "experience_digest",
        "task_success",
        "program_ok",
    )
    return fingerprint([{k: row[k] for k in fields} for row in evidence["result"]["episodes"]])


def _write(path, value):
    payload = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    path.write_text(payload, encoding="utf-8")
    return sha256(path.read_bytes()).hexdigest()


@pytest.mark.cross_repo
def test_reproducible_offline_research_matrix(tmp_path):
    v2 = pytest.importorskip("cap_harness.hosted.v2")
    target = Path(os.getenv("RIGO_V12_RESEARCH_OUTPUT", tmp_path))
    target.mkdir(parents=True, exist_ok=True)
    runs = {}
    records = {}
    for name, continual in [*((name, False) for name in SCRIPTS), ("agentic_libero", True)]:
        key = name + ("-continual" if continual else "")
        evidence = _run(name, continual)
        replay = _run(name, continual)
        digest = _semantic_digest(evidence)
        assert digest == _semantic_digest(replay)
        runs[key] = {
            "semantic_sha256": digest,
            "first_sha256": _write(target / f"{key}.json", evidence),
            "replay_sha256": _write(target / f"{key}.replay.json", replay),
            "comparison": evidence["result"]["comparison"],
            "matched_pairs": evidence["result"]["paired_count"],
        }
        records[key] = evidence["result"]
    total = billing_for(list(records.values()))
    assert total["scoring_episodes"] == 36 and len(total["preparation_sources"]) == 2
    assert total["cost_usd"] is None  # No audited preparation cost on the synthetic Sym-Ex artifact.
    root = Path(__file__).resolve().parents[2]
    sources = [Path(__file__), Path(__file__).with_name("test_v2_evaluation_adapters.py")]
    sources.extend((root / "alpha_agent/rigo/evaluation").glob("*.py"))
    checksums = {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest() for p in sources}
    checksums["cap_harness/hosted/v2.py"] = sha256(Path(v2.__file__).read_bytes()).hexdigest()
    _write(
        target / "manifest.json",
        {
            "scope": "Offline v2 contract checks. Synthetic target, model responses, token costs and Sym-Ex approval. "
            "No robot, production model or task benchmark. Timings reflect test execution only.",
            "python": platform.python_version(),
            "source_sha256": checksums,
            "reproduce": "RIGO_V12_RESEARCH_OUTPUT=outputs/v12-research PYTHONPATH=.:sdk:../agentic-on-liberopro/src "
            ".venv/bin/python -m pytest -q tests/integration/test_v2_research_matrix.py",
            "first_run_billing": total,
            "runs": runs,
        },
    )
