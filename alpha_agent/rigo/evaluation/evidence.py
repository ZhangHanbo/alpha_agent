"""Immutable input snapshots, append-only attempt evidence and comparable success metrics."""

from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import mean
import json
import re
import os
import shutil
from typing import Any

from ..core.digest import file_sha256, fingerprint
from ..core.jsonio import compact_json, json_value, write_new_json
from .metrics import _total
from .v3.reports import (
    PAIR_FIELDS,
    accounting,
    aggregate,
    historical_overhead,
    unique_history,
    summarize as trial_summary,
)

_SECRET = re.compile(r"api[_-]?key|password|secret|authorization|^token$|access_token|endpoint|base_url", re.I)


def clean(value) -> Any:
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items() if not _SECRET.search(str(k))}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return value


def _id(case):
    return str(case.get("case_id") or case.get("id") or case.get("seed"))


def _cases(plan):
    if "cases" in plan:
        return [{**case, "role": "test"} for case in plan["cases"]]
    rows = []
    for task in plan["tasks"]:
        for budget in plan["evaluation"]["budgets"]:
            for role in ("test", "debug"):
                cases = task[role + "_cases"]
                rows.extend(
                    {**case, "case_id": _id(case), "role": role, "task": task["task"], "budget": budget}
                    for case in (cases if role == "test" else cases[:budget])
                )
    return rows


def _key(row):
    return row.get("budget"), _id(row)


def _ratio(a, b):
    return a / b if b else None


def _wilson(k, n):
    if not n:
        return None
    z = 1.95996398454
    center = k + z * z / 2
    half = z * sqrt(k * (1 - k / n) + z * z / 4)
    return [max(0.0, (center - half) / (n + z * z)), min(1.0, (center + half) / (n + z * z))]


def _attempts(cases, trials):
    planned = {_key(c): c for c in cases if c.get("role", "test") == "test"}
    if len(planned) != sum(c.get("role", "test") == "test" for c in cases):
        raise ValueError("Duplicate planned case")
    attempts, results = set(), {}
    for row in trials:
        if row.get("role", "test") != "test":
            continue
        key = _key(row)
        if key not in planned:
            raise ValueError(f"Unplanned result {key}")
        attempts.add(key)
        value = row.get("success", row.get("task_success"))
        valid = row.get("completed", row.get("status") in ("completed", "timeout") and row.get("autonomous") is True)
        if valid is True and type(value) is bool:
            # Each case is counted once, at the first valid judgment. Keep every attempt in the ledger.
            results.setdefault(key, value and row.get("status") != "timeout")
    return planned, attempts, results


def summarize(cases, trials, official=None):
    planned, attempts, results = _attempts(cases, trials)
    n, done, wins = len(planned), len(results), sum(results.values())
    groups = defaultdict(list)
    for key, ok in results.items():
        case = planned[key]
        groups[case.get("task_id", case.get("task"))].append(ok)
    return dict(
        planned=n,
        attempted=len(attempts),
        completed=done,
        successful=wins,
        invalid=len(attempts) - done,
        missing=n - len(attempts),
        coverage=_ratio(done, n),
        completed_sr=_ratio(wins, done),
        completed_sr_ci95=_wilson(wins, done),
        macro_sr=mean(mean(g) for g in groups.values()) if groups else None,
        planned_success_lower_bound=_ratio(wins, n),
        official_sr=official if done == n and n else None,
        **{
            k: _total(trials, k)
            for k in (
                "online_s",
                "controls",
                "cost_usd",
                "input_tokens",
                "output_tokens",
                "recovery_attempts",
                "recovery_steps",
            )
        },
    )


def inventory(root):
    """Freeze relative paths in an experiment directory. Never read a symlink target."""
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Evidence cannot contain symbolic links")
        if path.is_file() and path != root / "report.json":
            result[str(path.relative_to(root))] = file_sha256(path)
    return result


def _research_stats(tasks, rows):
    # Keep legacy online_s/cost_usd (trial subtotals). New fields use the same
    # full accounting as Rigo, including compilation and learning between trials.
    known = all(t.get("history_status") != "unknown" for t in tasks)
    overhead_s, overhead_usd = _total(tasks, "overhead_s"), _total(tasks, "overhead_usd")
    if history := unique_history([row for row in rows if row.get("historical")]):
        rows = [*history, *(row for row in rows if not row.get("historical"))]
        overhead = [historical_overhead(history), *(t["deployment"] for t in tasks)]
        overhead_s = _total(overhead, "task_overhead_s")
        overhead_usd = _total(overhead, "task_overhead_usd")
    billing = accounting(rows, overhead_s=overhead_s, overhead_usd=overhead_usd, known=known)
    return {**billing, "experience_update_s": _total(tasks, "experience_update_s")}


class Recorder:
    def __init__(self, root, config, plan, components, emit=None):
        self.root = Path(root)
        self.emit = emit
        self.seq = 0
        self.plan = plan
        self.mode = config["evaluation"]["mode"]
        self.components = components
        self.cases = _cases(plan)
        self.root.mkdir(parents=True, exist_ok=True)
        for folder in ("native", "artifacts", "videos"):
            (self.root / folder).mkdir(exist_ok=True)
        self.write("experiment.json", {"config": config, "resolved": plan})
        self.write("components.json", components)
        self.rows("cases", self.cases)
        self.rows("events", [])

    def write(self, name, data):
        write_new_json(self.root / name, clean(json_value(data)))

    def rows(self, name, rows):
        with (self.root / f"{name}.jsonl").open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(compact_json(clean(json_value(row))) + "\n")

    def event(self, kind, data):
        self.seq += 1
        safe = clean(json_value(data))
        if kind == "policy.pinned":
            self.write("native/policy.json", safe["identity"])
        with (self.root / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(compact_json({"seq": self.seq, "type": kind, "data": safe}) + "\n")
        if self.emit:
            self.emit(kind, safe)

    def _index_videos(self, rows):
        for row in rows:
            if row.get("historical"):
                continue
            for index, clip in enumerate(row.get("videos", ())):
                if "path" not in clip:
                    continue
                source = (self.root / clip["path"]).resolve()
                if not source.is_relative_to(self.root.resolve()) or not source.is_file():
                    raise ValueError("Video must belong to this experiment")
                target = self.root / "videos" / (fingerprint([row["trial_id"], index])[:24] + source.suffix)
                try:
                    os.link(source, target)
                except OSError:
                    shutil.copyfile(source, target)
                row["videos"][index] = {**clip, "path": str(target.relative_to(self.root))}

    def finish(self, report):
        formal = self.mode == "benchmark"
        if formal:
            rows = report["trials"]
        else:
            rows = [r for task in report["tasks"] for r in task["trials"]]
            self.write("native/rigo.json", report)
            self._index_videos(rows)
        self.rows("trials", rows)
        stats = summarize(self.cases, rows, report.get("official_sr") if formal else None)
        if not formal:
            stats.update(_research_stats(report["tasks"], rows))
        files = inventory(self.root)
        result = {
            "contract": "alpha.eval.report/v1",
            "id": self.plan["id"],
            "mode": self.mode,
            "status": report.get("status", "completed" if stats["coverage"] == 1 else "incomplete"),
            "summary": stats,
            "native_summary": report.get("native_summary", report.get("summary", {})),
            "groups": report.get("groups", []),
            "pairs": report.get("pairs", []),
            "config_digest": self.plan["config_digest"],
            "files": files,
            "output": str(self.root),
        }
        result = clean(json_value(result))
        result["digest"] = fingerprint({k: v for k, v in result.items() if k != "output"})
        self.write("report.json", result)
        return result


def export(root, config, plan, report, identities, events):
    recorder = Recorder(root, config, plan, identities)
    for event in events:
        recorder.event(event["type"], event["data"])
    return recorder.finish(report)


def _verify_inventory(root, files, required):
    if not isinstance(files, dict) or required - files.keys():
        raise ValueError("Incomplete evidence inventory")
    for key, digest in files.items():
        location = root / key
        if (
            Path(key).is_absolute()
            or ".." in Path(key).parts
            or location.resolve() != location
            or not location.is_file()
            or file_sha256(location) != digest
        ):
            raise ValueError(f"Evidence digest mismatch: {key}")


def _verify_v3(plan, native, files):
    if native.get("config_digest") != plan["config_digest"] or native["id"] != plan["id"]:
        raise ValueError("Report differs from the frozen inputs")
    for task in native["tasks"]:
        rows = task["trials"]
        if plan.get("backend") == "cap":
            for row in rows:
                if row.get("historical"):
                    continue
                for clip in row.get("videos", ()):
                    if clip.get("url", clip.get("path")) not in files:
                        raise ValueError("Untracked CAP recording")
        recomputed = trial_summary(
            rows,
            task["num_test_trials"],
            overhead_s=task["overhead_s"],
            overhead_usd=task["overhead_usd"],
            overhead_calls=task["overhead_calls"],
            known=task["history_status"] != "unknown",
            complete=task["status"] == "completed" and task["history_status"] == "known",
        )
        if recomputed != task["summary"]:
            raise ValueError("Task summary differs from trial evidence")
    if any(native.get(name) != value for name, value in aggregate(plan, native["tasks"]).items()):
        raise ValueError("Budget summary differs from task evidence")


def _verify_research(root, report, resolved, trials):
    native = json.loads((root / "native/rigo.json").read_text())
    _verify_v3(resolved, native, report["files"])
    # Recorder indexes relative media paths when exporting native worker files.
    # The native and exported trial records must otherwise agree.
    rows = [r for task in native["tasks"] for r in task["trials"]]
    for row in rows:
        if row.get("historical"):
            continue
        for index, clip in enumerate(row.get("videos", ())):
            if "path" in clip:
                digest = fingerprint([row["trial_id"], index])[:24]
                name = f"videos/{digest}{Path(clip['path']).suffix}"
                if report["files"].get(clip["path"]) != report["files"].get(name) or name not in report["files"]:
                    raise ValueError("Video index differs from native media")
                clip["path"] = name
    if (
        rows != trials
        or native.get("summary", {}) != report["native_summary"]
        or any(native[key] != report[key] for key in ("groups", "pairs", "status"))
    ):
        raise ValueError("Trial ledger differs from Rigo evidence")
    return _research_stats(native["tasks"], trials)


def verify(directory):
    """Verify the file inventory and recompute the accounting from raw attempts."""
    root = Path(directory).resolve()
    report = json.loads((root / "report.json").read_text())
    if report.get("contract") not in {"alpha.eval.report/v1", "rigo.harness/v3"} or report.get("digest") != fingerprint(
        {k: v for k, v in report.items() if k not in ("digest", "output")}
    ):
        raise ValueError("Report digest mismatch")
    required = {"events.jsonl", "experiment.json"}
    if report["contract"] == "rigo.harness/v3":
        _verify_inventory(root, report.get("files"), required)
        _verify_v3(json.loads((root / "experiment.json").read_text()), report, report["files"])
        return report
    required.update(("cases.jsonl", "trials.jsonl", "components.json"))
    if report["mode"] == "research":
        required.add("native/rigo.json")
    _verify_inventory(root, report.get("files"), required)

    def read(name):
        return [json.loads(row) for row in (root / name).read_text().splitlines()]

    cases, trials = read("cases.jsonl"), read("trials.jsonl")
    experiment = json.loads((root / "experiment.json").read_text())
    resolved = experiment["resolved"]
    if (
        experiment["config"]["evaluation"]["mode"] != report["mode"]
        or resolved["config_digest"] != report["config_digest"]
        or resolved["id"] != report["id"]
        or _cases(resolved) != cases
        or resolved["components"] != json.loads((root / "components.json").read_text())
    ):
        raise ValueError("Report differs from the frozen inputs")
    formal = report["mode"] == "benchmark"
    official = None
    if formal and report["status"] != "cancelled":
        from . import benchmark

        projected = benchmark.verify(experiment["config"]["environment"], root / "native")
        if (
            clean(json_value(projected["trials"])) != trials
            or clean(json_value(projected.get("native_summary", {}))) != report["native_summary"]
        ):
            raise ValueError("Report differs from AlphaGym native evidence")
        official = projected.get("official_sr")
    metrics = summarize(cases, trials, official)
    if not formal and "total_online_s" in report["summary"]:
        metrics.update(_verify_research(root, report, resolved, trials))
    if metrics != report["summary"]:
        raise ValueError("Summary differs from the trial ledger")
    return report


_VARIABLES = frozenset({"harness", "settings", "model", "tools", "experience", "artifact"})


def _comparison_inputs(root):
    """Read only verified data. Compare effective bindings, never a run-specific digest."""
    report = verify(root)
    inputs = json.loads((root / "experiment.json").read_text())
    if report["contract"] == "rigo.harness/v3":
        plan, native = inputs, report
        mode = "research"
        rows = [r for task in native["tasks"] for r in task["trials"]]
    else:
        plan = inputs["resolved"]
        mode = report["mode"]
        native = json.loads((root / "native/rigo.json").read_text()) if mode == "research" else {}
        rows = [json.loads(line) for line in (root / "trials.jsonl").read_text().splitlines()]

    cases = _cases(plan)
    population, _, outcomes = _attempts(cases, rows)
    tests = [r for r in rows if r.get("role", "test") == "test"]
    ids = plan.get("components", {})
    origins = ids.get("origins", {})
    selected = plan.get("harness", {})
    tasks = plan.get("tasks", [])
    # Execution endpoint and controller identity are different concepts. Direct
    # and HTTP CAP runs can compare if the actual deployed environment matches.
    backend = plan["backend"]
    conditions = {
        "mode": mode,
        "backend": "cap" if backend == "studio" else backend,
        "environment": (
            [(t["environment"], t["task"], t.get("partition"), t.get("init_mode"), t.get("env_options")) for t in tasks]
            if mode == "research"
            else inputs["config"]["environment"]
        ),
        "runtime": ids.get("environment"),
        "framework": ids.get("framework"),
        "cases": fingerprint(cases),
        "limits": plan.get("limits"),
        "evaluation": plan.get("evaluation"),
        "population": plan.get("manifest_sha256", plan.get("population_sha256")),
        "resets": [(_key(row), row.get("reset_digest"), row.get("control_contract")) for row in tests],
    }
    policy = json.loads((root / "native/policy.json").read_text()) if "native/policy.json" in report["files"] else None
    components = {
        "harness": (ids.get("harness"), origins.get("harness"), selected.get("name"), selected.get("version")),
        "settings": selected.get("settings"),
        "model": (plan.get("model"), ids.get("model"), origins.get("model"), [r.get("model_digest") for r in tests]),
        "tools": (
            plan.get("tools"),
            ids.get("tools"),
            ids.get("tool_digest"),
            origins.get("tools"),
            [r.get("tool_digest") for r in tests],
        ),
        "experience": (
            plan.get("experience"),
            plan.get("library_digest"),
            [r.get("initial_experience_digest") for r in tests],
        ),
        "artifact": (policy, ids.get("policy"), [(t.get("artifact"), t.get("artifact_digest")) for t in tasks]),
    }
    missing = []
    if not population or len(outcomes) != len(population) or report["status"] != "completed":
        missing.append("incomplete")
    if mode == "research":
        if any(t.get("history_status") != "known" for t in native["tasks"]):
            missing.append("ineligible_history")
        missing.extend(key for key in PAIR_FIELDS if any(not row.get(key) for row in tests))
    return report, conditions, components, outcomes, missing


def compare(left, right, *, variables=()):
    """Disclose all component changes and pair only declared contrasts with full coverage."""
    allowed = set(variables)
    if unknown := allowed - _VARIABLES:
        raise ValueError(f"Unknown comparison variables: {sorted(unknown)}")
    a, ca, ia, oa, ma = _comparison_inputs(Path(left))
    b, cb, ib, ob, mb = _comparison_inputs(Path(right))
    changes = [key for key in ca if ca[key] != cb[key]]
    different = [key for key in sorted(ia) if ia[key] != ib[key]]
    rejected = sorted(set(different) - allowed)
    missing = sorted(set(ma + mb))
    paired = not (changes or rejected or missing) and oa.keys() == ob.keys()
    deltas = [int(ob[k]) - int(oa[k]) for k in oa] if paired else []
    official = paired and all(r["summary"].get("official_sr") is not None for r in (a, b))
    return {
        "conditions_changed": changes,
        "components_changed": different,
        "variables": sorted(allowed),
        "undeclared_changes": rejected,
        "missing_evidence": missing,
        "paired_cases": len(deltas),
        "right_minus_left": mean(deltas) if deltas else None,
        "gains": deltas.count(1),
        "losses": deltas.count(-1),
        "official_comparison": official,
    }
