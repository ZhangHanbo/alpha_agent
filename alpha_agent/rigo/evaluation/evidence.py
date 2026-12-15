"""Immutable input snapshots, append-only attempt evidence and comparable success metrics."""

from collections import defaultdict
from math import sqrt
from pathlib import Path
from statistics import mean
import re
import os
import shutil
from typing import Any

from ..core.digest import file_sha256, fingerprint
from ..core.jsonio import compact_json, json_value, write_new_json
from .metrics import _total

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
                clip["path"] = str(target.relative_to(self.root))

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
        files = {str(p.relative_to(self.root)): file_sha256(p) for p in sorted(self.root.rglob("*")) if p.is_file()}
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


def verify(directory):
    """Verify the file inventory and recompute the accounting from raw attempts."""
    import json

    root = Path(directory).resolve()
    report = json.loads((root / "report.json").read_text())
    if report.get("contract") != "alpha.eval.report/v1" or report.get("digest") != fingerprint(
        {k: v for k, v in report.items() if k not in ("digest", "output")}
    ):
        raise ValueError("Report digest mismatch")
    required = {"cases.jsonl", "trials.jsonl", "events.jsonl", "experiment.json", "components.json"}
    if required - report["files"].keys():
        raise ValueError("Incomplete evidence inventory")
    for key, digest in report["files"].items():
        path = (root / key).resolve()
        if not path.is_relative_to(root) or not path.is_file() or file_sha256(path) != digest:
            raise ValueError(f"Evidence digest mismatch: {key}")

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
    if metrics != report["summary"]:
        raise ValueError("Summary differs from the trial ledger")
    return report


def compare(left, right):
    """Pair only equivalent cases. Disclose deliberate component changes separately."""
    import json

    def load(directory):
        root = Path(directory)
        result = verify(root)
        inputs = json.loads((root / "experiment.json").read_text())
        plan = inputs["resolved"]
        ids = json.loads((root / "components.json").read_text())
        cases = [json.loads(line) for line in (root / "cases.jsonl").read_text().splitlines()]
        trials = [json.loads(line) for line in (root / "trials.jsonl").read_text().splitlines()]
        _, _, outcomes = _attempts(cases, trials)
        conditions = {
            "mode": result["mode"],
            "backend": plan["backend"],
            "environment": inputs["config"]["environment"],
            "runtime": ids.get("environment"),
            "framework": ids.get("framework"),
            "cases": fingerprint(cases),
            "limits": plan.get("limits"),
            "evaluation": plan.get("evaluation"),
            "coverage": result["summary"]["coverage"],
        }
        if (root / "native/policy.json").exists():
            ids["policy"] = json.loads((root / "native/policy.json").read_text())
        conditions["population"] = plan.get("manifest_sha256", plan.get("population_sha256"))
        conditions["resets"] = fingerprint(
            [
                [_key(row), row.get("reset_digest"), row.get("control_contract")]
                for row in trials
                if row.get("role", "test") == "test"
            ]
        )
        return result, conditions, ids, outcomes

    a, ca, ia, oa = load(left)
    b, cb, ib, ob = load(right)
    changes = [key for key in ca if ca[key] != cb[key]]
    different = [key for key in sorted(ia.keys() | ib.keys()) if ia.get(key) != ib.get(key)]
    paired = not changes and a["summary"]["coverage"] == b["summary"]["coverage"] == 1
    deltas = [int(ob[k]) - int(oa[k]) for k in oa] if paired else []
    official = paired and all(r["summary"].get("official_sr") is not None for r in (a, b))
    return {
        "conditions_changed": changes,
        "components_changed": different,
        "paired_cases": len(deltas),
        "right_minus_left": mean(deltas) if deltas else None,
        "gains": deltas.count(1),
        "losses": deltas.count(-1),
        "official_comparison": official,
    }
