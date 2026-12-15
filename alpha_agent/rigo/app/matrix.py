"""Paired Franka development trials with one independent change per arm."""

from pathlib import Path
from copy import deepcopy

from ..core.digest import fingerprint
from ..core.jsonio import write_json
from ..eval.catalog import select_cases
from ..runtime.tools.bindings import canonical_profile
from .config import local_settings, parse_config
from .harnesses import make_harness_run, harness_config
from .campaign import run_campaign
from .readiness import check_worker
from .evidence import paired_report

QWEN_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
CASES = ("relay-10005-left_to_right-nominal", "relay-10000-right_to_left-nominal")
VARIATIONS = {"A": None, "B": "harness", "C": "model", "D": "tools"}


def plan(local=None):
    values, path = local_settings(local)
    base = {
        "backend": "alphagym",
        "simulator": {
            "source_root": "${alphagym_root}",
            "source_commit": "${alphagym_source_commit}",
            "runtime_python": "${alphagym_python}",
            "allow_dirty": values.get("alphagym_allow_dirty", False),
            "env_id": "playground.franka",
            "env_task": "block_transfer",
            "env_options": {"control_mode": "cartesian"},
        },
        "runtime": {
            "mode": "bounded_auto",
            "max_calls": 64,
            "max_controls": 1600,
            "max_controls_per_call": 400,
            "max_wall_s": 900,
        },
        "recording": "turns",
        "harness": {"kind": "agentic_libero", "settings": {"max_turns": 6, "rsi": {"max_revisions_per_episode": 0}}},
        "model": {"profile": "commercial-vlm"},
        "tools": "matched-arm",
    }
    configs = {key: deepcopy(base) for key in VARIATIONS}
    configs["B"]["harness"] = {"kind": "capx", "settings": {"max_turns": 6}}
    configs["C"]["model"] = {"profile": "qwen3.5-4b"}
    configs["D"]["tools"] = canonical_profile("matched-arm")
    configs["D"]["tools"]["include"].append("plan_motion")
    cells = {}
    for key, raw in configs.items():
        config = parse_config(raw, path=path or Path.cwd() / "matrix.json", local=local).execution_dict()
        cases = select_cases(config, "development", selected=CASES)
        cases.sort(key=lambda case: CASES.index(case["id"]))
        name = config["model"]["profile"]
        profile = values.get("api_models", {}).get(name, {})
        components = {k: config[k] for k in ("harness", "tools")}
        components["tools"] = canonical_profile(components["tools"])
        components["model"] = {"profile": name, "config_sha256": fingerprint(profile)}
        components["environment"] = config["simulator"]
        components["protocol"] = {"runtime": config["runtime"], "recording": config["recording"], "cases": cases}
        digests = {k: fingerprint(v) for k, v in components.items()}
        if key != "A" and {k for k, v in digests.items() if cells["A"]["digests"][k] != v} != {VARIATIONS[key]}:
            raise ValueError(f"Unexpected component drift for {key}")
        blocker = None
        if not profile:
            blocker = f"Missing api_models.{name}"
        elif key == "C" and (
            profile.get("revision") != QWEN_REVISION
            or profile.get("transport") != "vllm"
            or profile.get("model") != "Qwen/Qwen3.5-4B"
        ):
            blocker = "C requires the pinned Qwen3.5-4B revision on a self-hosted endpoint"
        elif key != "C" and profile.get("transport", "commercial_api") not in ("codex_cli", "commercial_api"):
            blocker = "The commercial baseline requires Codex CLI or a commercial API"
        elif not profile.get("model") or not profile.get("revision"):
            blocker = f"Pin the model and revision for {name}"
        cells[key] = dict(config=config, digests=digests, changed=VARIATIONS[key], blocker=blocker)
    return dict(schema="rigo.franka/v1", partition="development", cases=cases, cells=cells)


def run_matrix(output, local=None, *, groups="ABCD", dry_run=False):
    output = Path(output)
    if not groups or len(set(groups)) != len(groups) or set(groups) - VARIATIONS.keys():
        raise ValueError("Select unique matrix groups A, B, C or D")
    frozen = plan(local)
    output.mkdir(exist_ok=False, parents=True)
    write_json(output / "plan.json", frozen)
    report = dict(groups={}, status="planned" if dry_run else "running")
    for key in groups:
        cell = frozen["cells"][key]
        directory = output / key
        status = report["groups"][key] = dict(status="preflight")
        write_json(output / "report.json", report)
        try:
            if cell["blocker"]:
                raise ValueError(cell["blocker"])
            check_worker(cell["config"])
            method = make_harness_run(cell["config"], local=local)
            config = harness_config(cell["config"])
            if dry_run:
                status.update(status="planned")
                continue
            if plan(local) != frozen:
                raise ValueError("Configuration changed after freeze")
            method.prepare(config, frozen["cases"], directory, partition="development")
            if key == "C" and method.model.identity.get("returned_model") != "Qwen/Qwen3.5-4B":
                raise ValueError("Model server did not return the pinned Qwen identity")
            status.update(status="running", identity=method.identity, preflight=deepcopy(method.model.audit))
            write_json(output / "report.json", report)
            _, code = run_campaign(config, frozen["cases"], directory, method=method)
            status.update(status="incomplete" if code else "recorded")
        except Exception as error:
            status.update(status="blocked", reason=f"{type(error).__name__}: {error}")
        finally:
            write_json(output / "report.json", report)
    if not dry_run:
        evidence = paired_report([output])
        write_json(output / "metrics.json", evidence)
        report["status"] = "incomplete"
        if not evidence["evidence_gaps"] and all(s["status"] == "recorded" for s in report["groups"].values()):
            report["status"] = "verified" if evidence["verified"] else "partial"
    write_json(output / "report.json", report)
    return report
