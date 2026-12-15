"""Preserve the configuration and manifest contract of the legacy CLI."""

from dataclasses import asdict
from pathlib import Path

from ..core.digest import file_sha256, fingerprint
from ..core.jsonio import read_json
from ..drivers.baselines import model_settings
from ..drivers.vlm.config import ModelConfig
from ..eval.benchmarks import REVISIONS, cases_for
from ..runtime.tools.profiles import resolve
from ..runtime.verify.workspace import SafetyPolicy


def load_legacy_config(path):
    config = read_json(path)
    if not isinstance(config, dict) or config.get("suite") not in REVISIONS:
        raise ValueError("Config must name alphagym, robocasa, or behavior as its suite")
    allowed = {
        "suite",
        "simulator",
        "tools",
        "budgets",
        "policy",
        "evaluation",
        "asset_identity",
        "task_profiles",
        "safety",
    }
    if config.keys() - allowed:
        raise ValueError(f"Unknown agent config fields: {sorted(config.keys() - allowed)}")
    for key in allowed - {"suite"}:
        if key in config and not isinstance(config[key], dict):
            raise ValueError(f"{key} must be an object")
    if "safety" in config:
        if config["suite"] == "behavior" and config.get("evaluation", {}).get("native", True):
            raise ValueError(
                "Rigo safety requires the shared dispatcher, which native BEHAVIOR evaluation does not use"
            )
        SafetyPolicy(config["safety"])
    return config


def budget(config):
    defaults = {
        "max_calls": 64 if config["suite"] == "alphagym" else 300,
        "max_controls": 1600 if config["suite"] == "alphagym" else 100_000,
        "max_controls_per_call": 400,
    }
    result = {**defaults, **config.get("budgets", {})}
    if result.keys() != defaults.keys() or any(type(value) is not int or value < 1 for value in result.values()):
        raise ValueError("Budgets must use positive max_calls, max_controls and max_controls_per_call")
    return result


def build_legacy_manifest(config, split, smoke, case_ids=()):
    suite = config["suite"]
    if case_ids and (smoke or split not in {"train", "development"}):
        raise ValueError("Explicit cases require a train or development selection without --smoke")
    cases = cases_for(suite, split, smoke=smoke)
    if case_ids:
        selected = set(case_ids)
        if len(selected) != len(case_ids) or selected - {case["id"] for case in cases}:
            raise ValueError("Each --case-id must name a unique case in the selected split")
        cases = [case for case in cases if case["id"] in selected]
    manifest = {
        "version": 1,
        "suite": suite,
        "split": split,
        "smoke": smoke,
        "subset": bool(case_ids),
        "benchmark_revision": REVISIONS[suite],
        "simulator": config.get("simulator", {}),
        "asset_identity": config.get("asset_identity", {}),
        "tools": config.get("tools", {}),
        "task_profiles": config.get("task_profiles", {}),
        "policy": policy_identity(config.get("policy", {})),
        "evaluation": config.get("evaluation", {}),
        "budgets": budget(config),
        "cases": cases,
    }
    if "safety" in config:
        manifest["safety"] = config["safety"]
    return {**manifest, "protocol_sha256": fingerprint(manifest)}


def policy_identity(config):
    if config.get("kind", "model") == "model":
        config = {**config, "model": asdict(ModelConfig.parse(model_settings(config)))}
    checkpoint = config.get("checkpoint")
    if not checkpoint:
        return config
    path = Path(checkpoint).expanduser().absolute()
    if path.is_file():
        return {**config, "checkpoint": str(path), "checkpoint_sha256": file_sha256(path)}
    if not path.is_dir():
        raise ValueError(f"Missing checkpoint: {path}")
    candidates = sorted(path.rglob("adapter_model.safetensors")) + sorted(path.glob("*.safetensors"))
    if not candidates:
        raise ValueError(f"No checkpoint weights found in {path}")
    return {
        **config,
        "checkpoint": str(path),
        "checkpoint_files": {str(file.relative_to(path)): file_sha256(file) for file in dict.fromkeys(candidates)},
    }


def tool_profiles(manifest, capabilities):
    defaults = manifest["tools"]
    overrides = manifest["task_profiles"]
    tasks = tuple(dict.fromkeys(case["task_id"] for case in manifest["cases"]))
    public_tasks = set(tasks)
    if manifest["smoke"] or manifest["subset"]:
        public_tasks.update(case["task_id"] for case in cases_for(manifest["suite"], manifest["split"]))
    if overrides.keys() - public_tasks:
        raise ValueError("Task tool profiles must name a public task in the frozen population")
    profiles = {}
    for task in tasks:
        override = overrides.get(task, {})
        if not isinstance(override, dict) or "providers" in override:
            raise ValueError("Task overrides must use the run's pinned providers")
        profile = {**defaults, **override}
        profiles[task] = (profile, resolve(profile, capabilities))
    return profiles
