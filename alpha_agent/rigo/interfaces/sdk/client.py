"""Adapt portable configurations to Rigo's existing campaign and episode services."""

from copy import deepcopy
from pathlib import Path
import re

from ...app.campaign import run_campaign
from ...app.config import local_settings, parse_config
from ...app.evaluation import EVALUATION_PARTITIONS, check_qualification, select_cases
from .extensions import Adapters
from ...app.launch import LaunchCatalog
from ...app.inference import api_profile_names
from ...app.methods import check_headless
from ...app.plugins import resolve_plugin_policy
from ...app.plugins.tasks import resolve_task
from ...app.preview import preview_batch, preview_episode
from ...app.readiness import check_worker
from ...app.remote_models import ModelProfiles
from ...core.digest import fingerprint
from ...core.jsonio import read_config, read_json, write_new_json
from ...runtime.tools.bindings import canonical_profile
from ...runtime.tools.definitions import REGISTRY, resolve
from .episode import manual, result_fields


def _load(source):
    if isinstance(source, dict):
        return deepcopy(source), Path.cwd() / "experiment.json"
    path = Path(source).expanduser().absolute()
    return read_config(path), path


def _config(raw, path, local):
    config = parse_config(raw, path=path, local=local).execution_dict()
    if str(config.get("simulator", {}).get("env_id", "")).startswith("real."):
        raise ValueError("Use stations.observe for a read-only station")
    check_qualification(config, qualification=False)
    if config.get("extensions"):
        presets = LaunchCatalog(local_config=local)
        config = resolve_task(config, presets.packages(), presets, preset=path.stem)
    if config.get("policy", {}).get("kind") == "plugin":
        if config.get("harness") or config.get("teacher"):
            raise ValueError("Select a single decision plugin")
        config = resolve_plugin_policy(config, local)
    return config


def _component(name, values, *, capabilities=(), revision=None, version=None):
    return dict(
        name=name, version=version, revision=revision, digest=fingerprint(values), capabilities=list(capabilities)
    )


def _identities(config, local, kind):
    simulator = config.get("simulator", {})
    environment = simulator.get("env_id", config["backend"])
    pin = simulator.get("source_distribution", {})
    model = config.get("model") or config.get("policy") or {}
    name = model.get("profile", model.get("kind", "none"))
    local_values, _ = local_settings(local)
    profiles = "api_models" if config.get("model") else "model_profiles"
    profile = local_values.get(profiles, {}).get(name, {})
    tools = canonical_profile(config.get("tools", "manipulation"))
    native = set(REGISTRY)
    if simulator.get("env_id"):
        from ...backends.alphagym_env import capabilities_for

        native = set(
            capabilities_for(
                environment,
                simulator.get("env_task"),
                simulator.get("env_options", {}),
                planner=bool(simulator.get("pddlstream")),
                mobile=bool(simulator.get("mobile_household")),
                learned=bool(simulator.get("hive_pi")),
            )
        )
    selection = resolve(tools, native)
    aliases = config.get("tools", {})
    label = aliases if isinstance(aliases, str) else aliases.get("profile", tools.get("profile"))
    aliases = aliases.get("bindings", {}) if isinstance(aliases, dict) else {}
    capabilities = [s.name for s in selection.tools]
    return {
        "environment": _component(
            environment,
            simulator,
            version=pin.get("version"),
            revision=pin.get("commit", simulator.get("source_commit")),
        ),
        "harness": _component(kind, config.get("harness", {"kind": kind}), version="rigo.harness/v1"),
        "model": _component(
            name,
            [model, profile],
            revision=profile.get("revision"),
            capabilities=[k for k in ("images", "tool_calls") if profile.get(k)],
        ),
        "tools": _component(label, [tools, selection.digest, aliases], capabilities=capabilities),
    }


def _output(path):
    destination = Path(path).expanduser().absolute()
    if destination.exists():
        raise FileExistsError(destination)
    return destination


class Plan:
    """Keep host-only objects separate from the public plan snapshot."""

    def __init__(self, source, local, partition, case_ids, registry):
        if (
            partition not in EVALUATION_PARTITIONS
            or isinstance(case_ids, str)
            or (case_ids is not None and not case_ids)
        ):
            raise ValueError("Select a valid partition and a non-empty sequence of case IDs or None")
        raw, path = _load(source)
        self.local, self.partition, self.path = local, partition, path
        self.rpent = isinstance(raw, dict) and {"rigo_config", "method"} <= raw.keys()
        self.overrides = {"partition": partition, **({"case_ids": list(case_ids)} if case_ids else {})}
        self.hosted = False
        if self.rpent:
            from alpha_agent.harness.runner import HarnessWrapper

            if isinstance(source, dict):
                raise ValueError("RPent requires a file so relative paths have an origin")
            self.runner = HarnessWrapper()
            plan = self.runner.preview(path, overrides=self.overrides, local=local)
            self.config, self.cases, self.kind = plan.config, plan.cases, plan.kind
            self.resolved = self.config
        else:
            self.config = _config(raw, path, local)
            self.cases = select_cases(self.config, partition, selected=case_ids or ())
            self.hosted = self.config.get("harness") is not None or bool(
                self.config.get("model") and not self.config.get("policy")
            )
            self.adapters = Adapters(self.config, local, registry)
            self.resolved = self.adapters.resolve() if self.hosted else self.config
            self.kind = (self.resolved.get("harness") or self.config.get("policy") or {}).get("kind", "hold")
            check_headless(self.config, partition, method=self.kind if self.hosted else None)
        self.components = _identities(
            self.config
            if not self.hosted
            else {
                **self.config,
                "harness": self.resolved["harness"],
                "tools": self.config.get("tools", self.resolved["tools"]),
            },
            local,
            self.kind,
        )

        if self.hosted:
            self.adapters.identify(self.components)

    def preview(self):
        checks = _checks(self, probe=False)
        rows = [preview_episode(self.resolved, case, self.path.stem, self.kind) for case in self.cases]
        cases = [{**case, "split": case.get("partition", case.get("split", self.partition))} for case in self.cases]
        return dict(
            config=self.config,
            cases=cases,
            components=self.components,
            requirements=[c["name"] for c in checks],
            blockers=[c["reason"] for c in checks if not c["passed"]],
            checks=checks,
            **preview_batch(rows),
        )

    def manual(self, output):
        if self.rpent or self.config.get("extensions") or self.config.get("policy", {}).get("kind") == "plugin":
            raise ValueError("Manual episodes require a simulator preset without a plugin or external driver")
        tools = self.config.get("tools", {})
        aliases = tools.get("bindings") if isinstance(tools, dict) else None
        return manual(self.resolved, self.cases[0], _output(output), aliases)

    def _campaign(self, path, collect):
        if collect and self.rpent:
            raise ValueError("RPent is an evaluation adapter")
        if self.rpent:
            summary = self.runner.run(self.path, output=path, overrides=self.overrides, local=self.local)
            return summary, int(not summary["complete"])
        if collect and self.config.get("teacher"):
            from ...app.teacher import run_teacher_campaign

            return run_teacher_campaign(self.config, self.cases, path, local=self.local)
        if collect and (self.hosted or self.config.get("policy", {}).get("kind") not in {"oracle", "scripted"}):
            raise ValueError("Collection requires a teacher, oracle or scripted policy on train cases")
        if self.hosted:
            if not self.config.get("simulator", {}).get("env_id"):
                raise ValueError("Hosted harnesses require an AlphaGym env_id")
            method = self.adapters.method()
            method.prepare(self.resolved, self.cases, path, partition=self.partition)
            return run_campaign(self.resolved, self.cases, path, partition=self.partition, method=method)
        with ModelProfiles(self.local) as profiles:
            return run_campaign(
                self.resolved, self.cases, path, partition=self.partition, collect=collect, model_profiles=profiles
            )

    def execute(self, output, *, collect=False):
        path = _output(output)
        if self.hosted:
            # Resolve local names again immediately before execution. Earlier cells can take hours.
            checked = _identities(
                {
                    **self.config,
                    "harness": self.resolved["harness"],
                    "tools": self.config.get("tools", self.resolved["tools"]),
                },
                self.local,
                self.kind,
            )
            self.adapters.identify(checked)
            if checked != self.components:
                raise ValueError("Component identities changed after planning")
        summary, code = self._campaign(path, collect)
        episodes = [result_fields(read_json(file)) for file in sorted(path.glob("episodes/*/result.json"))]
        result = dict(
            complete=code == 0, episodes=episodes, summary=summary, output=str(path), components=self.components
        )
        if collect:
            result["demonstrations_verified"] = summary.get("demonstrations_verified", 0)
        return result


def _check_model(plan, probe):
    name = plan.config.get("model", {}).get("profile")
    if plan.adapters.model is None and name not in api_profile_names(plan.local):
        raise ValueError(f"Unknown API model profile {name!r}")
    method = plan.adapters.method()
    client = method.model
    requirements = method.binding.describe()
    settings = plan.resolved["harness"].get("settings", {})
    if settings.get("vision", requirements["vision"]) and not client.identity.get("images"):
        raise ValueError("The harness requires model image support")
    if requirements["tool_calls"] and not client.identity.get("tool_calls"):
        raise ValueError("The harness requires model tool calls")
    if probe:
        client.preflight()
    return name


def _worker(config):
    sim = config.get("simulator", {})
    if sim.get("env_id") and "source_distribution" not in sim:
        if not (sim.get("source_root") and re.fullmatch("[0-9a-f]{40}", sim.get("source_commit") or "")):
            raise ValueError("Install the paired AlphaGym wheel or supply alphagym_root and alphagym_source_commit")
    check_worker(config)
    return sim.get("env_id", config["backend"])


def _checks(plan, probe):
    jobs = {"worker": lambda: _worker(plan.config)}
    if plan.hosted:
        jobs["model_probe" if probe else "model_profile"] = lambda: _check_model(plan, probe)
    checks = []
    for key, operation in jobs.items():
        try:
            checks.append(dict(name=key, passed=True, actual=operation()))
        except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
            checks.append(dict(name=key, passed=False, reason=str(exc)))
    return checks


def doctor(source, local, probe_models, registry):
    try:
        plan = Plan(source, local, "development", None, registry)
        checks = _checks(plan, probe_models)
        components = plan.components
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        checks = [dict(name="configuration", passed=False, reason=str(exc))]
        components = {}
    blockers = [item["reason"] for item in checks if not item["passed"]]
    return dict(
        ready=not blockers,
        status="NOT_READY" if blockers else "SIMULATION_READY",
        checks=checks,
        components=components,
        blockers=blockers,
        evidence={"probe_models": probe_models},
        requirements=[item["name"] for item in checks],
        warnings=[],
    )


def matrix(source, local, variations, output, registry):
    root = _output(output)
    baseline = Plan(source, local, "development", None, registry)
    if not baseline.hosted or not variations:
        raise ValueError("Choose a hosted baseline and at least one comparison")
    plans = {"baseline": baseline}
    for name, overrides in variations.items():
        if name in plans or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError("Use unique, simple matrix labels")
        if len(overrides) != 1 or overrides.keys() - {"model", "tools", "harness"}:
            raise ValueError("Each cell must replace exactly one harness, model or tool set")
        raw = _config({**baseline.config, **overrides}, baseline.path, local)
        variant = Plan(raw, local, "development", None, registry)
        changed = {k for k, v in variant.components.items() if v != baseline.components[k]}
        if changed != overrides.keys() or baseline.cases != variant.cases:
            raise ValueError(f"Unexpected component or case drift in {name}")
        plans[name] = variant
    for name, plan in plans.items():
        if blockers := plan.preview()["blockers"]:
            raise ValueError(f"Cannot start matrix cell {name}: {blockers}")
    root.mkdir(parents=True)
    runs = [plan.execute(root / name) for name, plan in plans.items()]
    summary = {
        name: {"components": plan.components, "complete": row["complete"]}
        for (name, plan), row in zip(plans.items(), runs, strict=True)
    }
    write_new_json(root / "matrix.json", summary)
    return dict(output=str(root), runs=runs, complete=all(r["complete"] for r in runs), summary=summary)
