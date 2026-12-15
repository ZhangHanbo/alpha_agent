"""Describe simulator tasks and resolve user selections before opening workers."""

from dataclasses import dataclass
from pathlib import Path

from ..contracts import AutonomyMode
from ..contracts.config import RuntimeConfig
from ..contracts.open_task import OPEN_TABLETOP_SCENE, OPEN_TABLETOP_TASK, is_open_tabletop, make_open_case
from ..core.jsonio import read_json
from .evaluation import available_partitions, select_cases
from .methods import BUILTINS, MODEL_METHODS, available_methods, descriptors, has_task_model
from .plugins import PluginCatalog, plugin_policy, resolve_plugin_policy
from .plugins.tasks import resolve_task, task_config
from .readiness import check_worker
from .config import load_config
from .policy import session_policy


_PACKAGED = Path(__file__).resolve().parents[1] / "configs"
_ENVIRONMENT_NAMES = {
    "alphagym": "AlphaGym",
    "libero": "LIBERO",
    "robocasa": "RoboCasa",
    "behavior": "BEHAVIOR",
    "open_tabletop": "Open Tabletop",
}
_TASK_NAMES = {
    "alphagym_relay_v2": "Relay",
    "alphagym_composition": "Composition",
    "alphagym_faults": "Relay faults",
    "alphagym_t08": "T08 skills",
    "alphagym_t08_planner": "T08 planner",
    "libero_smoke": "Spatial smoke test",
    "alphagym_tabletop_open": "Open instruction",
}
_MODES = set(AutonomyMode) - {AutonomyMode.SIM_UNBOUNDED}
_BUDGETS = {"max_calls", "max_controls", "max_controls_per_call", "max_wall_s", "risk_budget"}


@dataclass(frozen=True)
class LaunchSelection:
    config: dict
    case: dict
    driver: str
    step_mode: bool
    modern: bool

    def export_config(self):
        return {**self.config, "cases": [self.case], **({"step_mode": self.step_mode} if self.modern else {})}


def _environment(config):
    return OPEN_TABLETOP_TASK if is_open_tabletop(config) else config.get("backend", config.get("suite"))


def _defaults(config, local, models):
    policy = resolve_plugin_policy(config, local).get("policy", {})
    kind = policy.get("kind")
    method = policy.get("plugin") if kind == "plugin" else policy.get("method", kind)
    result = {"default_method": method}
    profile = policy.get("profile")
    if kind in MODEL_METHODS and profile and not any(row["method"] == kind and row["id"] == profile for row in models):
        raise ValueError("The configured model profile is unavailable")
    if profile:
        result["default_profile"] = profile
    if kind == "plugin":
        result["default_settings"] = policy["settings"]
    return result


def _configured_modes(config):
    _, ceiling = session_policy(config)
    order = list(AutonomyMode)
    return [mode for mode in order[: order.index(ceiling) + 1] if mode in _MODES]


def _configure_runtime(config, payload, opening):
    mode = payload.get("mode", "bounded_auto" if opening else "supervised")
    if not isinstance(mode, str) or mode not in _MODES:
        raise ValueError("Unknown autonomy mode")
    budgets = payload.get("budgets", {})
    if not isinstance(budgets, dict) or budgets.keys() - _BUDGETS:
        raise ValueError("Unknown episode budget")
    if any(type(value) not in {int, float} for value in budgets.values()):
        raise ValueError("Episode budgets must be numbers")
    runtime = {**config.get("runtime", {}), **budgets, "mode": mode}
    config["runtime"] = RuntimeConfig.model_validate(runtime).model_dump(mode="json", exclude_unset=True)
    if mode not in _configured_modes(config):
        raise ValueError("Selected autonomy exceeds the managed simulation ceiling")


def _resolve_case(config, payload, opening):
    if opening:
        if "case_id" in payload or "split" in payload:
            raise ValueError("Select an Open Tabletop preset and instruction")
        return make_open_case(payload.get("instruction"), scene_id=payload.get("preset", OPEN_TABLETOP_SCENE))
    if "instruction" in payload or "preset" in payload:
        raise ValueError("Custom instructions are available only in Open Tabletop")
    case_id, split = payload.get("case_id"), payload.get("split", "development")
    if not isinstance(case_id, str) or not case_id or not isinstance(split, str):
        raise ValueError("Select a benchmark split and case")
    return select_cases(config, split, selected=[case_id])[0]


class LaunchCatalog:
    def __init__(self, config_paths=(), local_config=None, *, models=None):
        paths = [*_PACKAGED.glob("*.json"), *map(Path, config_paths)]
        self.configs = {path.stem: path.expanduser().absolute() for path in paths}
        self.local_config, self.models = local_config, models

    def load(self, path):
        return load_config(path, local=self.local_config).execution_dict()

    def packages(self):
        return PluginCatalog(self.local_config)

    def task(self, name, catalog):
        if not isinstance(name, str):
            raise ValueError("Select a task")
        if name in self.configs:
            config = resolve_task(self.load(self.configs[name]), catalog, self, preset=name)
        else:
            package = catalog.require(name)
            base = self.configs.get(package.spec.base_task)
            if base is None:
                raise ValueError("Task package needs an existing base preset")
            config = task_config(package, self.load(base))
        if config.get("harness") or config.get("teacher") or (config.get("model") and not config.get("policy")):
            raise ValueError(
                "Use Deployment for paired Franka runs, rigo eval for a custom harness, or collect for a teacher."
            )
        return config

    def model_catalog(self, check=None):
        if self.models is None:
            if check is not None:
                raise ValueError("Unknown model profile")
            return []
        return self.models.catalog(check=check) if check is not None else self.models.catalog()

    def _task(self, name, path, models, registry, catalog, package=None):
        try:
            declared = read_json(path)
        except (ValueError, OSError):
            return None
        if not isinstance(declared, dict):
            return None
        environment = _environment(declared)
        if not isinstance(environment, str) or environment not in _ENVIRONMENT_NAMES:
            return None
        opening = environment == OPEN_TABLETOP_TASK
        label = declared.get("label")
        if not isinstance(label, str) or not label:
            label = _TASK_NAMES.get(name, name.replace("_", " "))
        if package is not None:
            label = package.spec.label
        row = {"id": name, "label": label, "environment": environment, "input": "instruction" if opening else "case"}
        try:
            config = self.task(name, catalog)
            check_worker(config)
            modes = _configured_modes(config)
            splits = available_partitions(config)
            methods = available_methods(config, models, registry)
            defaults = _defaults(config, self.local_config, models)
        except (ValueError, OSError, RuntimeError) as error:
            return {**row, "status": "unavailable", "detail": str(error)}
        return {
            **row,
            "status": "ready",
            **({"task_digest": config["extensions"]["digest"]} if config.get("extensions") else {}),
            "methods": methods,
            **defaults,
            "task_model": has_task_model(config),
            "splits": splits,
            "modes": modes,
            "step_mode": config.get("step_mode", opening),
            "faults": bool(config.get("fault_matrix")),
            **({"presets": [{"id": OPEN_TABLETOP_SCENE, "label": "Nine-block tabletop"}]} if opening else {}),
        }

    def catalog(self, *, check=None):
        models = self.model_catalog(check)
        groups = {}
        catalog = self.packages()
        registry = descriptors(catalog)
        entries = [(name, path, None) for name, path in sorted(self.configs.items())]
        for name, package in catalog.packages.items():
            if package.spec.kind == "task" and catalog.active(package) and name not in self.configs:
                base = self.configs.get(package.spec.base_task)
                if base:
                    entries.append((name, base, package))
        for name, path, package in entries:
            if task := self._task(name, path, models, registry, catalog, package):
                groups.setdefault(task["environment"], []).append(task)
        return {
            "environments": [
                {"id": key, "label": label, "tasks": groups[key]}
                for key, label in _ENVIRONMENT_NAMES.items()
                if key in groups
            ],
            "models": models,
            "methods": registry,
        }

    def cases(self, name, split, *, include_methods=True):
        catalog = self.packages()
        config = self.task(name, catalog)
        registry = descriptors(catalog) if include_methods else []
        models = self.model_catalog() if include_methods else []
        return [
            {
                "id": case["id"],
                "label": case.get("extension_instruction", case.get("instruction", case["id"])),
                **(
                    {"methods": available_methods(config, models, registry, case_id=case["id"], split=split)}
                    if include_methods
                    else {}
                ),
            }
            for case in select_cases(config, split)
        ]

    def resolve(self, payload):
        if not isinstance(payload, dict):
            raise ValueError("Launch request must be an object")
        modern = any(key in payload for key in ("environment", "task", "method"))
        name, method = (
            (payload.get("task"), payload.get("method")) if modern else (payload.get("config"), payload.get("driver"))
        )
        if not isinstance(name, str) or not isinstance(method, str):
            raise ValueError("Select a task and execution method")
        catalog = self.packages()
        config = self.task(name, catalog)
        opening = is_open_tabletop(config)
        if "task_digest" in payload and payload["task_digest"] != config.get("extensions", {}).get("digest"):
            raise ValueError("The task package has changed. Refresh the catalog")
        if modern:
            if payload.get("environment") != _environment(config) or {"config", "driver"} & payload.keys():
                raise ValueError("The selected task does not belong to this environment")
            check_worker(config)
        case = _resolve_case(config, payload, opening)
        self._configure_method(config, case, payload, method, catalog)
        _configure_runtime(config, payload, opening)
        step_mode = payload.get("step_mode", config.get("step_mode", opening))
        if type(step_mode) is not bool:
            raise ValueError("Step approval must be Boolean")
        return LaunchSelection(config, dict(case), method, step_mode, modern)

    def _configure_method(self, config, case, payload, method, catalog):
        permitted = available_methods(
            config,
            self.model_catalog(),
            descriptors(catalog),
            case_id=case["id"],
            split=payload.get("split", "development"),
        )
        if method not in permitted:
            raise ValueError("This method is unavailable for the selected task")
        profile = payload.get("profile")
        if method not in BUILTINS:
            config["policy"] = plugin_policy(
                catalog,
                method,
                config["backend"],
                profile=profile,
                settings=payload.get("settings"),
                digest=payload.get("digest"),
            )
        elif "settings" in payload:
            raise ValueError("Extension settings require an extension")
        elif method in MODEL_METHODS and profile is not None:
            if self.models is None or not isinstance(profile, str) or not profile:
                raise ValueError("Select a configured model profile")
            config["policy"] = self.models.policy(profile, method)
        elif profile is not None or method == "remote_model" or (method == "model" and not has_task_model(config)):
            raise ValueError("Select a configured model profile for the selected method")
        elif method in {"scripted", "model"}:
            config["policy"]["kind"] = method
        elif method == "oracle":
            config["policy"] = {"kind": "oracle"}
        else:
            config["policy"] = {"kind": "hold", "method": method}
