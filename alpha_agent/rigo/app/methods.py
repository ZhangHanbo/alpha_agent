"""Shared eligibility rules and user-visible names for policy and client methods."""

from ..contracts.open_task import is_open_tabletop
from ..runtime.tools.bindings import canonical_profile
from ..runtime.tools.definitions import REGISTRY, resolve
from .evaluation import TEST_SPLITS, supports_oracle
from .inference import api_profile_names


BUILTINS = {
    "manual": ("Manual", "manual"),
    "codex": ("Codex", "external"),
    "claude": ("Claude Code", "external"),
    "oracle": ("Oracle teacher", "oracle"),
    "scripted": ("Scripted", "scripted"),
    "model": ("Local Model", "model"),
    "remote_model": ("SSH Model", "model"),
}
MODEL_METHODS = {"model", "remote_model"}
HOLDOUT = {"final", "target", *TEST_SPLITS}


def has_task_model(config):
    policy = config.get("policy", {})
    return policy.get("kind") == "model" and not policy.get("profile")


def has_script(config, case_id=None):
    actions = config.get("policy", {}).get("actions")
    if isinstance(actions, dict):
        return any(_is_script(value) for key, value in actions.items() if case_id is None or key == case_id)
    return _is_script(actions)


def _is_script(actions):
    return isinstance(actions, list) and bool(actions) and all(isinstance(action, dict) for action in actions)


def allow_oracle(config, split):
    return split not in HOLDOUT and supports_oracle(config)


def check_headless(config, partition, *, mcp=False, method=None):
    if config.get("step_mode"):
        raise ValueError("Step approvals require the console")
    if mcp or method is not None:
        return
    policy = config.get("policy", {})
    if policy.get("method") in {"manual", "codex", "claude"}:
        raise ValueError("The selected launch method requires the console")
    if policy.get("kind") == "oracle" and not allow_oracle(config, partition):
        raise ValueError("Oracle evaluation is unavailable for this task or partition")


def descriptors(catalog):
    rows = [{"id": name, "label": label, "kind": kind} for name, (label, kind) in BUILTINS.items()]
    for package in catalog.packages.values():
        spec = package.spec
        if not catalog.active(package) or spec.kind == "task" or catalog.unavailable(package):
            continue
        row = {
            **package.identity,
            "label": spec.label,
            "backends": spec.backends,
            "tools": spec.tools,
            "settings": spec.model_dump()["settings"],
        }
        if "inference" in spec.permissions:
            row["profiles"] = [{"id": name, "label": name} for name in api_profile_names(catalog.local)]
            if not row["profiles"]:
                continue
        rows.append(row)
    return rows


def eligible_tools(config, names):
    """Check the profile ceiling here. Native capabilities are verified again at reset."""
    if not names:
        return True
    profile = canonical_profile(config.get("tools", "manipulation"))
    return set(names) <= {tool.name for tool in resolve(profile, REGISTRY).tools}


def available_methods(config, models, registry, *, case_id=None, split=None):
    methods = [name for name, (_, kind) in BUILTINS.items() if kind in {"manual", "external"}]
    if not is_open_tabletop(config):
        if allow_oracle(config, split):
            methods.append("oracle")
        if has_script(config, case_id):
            methods.append("scripted")
    available = {profile["method"] for profile in models}
    if has_task_model(config):
        available.add("model")
    methods.extend(sorted(available & MODEL_METHODS))
    methods.extend(
        row["id"]
        for row in registry
        if config["backend"] in row.get("backends", ()) and eligible_tools(config, row["tools"])
    )
    return methods
