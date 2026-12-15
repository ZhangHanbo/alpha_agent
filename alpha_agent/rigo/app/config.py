"""Resolve portable Rigo configurations at the application boundary."""

from copy import deepcopy
import os
from pathlib import Path
import re
from typing import Any

from ..contracts.config import RigoConfig, from_legacy
from ..core.errors import ConfigError
from ..core.jsonio import read_json
from ..eval.catalog import canonical_env, validate_backend_options


LOCAL_PATHS = frozenset({"runtime_python", "source_root", "config_root", "rpent_root", "asset_root"})
BACKENDS = frozenset({"alphagym", "libero", "robocasa", "behavior"})
_PLACEHOLDER = re.compile(r"\$\{([a-zA-Z_][a-zA-Z_0-9]*)\}")


def _select_local(local: Path | str | None) -> Path | None:
    named = local if local is not None else os.environ.get("RIGO_LOCAL_CONFIG")
    if named is not None:
        return Path(named).expanduser().absolute()
    candidates = (Path.cwd() / "rigo.local.json", Path.home() / ".config/rigo/local.json")
    return next((path for path in candidates if path.is_file()), None)


def local_settings(local: Path | str | None = None) -> tuple[dict[str, Any], Path | None]:
    """Read machine-specific settings separately from portable episode configuration."""
    path = _select_local(local)
    values = read_json(path) if path is not None else {}
    if not isinstance(values, dict):
        raise ConfigError("Local Rigo config must be an object")
    return values, path


def _resolve_path(value: str, base: Path, values: dict[str, Any], local_base: Path) -> str:
    match = _PLACEHOLDER.fullmatch(value)
    if match:
        name = match.group(1)
        replacement = values.get(name)
        if not isinstance(replacement, str) or not replacement:
            raise ConfigError(f"Missing local Rigo path {name!r} in rigo.local.json")
        value, base = replacement, local_base
    return str((base / Path(value).expanduser()).absolute())


def _environment_identity(simulator: dict[str, Any], values: dict[str, Any]) -> None:
    """Respect explicit pins. Fill absent pins from local settings or the paired wheel."""
    if any(key in simulator for key in ("source_root", "source_commit", "source_distribution")):
        return
    if "alphagym_root" in values and "alphagym_source_commit" in values:
        simulator.update(source_root="${alphagym_root}", source_commit="${alphagym_source_commit}")
        if "alphagym_python" in values:
            simulator.setdefault("runtime_python", "${alphagym_python}")
        simulator.setdefault("allow_dirty", values.get("alphagym_allow_dirty", False))
    elif (Path(__file__).parents[1] / "configs/distribution.json").is_file():
        from ..core.installed import alphagym_runtime

        simulator.update({**alphagym_runtime(), **simulator})


def resolve_config(
    mapping: dict[str, Any], *, base: Path | None = None, local: Path | str | None = None
) -> dict[str, Any]:
    """Resolve explicit file and local-file paths without filling omitted fields."""
    resolved = deepcopy(mapping)
    base = base or Path.cwd()
    values, local_path = local_settings(local)
    local_base = local_path.parent if local_path is not None else base

    def locate(section: Any, names: set[str] | frozenset[str]) -> None:
        if not isinstance(section, dict):
            return
        for name in names & section.keys():
            if isinstance(section[name], str):
                section[name] = _resolve_path(section[name], base, values, local_base)

    simulator = resolved.get("simulator", {})
    if (
        resolved.get("backend") == "alphagym"
        and isinstance(simulator, dict)
        and simulator.get("task")
        and "alphagym_allow_dirty" in values
    ):
        simulator.setdefault("allow_dirty", values["alphagym_allow_dirty"])
    if isinstance(simulator, dict) and simulator.get("env_id") and resolved.get("backend") == "alphagym":
        simulator["env_id"] = canonical_env(simulator["env_id"])
        _environment_identity(simulator, values)
    locate(simulator, LOCAL_PATHS)
    if isinstance(simulator, dict) and isinstance(simulator.get("source_commit"), str):
        if match := _PLACEHOLDER.fullmatch(simulator["source_commit"]):
            commit = values.get(match.group(1))
            if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
                raise ConfigError(f"Missing full Git commit for {match.group(1)!r} in rigo.local.json")
            simulator["source_commit"] = commit
    locate(resolved.get("policy", {}), {"checkpoint"})
    locate(resolved.get("harness", {}), {"artifact"})
    profile = resolved.get("tools", {})
    providers = profile.get("providers", {}) if isinstance(profile, dict) else {}
    if isinstance(providers, dict):
        for provider in providers.values():
            locate(provider, LOCAL_PATHS | {"checkpoint"})
    reliability = resolved.get("reliability", {})
    if isinstance(reliability, dict):
        locate(reliability, set(reliability))
    return resolved


def load_config(path: Path | str, *, local: Path | str | None = None) -> RigoConfig:
    path = Path(path).expanduser().absolute()
    return parse_config(read_json(path), path=path, local=local)


def parse_config(config: Any, *, path: Path, local: Path | str | None = None) -> RigoConfig:
    """Validate a decoded configuration relative to the original file."""
    backend = config.get("backend", config.get("suite")) if isinstance(config, dict) else None
    if not isinstance(backend, str) or backend not in BACKENDS:
        raise ConfigError("Rigo config must name a supported simulation backend")
    for name in ("simulator", "runtime", "policy"):
        if name in config and not isinstance(config[name], dict):
            raise ConfigError(f"{name} must be an object")
    if "tools" in config and not isinstance(config["tools"], dict | str):
        raise ConfigError("tools must be an object or profile name")
    if config.get("runtime", {}).get("simulation") is False:
        raise ConfigError("The Rigo run command accepts simulator backends")
    if "backend" not in config:
        config = from_legacy(config).to_dict()
    parsed = RigoConfig.from_mapping(resolve_config(config, base=path.parent, local=local))
    validate_backend_options(parsed.execution_dict())
    return parsed
