"""Resolve configured simulator and provider profiles to runtime workers."""

from ..eval.catalog import validate_backend_options
from ..runtime.worker import open_worker


_MODULES = {
    "alphagym": "alpha_agent.rigo.backends.alphagym.legacy_relay",
    "alphagym_env": "alpha_agent.rigo.backends.alphagym_env",
    "alphagym_v2": "alpha_agent.rigo.backends.alphagym",
    "behavior": "alpha_agent.rigo.backends.behavior",
    "libero": "alpha_agent.rigo.backends.libero",
    "perception": "alpha_agent.rigo.runtime.tools.providers.sam3",
    "robocasa": "alpha_agent.rigo.backends.robocasa",
}


def worker_module(name):
    if name == "alpha_agent.rigo.tools.providers.sam3":
        name = _MODULES["perception"]
    if name in _MODULES.values():
        return name
    try:
        return _MODULES[name]
    except KeyError as error:
        raise ValueError(f"Unknown worker {name!r}") from error


def backend_module(config):
    validate_backend_options(config)
    backend = config["backend"]
    simulator = config.get("simulator", {})
    if simulator.get("env_id"):
        return worker_module("alphagym_env")
    return worker_module("alphagym_v2" if backend == "alphagym" and simulator.get("task") else backend)


def provider_module(name):
    if name == "sam3":
        return worker_module("perception")
    raise ValueError(f"Unknown worker provider {name!r}")


def open_backend(config, **options):
    """Open a configured backend, using its default process boundary."""
    return open_worker(backend_module(config), config.get("simulator", {}), **options)


def open_registered_worker(name, config, **options):
    """Resolve a registered short name or its fully qualified name once."""
    return open_worker(worker_module(name), config, **options)


def open_perception(stack, provider):
    """Open the configured SAM3 worker for an application session."""
    return stack.enter_context(open_registered_worker(provider_module("sam3"), provider))
