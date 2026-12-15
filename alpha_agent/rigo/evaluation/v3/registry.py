"""Only explicitly authorized, installed Python methods run in the host process."""

from alpha_agent_sdk.host.extensions import trusted

from alpha_agent_sdk.harness import HarnessRegistry


def factories(registry=None):
    """Discover built-ins and opt-in installed methods. Never import a client-supplied path."""
    from .adapters import builtin_factories

    result = dict(builtin_factories())
    registered = HarnessRegistry()
    for name, factory in trusted("rigo.harness.v3", "RIGO_TRUSTED_HARNESSES_V3", result).items():
        spec = registered.register(factory)
        if spec.name != name or name not in registered.v3_factories():
            raise ValueError(f"Invalid V3 registration: {name}")
    result.update(registered.v3_factories())
    if registry is not None:
        extra = registry.v3_factories()
        if result.keys() & extra.keys():
            raise ValueError("Cannot replace an installed harness")
        result.update(extra)
    return result


def isolated_factories(*, local=None, backend="alphagym"):
    """Pin an enabled plugin wheel to its digest without importing the wheel in the host."""
    from functools import partial
    from ...app.plugins import PluginCatalog

    catalog = PluginCatalog(local)
    result = {}
    for name, package in catalog.packages.items():
        if (
            package.spec.kind == "task"
            or backend not in package.spec.backends
            or not catalog.active(package)
            or catalog.unavailable(package)
        ):
            continue
        from ..plugins import IsolatedHarnessV3

        result[name] = partial(IsolatedHarnessV3, name, backend=backend, digest=package.digest, seed=0, local=local)
    return result
