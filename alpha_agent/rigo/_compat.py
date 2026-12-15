"""Keep relocated Rigo imports lazy and bound to their canonical module objects."""

from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from importlib.util import find_spec, spec_from_loader
import sys


_PREFIX = "alpha_agent.rigo."
_PACKAGES = {
    "cli": "interfaces.cli",
    "console": "interfaces.console",
    "transports": "interfaces.transports",
    "tools": "runtime.tools",
    "verify": "runtime.verify",
}
_MODULES = {
    "belief": "runtime.belief",
    "eval.household": "experiments.household.cases",
    "eval.household_report": "experiments.household.report",
    "learn.household_sources": "experiments.household.sources",
}
_LEARNER_PACKAGES = {"data", "envs", "evaluation", "logging", "training", "visualization"}


class _AliasLoader(Loader):
    def __init__(self, destination):
        self.destination = destination

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        sys.modules[module.__name__] = import_module(self.destination)


class _RigoCompatibility(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(_PREFIX):
            return None
        relative = fullname.removeprefix(_PREFIX)
        root, _, suffix = relative.partition(".")
        if root == "learn" and suffix.split(".", 1)[0] in _LEARNER_PACKAGES:
            from .learn._aliases import find_alias_spec

            return find_alias_spec(fullname)
        destination = _MODULES.get(relative)
        if destination is None and root in _PACKAGES:
            destination = _PACKAGES[root] + ("." + suffix if suffix else "")
        if destination is None:
            return None

        canonical = _PREFIX + destination
        spec = find_spec(canonical)
        if spec is None:
            return None
        return spec_from_loader(
            fullname, _AliasLoader(canonical), is_package=spec.submodule_search_locations is not None
        )


_FINDER = _RigoCompatibility()


def install():
    if _FINDER not in sys.meta_path:
        sys.meta_path.insert(0, _FINDER)
