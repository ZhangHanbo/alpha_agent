"""Compatibility import for the RPent integration."""

from importlib import import_module
import sys

sys.modules[__name__] = import_module("alpha_agent.integrations.rpent")
