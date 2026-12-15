"""Explore the catalog before resolving a task-specific tool set."""

from alpha_agent_sdk import Rigo

for tool in Rigo().registry.tools():
    print(tool.name, tool.effect, tool.provider, tool.parameters.get("required", []))
