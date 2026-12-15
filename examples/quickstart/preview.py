"""Resolve public capabilities without starting a simulator or sending a model request."""

from alpha_agent_sdk import Rigo, RunConfig

plan = Rigo().preview(RunConfig())
print(plan.cases[0].id, plan.components["tools"].capabilities)
print(plan.blockers)
