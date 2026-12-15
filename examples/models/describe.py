"""List profile names without sending model requests or displaying API keys."""

from alpha_agent_sdk import Rigo

profiles = Rigo().registry
print(profiles.models())
