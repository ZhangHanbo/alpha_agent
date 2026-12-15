"""Compatibility imports for the relocated legacy agent CLI."""

from ..rigo.app import legacy

add_arguments = legacy.add_arguments
run = legacy.run
_config = legacy.load_legacy_config
_manifest = legacy.build_legacy_manifest
_budget = legacy.budget
_persist_episode = legacy.persist_episode
_policy_identity = legacy.policy_identity
_run_campaign = legacy.run_campaign
_segmenter = legacy.open_segmenter
_serve_mcp = legacy.serve_mcp
_tool_profiles = legacy.tool_profiles
_train = legacy.train
