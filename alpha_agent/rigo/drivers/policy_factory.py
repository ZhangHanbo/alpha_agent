"""Policy construction shared by the Rigo and compatibility entry points."""

from .baselines import model_settings


def make_policy(config, adapter=None):
    """Build a model, hold policy, or AlphaGym oracle from its configuration."""
    policy = config.get("policy", {})
    mode = policy.get("kind", "model")
    if mode == "model":
        from .vlm.checkpoint import load_policy

        return load_policy(model_settings(policy) or None, policy.get("checkpoint"))
    if mode == "hold":
        return lambda observation, tools, history: None
    if mode == "oracle":
        if config["suite"] != "alphagym" or adapter is None:
            raise ValueError("The typed oracle is available on AlphaGym")
        from ..runtime.worker import Worker

        if isinstance(adapter, Worker):
            return adapter.oracle_act
        from ..backends.alphagym_legacy import oracle_policy

        return oracle_policy(adapter)
    raise ValueError(f"Unknown policy kind {mode!r}")
