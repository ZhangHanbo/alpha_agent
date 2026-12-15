"""Bind configured drivers to a verified episode."""

from contextlib import nullcontext

from ..drivers.policy_factory import make_policy
from ..runtime.drive import ActorDriver, HoldDriver, ScriptedDriver, run_driver


def build_driver(config, backend, *, case=None, actor=None, remote_driver=None):
    policy = config.get("policy", {"kind": "hold"})
    kind = policy.get("kind", "hold")
    if kind == "scripted":
        actions = policy.get("actions", ())
        if isinstance(actions, dict):
            actions = actions.get((case or {})["id"], ())
        return ScriptedDriver(actions)
    if kind == "hold":
        return HoldDriver()
    if kind == "remote_model":
        if remote_driver is None:
            raise ValueError("The remote model must be prepared for this episode")
        return remote_driver
    if kind not in {"model", "oracle"}:
        raise ValueError(f"Unknown Rigo policy kind {kind!r}")
    if actor is None:
        actor = make_policy({"suite": config["backend"], "policy": policy}, backend)
    return ActorDriver(actor)


def drive_episode(
    session,
    config,
    adapter,
    case,
    *,
    before_call=None,
    actor=None,
    remote_driver=None,
    before_dispatch=None,
    on_ready=None,
):
    driver = build_driver(config, adapter, case=case, actor=actor, remote_driver=remote_driver)
    if config.get("policy", {}).get("kind") == "model":
        from ..recording.sample_store import TraceStore

        trace_root = getattr(session, "policy_trace_root", None)
        driver.actor.store = TraceStore(trace_root) if trace_root is not None else None
    return run_driver(
        session,
        driver,
        seed=case.get("seed", 0),
        before_call=before_call,
        before_dispatch=before_dispatch,
        on_ready=on_ready,
    )


def drive_configured_episode(episode, config, case, *, actor=None, remote=None, local=None, cancelled=None, **hooks):
    if config.get("policy", {}).get("kind") == "plugin":
        from .plugins import drive_plugin

        if actor is not None or remote is not None:
            raise ValueError("Choose one decision driver")
        return drive_plugin(episode, config, local=local, cancelled=cancelled, **hooks)
    scope = remote.driver(episode, cancelled=cancelled) if remote is not None else nullcontext(None)
    with scope as driver:
        return drive_episode(episode.session, config, episode.adapter, case, actor=actor, remote_driver=driver, **hooks)
