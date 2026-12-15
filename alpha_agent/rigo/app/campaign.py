"""Run batches of configured Python or MCP simulator episodes."""

from contextlib import ExitStack
import sys

from ..core.jsonio import read_json, write_new_json
from ..drivers.policy_factory import make_policy
from ..eval import summarize_evaluations
from ..recording import finish_run as finish_run
from ..recording import start_run as start_run
from .drivers import drive_configured_episode
from .episodes import hosted_episode, infrastructure_failure
from .evaluation import check_qualification, episode_provenance, evaluation_annex
from .methods import check_headless
from .plugins import resolve_plugin_policy
from .registry import open_backend
from .runs import RecordedRun
from .runs import build_manifest as build_manifest
from .runs import dependency_sources as dependency_sources
from .session import open_session


def _run_method(episode, method, case, directory):
    episode.bundle.update_provenance({"method": method.identity})
    outcome = method.drive(episode)
    result = episode.finish(
        outcome.get("stop_reason") or f"{method.kind}_stop",
        complete=not outcome.get("error"),
    )
    outcome = {**outcome, "case_id": case["id"], "complete": episode.complete}
    write_new_json(directory / "method.json", outcome)
    return result, outcome


def _drive_python(episode, config, case, dataset, *, collect, driver, actor, remote, identity, local=None):
    if driver == "model" and actor is None:
        actor = make_policy({"suite": config["backend"], "policy": config["policy"]}, episode.adapter)
    result = drive_configured_episode(episode, config, case, actor=actor, remote=remote, local=local)
    demonstration = None
    if (
        collect
        and result["status"] == "completed"
        and result["score"].get("scored", True) is True
        and result["score"]["success"]
    ):
        from ..learn.demonstrations import export_demonstration, replay_success

        with ExitStack() as replay_stack:
            replay_adapter = replay_stack.enter_context(open_backend(config))
            replay_session = open_session(replay_stack, replay_adapter, config, case)
            qualified = (
                replay_adapter.identity == identity
                and replay_session.provenance == episode.session.provenance
                and replay_success(replay_session, result)
            )
        result["demonstration_replay"] = {"verified": qualified}
        if qualified:
            demonstration = export_demonstration(dataset, case["id"], result)
    episode.save(result)
    return result, demonstration, actor


def _campaign_failure(directory, case, error, method_cases=None):
    if method_cases is not None:
        outcome = {"case_id": case["id"], "complete": False, "error": str(error)}
        method_cases.append(outcome)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "method.json"
        if not path.exists():
            write_new_json(path, outcome)
    annex_path = directory / "evaluator-annex.json"
    if annex_path.is_file():
        return {**read_json(annex_path), "status": "infrastructure_error"}
    return infrastructure_failure(case, error)["evaluator_annex"]


def _record_method(output, config, method):
    if method is not None:
        write_new_json(output / "method.json", method.identity)
        if getattr(method, "record_config", False):
            write_new_json(output / "rigo-config.json", config)


def _resolve_policy(config, model_profiles, method, *, mcp, collect):
    if mcp and method is not None:
        raise ValueError("A configured harness requires Python transport")
    policy = config.get("policy", {})
    remote = None
    if policy.get("kind") == "plugin":
        if mcp or collect or method is not None:
            raise ValueError("Select a single decision plugin for evaluation")
        config = resolve_plugin_policy(config, getattr(model_profiles, "local_path", None))
    if policy.get("kind") == "remote_model":
        if mcp or collect or model_profiles is None:
            raise ValueError("SSH model profiles are available for Python evaluation only")
        remote = model_profiles.prepare(policy.get("profile"))
    if model_profiles is not None:
        config = model_profiles.resolved_config(config)
    policy_identity = remote.identity if remote is not None else None
    if method is not None:
        policy_identity = getattr(method, "plan_identity", method.identity)
    return config, remote, policy_identity


def run_campaign(
    config,
    cases,
    output,
    *,
    transport="python",
    partition="development",
    collect=False,
    qualification=False,
    argv=(),
    diagnose=None,
    model_profiles=None,
    method=None,
):
    """Execute ordered cases and return their summary and exit status."""
    check_qualification(config, qualification=qualification)
    mcp = transport == "mcp"
    check_headless(config, partition, mcp=mcp, method=method)
    config, remote, policy_identity = _resolve_policy(config, model_profiles, method, mcp=mcp, collect=collect)
    client = method.kind if method is not None else transport
    run = RecordedRun(
        output,
        config,
        cases,
        partition=partition,
        client=client,
        qualification=qualification,
        policy_identity=policy_identity,
    )
    _record_method(output, config, method)
    profiles, annexes, method_cases = {}, [], []
    verified, identity, all_complete = 0, {}, True
    actor = None
    with run.record(argv=argv):
        for index, case in enumerate(cases):
            directory = run.episode_path(index)
            driver = client if mcp or method is not None else config.get("policy", {}).get("kind", "hold")
            demonstration = None
            try:
                with hosted_episode(config, case, directory, driver=driver) as episode:
                    session, adapter = episode.session, episode.adapter
                    identity = adapter.identity
                    check_qualification(config, identity, qualification=qualification)
                    profiles[case["id"]] = episode_provenance(episode)
                    if mcp:
                        from ..interfaces.transports.mcp.stdio import serve_stdio

                        run.write_protocol(identity, profiles)
                        explicit_finish = []
                        result = serve_stdio(
                            session, on_finish=episode.bundle.persist_result, on_close=explicit_finish.append
                        )
                        episode.save(result, complete=bool(explicit_finish and explicit_finish[0]))
                    elif method is not None:
                        result, outcome = _run_method(episode, method, case, directory)
                    else:
                        result, demonstration, actor = _drive_python(
                            episode,
                            config,
                            case,
                            output / "dataset",
                            collect=collect,
                            driver=driver,
                            actor=actor,
                            remote=remote,
                            identity=identity,
                            local=getattr(model_profiles, "local_path", None),
                        )
                if method is not None:
                    method_cases.append(outcome)
                if demonstration is not None:
                    from ..learn.prepare import write_replay_admission

                    write_replay_admission(
                        output / "dataset", case, result, demonstration, simulator=identity, bundle=directory
                    )
                    verified += 1
                annexes.append(evaluation_annex(result, episode.complete))
                all_complete = all_complete and episode.complete
            except (ImportError, OSError, RuntimeError, ValueError, KeyError) as error:
                all_complete = False
                annexes.append(_campaign_failure(directory, case, error, method_cases if method is not None else None))
                print(f"rigo: {case['id']}: {error}", file=sys.stderr)
                if diagnose is not None:
                    diagnose(error)
        if not run.protocol_path.exists():
            run.write_protocol(identity, profiles)
    summary = summarize_evaluations(annexes)
    if collect:
        summary["demonstrations_verified"] = verified
    if method is not None:
        summary.update(method=method.kind, method_cases=method_cases, complete=all_complete)
    write_new_json(output / "summary.json", summary)
    status = int(
        not all_complete or any(annex["status"] != "completed" for annex in annexes) or (collect and verified == 0)
    )
    return summary, status
