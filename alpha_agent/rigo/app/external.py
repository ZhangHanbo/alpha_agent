"""Run an external MCP client against one hosted Rigo episode."""

from contextlib import contextmanager
from secrets import token_urlsafe

from ..core.jsonio import write_new_json
from .episodes import hosted_episode
from .evaluation import episode_provenance, evaluation_annex, summarize_evaluations
from .runs import RecordedRun


@contextmanager
def attached_client(episode, driver, *, record_policy_view=False, **driver_options):
    """Run a CLI against an already hosted episode and expose its live bridge."""
    from ..drivers.external import run_attached
    from ..interfaces.transports.mcp.http import attach_http

    token = token_urlsafe(32)
    with attach_http(
        episode.session, token, on_finish=episode.bundle.persist_result, record_policy_view=record_policy_view
    ) as (url, bridge):
        yield run_attached(driver, url=url, token=token, bundle=episode.bundle, **driver_options), bridge


def finish_attached_episode(episode, client, bridge):
    """Record the native result and classify clients that leave without finishing."""
    if client["status"] == "completed" and not bridge.explicit_finish:
        client["status"] = "client_eof"
    return episode.finish(client["status"], complete=client["status"] == "completed")


def run_external(config, case, output, *, driver, partition, model=None, timeout=900, argv=(), diagnose=None):
    if config.get("step_mode"):
        raise ValueError("Step approvals require the console")
    if config.get("policy", {}).get("kind") == "plugin":
        raise ValueError("Choose an external client or a decision plugin")
    run = RecordedRun(output, config, [case], client=driver, partition=partition)
    result = {"driver": driver, "case_id": case["id"], "status": "infrastructure_error"}

    def client_details():
        return {"driver": driver, "version": result.get("client_version")}

    with run.record(argv=argv, client_details=client_details):
        try:
            with hosted_episode(config, case, run.episode_path(0), driver=driver) as episode:
                run.write_protocol(episode.adapter.identity, {case["id"]: episode_provenance(episode)})
                with attached_client(episode, driver, model=model, timeout=timeout) as (client, bridge):
                    result.update(client)
                native = finish_attached_episode(episode, result, bridge)
                result["native_result"] = {
                    key: value for key, value in native.items() if key not in {"history", "evaluator_annex"}
                }
            annex = evaluation_annex(native, episode.complete)
            write_new_json(output / "summary.json", summarize_evaluations([annex]))
        except (ImportError, OSError, RuntimeError, ValueError, KeyError) as error:
            result.update(status="infrastructure_error", error=str(error))
            if diagnose is not None:
                diagnose(error)
    write_new_json(output / "external-result.json", result)
    return result
