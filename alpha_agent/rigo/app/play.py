"""Run one unscored open task through the normal hosted episode."""

from ..contracts.open_task import is_open_tabletop, parse_open_case
from ..core.jsonio import write_new_json
from ..recording import finish_run, start_run
from .runs import build_manifest, dependency_sources
from .drivers import drive_configured_episode
from .episodes import hosted_episode
from .evaluation import episode_provenance, summarize_evaluations
from .policy import session_policy
from .plugins import resolve_plugin_policy


def play_case(config):
    if not is_open_tabletop(config):
        raise ValueError("rigo play requires an Open Tabletop configuration")
    cases = config.get("cases", [])
    if not isinstance(cases, list) or len(cases) != 1:
        raise ValueError("rigo play requires exactly one open case")
    runtime, _ = session_policy(config)
    if config.get("step_mode") or runtime["mode"] not in {"bounded_auto", "observe", "shadow"}:
        raise ValueError(
            "Interactive approvals require the console. Headless play supports bounded_auto, observe, or shadow."
        )
    if config.get("policy", {}).get("kind") not in {"model", "remote_model", "plugin"}:
        raise ValueError(
            "Headless play requires a local or SSH model or an enabled plugin. Use the console for Manual, Codex, or Claude Code."
        )
    return parse_open_case(cases[0])


def play(config, output, *, model_profiles, argv=()):
    case = play_case(config)
    config = model_profiles.resolved_config(config)
    if config["policy"]["kind"] == "plugin":
        config = resolve_plugin_policy(config, model_profiles.local_path)
    policy = config["policy"]
    driver = policy["kind"]
    output.mkdir(parents=True)
    run = start_run(output, config, argv=argv, dependencies=dependency_sources(config), client=driver)
    try:
        with hosted_episode(config, case, output / "episodes" / "00000", driver=driver) as episode:
            remote = model_profiles.prepare(policy.get("profile")) if driver == "remote_model" else None
            write_new_json(
                output / "protocol.json",
                build_manifest(
                    config,
                    [case],
                    episode.adapter.identity,
                    {case["id"]: episode_provenance(episode)},
                    driver,
                ),
            )
            result = episode.save(
                drive_configured_episode(
                    episode, config, case, remote=remote, local=getattr(model_profiles, "local_path", None)
                )
            )
        summary = summarize_evaluations([result["evaluator_annex"]])
        write_new_json(output / "summary.json", summary)
        return {key: result[key] for key in ("case_id", "status", "reason", "score", "calls", "controls")}
    finally:
        finish_run(output, run)
