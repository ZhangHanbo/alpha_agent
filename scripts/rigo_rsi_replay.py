"""Deterministic function-call fixtures over two native Franka development cases. Simulation only."""

import argparse
from pathlib import Path

from alpha_agent.rigo.app.campaign import run_campaign
from alpha_agent.rigo.app.harnesses import harness_config, make_harness_run
from alpha_agent.rigo.app.matrix import plan
from alpha_agent.rigo.core.digest import fingerprint
from alpha_agent.rigo.core.jsonio import read_json, write_new_json
from alpha_agent.rigo.recording import validate_bundle


def _client(actions):
    import json
    import httpx
    from alpha_agent.rigo.drivers.chat import ChatClient, ChatProfile

    responses = iter(actions)

    def fixture(request):
        body = json.loads(request.content)
        if body.get("tool_choice") == "required":
            name, args = "acknowledge", {"color": "blue"}
        else:
            name, args = next(responses)
        function = {"name": name, "arguments": json.dumps(args)}
        message = {"tool_calls": [{"id": "fixture", "type": "function", "function": function}]}
        return httpx.Response(
            200, json={"model": "fixture", "choices": [{"message": message, "finish_reason": "tool_calls"}]}
        )

    return ChatClient(
        ChatProfile("https://fixture.invalid", "fixture", images=True, tool_calls=True),
        transport=httpx.MockTransport(fixture),
    )


def main():

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    trial = plan(args.local)
    edit = (
        "revise",
        {
            "task_plan": "Observe the source arm",
            "experience_prompt": "Check the new frame",
            "skill_program": [{"tool": "focus_view", "args": {"camera": "base_0_rgb"}}],
        },
    )
    probe = ("ee_move", {"arm": "left", "position": [0.0, 0.0, 0.4]})
    stop = ("finish", {})
    fixtures = {
        "frozen": (0, [edit, stop], []),
        "rejected": (1, [("revise", {"skill_program": [{"tool": "reset", "args": {}}]}), edit, stop], ["rejected"]),
        "active": (1, [probe, edit, ("run_skill", {}), stop], ["activated"]),
        "rollback": (2, [edit, ("revise", {"rollback_to": fingerprint({})}), stop], ["activated", "activated"]),
    }
    report = {"driver": "scripted_model_fixture", "environment": "native_franka", "runs": []}
    for name, (limit, actions, decisions) in fixtures.items():
        config = trial["cells"]["A"]["config"]
        config["model"] = {"profile": "mock-http"}
        config["harness"]["settings"]["rsi"] = {"max_revisions_per_episode": limit}
        cases = trial["cases"]
        method = make_harness_run(config, model=_client(actions * len(cases)))
        run = root / name
        resolved = harness_config(config)
        method.prepare(resolved, cases, run, partition="development")
        _, code = run_campaign(resolved, cases, run, method=method)
        if code:
            raise RuntimeError(f"Incomplete fixture {name}")
        for directory in sorted((run / "episodes").iterdir()):
            method_log = read_json(directory / "method.json")
            result = read_json(directory / "result.json")
            rsi = method_log["rsi"]
            records = rsi["revisions"]
            if (
                [item["decision"] for item in records] != decisions
                or rsi["revisions_used"] != limit
                or not validate_bundle(directory)["valid"]
                or (records and records[0]["parent_sha256"] != fingerprint({}))
                or (name != "active" and rsi["active_sha256"] != fingerprint({}))
                or (name == "active" and len(method_log["executed_requests"]) != 2)
            ):
                raise ValueError(f"Invalid revision trace in {directory}")
            report["runs"].append(
                dict(
                    name=name,
                    case=result["case_id"],
                    episode_id=result["episode_id"],
                    controls=result["controls"],
                    calls=result["calls"],
                    rsi=rsi,
                )
            )
    write_new_json(root / "rsi.json", report)


if __name__ == "__main__":
    main()
