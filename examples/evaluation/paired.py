"""Compare two revision limits with the paired Franka wheel. No model server or credentials.

This diagnostic checks observation, tool verification, revision accounting and native scoring.
The gripper policy cannot complete block transfer. A completed run is not a task success.
"""

import argparse
from pathlib import Path

from alpha_agent_sdk import ExperimentConfig, HarnessSpec, ModelCompletion, ModelReadiness, Rigo


class WidthModel:
    identity = {"model": "width-fixture", "revision": "1", "images": False, "tool_calls": False}

    def preflight(self):
        return ModelReadiness(ready=True)

    def complete(self, messages, *, tools=None, tool_choice=None):
        return ModelCompletion(
            model="width-fixture",
            text="0.045",
            tool_calls=[],
            usage={"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0},
        )


class GripperCheck:
    def describe(self):
        return HarnessSpec("gripper_check", "1.0", supports_development=True, supports_debugging=True)

    def prepare(self, development, model, tools, *, experience, settings):
        width = model.complete([{"role": "user", "content": "Select a gripper width in metres."}]).text
        artifact = {"skill_program": [{"tool": "gripper_set", "args": {"arm": "left", "width_m": float(width)}}]}

        def inspect(episode):
            result = episode.run_policy(artifact)
            episode.finish()
            return {"program_ok": result["program_ok"]}

        if not development.run(inspect)["outcome"]["program_ok"]:
            raise RuntimeError("Gripper diagnostic failed")
        return artifact

    def run_episode(self, episode, model, tools, *, artifact, experience, settings):
        result = episode.run_policy(artifact)
        if result["program_ok"] and episode.remaining_budget["revisions"]:
            # Launch a changed sequence on the same trial; the host charges one revision.
            result = episode.run_policy(
                {"skill_program": [{"tool": "gripper_set", "args": {"arm": "left", "width_m": 0.055}}]}
            )
        episode.finish()
        return {"program_ok": result["program_ok"]}


def paired(output: Path, local: Path | None = None):
    rigo = Rigo(local=local)
    rigo.registry.register_model("width", WidthModel())
    rigo.evaluation.registry.register(GripperCheck)
    config = ExperimentConfig(
        harness="gripper_check",
        model="width",
        tools="matched-arm",
        environment="playground.franka",
        task="block_transfer",
        revision_limits=[0, 2],
    )
    prepared = rigo.evaluation.prepare(
        config,
        case_ids=["relay-10005-left_to_right-nominal"],
        output=output / "prepare",
    )
    report = rigo.evaluation.evaluate(
        config,
        prepared=prepared,
        case_ids=["relay-10000-left_to_right-nominal"],
        output=output / "score",
    )
    if (
        report.status != "completed"
        or report.paired_count != 1
        or [row.revisions for row in report.episodes] != [0, 1]
        or not all(row.program_ok for row in report.episodes)
    ):
        raise RuntimeError(f"Check the episode evidence in {report.output}/report.json")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local", type=Path)
    options = parser.parse_args()
    result = paired(options.output, options.local)
    print("Matched pairs:", result.paired_count)
    print("Task success:", [episode.task_success for episode in result.episodes])
    print("Report:", Path(result.output) / "report.json")
