"""A trusted V3 harness example that requires no model or private Rigo imports."""

from alpha_agent_sdk import ExperimentConfigV3, HarnessSpecV3, Rigo, TrialPort


class InspectTrial:
    """Exercise the observation contract. The native judge determines success."""

    def describe(self):
        return HarnessSpecV3(
            "inspect_trial",
            "1.0",
            label="Observation check",
            supported_environments=("alphagym",),
            supports_debugging=True,
            default_debug_trials=1,
            default_test_trials=2,
            settings_schema={
                "type": "object",
                "additionalProperties": False,
                "properties": {"inspect_twice": {"type": "boolean"}},
            },
            default_settings={"inspect_twice": False},
        )

    @staticmethod
    def inspect(trial: TrialPort):
        observation = trial.observe()["observation"]
        return {"observation_id": observation["id"]}

    def debug_task(self, task, model, tools, *, experience, settings):
        if task.remaining:
            task.run_debug_trial(self.inspect, initialization="next")
        return None

    def run_trial(self, trial, model, tools, *, artifact, experience, settings):
        result = self.inspect(trial)
        if settings["inspect_twice"]:
            result = self.inspect(trial)
        trial.finish()
        return result


def example():
    rigo = Rigo()
    rigo.evaluation.registry.register(InspectTrial)
    config = ExperimentConfigV3(
        harness={"name": "inspect_trial", "settings": {"inspect_twice": True}},
        tasks=[{"environment": "playground.franka", "task": "block_transfer"}],
    )
    return rigo, config


if __name__ == "__main__":
    host, config = example()
    print(host.evaluation.plan(config).to_dict())
