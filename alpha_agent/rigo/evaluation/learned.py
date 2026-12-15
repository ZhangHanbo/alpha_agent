"""Learning policies are selected as action tools, never as planning models."""

from alpha_agent_sdk import HarnessSpecV3


class PolicyOnly:
    def validate_selection(self, model, tools):
        if model is not None or len(tools) != 1 or tools[0].get("effect") != "learned":
            raise ValueError("policy_only requires model: null and one learned tool")

    def describe(self):
        return HarnessSpecV3("policy_only", "1.0", label="Policy only", supports_step=True, experience_format="none")

    def run_trial(self, trial, model, tools, *, artifact, experience, settings):
        (tool,) = tools.specs
        while not trial.finished:
            obs = trial.observe()["observation"]
            args = {}
            if "subgoal" in tool["parameters"].get("properties", {}):
                args["subgoal"] = obs.get("instruction") or "Complete the task"
            if "max_controls" in tool["parameters"].get("properties", {}):
                args["max_controls"] = min(trial.remaining_budget["controls"], tool.get("execute_horizon", 5))
            reply = trial.call(tool["name"], args, observation_id=obs["id"])
            receipt = reply["receipt"]
            if receipt["status"] != "ok":
                return {"stop_reason": receipt.get("reason") or receipt["status"]}
        return {"stop_reason": "trial_terminal"}

    def step_policy(self, model, tools):
        (tool,) = tools
        return tool.step_policy()


class HiveLibero:
    def describe(self):
        return {
            "name": "hive_pi05_libero",
            "version": 1,
            "description": "Execute a bounded HIVE LIBERO prefix.",
            "effect": "learned",
            "requires": ["vla_act"],
            "execute_horizon": 5,
            "environments": ["libero_classic"],
            "frame": "world",
            "units": ["normalized_delta7"],
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "required": ["subgoal", "max_controls"],
                "properties": {
                    "subgoal": {"type": "string", "minLength": 1},
                    "max_controls": {"type": "integer", "minimum": 1, "maximum": 5},
                },
            },
        }

    def execute(self, context, arguments):
        return context.action("vla_act", **arguments)


class HiveFranka:
    def describe(self):
        return {
            "name": "hive_franka",
            "version": 1,
            "effect": "learned",
            "description": "HIVE joint-space Franka policy for the native evaluator.",
            "frame": "joint",
            "units": ["rad", "m", "N"],
            "requires": ["native_step"],
            "environments": ["dual_franka"],
            "modes": ["benchmark"],
            "parameters": {"type": "object", "additionalProperties": False, "required": [], "properties": {}},
        }

    def execute(self, context, arguments):
        raise ValueError("This tool requires the AlphaGym step evaluator")

    def preflight(self):
        from .hive import franka_settings

        franka_settings()

    def step_policy(self):
        from .hive import franka_policy

        return franka_policy()


TOOLS = {"hive_pi05_libero": HiveLibero, "hive_franka": HiveFranka}
