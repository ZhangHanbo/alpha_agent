"""Method defaults and algorithm bridges. No scheduler or simulator imports."""

from functools import partial
from importlib.util import find_spec

from alpha_agent_sdk.contracts.v3 import HarnessSpecV3

from ..adapters import METHODS, make_harness
from ..learned import PolicyOnly
from ..development import prepare_code


def _object(**properties):
    return {"type": "object", "properties": properties, "additionalProperties": False}


def _count(limit, minimum=1):
    return {"type": "integer", "minimum": minimum, "maximum": limit}


class Method:
    def __init__(self, spec):
        self.spec = spec
        self.accepts_artifact = METHODS[spec.name].accepts_artifact

    def describe(self):
        return self.spec

    def run_trial(self, trial, model, tools, *, artifact, experience, settings):
        return make_harness(self.spec.name).run_episode(
            trial, model, tools, artifact=artifact, experience=experience, settings=settings
        )


class OnlinePractice(Method):
    """Optional warm-up on authorized layouts. Only completed debug notes can reach testing."""

    def debug_task(self, task, model, tools, *, experience, settings):
        def practice(trial):
            return self.run_trial(trial, model, tools, artifact=None, experience=experience, settings=settings)

        while task.remaining:
            result = task.run_debug_trial(practice)
            if result["success"] and result.get("program_ok") is not False:
                if result["outcome"].get("experience_update"):
                    task.apply_experience(result["trial_id"])
                break
        return None


class _Search:
    """Reserve independent search and verification layouts inside the public allowance."""

    requires_verification = True

    def __init__(self, task, searches):
        self.task = task
        self.remaining = min(searches, (task.initializations + 1) // 2)
        self.search = iter(range(self.remaining))
        self.verify = iter(range(self.remaining, task.initializations))

    def run(self, callback, *, verify=False):
        if not verify:
            self.remaining -= 1
        index = next(self.verify if verify else self.search, None)
        if index is None or not self.task.remaining:
            raise ValueError("No independent verification layout left")
        result = self.task.run_debug_trial(callback, initialization=index, verify=verify)
        return {**result, "success": result["success"] and result["program_ok"] is True}


class SearchMethod(Method):
    def debug_task(self, task, model, tools, *, experience, settings):
        bridge = _Search(task, settings.get("max_attempts", 1))
        return prepare_code(self.spec.name, bridge, model, tools, experience, settings)


def builtin_factories():
    common = ("libero-pro", "robocasa", "alphagym")
    result: dict = {"policy_only": PolicyOnly}

    def register(name, label, *, budget=0, schema=None, defaults=None, environments=common, adapter=Method, **options):
        method = METHODS[name]
        spec = HarnessSpecV3(
            name,
            "3.0",
            label=label,
            supported_environments=environments,
            supports_recovery=True,
            settings_schema=schema or _object(),
            default_settings=defaults or {},
            default_debug_trials=budget,
            supports_debugging=bool(budget) or adapter is OnlinePractice,
            requires_model=method.requires_model,
            requires_program=method.requires_program,
            requires_images=method.factory.requires_images,
            requires_artifact=method.factory.requires_artifact,
            **options,
        )
        result[name] = partial(SearchMethod if budget else adapter, spec)

    register("cap", "CaP", schema=_object(max_helpers=_count(16)), defaults={"max_helpers": 6})
    register(
        "capx",
        "CaP-X",
        schema=_object(max_turns=_count(12)),
        defaults={"max_turns": 3},
        supports_continual_learning=True,
    )
    register(
        "aspire",
        "ASPIRE · Rigo research",
        budget=6,
        schema=_object(max_attempts=_count(12)),
        defaults={"max_attempts": 3},
        experience_format="aspire",
        environments=("libero-pro", "alphagym"),
    )
    register(
        "rax",
        "RAX · Rigo research",
        budget=2,
        schema=_object(max_turns=_count(32)),
        defaults={"max_turns": 8},
    )
    register(
        "rax-online", "RAX Online · Rigo research", schema=_object(max_turns=_count(32)), defaults={"max_turns": 8}
    )
    register(
        "rpent",
        "RPent Bridge",
        requires_tool_calls=True,
        schema=_object(max_turns=_count(256)),
        defaults={"max_turns": 32},
    )
    register("sym-ex", "Sym-Ex · Frozen", experience_format="sym-ex", environments=("libero-pro",))
    register(
        "agentic_libero",
        "Agentic Libero",
        adapter=OnlinePractice,
        requires_tool_calls=True,
        supports_continual_learning=True,
        schema=_object(
            max_turns=_count(256),
            instructions={"type": "string", "maxLength": 4096},
            rsi=_object(
                max_submissions=_count(256, 0),
                editable={
                    "type": "array",
                    "items": {"type": "string", "enum": ["task_plan", "experience_prompt", "skill_program"]},
                    "uniqueItems": True,
                    "minItems": 1,
                },
            ),
        ),
        defaults={
            "max_turns": 16,
            "instructions": "",
            "rsi": {"max_submissions": 16, "editable": ["task_plan", "experience_prompt", "skill_program"]},
        },
    )
    if find_spec("cap_harness") and find_spec("cap_harness.hosted.v3"):
        from cap_harness.hosted.v3 import native_factories

        result.update(native_factories())
    return result
