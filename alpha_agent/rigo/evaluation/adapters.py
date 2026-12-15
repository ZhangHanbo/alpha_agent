"""Built-in v2 workflows. All program starts and native actions cross the episode port."""

from contextlib import nullcontext
from dataclasses import asdict, dataclass
from types import SimpleNamespace

from alpha_agent_sdk import HarnessSpec

from .preparation import TARGET_TASK_METHODS
from .rpent import RPent

from ...integrations.harnesses import authoring, cap
from .model import complete, program_artifact, program_prompt, public_feedback, public_prompt, uses_cap


class _Code:
    """The development port is the only way these adapters can request fresh development resets."""

    spec: HarnessSpec
    requires_artifact = False
    requires_images = False

    def describe(self):
        return self.spec

    def prepare(self, development, model, tools, *, experience=None, settings=None):
        from .development import prepare_code

        return prepare_code(self.spec.name, development, model, tools, experience or {}, settings or {})

    def run_episode(self, episode, model, tools, *, artifact=None, experience=None, settings=None):
        if artifact is None:
            raise ValueError(f"{self.spec.name} requires a frozen artifact")
        if self.spec.name == "sym-ex" and not artifact.get("sym_ex"):
            raise ValueError("Sym-Ex requires its operator library, manifest and APPROVE verdict")
        result = episode.run_policy(artifact)
        if not result["started"]:
            raise ValueError(result.get("error") or "Policy did not pass execution admission")
        episode.finish()
        return {"program_ok": result.get("program_ok"), "error": result.get("error")}


class _CaP(_Code):
    spec = HarnessSpec("cap", "2.0", supports_development=True, supports_recovery=True)

    def run_episode(self, episode, model, tools, *, artifact=None, experience=None, settings=None):
        if artifact is None:
            options = settings or {}
            messages = [
                program_prompt(
                    tools,
                    "Compose a Code-as-Policies solution using geometry and reusable helpers.",
                    options,
                    experience,
                ),
                public_prompt(episode.observe(), cap=uses_cap(tools), vision=options.get("vision", False)),
            ]
            if not uses_cap(tools) and any(item["name"] == "ee_move" for item in tools.specs):
                messages[0]["content"] += "\nExample adapter:\n" + cap.MOVE_TO_POSE_EXAMPLE
            source = authoring.python_source(authoring.model_text(complete(model, messages)))
            names = None
            reference = getattr(tools, "policy_reference", None)
            if isinstance(reference, dict):
                names = {name for key in ("tools", "constructors", "injected") for name in reference.get(key, ())}
            if not uses_cap(tools) or names is not None:
                author = SimpleNamespace(complete=lambda prompt: complete(model, prompt))
                source = cap.with_helpers(source, author, tools, options, messages, available_names=names)
            artifact = program_artifact(source, tools)
        return super().run_episode(episode, model, tools, artifact=artifact)


class _CaPX(_Code):
    spec = HarnessSpec(
        "capx",
        "2.0",
        supports_development=True,
        supports_debugging=True,
        supports_recovery=True,
        supports_continual_learning=True,
    )
    requires_images = True

    def run_episode(self, episode, model, tools, *, artifact=None, experience=None, settings=None):
        if artifact is not None:
            return super().run_episode(episode, model, tools, artifact=artifact)
        options = settings or {}
        turns = authoring.positive_count(options, "max_turns", 3, 12)
        messages = [
            program_prompt(
                tools,
                "Inspect RGB evidence and write a Python policy. On later turns return FINISH or REGENERATE "
                "followed by a revised script using public execution feedback. The scene persists between programs.",
                options,
                experience,
            )
        ]
        result = {}
        source = None
        for turn in range(turns):
            if episode.finished:
                break
            with episode.debugging() if turn else nullcontext():
                messages.append(public_prompt(episode.observe(), cap=uses_cap(tools), require_images=True))
                text = authoring.model_text(complete(model, messages))
                if turn and text == "FINISH":
                    break
                candidate = authoring.python_source(text.removeprefix("REGENERATE\n"))
            result = episode.run_policy(program_artifact(candidate, tools))
            if result.get("started", True):
                source = candidate
            if episode.finished or (source is not None and episode.remaining_budget.get("revisions") == 0):
                break
            messages.extend(
                [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": "Execution feedback: " + public_feedback(result)},
                ]
            )
        episode.finish()
        outcome = {"program_ok": result.get("program_ok"), "error": result.get("error")}
        if source and result.get("program_ok") is True:
            # Only offer a candidate to the host. Independent runs ignore it.
            outcome["experience_update"] = {"previous_controller.py": source}
        return outcome


class _Aspire(_Code):
    spec = HarnessSpec("aspire", "2.0", supports_development=True, supports_recovery=True)
    requires_artifact = True


class _Rax(_Code):
    spec = HarnessSpec("rax", "2.0", supports_development=True, supports_recovery=True)
    requires_artifact = True


class _OnlineRax:
    """Rigo research variant using the exploration loop directly on scoring observations."""

    spec = HarnessSpec("rax-online", "2.0", supports_recovery=True)
    requires_artifact = False
    requires_images = False

    def describe(self):
        return self.spec

    def run_episode(self, episode, model, tools, *, artifact, experience, settings):
        from .development import rax_actions

        if artifact is not None:
            raise ValueError("Use rax to execute a frozen controller")
        trace, _ = rax_actions(episode, model, tools, experience, settings, online=True)
        episode.finish()
        return {"online_calls": len(trace)}


class _SymEx(_Code):
    # Studio produces the approved, frozen bundle through its existing independent review.
    spec = HarnessSpec("sym-ex", "2.0", supports_recovery=True)
    requires_artifact = True


class _AgenticLibero:
    spec = HarnessSpec(
        "agentic_libero",
        "2.0",
        supports_debugging=True,
        supports_recovery=True,
        supports_continual_learning=True,
    )
    requires_artifact = False
    requires_images = False

    def describe(self):
        return self.spec

    def run_episode(self, episode, model, tools, *, artifact=None, experience=None, settings=None):
        from .agentic import run_agentic

        if artifact is not None:
            raise ValueError("Agentic Libero uses online decisions and read-only experience, not an imported program")
        return run_agentic(episode, model, tools, experience or {}, settings or {})


@dataclass(frozen=True)
class MethodInfo:
    label: str
    factory: type
    workflow: str
    accepts_artifact: bool
    requires_model: bool

    @property
    def requires_program(self):
        return issubclass(self.factory, _Code)


# One reviewed method catalog. V3 adds lifecycle settings to these algorithm facts.
METHODS = {
    _CaP.spec.name: MethodInfo(
        "CaP", _CaP, "Generate once or execute a frozen program", accepts_artifact=True, requires_model=True
    ),
    _CaPX.spec.name: MethodInfo(
        "CaP-X", _CaPX, "Revise from public feedback in the current trial", accepts_artifact=True, requires_model=True
    ),
    _Aspire.spec.name: MethodInfo(
        "ASPIRE",
        _Aspire,
        "Task-specific repair and independent verification, then frozen scoring",
        accepts_artifact=True,
        requires_model=True,
    ),
    _Rax.spec.name: MethodInfo(
        "RAX",
        _Rax,
        "RAX frozen-controller subset: task-specific exploration, compilation and rehearsal, then frozen scoring",
        accepts_artifact=True,
        requires_model=True,
    ),
    _OnlineRax.spec.name: MethodInfo(
        "RAX online (Rigo research)",
        _OnlineRax,
        "Decide on each scoring observation with the Rigo RAX exploration loop",
        accepts_artifact=False,
        requires_model=True,
    ),
    RPent.spec.name: MethodInfo(
        "RPent (Rigo planner bridge)",
        RPent,
        "RPent-style API planner using the Rigo model and tool ports in simulation",
        accepts_artifact=False,
        requires_model=True,
    ),
    _SymEx.spec.name: MethodInfo(
        "Sym-Ex", _SymEx, "Execute an independently approved frozen policy", accepts_artifact=True, requires_model=False
    ),
    _AgenticLibero.spec.name: MethodInfo(
        "Agentic Libero",
        _AgenticLibero,
        "Online decisions and executable skill revision",
        accepts_artifact=False,
        requires_model=True,
    ),
}


def make_harness(name: str):
    if name not in METHODS:
        raise ValueError(f"Unknown built-in harness {name!r}")
    return METHODS[name].factory()


def list_harnesses():
    """supports_debugging describes the scored episode, never the prior task-specific work."""
    return [
        {
            **asdict(cls.spec),
            "id": name,
            "label": info.label,
            "target_task_debugging": name in TARGET_TASK_METHODS,
            "frozen_scoring": cls.requires_artifact,
            "debugging_scope": (
                "target_task_preparation"
                if name in TARGET_TASK_METHODS
                else "scored_episode"
                if cls.spec.supports_debugging
                else "none"
            ),
            "workflow": info.workflow,
            "requires_artifact": cls.requires_artifact,
            "requires_images": cls.requires_images,
            "environments": ["libero-pro"] if name == "sym-ex" else ["libero-pro", "robocasa"],
        }
        for name, info in METHODS.items()
        for cls in (info.factory,)
    ]


specs = list_harnesses
