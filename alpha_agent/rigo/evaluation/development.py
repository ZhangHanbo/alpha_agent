"""Prepare reusable programs on assigned cases, accounting separately for target-task work."""

from collections.abc import Mapping
from contextlib import nullcontext
from copy import deepcopy
import json
from time import monotonic
from uuid import uuid4

from alpha_agent_sdk.contracts.harness import require_active_harness

from ...integrations.harnesses import authoring
from ..core.digest import fingerprint
from .metrics import _total
from .model import complete, context, program_artifact, program_prompt, public_feedback, public_prompt, uses_cap
from .preparation import TARGET_TASK_METHODS, preparation_role, provenance
from .protocol import Halt


def _replay(artifact):
    def verify(episode):
        result = episode.run_policy(artifact)
        episode.finish()
        return {"error": result.get("error"), "program_ok": result.get("program_ok")}

    return verify


def rax_actions(episode, model, tools, experience, options, *, online):
    """A bounded tool loop shared by frozen-controller search and the online Rigo variant."""
    task = None
    instruction = (
        "Complete the task using one declared tool per turn. Replan from verified effects. Select finish to stop."
        if online
        else "Explore using one declared tool per decision. Inspect receipts. Select finish when ready to compile."
    )
    trace = []
    functions = [
        {"type": "function", "function": {k: spec[k] for k in ("name", "description", "parameters")}}
        for spec in tools.specs
    ]

    functions.append(
        {
            "type": "function",
            "function": {
                "name": "finish",
                "description": "End this decision loop.",
                "parameters": {"type": "object", "additionalProperties": False},
            },
        }
    )

    messages = [
        {
            "role": "system",
            "content": instruction + context(experience),
        }
    ]
    for _ in range(authoring.positive_count(options, "max_turns", 8, 32)):
        if episode.finished:
            break
        view = episode.observe()
        task = view["observation"]["instruction"]
        messages.append(public_prompt(view, cap=uses_cap(tools), vision=options.get("vision", True)))
        calls = complete(model, messages, tools=functions).tool_calls
        if not calls:
            break
        if len(calls) != 1:
            raise ValueError("RAX expects a single tool per decision")
        item = calls[0]["function"]
        name = item["name"]
        arguments = json.loads(item["arguments"])
        if name == "finish" and not arguments:
            break
        if name not in {spec["name"] for spec in tools.specs} or not isinstance(arguments, dict):
            raise ValueError("RAX selected an undeclared tool or invalid arguments")
        result = episode.call(name, arguments, observation_id=view["observation"]["id"])
        row = {"tool": name, "args": arguments, "receipt": authoring.public_text(result["receipt"])[:8192]}
        trace.append(row)
        messages.append({"role": "user", "content": "Public result: " + json.dumps(row)})
    return trace, task


def _rax(development, model, tools, experience, options):
    ready = {}

    def explore(episode):
        ready["trace"], ready["instruction"] = rax_actions(episode, model, tools, experience, options, online=False)
        ready["prompt"] = program_prompt(
            tools,
            "Compile a reusable controller from the trace. Re-ground at runtime, verify receipts "
            "and include failure recovery where appropriate.",
            options,
            experience,
            entrypoint="main",
        )
        episode.finish()
        return {}

    development.run(explore)
    trace = ready["trace"]
    if not trace:
        raise ValueError("RAX exploration produced no tool evidence")
    messages = [
        ready["prompt"],
        {"role": "user", "content": json.dumps({"instruction": ready["instruction"], "exploration": trace})},
    ]
    source = authoring.python_source(authoring.model_text(complete(model, messages)))
    artifact = program_artifact(source, tools, entrypoint="main")
    if not development.run(_replay(artifact), verify=True)["success"]:
        raise ValueError("RAX controller failed fresh-reset rehearsal")
    return artifact


def prepare_code(name, development, model, tools, experience, settings):
    """Use a new development trial for every draft, and a disjoint case for verification."""
    if name == "rax":
        return _rax(development, model, tools, experience, settings)
    feedback = []
    artifact = None

    def draft(episode):
        with episode.debugging() if feedback else nullcontext():
            return generate_and_execute(episode)

    def generate_and_execute(episode):
        nonlocal artifact
        messages = [
            program_prompt(
                tools,
                "Develop one complete policy from a fresh reset. Use previous failure evidence to repair it. "
                "All earlier steps must work again.",
                settings,
                experience,
            ),
            *feedback,
            public_prompt(episode.observe(), cap=uses_cap(tools), vision=settings.get("vision", True)),
        ]
        source = authoring.python_source(authoring.model_text(complete(model, messages)))
        artifact = program_artifact(source, tools)
        result = episode.run_policy(artifact)
        evidence = public_feedback(result)
        if not episode.finished:
            evidence += "\n" + authoring.public_text(episode.observe())[:4096]
        feedback[:] = [
            {"role": "assistant", "content": source},
            {"role": "user", "content": "Previous development evidence: " + evidence},
        ]
        episode.finish()
        return {"program_ok": result.get("program_ok"), "error": result.get("error")}

    # The task search budget is separate from the scored episode revision limit.
    count = authoring.positive_count(settings, "max_attempts", 3, 12) if name == "aspire" else development.remaining
    for _ in range(count):
        if not development.remaining:
            break
        if not development.run(draft)["success"]:
            continue
        if not development.requires_verification or development.run(_replay(artifact), verify=True)["success"]:
            return artifact
        feedback.append({"role": "user", "content": "Replay of that exact draft failed fresh-reset verification."})
    raise ValueError(f"No {name} program passed the assigned development and verification cases")


class _DevelopmentModel:
    def __init__(self, model, cancelled):
        self.base, self.cancelled = model, cancelled
        self.requests = []
        self.initial_generation_s = None

    @property
    def identity(self):
        return getattr(self.base, "identity", None)

    def preflight(self):
        return self.base.preflight()

    def complete(self, *args, **kwargs):
        if self.cancelled():
            raise Halt("cancelled")
        started = monotonic()
        record = {}
        self.requests.append(record)
        try:
            reply = self.base.complete(*args, **kwargs)
            usage = reply.get("usage") if isinstance(reply, Mapping) else getattr(reply, "usage", None)
            record.update(dict(usage or {}))
            return reply
        finally:
            record["latency_s"] = monotonic() - started
            if self.initial_generation_s is None and not kwargs.get("tools"):
                self.initial_generation_s = record["latency_s"]

    def metrics(self, offset=0):
        requests = self.requests[offset:]
        return {
            "model_calls": len(requests),
            "model_latency_s": _total(requests, "latency_s"),
            "cost_usd": _total(requests, "cost_usd"),
            "gpu_s": _total(requests, "gpu_s"),
            "input_tokens": _total(requests, "input_tokens", "prompt_tokens"),
            "output_tokens": _total(requests, "output_tokens", "completion_tokens"),
        }


class _CallbackHarness:
    def __init__(self, harness, callback):
        self.harness, self.callback = harness, callback

    def describe(self):
        return self.harness.describe()

    def run_episode(self, episode, model, tools, **kwargs):
        return self.callback(episode)


class _Development:
    def __init__(self, config, harness, model, *, tools, backend_factory, experience, emit, cancelled):
        self.config, self.harness, self.model = config, harness, model
        self.emit = emit
        self.options = dict(tools=tools, experience=experience, cancelled=cancelled, backend_factory=backend_factory)
        cases = config["cases"]
        if not cases or len(set(map(fingerprint, cases))) != len(cases):
            raise ValueError("The preparation pool requires distinct cases")
        if any(case.get("partition", "development") != "development" for case in cases):
            raise ValueError("The preparation pool may only contain development cases")
        self.requires_verification = harness.describe().name in TARGET_TASK_METHODS
        if self.requires_verification and len(cases) < 2:
            raise ValueError("Provide at least two independent development seeds for verification")
        split = {"aspire": (len(cases) + 1) // 2, "rax": len(cases) - 1}.get(harness.describe().name, len(cases))
        self.limits = {
            "attempts": min(split, config.get("settings", {}).get("max_attempts", 3))
            if harness.describe().name == "aspire"
            else 1
            if harness.describe().name == "rax"
            else split,
            "verifications": 1 if harness.describe().name == "rax" else len(cases) - split,
        }
        self.development = iter(cases[:split])
        self.verification = iter(cases[split:])
        self.remaining = split
        self.trials = []
        self.resets = set()
        self.candidate = None
        self.revisions = 0

    def _record(self, row, verify):
        """Only host-confirmed starts can replace the previous executable."""
        revision = None
        launched = [p for trial in row["trials"] for p in trial["programs"] if p["started"]]
        for program in launched:
            digest = program["digest"]
            if self.candidate is not None and digest != self.candidate:
                self.revisions += 1
            self.candidate = digest
            revision = self.revisions
            program["preparation_revision"] = revision
        row.update(
            verification=verify,
            preparation_revision=revision,
            program_started=bool(launched),
            candidate_digest=self.candidate if launched else None,
        )
        self.trials.append(row)

    def run(self, trial, *, verify=False):
        from . import run_single

        case = next(self.verification if verify else self.development, None)
        if case is None:
            raise ValueError("Assigned development or verification cases exhausted")
        if not verify:
            self.remaining -= 1
        request_offset = len(self.model.requests)

        def forward(kind, data):
            if kind == "trial.ready" and verify:
                reset = data.get("reset_digest")
                if not reset or reset in self.resets:
                    raise ValueError("Independent verification requires a distinct realized reset witness")
            # Stamp the final row with costs and revisions before it becomes durable.
            if self.emit and kind != "episode.completed":
                self.emit(kind, data)

        row = run_single(
            self.config,
            emit=forward,
            case=case,
            limit=0,
            model_factory=lambda: self.model,
            harness_factory=lambda: _CallbackHarness(self.harness, trial),
            **self.options,
        )
        if self.trials and not verify:
            row["debug_s"] += row["reset_s"]
        row.update(self.model.metrics(request_offset))
        self._record(row, verify)
        if self.emit:
            self.emit("episode.completed", deepcopy(row))
        if row["status"] in {"interrupted", "cancelled"}:
            raise Halt("cancelled")
        if row["status"] == "failed":
            raise ValueError(row.get("error") or "Preparation trial failed")
        reset = row.get("reset_digest")
        if reset:
            self.resets.add(reset)
        return {
            "status": row["status"],
            "success": row["status"] == "completed" and row["task_success"] is True and row.get("program_ok") is True,
            "outcome": row.get("outcome"),
        }

    def metrics(self, started):
        return {
            "elapsed_s": monotonic() - started,
            "trials": len(self.trials),
            "limits": self.limits,
            "attempts": sum(not row["verification"] for row in self.trials),
            "program_starts": sum(row["program_started"] for row in self.trials),
            "development_revisions": self.revisions,
            "controls": sum(row["controls"] for row in self.trials),
            "calls": sum(row["calls"] for row in self.trials),
            "verifications": sum(row["verification"] for row in self.trials),
            "debug_s": sum(row["debug_s"] for row in self.trials),
            "initial_generation_s": self.model.initial_generation_s,
            "execution_s": sum(row["execution_s"] for row in self.trials),
            "reset_s": sum(row["reset_s"] for row in self.trials),
            "seeds": [row["seed"] for row in self.trials],
            **self.model.metrics(),
        }


def run_development(
    config,
    *,
    backend_factory,
    harness_factory,
    model_factory,
    tools,
    experience=None,
    emit=None,
    cancelled=None,
):
    """Return a frozen candidate and the evidence needed to audit its development cost."""
    started = monotonic()
    harness = harness_factory()
    spec = harness.describe()
    require_active_harness(spec.name)
    if not spec.supports_development:
        raise ValueError("This method has no preparation workflow")
    config = deepcopy(config)
    config["id"] = config.get("id") or uuid4().hex
    config["episode_role"] = preparation_role(spec.name, config.get("episode_role"))
    cancelled = cancelled or (lambda: False)
    model = _DevelopmentModel(model_factory(), cancelled)
    development = _Development(
        config,
        harness,
        model,
        tools=tools,
        backend_factory=backend_factory,
        experience=experience,
        emit=emit,
        cancelled=cancelled,
    )
    result: dict = {"status": "failed"}
    try:
        artifact = harness.prepare(
            development,
            model,
            tools,
            experience=deepcopy(experience or {}),
            settings=deepcopy(config.get("settings", {})),
        )
        if not artifact:
            raise ValueError("No artifact was prepared")
        if cancelled():
            raise Halt("cancelled")
        result["status"] = "completed"
    except Exception as exc:
        if cancelled() or isinstance(exc, Halt) and exc.reason == "cancelled":
            result["status"] = "cancelled"
        result["error"] = str(exc)
        raise
    finally:
        result["metrics"] = development.metrics(started)
        if emit:
            emit("development.completed", deepcopy(result))
    return {
        "artifact": artifact,
        "trials": development.trials,
        "metrics": result["metrics"],
        "provenance": provenance(config, spec, artifact, result["metrics"], development.trials),
    }
