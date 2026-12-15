"""Bind an independent harness, model endpoint, and tools to hosted Rigo episodes."""

from contextlib import contextmanager, nullcontext
from copy import deepcopy
from importlib import import_module
from pathlib import Path
from time import monotonic
from warnings import warn

from ..contracts.harness import DEFAULT_HARNESS, HARNESS_VERSION
from ..core.digest import fingerprint, is_sha256
from ..core.jsonio import read_json, write_new_json
from ..drivers.chat import ChatClient
from ..runtime.drive import actor_context
from ..runtime.tools.bindings import DEFAULT_PROFILES, ToolBindings, canonical_profile
from ..runtime.tools.definitions import resolve
from ..runtime.tools.registry import tool_specs
from . import inference
from .inference import api_profile_names as api_profile_names
from .episodes import hosted_episode
from .evaluation import episode_provenance, select_cases
from .registry import open_backend
from .runs import RecordedRun


_HARNESSES = {name: f"alpha_agent.integrations.harnesses.{name}" for name in DEFAULT_PROFILES}
_ARTIFACT_VERSION = "rigo.harness-artifact/v1"


def _binding(kind):
    if not isinstance(kind, str) or kind not in _HARNESSES:
        raise ValueError(f"Unknown harness {kind!r}")
    return import_module(_HARNESSES[kind])


def describe(kind=DEFAULT_HARNESS):
    """Describe one reviewed adapter without loading a model or starting an environment."""
    binding = _binding(kind)
    return {
        "contract": HARNESS_VERSION,
        "kind": kind,
        "default_profile": DEFAULT_PROFILES[kind],
        "prepare": callable(getattr(binding, "prepare", None)),
        **binding.describe(),
    }


def api_client(name, local=None):
    return inference.api_client(name, local, factory=ChatClient)


class EpisodePort:
    """Policy-visible view and dispatcher, without reset, backend, or score methods."""

    def __init__(self, session, bindings, *, record_policy_view=False):
        self._session = session
        self._bindings = bindings
        self._record_policy_view = record_policy_view
        self._request = 0
        self._observed_id = session.observation["id"]
        self.explicit_finish = False
        self.executed_requests = []
        self.observation_reads = []

    @property
    def bindings(self):
        return self._bindings

    @property
    def finished(self):
        return self._session.finished

    @property
    def simulation(self):
        return self._session.simulation

    def observe(self):
        started = monotonic()
        snapshot = deepcopy(self._session.context())
        self._observed_id = snapshot["observation"]["id"]
        snapshot["tools"] = deepcopy(self._bindings.specs)
        snapshot["episode_finished"] = self.finished
        self.observation_reads.append({"observation_id": self._observed_id, "elapsed_s": monotonic() - started})
        return snapshot

    def call(self, tool, args, *, observation_id=None, intent=None, phase=None, proposal_id=None):
        if tool == "observe" and not args:
            return self.observe()
        if tool == "finish" and not args:
            return self.finish()
        view, _ = self.call_with_request(
            tool, args, observation_id=observation_id, intent=intent, phase=phase, proposal_id=proposal_id
        )
        return view

    def call_with_request(self, tool, args, *, observation_id=None, intent=None, phase=None, proposal_id=None):
        target, arguments = self._bindings.resolve(tool, args)
        if observation_id is None and not self.simulation:
            raise ValueError("A real tool call requires the observation_id used for the decision")
        request_id = f"harness-{self._request:05d}"
        self._request += 1
        action = {
            "request_id": request_id,
            "observation_id": self._observed_id if observation_id is None else observation_id,
            "tool": target,
            "args": arguments,
        }
        action.update(
            {
                key: value
                for key, value in {"intent": intent, "phase": phase, "proposal_id": proposal_id}.items()
                if value is not None
            }
        )
        options = {}
        if self._record_policy_view:
            options["policy_observation"] = actor_context(self._session.context())["observation"]
        receipt = self._session.dispatch(action, **options)
        self.executed_requests.append({"tool": target, "request_id": request_id})
        self._bindings.validate_receipt(tool, receipt)
        return {**self.observe(), "receipt": deepcopy(receipt)}, action

    def finish(self):
        if not self.explicit_finish:
            options = {}
            if self._record_policy_view:
                options = {"sample": {}, "policy_observation": actor_context(self._session.context())["observation"]}
            self._session.finish("policy_stop", **options)
            self.explicit_finish = True
        return {"episode_finished": True}


class DevelopmentEpisodes:
    """Run bounded development trials with a distinct program verification case."""

    def __init__(self, harness, config, cases, output):
        self.harness = harness
        self.config = config
        self.recorded_run = RecordedRun(
            output, config, cases, partition="development", client=harness.kind, policy_identity=harness.identity
        )
        split = (len(cases) + 1) // 2 if harness.kind == "aspire" else len(cases) - 1
        self.development = iter(enumerate(cases[:split]))
        self.verification = iter(enumerate(cases[split:], start=split))
        self.profiles = {}
        self.identity = {}
        self.reset_witnesses = set()
        self.tool_digest = None
        self.trials = []

    @contextmanager
    def record(self):
        with self.recorded_run.record():
            try:
                yield self
            finally:
                self.recorded_run.write_protocol(self.identity, self.profiles)

    def run(self, trial, *, verify=False):
        selection = next(self.verification if verify else self.development, None)
        if selection is None:
            raise ValueError("The selected development or verification cases have been exhausted")
        index, case = selection
        directory = self.recorded_run.episode_path(index)
        with hosted_episode(self.config, case, directory, driver=self.harness.kind) as episode:
            self.identity = episode.adapter.identity
            profile = self.profiles[case["id"]] = episode_provenance(episode)
            reset = profile.get("realized_reset_sha256")
            if verify and reset and reset in self.reset_witnesses:
                raise ValueError("Harness verification aliases a development reset")
            if reset:
                self.reset_witnesses.add(reset)
            port = self.harness.port(episode)
            if self.tool_digest and self.tool_digest != port.bindings.digest:
                raise ValueError("Harness tool bindings changed during preparation")
            self.tool_digest = port.bindings.digest
            write_new_json(directory / "tool-bindings.json", port.bindings.evidence)
            with self.harness.model_window(episode):
                outcome = trial(port)
            result = episode.finish()
            score = result.get("score") or {}
            trial_result = {
                "success": score.get("scored") is not False
                and score.get("success") is True
                and not outcome.get("error"),
                "status": result["status"],
                "outcome": outcome,
            }
            self.trials.append(
                {
                    "case_id": case["id"],
                    "verification": verify,
                    "realized_reset_sha256": reset,
                    "success": trial_result["success"] and episode.complete and port.explicit_finish,
                }
            )
            write_new_json(directory / "method.json", trial_result)
            return trial_result


def _unpack_artifact(kind, document):
    if document is None:
        return None, None
    if "version" not in document and isinstance(document.get("program"), str):
        warn("Legacy harness artifact lacks preparation evidence and is ineligible for qualification", stacklevel=3)
        return document, None
    unsigned = {key: value for key, value in document.items() if key != "sha256"}
    if document.get("version") != _ARTIFACT_VERSION or document.get("sha256") != fingerprint(unsigned):
        raise ValueError("Unknown harness artifact version or invalid checksum")
    artifact, evidence = document.get("artifact"), document.get("preparation")
    if not isinstance(artifact, dict) or not isinstance(evidence, dict) or evidence.get("kind") != kind:
        raise ValueError("Frozen artifact does not match the requested harness")
    trials = evidence.get("trials")
    if not is_sha256(evidence.get("tool_bindings_sha256")) or not isinstance(trials, list) or not trials:
        raise ValueError("Missing harness preparation evidence")
    if any(
        not isinstance(t, dict)
        or not t.get("case_id")
        or (t.get("realized_reset_sha256") is not None and not is_sha256(t["realized_reset_sha256"]))
        for t in trials
    ):
        raise ValueError("Invalid harness preparation evidence")
    return artifact, evidence


class HarnessRun:
    def __init__(self, kind, binding, model, settings, tool_settings, artifact=None):
        self.kind = kind
        self.binding = binding
        self.model = model
        self.settings = settings
        self.tool_settings = tool_settings
        self.artifact, self.preparation = _unpack_artifact(kind, artifact)
        self.qualification = False

    @property
    def identity(self):
        return {
            "kind": self.kind,
            "binding": self.binding.__name__,
            "model": self.model.identity,
            "settings": self.settings,
            "settings_sha256": fingerprint(self.settings),
            "profile": self.tool_settings,
            "artifact_sha256": fingerprint(self.artifact) if self.artifact is not None else None,
            **({"preparation": self.preparation} if self.artifact is not None else {}),
        }

    def _require_verified_artifact(self):
        if not self.qualification or self.artifact is None:
            return
        trials = self.preparation["trials"] if self.preparation else []
        if not trials or any(not is_sha256(trial.get("realized_reset_sha256")) for trial in trials):
            raise ValueError("Qualification requires harness preparation and reset evidence")
        resets = {trial["realized_reset_sha256"] for trial in trials if not trial.get("verification")}
        if not resets or not any(
            trial.get("verification") and trial.get("success") and trial["realized_reset_sha256"] not in resets
            for trial in trials
        ):
            raise ValueError("Qualification requires independent successful harness verification")

    def preflight(self):
        requirements = self.binding.describe()
        vision = self.settings.get("vision", requirements["vision"])
        features = getattr(self.model, "profile", None)
        images = getattr(features, "images", self.model.identity.get("images", False))
        calls = getattr(features, "tool_calls", self.model.identity.get("tool_calls", False))
        if (vision or getattr(self.binding, "REQUIRES_IMAGES", False)) and not images:
            raise ValueError(f"{self.kind} needs an image-capable model profile; disable optional vision if supported")
        if requirements["tool_calls"] and self.artifact is None and not calls:
            raise ValueError(f"{self.kind} needs a model profile with structured tool calls")
        if check := getattr(self.binding, "preflight", None):
            check(self.settings)
        self.model.preflight()

    def bindings(self, specs, profile_digest):
        aliases = getattr(self.binding, "TOOL_BINDINGS", {}).get(self.tool_settings.get("profile"), {})
        return ToolBindings(specs, {**aliases, **self.tool_settings.get("bindings", {})}, profile_digest=profile_digest)

    def port(self, episode, *, record_policy_view=False):
        return EpisodePort(
            episode.session,
            self.bindings(episode.session.specs, episode.session.tool_profile_sha256),
            record_policy_view=record_policy_view,
        )

    def model_window(self, episode):
        cancel_when = getattr(self.model, "cancel_when", None)
        if not cancel_when:
            return nullcontext()
        return cancel_when(lambda: episode.operator_stop.is_set() or episode.session.budgets["wall_s"] <= 0)

    def drive(self, episode, *, record_policy_view=False):
        from ..recording.bundle import json_value

        reset = episode_provenance(episode).get("realized_reset_sha256")
        port = self.port(episode, record_policy_view=record_policy_view)
        if self.preparation:
            if self.qualification and not reset:
                raise ValueError("Qualification requires an evaluation reset witness")
            if reset and any(reset == trial.get("realized_reset_sha256") for trial in self.preparation["trials"]):
                raise ValueError("The evaluation case aliases a harness development reset")
            if port.bindings.digest != self.preparation["tool_bindings_sha256"]:
                raise ValueError("The evaluation tool bindings differ from the frozen harness artifact")
        episode.bundle.update_provenance({"harness": self.identity, "tool_bindings_sha256": port.bindings.digest})
        write_new_json(episode.bundle.directory / "tool-bindings.json", port.bindings.evidence)
        audit = getattr(self.model, "audit", [])
        start = len(audit)
        with self.model_window(episode):
            outcome = self.binding.run_episode(
                port, self.model, port.bindings, artifact=self.artifact, settings=self.settings
            )
        completions = audit[start:]
        if not isinstance(outcome, dict):
            raise ValueError("A harness adapter must return an outcome mapping")
        return {
            **json_value(outcome),
            "explicit_finish": port.explicit_finish,
            "executed_requests": port.executed_requests,
            "observation_reads": port.observation_reads,
            "tool_bindings_sha256": port.bindings.digest,
            "model_completions": completions,
            "prompt_sha256": fingerprint([entry["prompt_sha256"] for entry in completions]),
        }

    def prepare(self, config, cases, output, *, partition, qualification=False):
        self.qualification = qualification
        self._require_verified_artifact()
        self.preflight()
        with open_backend(config) as backend:
            profile = resolve(config.get("tools", "manipulation"), backend.capabilities)
            limits = config.get("runtime", {}).get("max_controls_per_call", 400)
            bindings = self.bindings(tool_specs(profile, limits, backend.tool_overrides), profile.digest)
        if getattr(self.binding, "prepare", None) is None or self.artifact is not None:
            return
        selected = {case["id"] for case in cases}
        development = [case for case in select_cases(config, "development") if case["id"] not in selected]
        if len(development) < 2:
            raise ValueError("Harness preparation requires two development cases separate from the evaluated cases")
        directory = output.with_name(output.name + ".development")
        audit = getattr(self.model, "audit", [])
        start = len(audit)
        with DevelopmentEpisodes(self, config, development, directory).record() as trials:
            self.artifact = self.binding.prepare(trials, self.model, bindings, settings=self.settings)
            if not isinstance(self.artifact, dict):
                raise ValueError("Harness preparation must produce a frozen artifact mapping")
            self.preparation = {
                "kind": self.kind,
                "model": self.model.identity,
                "settings_sha256": fingerprint(self.settings),
                "trials": trials.trials,
                "tool_bindings_sha256": trials.tool_digest,
                "model_completions": audit[start:],
            }
        self._require_verified_artifact()
        document = {"version": _ARTIFACT_VERSION, "artifact": self.artifact, "preparation": self.preparation}
        write_new_json(directory / "harness-artifact.json", {**document, "sha256": fingerprint(document)})


def _definition(config):
    definition = config.get("harness", {})
    if not isinstance(definition, dict) or definition.keys() - {"kind", "settings", "artifact"}:
        raise ValueError("A harness config requires a kind and optional settings or artifact")
    if "kind" not in definition and isinstance(definition.get("settings"), dict) and "rsi" in definition["settings"]:
        raise ValueError("The previous RSI default was retired. Select a harness and its settings explicitly.")
    return {"kind": DEFAULT_HARNESS, **definition}


def _tool_settings(config, kind):
    if config.get("tools"):
        return config["tools"]
    if kind == DEFAULT_HARNESS and config.get("simulator", {}).get("env_id") == "dual_franka":
        task = config["simulator"].get("env_task")
        if task in {"composition", "franka_dual_pnp_compose/v1"} or str(task).startswith("composition/"):
            return {"profile": "perception", "include": ["native_step"]}
        return "matched-arm"
    return DEFAULT_PROFILES[kind]


def harness_config(config):
    """Resolve the canonical session tool profile while leaving bindings outside it."""
    result = deepcopy(config)
    result["harness"] = _definition(result)
    kind = result["harness"]["kind"]
    _binding(kind)
    result["tools"] = canonical_profile(_tool_settings(result, kind))
    return result


def make_harness_run(config, *, local=None, model=None, for_teacher=False):
    definition = _definition(config)
    kind = definition["kind"]
    if config.get("policy"):
        raise ValueError("Select either a harness with an API model or an existing Rigo policy")
    binding = _binding(kind)
    if for_teacher and (definition.get("artifact") is not None or getattr(binding, "prepare", None) is not None):
        raise ValueError("API teacher collection requires live per-episode model requests without a frozen artifact")
    settings = definition.get("settings", {})
    if not isinstance(settings, dict):
        raise ValueError("harness.settings must be an object")
    if validate := getattr(binding, "validate_settings", None):
        settings = validate(settings, simulation=config.get("runtime", {}).get("simulation", True))
    if definition.get("artifact") is not None and not binding.describe()["accepts_artifact"]:
        raise ValueError(f"{kind} does not load unreviewed episode artifacts")
    if model is None:
        selected = config.get("model", {})
        if not isinstance(selected, dict) or selected.keys() != {"profile"} or not isinstance(selected["profile"], str):
            raise ValueError("Select an API profile in model.profile")
        model = api_client(selected["profile"], local=local)
    tool_settings = _tool_settings(config, kind)
    if isinstance(tool_settings, str):
        tool_settings = {"profile": tool_settings}
    artifact_path = definition.get("artifact")
    artifact = read_json(Path(artifact_path)) if artifact_path is not None else None
    if artifact_path is not None and not isinstance(artifact, dict):
        raise ValueError("The frozen harness artifact must be an object")
    return HarnessRun(kind, binding, model, settings, tool_settings, artifact)
