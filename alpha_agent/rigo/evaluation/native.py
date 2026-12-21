"""Bind the evaluation host to the existing verified simulator session and isolated ctx runner."""

from collections.abc import Mapping
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from ...integrations.harnesses import program, rax
from ..app.episodes import hosted_episode
from ..app.evaluation import episode_provenance
from ..app.harnesses import EpisodePort
from ..app.registry import open_backend
from ..contracts import CONTRACT_VERSION
from ..core.digest import fingerprint
from ..runtime.tools.bindings import ToolBindings, canonical_profile
from ..runtime.tools.definitions import resolve
from ..runtime.tools.registry import tool_specs


def _bindings(config, specs, digest):
    tools = config.get("tools", "manipulation")
    settings = tools if isinstance(tools, Mapping) else {"profile": tools}
    harness = config.get("harness")
    kind = harness.get("kind") if isinstance(harness, Mapping) else harness
    overrides = {}
    if kind in {"rax", "rax-online"} and "explicit_toolset" not in config:
        overrides.update(rax.TOOL_BINDINGS.get(settings.get("profile", ""), {}))
    overrides.update(settings.get("bindings", {}))
    return ToolBindings(specs, overrides, profile_digest=digest)


def native_tools(config):
    """Resolve tools in preflight without giving a harness any simulator controls."""
    with open_backend(config) as backend:
        profile = resolve(canonical_profile(config.get("tools", "manipulation")), backend.capabilities)
        per_call = config.get("runtime", {}).get("max_controls_per_call", 400)
        specs = tool_specs(profile, per_call, backend.tool_overrides)
        # Compare the entire EpisodeSession contract, including per-call envelopes.
        digest = fingerprint(
            {
                "contract": CONTRACT_VERSION,
                "resolved": profile.digest,
                "specs": [spec.to_dict() for spec in specs.values()],
            }
        )
        return _bindings(config, specs, digest)


class NativeBackend:
    """One existing Rigo HostedEpisode per trial. Its native result stays evaluator-only."""

    def __init__(self, config, tools, directory, *, frame_sink=None):
        self.config = deepcopy(config)
        self.tools = tools
        self.root = Path(directory)
        self.frame_sink = frame_sink
        self.public_tools = tools
        self.stack = ExitStack()
        self.hosted = None
        self.remaining_budget = {}
        self.reset_digest = None
        self.control_contract = None
        # Direct actions and ctx.call() both pass through the host's metered tool port.
        self.evidence_complete = self.config.get("evaluation_contract") == "rigo.harness/v3"

    def begin_episode(self, episode_id, trial_id):
        self.trial_scope = (episode_id, trial_id)
        self.directory = self.root / episode_id / trial_id

    def bind_port(self, port):
        self.public = port

    @property
    def controls(self):
        return self.hosted.session.controls if self.hosted is not None else 0

    @property
    def finished(self):
        return self.hosted is not None and self.hosted.session.finished

    def reset(self, case):
        runtime = self.config.setdefault("runtime", {})
        if runtime.get("simulation", True) is not True:
            raise ValueError("Native v2 evaluation requires simulation")
        for name in ("calls", "controls", "wall_s"):
            maximum = self.remaining_budget[name]
            key = "max_" + name
            runtime[key] = min(runtime.get(key, maximum), maximum)
        simulator = self.config.get("simulator", {})
        if simulator.get("autolife_tools"):
            simulator["_control_limit"] = runtime["max_controls"]
        self.hosted = self.stack.enter_context(
            hosted_episode(
                {**self.config, "tools": canonical_profile(self.config.get("tools", "manipulation"))},
                case,
                self.directory,
                driver=self.config.get("evaluation_contract", "rigo.harness/v2"),
                frame_sink=self.frame_sink,
                trial_scope=self.trial_scope,
            )
        )
        provenance = episode_provenance(self.hosted)
        self.reset_digest = provenance.get("realized_reset_sha256")
        self.control_contract = fingerprint(
            {
                "backend": self.config["backend"],
                "embodiment": provenance.get("embodiment_sha256"),
                "runtime": provenance.get("runtime_identity_sha256"),
            }
        )
        session = self.hosted.session
        actual = _bindings(self.config, session.specs, session.tool_profile_sha256)
        if actual.digest != self.tools.digest:
            raise ValueError("Tool profile changed after evaluation preflight")
        self.dispatcher = EpisodePort(session, actual)
        self.hosted.bundle.update_provenance({"tool_bindings_sha256": actual.digest})

    def observe(self):
        return self.dispatcher.observe()

    def call(self, tool, args, *, observation_id, **kwargs):
        return self.dispatcher.call(tool, args, observation_id=observation_id, **kwargs)

    def preflight(self, artifact):
        if "sym_ex" in artifact:
            raise ValueError("Sym-Ex requires an approval-aware CAP worker")
        if artifact.get("entrypoint", "script") not in {"script", "main"}:
            raise ValueError("Unknown native entrypoint")
        if len(artifact["program"].encode()) > 64 << 10:
            raise ValueError("Native programs cannot exceed 64 KiB")
        compile(artifact["program"], "<robot-program>", "exec")

    def run_policy(self, artifact, *, on_start):
        # Calls route through the outer port for request de-duplication and episode-wide budgets.
        outcome = program.run_program(
            self.public,
            self.public_tools,
            artifact["program"],
            entrypoint=artifact.get("entrypoint", "script"),
            timeout=min(120, self.remaining_budget["wall_s"]),
            on_start=on_start,
        )
        return {**asdict(outcome), "program_ok": outcome.ok, "tool_calls": 0}

    def score(self):
        if self.hosted is None:
            return {"scored": False}
        self.hosted.session.evaluate_terminal()
        result = self.hosted.finish()
        if result["status"] != "completed":
            raise RuntimeError(result.get("error") or "Native trial failed to finalize")
        return result["score"]

    def close(self):
        try:
            if self.hosted is not None and self.hosted.result is None:
                self.hosted.finish("trial_end")
        finally:
            self.stack.close()
        if self.evidence_complete and hasattr(self, "directory"):
            return {
                "videos": [
                    {"camera": clip.stem, "path": str(clip.relative_to(self.root.parent))}
                    for clip in sorted((self.directory / "video").glob("*.mp4"))
                    if clip.stat().st_size
                ]
            }
