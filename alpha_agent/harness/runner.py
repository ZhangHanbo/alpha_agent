"""Evaluate workflow adapters with the same simulator sessions used for training."""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from types import ModuleType

from alpha_agent.rigo.app.campaign import run_campaign
from alpha_agent.rigo.app.config import load_config, resolve_config
from alpha_agent.rigo.app.evaluation import EVALUATION_PARTITIONS, check_qualification, select_cases


_METHODS = {"rpent": "alpha_agent.integrations.rpent"}
_FIELDS = {"rigo_config", "method", "agent", "tools", "partition", "case_ids", "smoke"}
_LIBRARY_BYTES = 64 * 1024


def _path(value, base, label):
    if not isinstance(value, str | Path) or not str(value).strip():
        raise ValueError(f"{label} must be a path")
    return (base / Path(value).expanduser()).resolve()


def _object(value, base, label):
    if isinstance(value, str | Path):
        path = _path(value, base, label)
        value, base = json.loads(path.read_text(encoding="utf-8")), path.parent
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object or a JSON file containing an object")
    return dict(value), base


def _libraries(entries, base):
    if not isinstance(entries, list | tuple):
        raise ValueError("tools.libraries must be a list of skill files or skill directories")
    remaining = _LIBRARY_BYTES
    texts, records, paths = [], [], set()
    for entry in entries:
        path = _path(entry, base, "Tool library")
        if path.is_dir():
            path = (path / "SKILL.md").resolve()
        if not path.is_file():
            raise ValueError(f"Tool library must be a file or a directory containing SKILL.md: {path}")
        if path in paths:
            raise ValueError(f"Duplicate tool library: {path}")
        paths.add(path)
        with path.open("rb") as stream:
            raw = stream.read(remaining + 1)
        remaining -= len(raw)
        if remaining < 0 or not raw.strip():
            raise ValueError("Tool libraries must be nonempty and at most 64 KiB in total")
        texts.append(f"Tool library {path.name}\n\n{raw.decode('utf-8').strip()}")
        records.append({"name": path.name, "sha256": sha256(raw).hexdigest()})
    return texts, records


@dataclass(frozen=True)
class HarnessPlan:
    binding: ModuleType
    kind: str
    config: dict
    agent: dict
    partition: str
    cases: list
    prompt: str
    libraries: list


def _plan(spec, overrides, *, local=None):
    spec, base = _object(spec, Path.cwd(), "Harness config")
    if overrides:
        spec.update(overrides)
    if unknown := spec.keys() - _FIELDS:
        raise ValueError(f"Unknown harness config fields: {sorted(unknown)}")
    method = spec.get("method", {})
    kind = method.get("kind") if isinstance(method, dict) else None
    if not isinstance(kind, str) or kind not in _METHODS or method.keys() != {"kind"}:
        raise ValueError(f"Harness method must specify one of {', '.join(_METHODS)} as its kind")
    binding = import_module(_METHODS[kind])
    config = load_config(_path(spec.get("rigo_config"), base, "rigo_config"), local=local).execution_dict()
    config.pop("policy", None)
    config.setdefault("recording", "turns")
    agent, _ = _object(spec.get("agent", {}), base, "agent")
    if agent.pop("kind", "api") != "api":
        raise ValueError(f"The {kind} adapter requires an API agent")
    instructions = agent.pop("instructions", "")
    if not isinstance(instructions, str):
        raise ValueError("agent.instructions must be text")
    texts, libraries = [], []
    if "tools" in spec:
        tools, tool_base = _object(spec["tools"], base, "tools")
        texts, libraries = _libraries(tools.pop("libraries", []), tool_base)
        config = resolve_config({**config, "tools": tools}, base=tool_base, local=local)
    prompt = "\n\n".join(part for part in [instructions.strip(), *texts] if part)
    selected = spec.get("case_ids", ())
    if not isinstance(selected, tuple | list) or any(not isinstance(case, str) or not case for case in selected):
        raise ValueError("case_ids must be a list of nonempty case IDs")
    partition, smoke = spec.get("partition", "development"), spec.get("smoke", False)
    if not isinstance(partition, str) or partition not in EVALUATION_PARTITIONS or type(smoke) is not bool:
        raise ValueError("Use a Rigo evaluation partition and a Boolean smoke setting")
    cases = select_cases(config, partition, smoke, selected)
    return HarnessPlan(binding, kind, config, agent, partition, cases, prompt, libraries)


class _RPentRun:
    """Keep the legacy spec while using the shared campaign lifecycle."""

    record_config = True

    def __init__(self, plan, runtime, *, model_injected):
        self.plan = plan
        self.runtime = runtime
        self.kind = plan.kind
        self.identity = {
            "kind": plan.kind,
            "agent": plan.agent,
            "sdk_model": runtime.model_identity,
            "sdk_model_injected": model_injected,
            "prompt_sha256": sha256(plan.prompt.encode()).hexdigest(),
            "tool_libraries": plan.libraries,
        }
        self.plan_identity = None

    def drive(self, episode):
        return self.plan.binding.run_episode(episode, self.runtime, prompt=self.plan.prompt or None)


class HarnessWrapper:
    """Bind an agent and a method to the selected Rigo episodes."""

    def preview(self, spec, *, overrides=None, local=None, qualification=False):
        plan = _plan(spec, overrides, local=local)
        if plan.config.get("step_mode"):
            raise ValueError("Step approvals require the console")
        check_qualification(plan.config, qualification=qualification)
        return plan

    def run(self, spec, *, output, model=None, overrides=None, local=None, qualification=False, recording=None):
        """Run a config mapping or JSON file, optionally with an injected SDK model."""
        plan = self.preview(spec, overrides=overrides, local=local, qualification=qualification)
        config = plan.config if recording is None else {**plan.config, "recording": recording}
        with plan.binding.resolve_runtime(plan.agent, model=model) as runtime:
            directory = Path(output).expanduser().absolute()
            method = _RPentRun(plan, runtime, model_injected=model is not None)
            summary, _ = run_campaign(
                config,
                plan.cases,
                directory,
                partition=plan.partition,
                method=method,
                qualification=qualification,
            )
            return summary
