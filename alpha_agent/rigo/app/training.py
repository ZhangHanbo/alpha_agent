"""Prepare replay-verified data, train policies and build reports."""

from contextlib import ExitStack
import os
from pathlib import Path

from ..drivers.baselines import model_settings
from ..contracts import CONTRACT_VERSION
from ..contracts.open_task import require_benchmark
from ..core.errors import ConfigError
from ..core.jsonio import read_json
from .runs import build_manifest
from ..eval.catalog import native_training_split
from .evaluation import select_cases
from .registry import open_backend
from .session import open_session


def prepare_data(config, sources, output, *, selected=()):
    from ..learn.demonstrations import replay_student_skills, replay_success
    from ..learn.prepare import prepare_data as prepare_dataset

    require_benchmark(config)
    teacher = config.get("teacher", {})
    if teacher.get("kind") == "api":
        from .harnesses import harness_config

        config = harness_config(config)
    if config.get("policy", {}).get("kind") in {"remote_model", "plugin"}:
        raise ValueError("Data preparation requires a local policy configuration")
    cases = select_cases(config, "train", False, selected)
    native = native_training_split(config)
    if native and any(case.get("native_split", case.get("split")) != native for case in cases):
        raise ValueError("Data preparation requires native training cases")
    student_tools = teacher.get("student_tools")
    if student_tools is not None and not isinstance(student_tools, dict | str):
        raise ValueError("teacher.student_tools must name a tool profile or configuration")

    def replay(case, original, manifest):
        provenance = manifest["provenance"]
        recorded_case = manifest["case"]
        if recorded_case["id"] != case["id"]:
            return False
        with ExitStack() as stack:
            adapter = stack.enter_context(open_backend(config))
            if adapter.identity != provenance["simulator"]:
                return False
            session = open_session(stack, adapter, config, recorded_case)
            if any(provenance.get(key) != value for key, value in session.provenance.items()):
                return False
            return replay_success(session, original)

    def project(_case, original, manifest):
        provenance = manifest["provenance"]
        student_case = manifest["case"]
        if "student_instruction" in student_case:
            instruction = student_case["student_instruction"]
            if not isinstance(instruction, str) or not instruction.strip():
                raise ValueError("student_instruction must be nonempty text")
            student_case = {**student_case, "instruction": instruction}
        with ExitStack() as stack:
            adapter = stack.enter_context(open_backend(config))
            if adapter.identity != provenance["simulator"]:
                return None
            session = open_session(stack, adapter, {**config, "tools": student_tools}, student_case)
            if session.provenance["case_identity_sha256"] != provenance["case_identity_sha256"]:
                return None
            return replay_student_skills(session, original)

    result = prepare_dataset(
        sources,
        output,
        train_cases=cases,
        replay_bundle=replay,
        teacher_order=teacher.get("order", ()),
        student_replay=project if student_tools is not None else None,
    )
    return {"manifest": str(output / "manifest.json"), "dataset_sha256": result["dataset_sha256"], **result["counts"]}


def _training_config(config, local, *, resume, sft_checkpoint):
    policy = config.get("policy", {})
    if policy.get("kind") in {"remote_model", "plugin"}:
        raise ConfigError("Training requires a local model configuration")
    if not policy.get("profile"):
        return config
    if policy.get("kind") != "model":
        raise ConfigError("Training a named model profile requires policy.kind=model")
    from .remote_models import ModelProfiles

    with ModelProfiles(local) as profiles:
        resolved = profiles.resolved_config(config)
    if checkpoint := resolved["policy"].get("checkpoint"):
        selected = {Path(path).expanduser().resolve() for path in (resume, sft_checkpoint) if path}
        if Path(checkpoint) not in selected:
            raise ConfigError("The model profile checkpoint must match --resume or --sft-checkpoint")
    return resolved


def train(
    config,
    stage,
    output,
    *,
    demonstrations=None,
    sft_checkpoint=None,
    resume=None,
    resume_rollouts=None,
    steps=1,
    seed=0,
    group_size=4,
    max_groups=8,
    rollout_workers=1,
    learning_rate=None,
    grad_accum=1,
    save_every=1,
    clip=0.2,
    beta=0.01,
    smoke=False,
    require_recovery_replay=False,
    selected=(),
    local=None,
):
    require_benchmark(config)
    config = _training_config(config, local, resume=resume, sft_checkpoint=sft_checkpoint if stage == "grpo" else None)
    from ..learn.grpo import train_grpo
    from ..learn.sft import train_sft

    model = model_settings(config.get("policy", {})) or None
    optimizer_settings = {} if learning_rate is None else {"learning_rate": learning_rate}
    if stage == "sft":
        if not demonstrations:
            raise ValueError("SFT requires a replay-verified demonstration directory")
        result = train_sft(
            model,
            demonstrations,
            output,
            steps=steps,
            seed=seed,
            resume=resume,
            grad_accum=grad_accum,
            save_every=save_every,
            **optimizer_settings,
        )
    else:
        from .rollouts import ParallelRollouts

        if not sft_checkpoint:
            raise ValueError("GRPO requires an SFT checkpoint")
        cases = select_cases(config, "train", smoke, selected)
        with open_backend(config) as adapter:
            simulator = adapter.identity
        profiles = {"reliability": {name: read_json(path) for name, path in config.get("reliability", {}).items()}}
        if managed := os.environ.get("RIGO_MANAGED_POLICY"):
            profiles["managed"] = read_json(managed)
        protocol = build_manifest(config, cases, simulator, profiles, "grpo")
        identity = {
            "contract": CONTRACT_VERSION,
            "runner": "hosted-v1",
            "comparison_sha256": protocol["comparison_sha256"],
        }
        if resume:
            previous = read_json(resume / "checkpoint.json")["run"]
            if (previous.get("rollout_identity") or {}).get("runner") is None:
                # Legacy Rigo checkpoints predate the explicit campaign partition field.
                cases = [{key: value for key, value in case.items() if key != "partition"} for case in cases]
                protocol = build_manifest(config, cases, simulator, {}, "grpo")
                identity = {"contract": CONTRACT_VERSION, "comparison_sha256": protocol["comparison_sha256"]}
        resume_root = resume_rollouts or (resume.parent if resume else None)
        rollouts = ParallelRollouts(
            config, workers=rollout_workers, resume_root=resume_root, expected_identity=simulator
        )
        result = train_grpo(
            model,
            sft_checkpoint,
            cases,
            None,
            output,
            steps=steps,
            seed=seed,
            group_size=group_size,
            max_groups=max_groups,
            resume=resume,
            rollout_identity=identity,
            require_recovery_replay=require_recovery_replay,
            batch_rollout=rollouts,
            protocol=protocol,
            clip=clip,
            beta=beta,
            save_every=save_every,
            **optimizer_settings,
        )
    return result


def training_report(run, output=None):
    from ..learn.report import write_training_report

    return write_training_report(run, output or run / "training-report.html")
