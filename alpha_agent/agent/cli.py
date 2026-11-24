"""Configure, collect, train, and evaluate tool-using robot agents."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

from .baselines import model_settings
from .loop import replay_demonstration, run_episode
from .protocol import REVISIONS, cases_for
from .report import file_sha256, read_json, report, write_new_json
from .runtime import Worker, open_worker
from .tools import fingerprint, resolve
from .trace import write_trace


def _config(path):
    config = read_json(path)
    if not isinstance(config, dict) or config.get("suite") not in REVISIONS:
        raise ValueError("Config must name alphagym, robocasa, or behavior as its suite")
    allowed = {"suite", "simulator", "tools", "budgets", "policy", "evaluation", "asset_identity", "task_profiles"}
    if config.keys() - allowed:
        raise ValueError(f"Unknown agent config fields: {sorted(config.keys() - allowed)}")
    for key in allowed - {"suite"}:
        if key in config and not isinstance(config[key], dict):
            raise ValueError(f"{key} must be an object")
    return config


def _budget(config):
    defaults = {
        "max_calls": 64 if config["suite"] == "alphagym" else 300,
        "max_controls": 1600 if config["suite"] == "alphagym" else 100_000,
        "max_controls_per_call": 400,
    }
    result = {**defaults, **config.get("budgets", {})}
    if result.keys() != defaults.keys() or any(type(value) is not int or value < 1 for value in result.values()):
        raise ValueError("Budgets must use positive max_calls, max_controls and max_controls_per_call")
    return result


def _manifest(config, split, smoke, case_ids=()):
    suite = config["suite"]
    if case_ids and (smoke or split not in {"train", "development"}):
        raise ValueError("Explicit cases require a train or development selection without --smoke")
    cases = cases_for(suite, split, smoke=smoke)
    if case_ids:
        selected = set(case_ids)
        if len(selected) != len(case_ids) or selected - {case["id"] for case in cases}:
            raise ValueError("Each --case-id must name a unique case in the selected split")
        cases = [case for case in cases if case["id"] in selected]
    manifest = {
        "version": 1, "suite": suite, "split": split, "smoke": smoke, "subset": bool(case_ids),
        "benchmark_revision": REVISIONS[suite], "simulator": config.get("simulator", {}),
        "asset_identity": config.get("asset_identity", {}),
        "tools": config.get("tools", {}), "task_profiles": config.get("task_profiles", {}),
        "policy": _policy_identity(config.get("policy", {})),
        "evaluation": config.get("evaluation", {}), "budgets": _budget(config), "cases": cases,
    }
    return {**manifest, "protocol_sha256": fingerprint(manifest)}


def _policy_identity(config):
    if config.get("kind", "model") == "model":
        from .model import ModelConfig

        config = {**config, "model": asdict(ModelConfig.parse(model_settings(config)))}
    checkpoint = config.get("checkpoint")
    if not checkpoint:
        return config
    path = Path(checkpoint).expanduser().absolute()
    if path.is_file():
        return {**config, "checkpoint": str(path), "checkpoint_sha256": file_sha256(path)}
    if not path.is_dir():
        raise ValueError(f"Missing checkpoint: {path}")
    candidates = sorted(path.rglob("adapter_model.safetensors")) + sorted(path.glob("*.safetensors"))
    if not candidates:
        raise ValueError(f"No checkpoint weights found in {path}")
    return {
        **config, "checkpoint": str(path),
        "checkpoint_files": {str(file.relative_to(path)): file_sha256(file) for file in dict.fromkeys(candidates)},
    }


def _make_policy(config, adapter=None):
    policy = config.get("policy", {})
    mode = policy.get("kind", "model")
    if mode == "model":
        from .model import load_policy
        return load_policy(model_settings(policy) or None, policy.get("checkpoint"))
    if mode == "hold":
        return lambda observation, tools, history: None
    if mode == "oracle":
        if config["suite"] != "alphagym" or adapter is None:
            raise ValueError("The typed oracle is available on AlphaGym")
        if isinstance(adapter, Worker):
            return adapter.oracle_act
        from .alphagym import oracle_policy
        return oracle_policy(adapter)
    raise ValueError(f"Unknown policy kind {mode!r}")


def _tool_profiles(manifest, capabilities):
    defaults = manifest["tools"]
    overrides = manifest["task_profiles"]
    tasks = tuple(dict.fromkeys(case["task_id"] for case in manifest["cases"]))
    public_tasks = set(tasks)
    if manifest["smoke"] or manifest["subset"]:
        public_tasks.update(case["task_id"] for case in cases_for(manifest["suite"], manifest["split"]))
    if overrides.keys() - public_tasks:
        raise ValueError("Task tool profiles must name a public task in the frozen population")
    profiles = {}
    for task in tasks:
        override = overrides.get(task, {})
        if not isinstance(override, dict) or "providers" in override:
            raise ValueError("Task overrides must use the run's pinned providers")
        profile = {**defaults, **override}
        profiles[task] = (profile, resolve(profile, capabilities))
    return profiles


def _segmenter(stack, config, profiles):
    if any(spec.name == "segment" for _, resolved in profiles.values() for spec in resolved.tools):
        provider = config["tools"]["providers"]["sam3"]
        return stack.enter_context(open_worker("perception", provider))
    return None


def _persist_episode(directory, result, save_trace):
    history = result.pop("history", [])
    result["failed_calls"] = sum(turn["receipt"]["status"] == "failed" for turn in history)
    result["rejected_calls"] = sum(turn["receipt"]["status"] == "rejected" for turn in history)
    if save_trace:
        write_trace(directory, history)
    write_new_json(directory / "result.json", result)


def _run_campaign(config, manifest, output, *, collect=False, save_trace=True):
    suite = manifest["suite"]
    sim = manifest["simulator"]
    native = suite == "behavior" and manifest["evaluation"].get("native", True)
    if manifest["split"] in {"final", "pretrain", "target"} and config.get("policy", {}).get("kind") == "oracle":
        raise ValueError("Oracle scores use development cases")
    if collect and manifest["split"] != "train":
        raise ValueError("Demonstrations may only be collected on train resets")

    output.mkdir(parents=True)
    episodes = output / "episodes"
    episodes.mkdir()
    write_new_json(output / "protocol.json", manifest)

    with ExitStack() as stack:
        oracle = config.get("policy", {}).get("kind") == "oracle"
        try:
            adapter = None if native else stack.enter_context(open_worker(suite, sim))
            if native:
                from .behavior import _native_identity, evaluate_native, native_capabilities
                capabilities = native_capabilities(sim)
                runtime_identity = _native_identity(sim)
            else:
                capabilities = adapter.capabilities
                runtime_identity = getattr(adapter, "identity", {})
            profiles = _tool_profiles(manifest, capabilities)
            segmenter = _segmenter(stack, config, profiles)
            policy = None if oracle else _make_policy(config, adapter)
        except (ImportError, OSError, RuntimeError, ValueError, KeyError) as error:
            write_new_json(output / "preflight_error.json", {"error": f"{type(error).__name__}: {error}"})
            summary = report(output)
            write_new_json(output / "summary.json", summary)
            print(f"agent: preflight: {error}", file=sys.stderr)
            return summary
        write_new_json(output / "resolved_tools.json", {
            task: {"sha256": resolved.digest, "tools": resolved.schemas} for task, (_, resolved) in profiles.items()
        })
        write_new_json(output / "runtime.json", runtime_identity)
        if segmenter is not None:
            write_new_json(output / "providers.json", {"sam3": segmenter.identity})
        budgets = manifest["budgets"]
        for index, case in enumerate(manifest["cases"]):
            directory = episodes / f"{index:05d}"
            directory.mkdir()
            started = time.monotonic()
            profile, resolved = profiles[case["task_id"]]
            try:
                # An oracle can retain task-local state, so create a new instance for every reset.
                if oracle:
                    policy = _make_policy(config, adapter)
                if native:
                    result = evaluate_native(
                        sim, case, policy, output=directory / "native", profile=profile, segmenter=segmenter, **budgets,
                    )
                else:
                    result = run_episode(
                        adapter, case, policy, profile=resolved, segmenter=segmenter, seed=case["seed"], **budgets,
                    )
                successful = result["status"] == "completed" and result["score"]["success"]
                if collect and successful:
                    replay = replay_demonstration(
                        adapter, case, result, profile=resolved, segmenter=segmenter, seed=case["seed"], **budgets,
                    )
                    result["demonstration_replay"] = replay
                    if replay["verified"]:
                        from .training import write_demonstration
                        write_demonstration(output / "demonstrations", case["id"], result["history"])
                result["attempt_elapsed_s"] = time.monotonic() - started
                _persist_episode(directory, result, save_trace)
            except (ImportError, OSError, RuntimeError, ValueError, KeyError) as error:
                write_new_json(directory / "result.json", {
                    "case_id": case["id"], "status": "infrastructure_error",
                    "error": f"{type(error).__name__}: {error}",
                    "attempt_elapsed_s": time.monotonic() - started,
                })
                print(f"agent: {case['id']}: {error}", file=sys.stderr)
    summary = report(output)
    if collect and not summary["demonstrations_verified"]:
        summary["status"] = "no_verified_demonstrations"
    write_new_json(output / "summary.json", summary)
    return summary


def _train(config, args):
    from .training import train_grpo, train_sft

    if config["suite"] != "alphagym":
        raise ValueError("The first training baseline is qualified for AlphaGym")
    model = model_settings(config.get("policy", {}))
    if args.stage == "sft":
        if not args.demonstrations:
            raise ValueError("--demonstrations is required for SFT")
        if args.case_id:
            raise ValueError("Select SFT cases during collect")
        return train_sft(model, args.demonstrations, args.output, steps=args.steps, resume=args.resume, seed=args.seed)
    if not args.sft_checkpoint:
        raise ValueError("--sft-checkpoint is required for GRPO")
    manifest = _manifest(config, "train", args.smoke, args.case_id)
    with ExitStack() as stack:
        adapter = stack.enter_context(open_worker("alphagym", manifest["simulator"]))
        profiles = _tool_profiles(manifest, adapter.capabilities)
        segmenter = _segmenter(stack, config, profiles)
        profile_digests = {task: resolved.digest for task, (_, resolved) in profiles.items()}

        def rollout(case, policy, seed):
            try:
                return run_episode(
                    adapter, case, policy, profile=profiles[case["task_id"]][1],
                    segmenter=segmenter, seed=seed, **manifest["budgets"],
                )
            except (OSError, RuntimeError, ValueError) as error:
                return {"case_id": case["id"], "status": "infrastructure_error", "error": str(error)}

        result = train_grpo(
            model, args.sft_checkpoint, manifest["cases"], rollout, args.output, steps=args.steps,
            group_size=args.group_size, max_groups=args.max_groups, resume=args.resume, seed=args.seed,
            rollout_identity={
                "protocol_sha256": manifest["protocol_sha256"], "tools": profile_digests,
                "simulator": getattr(adapter, "identity", {}),
            },
            require_recovery_replay=True,
        )
    write_new_json(args.output / "protocol.json", manifest)
    write_new_json(args.output / "resolved_tools.json", profile_digests)
    return result


def add_arguments(parser):
    commands = parser.add_subparsers(dest="agent_command", required=True)
    for name in ("validate", "collect", "eval"):
        command = commands.add_parser(name)
        command.add_argument("--config", required=True, type=Path)
        command.add_argument("--output", type=Path, required=name != "validate")
        if name != "collect":
            command.add_argument("--split", default="development")
        command.add_argument("--smoke", action="store_true")
        command.add_argument("--case-id", action="append", default=[], help="Select an exact train or development case")
        if name == "validate":
            command.add_argument("--runtime", action="store_true")
        else:
            command.add_argument("--no-traces", action="store_true")
    train = commands.add_parser("train")
    train.add_argument("stage", choices=("sft", "grpo"))
    train.add_argument("--config", required=True, type=Path)
    train.add_argument("--output", required=True, type=Path)
    train.add_argument("--demonstrations", type=Path)
    train.add_argument("--sft-checkpoint", type=Path)
    train.add_argument("--resume", type=Path)
    train.add_argument("--steps", type=int, default=1)
    train.add_argument("--group-size", type=int, default=4)
    train.add_argument("--max-groups", type=int, default=8)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--smoke", action="store_true")
    train.add_argument("--case-id", action="append", default=[], help="Select an exact GRPO train case")
    summaries = commands.add_parser("report")
    summaries.add_argument("run", type=Path)
    summaries.add_argument("--compare", type=Path)
    summaries.add_argument("--output", type=Path)


def run(args):
    name = args.agent_command
    if name == "report":
        result = report(args.run, args.compare)
        if args.output:
            write_new_json(args.output, result)
    else:
        config = _config(args.config)
        if name == "train":
            result = _train(config, args)
        else:
            manifest = _manifest(config, "train" if name == "collect" else args.split, args.smoke, args.case_id)
            if name == "validate":
                result = manifest
                if args.runtime:
                    with open_worker(config["suite"], manifest["simulator"]) as adapter:
                        profiles = _tool_profiles(manifest, adapter.capabilities)
                        result = {**manifest, "resolved_tools": {
                            task: {"sha256": resolved.digest, "tools": resolved.schemas}
                            for task, (_, resolved) in profiles.items()
                        }}
                if args.output:
                    write_new_json(args.output, result)
                    result = {"protocol_sha256": manifest["protocol_sha256"], "case_count": len(manifest["cases"])}
            else:
                if name == "collect" and config.get("policy", {}).get("kind") != "oracle":
                    raise ValueError("Demonstration collection requires the typed oracle policy")
                result = _run_campaign(
                    config, manifest, args.output.expanduser().absolute(), collect=name == "collect",
                    save_trace=not args.no_traces,
                )
    print(json.dumps(result, indent=2, allow_nan=False))
    status = result.get("status", "completed")
    paired_status = result.get("paired", {}).get("status", "completed")
    return int(status != "completed" or paired_status != "completed")
