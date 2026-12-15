"""Configure, collect, train, and evaluate tool-using robot agents."""

from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path
import sys
import time

from ..core.jsonio import write_new_json
from ..drivers.baselines import model_settings
from ..drivers.policy_factory import make_policy
from ..eval.reports import report
from ..recording.trace import write_trace
from ..runtime.legacy_loop import replay_demonstration, run_episode
from ..runtime.legacy_projection import RELAY_PROFILE_SHA256, run_verified_relay
from .legacy_config import (
    budget as budget,
    build_legacy_manifest as build_legacy_manifest,
    load_legacy_config as load_legacy_config,
    policy_identity as policy_identity,
    tool_profiles as tool_profiles,
)
from .registry import open_perception
from .registry import open_registered_worker as open_worker


def open_segmenter(stack, config, profiles):
    if any(spec.name == "segment" for _, resolved in profiles.values() for spec in resolved.tools):
        provider = config["tools"]["providers"]["sam3"]
        return open_perception(stack, provider)
    return None


def persist_episode(directory, result, save_trace):
    history = result.pop("history", [])
    result["failed_calls"] = sum(turn["receipt"]["status"] == "failed" for turn in history)
    result["rejected_calls"] = sum(turn["receipt"]["status"] == "rejected" for turn in history)
    result["interrupted_calls"] = sum(turn["receipt"]["status"] == "interrupted" for turn in history)
    if save_trace:
        write_trace(directory, history)
    write_new_json(directory / "result.json", result)


def _open_campaign(stack, config, manifest, *, native, oracle):
    suite, sim = manifest["suite"], manifest["simulator"]
    adapter = None if native else stack.enter_context(open_worker(suite, sim))
    if native:
        from ..backends.behavior import evaluate_native, native_capabilities, native_identity

        capabilities = native_capabilities(sim)
        runtime_identity = native_identity(sim)
    else:
        evaluate_native = None
        capabilities = adapter.capabilities
        runtime_identity = getattr(adapter, "identity", {})
    profiles = tool_profiles(manifest, capabilities)
    segmenter = open_segmenter(stack, config, profiles)
    policy = None if oracle else make_policy(config, adapter)
    return adapter, evaluate_native, runtime_identity, profiles, segmenter, policy


def run_campaign(config, manifest, output, *, collect=False, save_trace=True):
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
            adapter, evaluate_native, runtime_identity, profiles, segmenter, policy = _open_campaign(
                stack, config, manifest, native=native, oracle=oracle
            )
        except (ImportError, OSError, RuntimeError, ValueError, KeyError) as error:
            write_new_json(output / "preflight_error.json", {"error": f"{type(error).__name__}: {error}"})
            summary = report(output)
            write_new_json(output / "summary.json", summary)
            print(f"agent: preflight: {error}", file=sys.stderr)
            return summary
        write_new_json(
            output / "resolved_tools.json",
            {task: {"sha256": resolved.digest, "tools": resolved.schemas} for task, (_, resolved) in profiles.items()},
        )
        write_new_json(output / "runtime.json", runtime_identity)
        if segmenter is not None:
            write_new_json(output / "providers.json", {"sam3": segmenter.identity})
        budgets = manifest["budgets"]
        qualified_relay = (
            suite == "alphagym"
            and oracle
            and segmenter is None
            and "safety" not in manifest
            and sim.keys() <= {"source_root", "runtime_python"}
            and budgets == budget({"suite": "alphagym"})
        )
        for index, case in enumerate(manifest["cases"]):
            directory = episodes / f"{index:05d}"
            directory.mkdir()
            started = time.monotonic()
            profile, resolved = profiles[case["task_id"]]
            runner = run_verified_relay if qualified_relay and resolved.digest == RELAY_PROFILE_SHA256 else run_episode
            try:
                # An oracle can retain task-local state, so create a new instance for every reset.
                if oracle:
                    policy = make_policy(config, adapter)
                if native:
                    result = evaluate_native(
                        sim,
                        case,
                        policy,
                        output=directory / "native",
                        profile=profile,
                        segmenter=segmenter,
                        **budgets,
                    )
                else:
                    result = runner(
                        adapter,
                        case,
                        policy,
                        profile=resolved,
                        segmenter=segmenter,
                        seed=case["seed"],
                        safety=manifest.get("safety"),
                        **budgets,
                    )
                successful = result["status"] == "completed" and result["score"]["success"]
                if collect and successful:
                    replay = replay_demonstration(
                        adapter,
                        case,
                        result,
                        runner=runner,
                        profile=resolved,
                        segmenter=segmenter,
                        seed=case["seed"],
                        safety=manifest.get("safety"),
                        **budgets,
                    )
                    result["demonstration_replay"] = replay
                    if replay["verified"]:
                        from ..learn.dataset import write_demonstration

                        write_demonstration(output / "demonstrations", case["id"], result["history"])
                result["attempt_elapsed_s"] = time.monotonic() - started
                persist_episode(directory, result, save_trace)
            except (ImportError, OSError, RuntimeError, ValueError, KeyError) as error:
                write_new_json(
                    directory / "result.json",
                    {
                        "case_id": case["id"],
                        "status": "infrastructure_error",
                        "error": f"{type(error).__name__}: {error}",
                        "attempt_elapsed_s": time.monotonic() - started,
                    },
                )
                print(f"agent: {case['id']}: {error}", file=sys.stderr)
    summary = report(output)
    if collect and not summary["demonstrations_verified"]:
        summary["status"] = "no_verified_demonstrations"
    write_new_json(output / "summary.json", summary)
    return summary


def serve_mcp(config, args):
    from ..interfaces.transports.mcp.legacy import serve_stdio
    from ..runtime.legacy_session import EpisodeSession

    if config["suite"] != "alphagym":
        raise ValueError("The Rigo MCP server supports AlphaGym simulation only")
    simulator = {**config.get("simulator", {})}
    simulator.setdefault("runtime_python", sys.executable)
    config = {**config, "simulator": simulator, "policy": {"kind": "mcp", "client": args.client}}
    manifest = build_legacy_manifest(config, "development", False, [args.case_id])
    case = manifest["cases"][0]
    output = args.output.expanduser().absolute()
    output.mkdir(parents=True)
    directory = output / "episodes" / "00000"
    directory.mkdir(parents=True)
    write_new_json(output / "protocol.json", manifest)
    started = time.monotonic()
    session = None

    def persist(result):
        if not (directory / "result.json").exists():
            persist_episode(directory, {**result, "attempt_elapsed_s": time.monotonic() - started}, True)

    def record_if_finished(*_):
        if session.finished:
            persist(session.result())

    try:
        with ExitStack() as stack:
            adapter = stack.enter_context(open_worker("alphagym", simulator))
            profiles = tool_profiles(manifest, adapter.capabilities)
            segmenter = open_segmenter(stack, config, profiles)
            _, resolved = profiles[case["task_id"]]
            write_new_json(
                output / "resolved_tools.json",
                {
                    case["task_id"]: {"sha256": resolved.digest, "tools": resolved.schemas},
                },
            )
            write_new_json(output / "runtime.json", adapter.identity)
            if segmenter is not None:
                write_new_json(output / "providers.json", {"sam3": segmenter.identity})
            session = EpisodeSession(
                adapter,
                case,
                profile=resolved,
                segmenter=segmenter,
                safety=manifest.get("safety"),
                **manifest["budgets"],
            )
            persist(serve_stdio(session, on_turn=record_if_finished, on_finish=persist))
    except Exception as error:
        detail = f"{type(error).__name__}: {error}"
        if session is None:
            persist({"case_id": case["id"], "status": "infrastructure_error", "error": detail})
        else:
            persist(session.finish("client_error", error=detail))
        print(f"agent: MCP: {error}", file=sys.stderr)
    summary = report(output)
    write_new_json(output / "summary.json", summary)
    return int(summary["status"] != "completed")


def train(config, args):
    from ..learn.grpo import train_grpo
    from ..learn.sft import train_sft

    if config["suite"] != "alphagym":
        raise ValueError("The first training baseline is qualified for AlphaGym")
    model = model_settings(config.get("policy", {}))
    if args.stage == "sft":
        if not args.demonstrations:
            raise ValueError("--demonstrations is required for SFT")
        if args.case_id:
            raise ValueError("Select SFT cases during collect")
        sft_options = {}
        if args.learning_rate is not None:
            sft_options["learning_rate"] = args.learning_rate
        return train_sft(
            model,
            args.demonstrations,
            args.output,
            steps=args.steps,
            resume=args.resume,
            seed=args.seed,
            grad_accum=args.grad_accum,
            save_every=args.save_every,
            **sft_options,
        )
    if not args.sft_checkpoint:
        raise ValueError("--sft-checkpoint is required for GRPO")
    manifest = build_legacy_manifest(config, "train", args.smoke, args.case_id)
    with ExitStack() as stack:
        adapter = stack.enter_context(open_worker("alphagym", manifest["simulator"]))
        profiles = tool_profiles(manifest, adapter.capabilities)
        segmenter = open_segmenter(stack, config, profiles)
        profile_digests = {task: resolved.digest for task, (_, resolved) in profiles.items()}

        def rollout(case, policy, seed):
            try:
                return run_episode(
                    adapter,
                    case,
                    policy,
                    profile=profiles[case["task_id"]][1],
                    segmenter=segmenter,
                    seed=seed,
                    safety=manifest.get("safety"),
                    **manifest["budgets"],
                )
            except (OSError, RuntimeError, ValueError) as error:
                return {"case_id": case["id"], "status": "infrastructure_error", "error": str(error)}

        grpo_options = {}
        if args.learning_rate is not None:
            grpo_options["learning_rate"] = args.learning_rate
        result = train_grpo(
            model,
            args.sft_checkpoint,
            manifest["cases"],
            rollout,
            args.output,
            steps=args.steps,
            group_size=args.group_size,
            max_groups=args.max_groups,
            resume=args.resume,
            seed=args.seed,
            save_every=args.save_every,
            clip=args.clip,
            beta=args.beta,
            rollout_identity={
                "protocol_sha256": manifest["protocol_sha256"],
                "tools": profile_digests,
                "simulator": getattr(adapter, "identity", {}),
            },
            require_recovery_replay=not args.no_recovery_replay,
            **grpo_options,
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
    mcp = commands.add_parser("serve-mcp", help="Serve one AlphaGym development case over stdio")
    mcp.add_argument("--config", required=True, type=Path)
    mcp.add_argument("--case-id", required=True, help="Bind the server to an exact development case")
    mcp.add_argument("--output", required=True, type=Path)
    mcp.add_argument("--client", default="mcp", help="External planner identity for the benchmark record")
    train = commands.add_parser("train")
    train.add_argument("stage", choices=("sft", "grpo"))
    train.add_argument("--config", required=True, type=Path)
    train.add_argument("--output", required=True, type=Path)
    train.add_argument("--demonstrations", type=Path)
    train.add_argument("--sft-checkpoint", type=Path)
    train.add_argument("--resume", type=Path)
    train.add_argument("--steps", type=int, default=1)
    train.add_argument("--learning-rate", type=float)
    train.add_argument("--grad-accum", type=int, default=1)
    train.add_argument("--save-every", type=int, default=1)
    train.add_argument("--group-size", type=int, default=4)
    train.add_argument("--max-groups", type=int, default=8)
    train.add_argument("--clip", type=float, default=0.2)
    train.add_argument("--beta", type=float, default=0.01)
    train.add_argument("--no-recovery-replay", action="store_true")
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--smoke", action="store_true")
    train.add_argument("--case-id", action="append", default=[], help="Select an exact GRPO train case")
    summaries = commands.add_parser("report")
    summaries.add_argument("run", type=Path)
    summaries.add_argument("--compare", type=Path)
    summaries.add_argument("--output", type=Path)
    summaries.add_argument("--strict", action="store_true", help="Require matching portable Rigo comparison inputs")


def run(args):
    name = args.agent_command
    if name == "report":
        result = report(args.run, args.compare, strict=args.strict)
        if args.output:
            write_new_json(args.output, result)
    else:
        config = load_legacy_config(args.config)
        if name == "serve-mcp":
            return serve_mcp(config, args)
        if name == "train":
            result = train(config, args)
        else:
            manifest = build_legacy_manifest(
                config, "train" if name == "collect" else args.split, args.smoke, args.case_id
            )
            if name == "validate":
                result = manifest
                if args.runtime:
                    with open_worker(config["suite"], manifest["simulator"]) as adapter:
                        profiles = tool_profiles(manifest, adapter.capabilities)
                        result = {
                            **manifest,
                            "resolved_tools": {
                                task: {"sha256": resolved.digest, "tools": resolved.schemas}
                                for task, (_, resolved) in profiles.items()
                            },
                        }
                if args.output:
                    write_new_json(args.output, result)
                    result = {"protocol_sha256": manifest["protocol_sha256"], "case_count": len(manifest["cases"])}
            else:
                if name == "collect" and config.get("policy", {}).get("kind") != "oracle":
                    raise ValueError("Demonstration collection requires the typed oracle policy")
                result = run_campaign(
                    config,
                    manifest,
                    args.output.expanduser().absolute(),
                    collect=name == "collect",
                    save_trace=not args.no_traces,
                )
    print(json.dumps(result, indent=2, allow_nan=False))
    status = result.get("status", "completed")
    paired_status = result.get("paired", {}).get("status", "completed")
    return int(status != "completed" or paired_status != "completed")
