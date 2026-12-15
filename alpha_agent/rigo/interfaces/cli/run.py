"""CLI binding for Python and MCP simulator campaigns."""

import json
from pathlib import Path
import sys

from ...app.campaign import run_campaign
from ...app.config import parse_config
from ...app.evaluation import EVALUATION_PARTITIONS, check_qualification, select_cases, with_checkpoint
from ...app.launch import LaunchCatalog
from ...app.methods import check_headless
from ...app.plugins import resolve_plugin_policy
from ...app.plugins.tasks import resolve_task
from ...app.preview import preview_batch, preview_episode
from ...app.remote_models import ModelProfiles
from ...core.jsonio import read_config
from .diagnostics import print_diagnostics


def register(commands):
    for command in ("eval", "collect", "serve-mcp"):
        sub = commands.add_parser(command)
        sub.add_argument("--config", required=True, type=Path)
        sub.add_argument("--output", required=command != "eval", type=Path)
        sub.add_argument("--record", choices=("turns", "video", "full", "off"))
        sub.add_argument(
            "--split", default="train" if command == "collect" else "development", choices=EVALUATION_PARTITIONS
        )
        if command != "serve-mcp":
            sub.add_argument("--smoke", action="store_true")
            sub.add_argument("--case-id", action="append", default=[])
        else:
            sub.add_argument("--case-id", required=True)
        if command == "collect":
            sub.add_argument("--teacher", choices=("codex",), help="Collect replay-verified Codex teacher traces")
            sub.add_argument("--teacher-timeout", type=float, help="Maximum seconds per Codex episode (default: 900)")
            sub.add_argument("--max-admitted", type=int, help="Stop after this many verified Codex episodes")
            sub.add_argument("--recovery-from", type=Path, help="Prior qualified nominal run for recovery cases")
        else:
            sub.add_argument("--qualification", action="store_true")
        if command == "eval":
            sub.add_argument("--preflight", action="store_true", help="Check resources without running the experiment")
            sub.add_argument("--checkpoint", type=Path)
            sub.add_argument(
                "--dry-run", action="store_true", help="Resolve the cases and budgets without starting a run"
            )
            sub.add_argument("--plugin", help="Enabled model adapter, agent or harness ID")
            sub.add_argument("--profile", help="Host inference profile for the plugin")
            sub.add_argument("--task-plugin", help="Enabled task extension for this base preset")
        sub.set_defaults(handler=run)


def _preview(args, config, cases, method=None):
    task = config.get("extensions", {}).get("task", args.config.stem)
    plan = preview_batch([preview_episode(config, case, task, method) for case in cases])
    print(json.dumps(plan, indent=2, allow_nan=False))
    return 0


def _extensions(config, args, path):
    if args.command == "eval":
        if args.task_plugin:
            if config.get("extensions"):
                raise ValueError("Select a task extension only once")
            config["extensions"] = {"task": args.task_plugin}
        if args.plugin:
            config["policy"] = {"kind": "plugin", "plugin": args.plugin}
        if args.profile:
            if config.get("policy", {}).get("kind") != "plugin":
                raise ValueError("--profile requires a plugin policy")
            config["policy"]["profile"] = args.profile
    if config.get("extensions"):
        presets = LaunchCatalog(local_config=args.local)
        config = resolve_task(config, presets.packages(), presets, preset=path.stem)
    if config.get("policy", {}).get("kind") == "plugin":
        if args.command != "eval" or config.get("harness") or config.get("teacher"):
            raise ValueError("Select a single decision plugin for evaluation")
        config = resolve_plugin_policy(config, args.local)
    return config


def run_v3(args):
    """Both batch and matrix evaluation use the same portable schedule."""
    from alpha_agent_sdk import Rigo

    if (
        any(
            getattr(args, key, None)
            for key in (
                "smoke",
                "qualification",
                "record",
                "checkpoint",
                "plugin",
                "profile",
                "task_plugin",
                "case_id",
            )
        )
        or getattr(args, "split", "development") != "development"
    ):
        raise ValueError("Set V3 methods, budgets, partitions and case selectors in the config")
    service = Rigo(local=args.local).evaluation
    if getattr(args, "preflight", False):
        if args.dry_run:
            raise ValueError("Select either --dry-run or --preflight")
        print(json.dumps(service.preflight(args.config).to_dict(), indent=2, allow_nan=False))
        return 0
    plan = service.plan(args.config) if args.dry_run else service.evaluate(args.config, output=args.output)
    print(json.dumps(plan.to_dict(), indent=2, allow_nan=False))
    return 0 if args.dry_run or plan.status == "completed" else 1


def run(args):
    path = args.config.expanduser().absolute()
    mapping = read_config(path)
    if args.command == "eval" and isinstance(mapping, dict) and mapping.get("contract") == "alpha.eval/v1":
        return run_v3(args)
    if getattr(args, "preflight", False):
        raise ValueError("--preflight requires an alpha.eval/v1 experiment")
    if args.output is None and not getattr(args, "dry_run", False):
        raise ValueError("--output is required unless --dry-run is specified")
    if args.command == "eval" and isinstance(mapping, dict) and mapping.get("contract") == "rigo.harness/v3":
        return run_v3(args)
    if args.command == "eval" and isinstance(mapping, dict) and {"rigo_config", "method"} <= mapping.keys():
        if args.plugin or args.profile or args.task_plugin:
            raise ValueError("Select plugins using a simulator preset")
        return _rpent(args, path)
    config = parse_config(mapping, path=path, local=args.local).execution_dict()
    if config.get("step_mode"):
        raise ValueError("Step approvals require the console")
    check_qualification(config, qualification=getattr(args, "qualification", False))
    config = _extensions(config, args, path)
    checkpoint = getattr(args, "checkpoint", None)
    if checkpoint is not None and config.get("policy", {}).get("kind") == "remote_model":
        raise ValueError("A local --checkpoint cannot override an SSH model profile")
    if checkpoint is not None and config.get("policy", {}).get("kind") == "plugin":
        raise ValueError("A local --checkpoint cannot override a plugin")
    config = with_checkpoint(config, checkpoint)
    collect, mcp = args.command == "collect", args.command == "serve-mcp"
    if args.record is not None:
        config["recording"] = args.record
    elif collect:
        config.setdefault("recording", "turns")
    if collect and (args.teacher or config.get("teacher")):
        return _teacher(args, config)
    if config.get("harness") is not None or (config.get("model") and not config.get("policy")):
        if args.command != "eval" or checkpoint is not None:
            raise ValueError("Use rigo eval for a configured API harness, or specify teacher.kind=api for collection")
        return _harness(args, config)
    return _campaign(args, config, collect=collect, mcp=mcp)


def _campaign(args, config, *, collect, mcp):
    if collect and any(value is not None for value in (args.teacher_timeout, args.max_admitted, args.recovery_from)):
        raise ValueError("Teacher collection options require --teacher codex")
    kind = config.get("policy", {}).get("kind")
    check_headless(config, args.split, mcp=mcp)
    if collect and (args.split != "train" or kind not in {"oracle", "scripted"}):
        raise ValueError("Rigo demonstration collection uses an oracle or scripted policy on train cases")
    selected = [args.case_id] if mcp else args.case_id
    cases = select_cases(config, args.split, getattr(args, "smoke", False), selected)
    with ModelProfiles(args.local) as profiles:
        if getattr(args, "dry_run", False):
            policy = config.get("policy", {})
            if kind == "remote_model" or kind == "model" and policy.get("profile"):
                profiles.policy(policy.get("profile"), kind)
            return _preview(args, config, cases)
        summary, code = run_campaign(
            config,
            cases,
            args.output.expanduser().absolute(),
            transport="mcp" if mcp else "python",
            partition=args.split,
            collect=collect,
            qualification=getattr(args, "qualification", False),
            argv=sys.argv,
            diagnose=print_diagnostics if args.debug else None,
            model_profiles=profiles,
        )
    if not mcp:
        print(json.dumps(summary, indent=2, allow_nan=False))
    return code


def _teacher(args, config):
    from ...app.teacher import run_teacher_campaign

    if args.split != "train":
        raise ValueError("Teacher collection is restricted to the training partition")
    teacher = config.get("teacher", {})
    if args.teacher and teacher.get("kind", args.teacher) != args.teacher:
        raise ValueError("--teacher conflicts with teacher.kind")
    cases = select_cases(config, "train", args.smoke, args.case_id)
    if args.smoke and not args.case_id:
        cases = cases[:1]
    summary, code = run_teacher_campaign(
        config,
        cases,
        args.output.expanduser().absolute(),
        timeout=args.teacher_timeout if args.teacher_timeout is not None else 900,
        max_admitted=args.max_admitted,
        recovery_from=args.recovery_from.expanduser().absolute() if args.recovery_from else None,
        argv=sys.argv,
        diagnose=print_diagnostics if args.debug else None,
        local=args.local,
    )
    print(json.dumps(summary, indent=2, allow_nan=False))
    return code


def _rpent(args, path):
    from alpha_agent.harness.runner import HarnessWrapper

    if args.checkpoint is not None:
        raise ValueError("An RPent API run does not load a Rigo checkpoint")
    overrides = {"partition": args.split}
    if args.case_id:
        overrides["case_ids"] = args.case_id
    if args.smoke:
        overrides["smoke"] = True
    if args.dry_run:
        plan = HarnessWrapper().preview(path, overrides=overrides, local=args.local, qualification=args.qualification)
        return _preview(args, plan.config, plan.cases, plan.kind)
    summary = HarnessWrapper().run(
        path,
        output=args.output,
        overrides=overrides,
        local=args.local,
        qualification=args.qualification,
        recording=args.record,
    )
    print(json.dumps(summary, indent=2, allow_nan=False))
    return int(not summary["complete"])


def _harness(args, config):
    from ...app.harnesses import harness_config, make_harness_run

    if config["backend"] != "alphagym" or not config.get("simulator", {}).get("env_id"):
        raise ValueError("A harness run requires an AlphaGym simulator.env_id")
    cases = select_cases(config, args.split, args.smoke, args.case_id)
    method = make_harness_run(config, local=args.local)
    config = harness_config(config)
    if args.dry_run:
        return _preview(args, {**config, "policy": config["model"]}, cases, method.kind)
    output = args.output.expanduser().absolute()
    if output.exists():
        raise FileExistsError(output)
    method.prepare(config, cases, output, partition=args.split, qualification=args.qualification)
    summary, code = run_campaign(
        config,
        cases,
        output,
        partition=args.split,
        method=method,
        qualification=args.qualification,
        argv=sys.argv,
        diagnose=print_diagnostics if args.debug else None,
    )
    print(json.dumps(summary, indent=2, allow_nan=False))
    return code
