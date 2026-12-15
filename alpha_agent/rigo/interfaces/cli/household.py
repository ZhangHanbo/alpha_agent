"""On-demand data, case, and report commands for the household experiment."""

import json
from pathlib import Path

from ...core.jsonio import write_new_json
from ...experiments.household.cases import household_config
from .diagnostics import print_diagnostics


def register(commands):
    household = commands.add_parser("household", help="Inspect sources and freeze household experiments")
    stages = household.add_subparsers(dest="household_stage", required=True)
    plan = stages.add_parser("inventory")
    plan.add_argument("--catalog-db", required=True, type=Path)
    plan.add_argument("--sample", action="append", default=[], metavar="DATASET:VERSION=ROOT")
    plan.add_argument("--sample-limit", type=int, default=3)
    plan.add_argument("--output", required=True, type=Path)
    plan.set_defaults(handler=run_inventory)
    cases = stages.add_parser("cases")
    cases.add_argument("--backend", required=True, choices=("robocasa", "behavior"))
    cases.add_argument("--partition", required=True, choices=("train", "development", "final"))
    cases.add_argument("--base-config", type=Path)
    cases.add_argument("--baseline", choices=("mimo-9b", "qwen-9b"), default="mimo-9b")
    cases.add_argument("--checkpoint", type=Path)
    cases.add_argument("--recovery-from", type=Path)
    cases.add_argument("--include-nominal", action="store_true", help="Build a combined preparation config")
    cases.add_argument("--perturbations", action="store_true")
    cases.add_argument("--plan-dir", type=Path, help="Also save the frozen evaluation plan")
    cases.add_argument("--output", required=True, type=Path)
    cases.set_defaults(handler=run_cases)
    report = stages.add_parser("report")
    report.add_argument("--run", action="append", required=True, metavar="NAME=RUN_DIR")
    report.add_argument("--reference", required=True)
    report.add_argument("--output", required=True, type=Path)
    report.set_defaults(handler=run_report)


def _named_paths(entries):
    paths = {}
    for value in entries:
        name, separator, path = value.partition("=")
        if not separator or not name or not path or name in paths:
            raise ValueError(f"Expected a unique NAME=PATH argument: {value}")
        paths[name] = Path(path).expanduser()
    return paths


def _write(path, content, summary):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_new_json(path, content)
    print(json.dumps({"output": str(path), **summary}, indent=2))
    return 0


def run_inventory(args):
    from ...experiments.household.sources import inventory

    try:
        content = inventory(args.catalog_db, _named_paths(args.sample), limit=args.sample_limit)
        return _write(
            args.output, content, {"sources": len(content["sources"]), "manifest_sha256": content["manifest_sha256"]}
        )
    except (OSError, ValueError) as error:
        print_diagnostics(error)
        return 1


def run_cases(args):
    from ...app.config import load_config
    from ...eval.catalog import select_cases
    from ...eval.protocol import freeze_evaluation

    if args.output.exists():
        raise FileExistsError(args.output)
    base = load_config(args.base_config, local=args.local).execution_dict() if args.base_config else None
    content = household_config(
        args.backend,
        args.partition,
        base=base,
        perturbations=args.perturbations,
        baseline=args.baseline,
        checkpoint=args.checkpoint,
        recovery_from=args.recovery_from,
        include_nominal=args.include_nominal,
    )
    summary = {"cases": len(content["cases"])}
    if args.plan_dir is not None:
        args.plan_dir.mkdir(parents=True, exist_ok=True)
        plan = freeze_evaluation(
            args.plan_dir,
            content,
            select_cases(content, args.partition),
            partition=args.partition,
            client="household-plan",
            policy_identity=None,
        )
        summary.update(plan=str(args.plan_dir / "evaluation-plan.json"), plan_sha256=plan["plan_sha256"])
    return _write(args.output, content, summary)


def run_report(args):
    from ...experiments.household.report import report

    content = report(_named_paths(args.run), args.reference)
    _write(args.output, content, {"status": content["status"], "backend": content["backend"]})
    return int(content["status"] != "complete")
