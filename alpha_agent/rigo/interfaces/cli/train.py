"""CLI bindings for Rigo training and data preparation."""

import json
from pathlib import Path

from ...app.config import load_config
from ...app.training import prepare_data, train, training_report


def register(commands):
    train = commands.add_parser("train")
    train.add_argument("stage", choices=("sft", "grpo"))
    train.add_argument("--config", required=True, type=Path)
    train.add_argument("--output", required=True, type=Path)
    train.add_argument("--demonstrations", type=Path)
    train.add_argument("--sft-checkpoint", type=Path)
    train.add_argument("--resume", type=Path)
    train.add_argument("--resume-rollouts", type=Path, help="Reuse a previous run's matching GRPO member journals")
    train.add_argument("--steps", type=int, default=1)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--group-size", type=int, default=4)
    train.add_argument("--max-groups", type=int, default=8)
    train.add_argument("--rollout-workers", type=int, default=1)
    train.add_argument("--learning-rate", type=float)
    train.add_argument("--grad-accum", type=int, default=1)
    train.add_argument("--save-every", type=int, default=1)
    train.add_argument("--clip", type=float, default=0.2)
    train.add_argument("--beta", type=float, default=0.01)
    train.add_argument("--smoke", action="store_true")
    train.add_argument("--require-recovery-replay", action="store_true")
    train.add_argument("--case-id", action="append", default=[])
    prepare = commands.add_parser("prepare-data")
    prepare.add_argument("--config", required=True, type=Path)
    prepare.add_argument("--source", required=True, type=Path, action="append")
    prepare.add_argument("--output", required=True, type=Path)
    prepare.add_argument("--case-id", action="append", default=[])
    report = commands.add_parser("training-report")
    report.add_argument("run", type=Path)
    report.add_argument("--output", type=Path)
    train.set_defaults(handler=run_train)
    prepare.set_defaults(handler=run_prepare)
    report.set_defaults(handler=run_report)


def run_train(args):
    result = train(
        load_config(args.config, local=args.local).execution_dict(),
        args.stage,
        args.output,
        local=args.local,
        demonstrations=args.demonstrations,
        sft_checkpoint=args.sft_checkpoint,
        resume=args.resume,
        resume_rollouts=args.resume_rollouts,
        steps=args.steps,
        seed=args.seed,
        group_size=args.group_size,
        max_groups=args.max_groups,
        rollout_workers=args.rollout_workers,
        learning_rate=args.learning_rate,
        grad_accum=args.grad_accum,
        save_every=args.save_every,
        clip=args.clip,
        beta=args.beta,
        smoke=args.smoke,
        require_recovery_replay=args.require_recovery_replay,
        selected=args.case_id,
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(result["status"] != "completed")


def run_prepare(args):
    result = prepare_data(
        load_config(args.config, local=args.local).execution_dict(), args.source, args.output, selected=args.case_id
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    return int(not result["admitted"])


def run_report(args):
    print(training_report(args.run, args.output))
    return 0
