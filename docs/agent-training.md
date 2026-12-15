# Tool-using robot agents

Use `alpha-agent rigo` to freeze evaluation cases, collect verified demonstrations, train a vision-language planner, and report native simulator outcomes. Rigo uses the same verified simulator sessions for collection, training rollouts, and evaluation. Install the shared commands with `uv sync --extra agent`. Install the `train` extra for the learner and use a CUDA-compatible environment for GPU training.

The [mobile household runbook](household-training.md) covers the Rigo Codex teacher, RoboCasa365 source intake, and the held-out BEHAVIOR experiment.

Use `rigo eval` and `rigo collect` for the shared API harness and teacher workflows. An OpenAI-compatible model profile can also serve a trained checkpoint for harness evaluation. [API harness runbook](rigo-harnesses.md)

## Rigo learning workflow

The learner uses flat modules under `alpha_agent/rigo/learn/`. [Learning modules](../alpha_agent/rigo/learn/)

| Modules | Responsibility |
| --- | --- |
| `dataset.py`, `demonstrations.py`, `prepare.py` | Indexed datasets, demonstration export and replay, and admission from recorded episodes |
| `rollouts.py` | Parallel same-reset rollouts, attempt journals, and rollout resume |
| `sft.py`, `grpo.py`, `sample_replay.py`, `checkpoints.py` | LoRA SFT and GRPO, exact sample replay, and training checkpoint save and restore |
| `metrics.py`, `report.py` | JSONL metrics, optional TensorBoard scalars, and standalone HTML learning curves |

The rollout application code supplies hosted simulator episodes. GRPO runs each actor through the shared Rigo driver with its own sampling seed. Evaluation uses the VLM checkpoint loader to resolve checkpoint identity and provenance. [Hosted rollouts](../alpha_agent/rigo/app/rollouts.py) · [Shared driver](../alpha_agent/rigo/runtime/drive.py) · [VLM checkpoint loader](../alpha_agent/rigo/drivers/vlm/checkpoint.py)

Use a scripted or oracle policy in `teacher.json` and a model policy in `model.json` with the same simulator, tool profile, and training catalog. Give explicit cases a `partition` and give RoboCasa or BEHAVIOR cases their native `split` as well. The [refactor plan](archive/agent-training-refactor-plan.md) records the design and qualification gates.

```bash
uv run --extra agent alpha-agent rigo collect --config teacher.json --smoke --output outputs/rigo-demos
uv run --extra agent alpha-agent rigo prepare-data --config teacher.json \
  --source outputs/rigo-demos --output outputs/rigo-dataset
uv run --extra train --extra observe alpha-agent rigo train sft --config model.json \
  --demonstrations outputs/rigo-dataset --output outputs/rigo-sft --steps 1
uv run --extra train --extra observe alpha-agent rigo train grpo --config model.json --smoke \
  --sft-checkpoint outputs/rigo-sft/checkpoint-000001 --rollout-workers 2 \
  --output outputs/rigo-grpo --steps 1
uv run --extra agent alpha-agent rigo training-report outputs/rigo-grpo
uv run --extra train alpha-agent rigo eval --config model.json --split development \
  --checkpoint outputs/rigo-sft/checkpoint-000001 --record turns --output outputs/rigo-sft-eval
```

`prepare-data` accepts repeatable `--source` flags for collection runs, verified export directories, and raw episode bundles. Its manifest records the accepted rows, rejected sources, and checksums. For GRPO, each worker owns its simulator and reset. Workers share one model with separate sampling state. The trainer updates only from a complete mixed-reward group. Each member's episode bundle is available in the Rigo Console.

With `--extra observe`, TensorBoard reads the `tensorboard/` directories under `outputs/`. Each run also writes `metrics.jsonl` and supports an offline HTML report. Resume with `--resume CHECKPOINT` and a new output directory. Use `--resume-rollouts PREVIOUS_RUN` to reuse matching journals from an interrupted run, including interruptions before the first optimizer checkpoint. Set `--steps` to the total optimizer step target after restoring.

Run the local LIBERO parity and CPU learning smokes from the repository root after provisioning the simulator and setting its local worker paths. [Worker setup](rigo-v1-runbook.md#configure-local-worker-paths)

```bash
uv run --extra mcp python scripts/smoke_libero.py --output outputs/libero-rigo-parity
uv run --extra train --extra observe python scripts/smoke_training.py \
  --parity-run outputs/libero-rigo-parity --output outputs/libero-rigo-learning
```

## Tool profiles

A JSON run config names a simulator and a tool profile. Start with `motion`, `perception`, `manipulation`, or `learned`. To select tools by group use `sets` with entries from `observation`, `geometry`, `motion`, `perception`, `manipulation`, and `learned`. `include` explicitly requires named tools and `exclude` masks them. Explicit requirements fail when an adapter or provider cannot meet them.

For a motion-only comparison, use the `motion` profile. To preserve all skills except `push`, set `"exclude": ["push"]` under `tools`. To remove a model capability, set `"disable_providers": ["sam3"]`. If a native skill uses SAM3 internally, declare that with `"dependencies": {"grasp": ["sam3"]}`. Disabling SAM3 then also removes that skill. The resolved schemas and their digest are saved beside the cases. Use top-level `task_profiles` to override tool settings for a public task ID in the frozen population. All tasks share the run’s pinned providers.

For AlphaGym motion-only experiments that require contact, set `simulator.low_level_contact` to `true`. The native controller selects a nearby contact body from current gripper geometry when closing. This option is off by default and recorded in the simulator config.

Tools use metres and radians. `ee_move` accepts a Cartesian position, optional rotation vector, and an optional absolute or delta mode. Use the declared world or robot base frame. A skill target is either a fresh target reference from `project_target` or an inline `{"camera":"name","pixel":[u,v]}` backed by calibrated depth. `push`, `open`, and `close` also take a direction and travel distance. An accepted motion invalidates older target references. The policy receives the actual outcome and native control cost.

To enable SAM3, install [SAM3 at the pinned source revision](https://github.com/facebookresearch/sam3/tree/31cb7e624e4fe95301b1be1d4e809111593d2e45) in a separate environment and provision the [gated checkpoint](https://huggingface.co/facebook/sam3/tree/3c879f39826c281e95690f02c7821c4de09afae7). Add a `tools.providers.sam3` object with `runtime_python`, `source_root`, `checkpoint`, and the checkpoint file's `sha256`. The provider accepts a short text prompt and an optional normalized center-x, center-y, width, height box. Segmentation returns mask references, boxes, and scores. The geometry tool uses aligned depth to ground a mask or pixel.

## AlphaGym and training

The legacy AlphaGym Relay oracle runs through the verified Rigo session with the qualified manipulation profile and default budgets. It writes the legacy protocol, trace, and demonstration formats. Legacy model, GRPO, and MCP routes retain their established execution paths.

The examples below use the legacy `alpha-agent agent` CLI. Its sample AlphaGym config expects a clean checkout of AlphaGym at `49a906c440500cedfa97f3fe6a7abb1f5718259a`, with PyBullet and its robot assets installed in the configured interpreter. Clone to an isolated path to preserve ongoing AlphaGym work. [AlphaGym relay config](../alpha_agent/agent/configs/alphagym_relay.json)

```bash
git clone --no-local ../alpha_gym outputs/alphagym-pinned
git -C outputs/alphagym-pinned checkout --detach 49a906c440500cedfa97f3fe6a7abb1f5718259a
alpha_config=alpha_agent/agent/configs/alphagym_relay.json
uv run --extra agent alpha-agent agent validate --config "$alpha_config" --runtime --smoke
uv run --extra agent alpha-agent agent eval --config "$alpha_config" --smoke --output outputs/agent-alpha-dev
uv run --extra agent alpha-agent agent collect --config "$alpha_config" --smoke --output outputs/agent-alpha-demos
```

The typed oracle uses simulator information to choose actions, and the exported demonstration contains policy-visible inputs and tool outcomes. Only native successes that repeat under replay from the same reset enter the SFT data. Failed episodes remain in the collection report. The default run budget is 1,600 native controls and 64 turns. The train, development, and held-out seed ranges are independent. Each includes both directions and matched nominal and first-grasp-miss conditions. Use repeated `--case-id` flags to qualify specific train or development cases. The output marks this selection as a subset.

Switch `policy.kind` to `model` in a copy of the config for planner comparisons. With no model override, the loader uses [pinned Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a). Point `policy.checkpoint` to a trained adapter directory for evaluation. Use `policy.baseline` to select `qwen-4b`, `guava-4b`, `agenticroborl-sft`, or `mimo-9b`. These presets pin checkpoint sources for shared-interface transfer runs. Verify each model's image and tool template in development before scoring. To set a custom model, specify `policy.model.source` and `policy.model.revision`. For MiMo-V2.6 (`XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B`) hybrid Qwen3.5 LoRA targets, `<think>` trace parsing, and QZ Docker/Inspire workflows, start from [alphagym_mimo_v26.json](../alpha_agent/agent/configs/alphagym_mimo_v26.json) and see [the QZ MiMo-V2.6 runbook](qz-mimo-v26.md).

```bash
uv run --extra train alpha-agent agent train sft --config "$alpha_config" \
  --demonstrations outputs/agent-alpha-demos/demonstrations --output outputs/agent-sft --steps 1
uv run --extra train alpha-agent agent train grpo --config "$alpha_config" --smoke \
  --sft-checkpoint outputs/agent-sft/checkpoint-000001 --output outputs/agent-grpo --steps 1
```

The GRPO trainer uses four same-reset rollouts by default. Native success is the reward. A homogeneous group is recorded and skipped, and the command reports insufficient mixed reward if the configured attempt budget yields no update. Set `--resume` to a checkpoint, use a new output path, and set `--steps` to the total target after restoration. The trace store preserves ordered image content, exact processor tensors, sampled token IDs, old log probabilities, and response masks.

## RoboCasa365 and BEHAVIOR-1K

These campaign examples use the legacy `alpha-agent agent` CLI. Use separate simulator environments and set their Python paths in the sample configs. Set `policy.kind` to `hold` for a policy-independent smoke or use a verified checkpoint for the tool-agent run. Use a distinct output directory for each arm. [Rigo mobile household workflow](household-training.md)

| Simulator | Provisioning | Full campaign |
| --- | --- | --- |
| RoboCasa365 | Install [RoboCasa v1.0.1 at the pinned commit](https://github.com/robocasa/robocasa/tree/7bfc60c9d26c02506d4265cbe0e86b35e6e25d42), [RoboSuite at the matching revision](https://github.com/ARISE-Initiative/robosuite/tree/5ce6643f3092639d08f7b0f90ed1c6a84f50552c), and [kitchen and object assets](https://robocasa.ai/docs/build/html/introduction/installation.html). Start with [robocasa365.json](../alpha_agent/agent/configs/robocasa365.json). | `--split pretrain` runs all 50 target tasks with 50 scenarios per task and uses native horizons and success. `--split target` uses held-out kitchens and objects. |
| BEHAVIOR-1K | Follow [OmniGibson installation](https://behavior.stanford.edu/installation.html) and provision the 2026 task instances through the official dataset setup. Use [v3.9.3-post2](https://github.com/StanfordVL/BEHAVIOR-1K/releases/tag/v3.9.3-post2) and [behavior2026_r1pro.json](../alpha_agent/agent/configs/behavior2026_r1pro.json). | `--split final` runs all 100 tasks on public indices 0–9 using the official evaluator and its native timeout. The output contains per-episode native scores and video. |

```bash
uv run --extra agent alpha-agent agent validate --config RUN.json --split final --output cases.json
uv run --extra train alpha-agent agent eval --config RUN.json --split development --smoke --output outputs/agent-smoke
uv run --extra train alpha-agent agent eval --config RUN.json --split final --output outputs/agent-eval
uv run --extra agent alpha-agent agent report outputs/agent-eval --compare outputs/agent-reference
```

Install the pinned simulator checkouts in editable mode so source verification can identify the loaded code. On headless RoboCasa hosts, set `MUJOCO_GL=egl` in the simulator environment. Set BEHAVIOR’s `OMNIGIBSON_DATA_PATH` to the challenge asset root. The stock R1Pro websocket receives native joint controls. To expose Cartesian arm moves through that bridge, configure `simulator.kinematics_factory` as `module:factory` and pass its settings under `simulator.kinematics`. The provider takes onboard proprioception and returns a robot-relative six-by-seven arm Jacobian.

Use `--split final` for the AlphaGym model comparison, with 128 held-out episodes. On RoboCasa365, `final` aliases `pretrain`. For a paired comparison, both runs need the same ordered cases, simulator settings, and budgets. The report preserves incomplete attempts, native timeouts, and infrastructure failures. Provider, checkpoint, and tool identities are recorded per arm.

For the RoboCasa365 learned-contact profile, configure `simulator.vla` with `"kind": "rldx"`, `checkpoint`, and `rpent_root`. Install [RPent at its pinned commit](https://github.com/RLinf/RPent/tree/c5876ae37835013b5fc85c48321830ad54352f02) and its RoboCasa VLA runtime in the simulator environment. Use the [RLDX checkpoint and normalization snapshot](https://huggingface.co/RLWRLD/RLDX-1-FT-RC365/tree/587e9ecdcc5e7184fcc17f58713908edff5af041), set the tools profile to `learned`, and declare `tools.providers.vla` with the pinned provider identity. The dispatcher enforces the per-call native control limit.

## Research baselines

| Reference | Comparison to run | Input or protocol difference to preserve |
| --- | --- | --- |
| [AgenticRoboRL](https://arxiv.org/html/2610.28589v2#S3) and [Guava](https://arxiv.org/html/2606.18363v3#S2) | Frozen robot-tuned checkpoints, then local SFT and same-reset online training. | Both have their own action vocabularies. Measure format and execution errors when mapping their calls to the local schemas. AgenticRoboRL's published RL uses dual-clip PPO. |
| [NVIDIA ASPIRE](https://arxiv.org/html/2607.00272v2#S2) | Reference run from [ASPIRE code](https://github.com/NVlabs/ASPIRE) on its released cases. | A frozen coding agent searches and validates control programs and repair guidance. The search budget and persistent skill library are part of the method. |
| [Harness VLA](https://arxiv.org/html/2607.08448v3#S2) | RLDX-1 direct and as a bounded contact primitive through [RPent](https://rpent.readthedocs.io/en/latest/rst_source/simulators/robocasa.html). | Pin the RPent simulator and model fork, the memory recipe, and the case manifest. Its RoboCasa experiment uses a different population from Target50 leaderboard evaluation. |
| [Show-Harness](https://arxiv.org/html/2609.10522v1#S3), [Pigey](https://arxiv.org/html/2607.21725v1#S14), and [PEAR](https://arxiv.org/html/2611.18562v1#S3) | Motion-only and manipulation-tool ablations with the same local executor. | The papers respectively use discrete controls, analytic and learned skills, and pose-level actions trained with sparse rewards. |
| [CaPtain](https://arxiv.org/html/2610.40799#S3) and [HexaShell](https://hexafuture.ai/blog/hexashell-universal/) | External code-as-policy references for the value of a low-level tool surface. | CaPtain uses a privileged training critic. HexaShell uses program synthesis and optional task guidance. |
| [RoboCasa365 native baselines](https://robocasa.ai/docs/build/html/benchmarking/multitask_learning.html) and [BEHAVIOR starter policies](https://behavior.stanford.edu/challenge/baselines) | Run direct π0.5 on each benchmark using its native checkpoint or the official fine-tuning recipe. | Keep the benchmark-specific action representation, embodiment, training dataset, and scoring script. |
