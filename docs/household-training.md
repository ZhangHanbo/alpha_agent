# Mobile household training in Rigo

Train the MiMo 9B planner on replay-verified Codex demonstrations in RoboCasa365. Evaluate the frozen planner on held-out RoboCasa365 compositions and BEHAVIOR-1K R1Pro in Isaac Sim. Each command runs on demand and writes to a new directory.

## AlphaGym mobile qualification

The public benchmark bridge uses AlphaGym’s calibrated robot measurements and native action encoder. The `mobile-household` profile composes the measured controls into navigation, grasp, placement, and fixture tools. Native scoring stays with each benchmark. Start with one `RestockBowls` reset from RoboCasa365 `pretrain`, then one `bringing_water` reset from BEHAVIOR-1K `train`. The BEHAVIOR worker must expose mobile controls for instance 0 and allow repeated resets. [RoboCasa config](examples/alphagym_robocasa_mobile.json) · [BEHAVIOR config](examples/alphagym_behavior_mobile.json)

Set the pinned AlphaGym checkout and runtime interpreter in the local Rigo settings. Use the simulator guide to install the pinned packages and assets and to start the BEHAVIOR worker. The example profiles use calibrated pixel annotations. A configured segmentation provider can supply masks when the recipe calls for them. [AlphaGym environment guide](../../alpha_gym/docs/ENVIRONMENTS.md)

Give the qualification runner an RGB-D recipe for the chosen reset. The recipe specifies an approach landmark, a blocked corridor landmark, open and close fixture targets, and the ordered object transfers. Each transfer specifies a grasp target, carry landmark, and placement target. The runner uses Rigo’s hosted campaign and records nominal, blocked-route, stale-reference, and missed-grasp episodes. A full pass requires consistent reset witnesses, a zero-tick blocked route, a zero-tick stale reference rejection after motion, a measured missed grasp followed by recovery, and native success for the completed sequences. [Qualification runner](../scripts/qualify_mobile_household.py)

## Inspect the dataset sources

Install the `data` extra to inspect LeRobot Parquet samples. The inventory queries the cached Inspire catalog read-only. It records the dataset versions and licenses, and verifies and hashes sampled source metadata and data shards. The `--sample` argument is optional and repeatable. Point it at a local sample with its original directory layout.

```bash
uv sync --extra agent --extra data
uv run --extra data alpha-agent rigo household inventory \
  --catalog-db ../agentic-on-liberopro/outputs/inspire-datasets/catalog.sqlite3 \
  --sample robocasa365:pretrain-atomic=outputs/household-pilot/samples/atomic \
  --sample robocasa365:pretrain-composite=outputs/household-pilot/samples/composite \
  --output outputs/household-pilot/sources.json
```

Inspect the declared camera features, action and observation vector schemas, timestamps, and subtask labels. Missing reset or asset provenance stays unknown. Imported segments propose tool calls for collection or replay. Rigo's verified demonstration store accepts recorded tool decisions and executed outcomes. Reserve BEHAVIOR demonstrations for transfer analysis.

In the pinned EMBER samples, both datasets have 20 Hz frame timestamps, 12 action values, 16 state values, and indexed video ranges for three views. The sampled exports lack subtask stage labels and native reset identity. The importer therefore proposes inspection points from continuous base commands and gripper-command transitions. Generate fresh teacher episodes for replay admission.

## Qualify the simulators

Use separate simulator workers and the pinned revisions in the [training guide](agent-training.md). Use a portable Rigo base config with the chosen simulator's Python and source paths, plus the verified SAM3 runtime, checkpoint, and SHA-256. Copy the provider settings from a qualified perception config. Supply machine-specific paths through [Rigo local settings](rigo-v1-runbook.md#configure-local-worker-paths).

```bash
alpha-agent rigo household cases --backend robocasa --partition development \
  --base-config ROBOCASA_BASE.json --output outputs/household-pilot/robocasa-dev.json
alpha-agent rigo household cases --backend behavior --partition development \
  --base-config BEHAVIOR_BASE.json --output outputs/household-pilot/behavior-dev.json
```

Use the `mobile-household` profile with fresh RGB-D references. Verify a route, fixture actuation, grasp, carry, placement, and native success on both backends. Qualify rejected stale targets, blocked routes, interruption, and missed grasps on development cases. BEHAVIOR development uses native train instances. Final cases reserve public indices 0–19 for each of the three household tasks.

## Collect and prepare Codex demonstrations

Use a signed-in Codex CLI that accepts `gpt-6.2-sol` with medium effort. The teacher receives the public simulator view and calls the bound Rigo MCP server. Keep the nominal collection, body of each episode, and repaired branch artifacts for replay and rejection diagnosis.

```bash
alpha-agent rigo household cases --backend robocasa --partition train \
  --base-config ROBOCASA_BASE.json --output outputs/household-pilot/train.json
alpha-agent rigo collect --teacher codex --split train --smoke \
  --config outputs/household-pilot/train.json --output outputs/household-pilot/teacher-smoke
```

After the smoke, collect 300 admitted nominal demonstrations with `--max-admitted 300`. Generate branch cases from that run and collect 100 admitted repairs. Preserve the parent ID and replay the parent prefix from the exact reset before the deterministic grasp miss.

```bash
alpha-agent rigo household cases --backend robocasa --partition train \
  --base-config ROBOCASA_BASE.json --recovery-from NOMINAL_RUN \
  --output outputs/household-pilot/recovery.json
alpha-agent rigo collect --teacher codex --split train --recovery-from NOMINAL_RUN \
  --config outputs/household-pilot/recovery.json --max-admitted 100 --output RECOVERY_RUN
```

Use `rigo household cases --recovery-from NOMINAL_RUN --include-nominal` with the same RoboCasa base config to generate `HOUSEHOLD_TRAIN.json`. Supply the nominal and recovery runs as separate `--source` arguments to `rigo prepare-data --config HOUSEHOLD_TRAIN.json`. Check the accepted counts, rejection reasons, and dataset digest before training. The evaluator annex remains separate from training inputs.

## Train and compare

Follow the [MiMo GPU qualification](qz-mimo-v26.md), then use the Rigo learner with the household config. Evaluate on RoboCasa development cases when selecting checkpoints.

```bash
uv run --extra train alpha-agent rigo train sft --config HOUSEHOLD_TRAIN.json \
  --demonstrations PREPARED_DATA --output SFT_RUN --steps 1
uv run --extra train alpha-agent rigo train grpo --config HOUSEHOLD_TRAIN.json \
  --sft-checkpoint SFT_CHECKPOINT --group-size 8 --output GRPO_RUN --steps 1
```

Require a native mixed-reward update and verify checkpoint resume before scaling. Freeze final configs with `rigo household cases --partition final --perturbations`. Include `--plan-dir PLAN_DIR` to record the frozen case-plan digest alongside the runnable config. Run Rigo evaluation for the base and trained checkpoints with the same final cases and recording level. Generate the Qwen3.5-9B baseline config using `--baseline qwen-9b`.

```bash
alpha-agent rigo household report --reference base \
  --run base=BASE_EVAL --run sft=SFT_EVAL --run grpo=GRPO_EVAL \
  --output outputs/household-pilot/paired-report.json
```

Run the report separately for RoboCasa and BEHAVIOR. It reports clean and perturbed conditions independently, uses verified reset and tool identities for pairing, and retains missing or invalid episodes in the report.
