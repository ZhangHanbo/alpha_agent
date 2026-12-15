# Rigo Round 3 local qualification

The December 1, 2026 simulator runs reproduced the recorded Round 2 behavior for relay, composition, and the relay fault matrix. On December 14, both native T08 profiles passed on Linux x86-64. The [Round 3 plan](rigo-plan.md#round-3-refactor-plan), [runbook](rigo-v1-runbook.md), and [lab job](../.github/workflows/sim.yml) describe the release checks.

| Check | Local result | Evidence under `outputs/` |
| --- | --- | --- |
| Legacy AlphaGym relay | 4/4 native successes, both forced misses recovered. Control counts matched the original development run in case order, 1,106, 1,258, 1,010, and 1,160. | `rigo-rf6-legacy-relay` and `rigo-smoke-20261129-172847/oracle` |
| AlphaGym Runtime V2 relay | 4/4 native successes. Both forced misses recovered. Control counts were 753, 885, 789, and 937. | `rigo-rf6-relay` |
| Composition | 6/6 native successes for `validation_00` through `validation_05`. Control counts were 3,313, 3,605, 3,552, 4,495, 1,217, and 965. | `rigo-rf6-composition` |
| Runtime V2 relay fault matrix | 14/14 native successes. The oracle recovered both injected instances of each of the six faults. The evaluator annexes and summary matched after removing measured times. | `rigo-rf6-relay-faults` |
| LIBERO Python and MCP | The Spatial workspace denial and preview each consumed zero controls. The admitted commit consumed five. The Object case reached native success in 123 controls. Both transports agreed. | `rigo-r3-libero-check.1H1O4P/parity` |
| Marked tests | 12 simulator tests and 4 optional local harness tests passed across two invocations. The harness checks included RPent replay parity and one tiny CPU SFT checkpoint inference. | [Simulator tests](../tests/sim/test_rigo_alphagym_v2.py) and [harness tests](../tests/sim/test_harness_rpent_relay.py) |
| Round 2 replay | The console replay reader opened all 70 bundles in the `rigo-r2-*` episode directories. Validation accepted 67 complete and 3 incomplete bundles. | `rigo-r2-*/**/episodes/*/manifest.json` |

All 28 new AlphaGym bundles validated. For the 24 Runtime V2 cases, the recorded calls, receipts, native scores, control counts, reset digests, and tool-profile digests matched the Round 2 runs. The receipt comparison excludes measured execution duration and remaining wall time.

## Reproduce the native runs

Run from the Alpha Agent checkout with the `console` and `train` extras and the development dependency group installed. The AlphaGym workers used NumPy 1.26.4 and PyBullet 3.2.7.

- Legacy AlphaGym used `outputs/alphagym-pinned` at clean commit `49a906c440500cedfa97f3fe6a7abb1f5718259a`.
- Runtime V2 used the sibling `../alpha_gym` checkout at `af1d89c1595a1bf62462eabbcdde0f04b2462b5e` with the local scorer and tick hooks. The worker recorded dirty source digest `571fc7de43724f722a46ae7c47edb186d059a956de11c4791522b7057880660f`. Both AlphaGym profiles used `../alpha_gym/.venv/bin/python`. [Local settings](../rigo.local.example.json)
- LIBERO used a clean `outputs/rigo-libero-source` at `f78abd68ee283de9f9be3c8f7e2a9ad60246e95c`, `outputs/rigo-libero-venv/bin/python`, and `outputs/rigo-libero-config`. [Provisioning script](../deploy/envs/provision_libero.sh)

The revisions above record the historical runs. For a new run, point the local settings and test environment at the clean [current Runtime V2 pin](rigo-v1-runbook.md#configure-local-worker-paths). Use fresh output directories.

```bash
config_dir=alpha_agent/rigo/configs
uv run --no-sync alpha-agent rigo --local rigo.local.example.json eval \
  --config "$config_dir/alphagym_relay_v2.json" --smoke --record turns \
  --output outputs/recheck-relay
uv run --no-sync alpha-agent rigo --local rigo.local.example.json eval \
  --config "$config_dir/alphagym_composition.json" --record turns \
  --output outputs/recheck-composition
uv run --no-sync python scripts/smoke_libero.py --local rigo.local.example.json \
  --output outputs/recheck-libero
```

For the legacy smoke, copy `alphagym_faults.json` to a temporary config and remove `fault_matrix`. For the Runtime V2 matrix, copy `alphagym_relay_v2.json` and add `"fault_matrix": true`. Run each copy with the same `eval --smoke --record turns` flags and a fresh output directory. [Packaged configurations](../alpha_agent/rigo/configs/)

The comparison script takes campaign directories or individual episode directories. Copy the archived inputs to the lab runner to compare it with these same baselines. It checks bundle integrity, case membership, calls, receipts, native results, and evaluator annexes. [Comparison script](../scripts/compare_native_runs.py)

```bash
uv run --no-sync python scripts/compare_native_runs.py \
  --before outputs/rigo-r2-relay-check.TLAXaK/oracle --after outputs/recheck-relay
uv run --no-sync python scripts/compare_native_runs.py \
  --before outputs/rigo-r2-composition-early-validation \
    outputs/rigo-r2-composition-validation02-smoke outputs/rigo-r2-composition-late-validation \
  --after outputs/recheck-composition
uv run --no-sync python scripts/compare_native_runs.py \
  --before outputs/rigo-r2-faults-check.fqEsN3/relay-oracle --after outputs/recheck-relay-faults
```

## Local test and training checks

The optional harness checks used the local RPent checkout at `6b7255bf86dfdd7fc2feece5ff5605b949441a89` with its dependencies from the local cache. The FunctionModel fixture made no provider calls.

```bash
export RIGO_SIM_ALPHAGYM_ROOT="$PWD/outputs/alphagym-pinned"
export RIGO_SIM_ALPHAGYM_PYTHON="$PWD/../alpha_gym/.venv/bin/python"
export RIGO_SIM_ALPHAGYM_V2_ROOT="$PWD/../alpha_gym"
export RIGO_SIM_ALPHAGYM_V2_PYTHON="$PWD/../alpha_gym/.venv/bin/python"
unset RIGO_SIM_ALPHAGYM_V2_COMMIT
export RIGO_SIM_ALPHAGYM_V2_ALLOW_DIRTY=0
export RIGO_SIM_LIBERO_ROOT="$PWD/outputs/rigo-libero-source"
export RIGO_SIM_LIBERO_PYTHON="$PWD/outputs/rigo-libero-venv/bin/python"
export RIGO_SIM_LIBERO_CONFIG_ROOT="$PWD/outputs/rigo-libero-config"

uv run --no-sync pytest --strict-markers --fail-on-skip \
  -m 'sim and not gpu and not rpent' -k 'not t08_profiles'

# Use a host interpreter with the pinned RPent package and its dependencies available.
export RIGO_ALPHAGYM_TRAINED_MODEL="$PWD/outputs/rigo-v1-tiny-cpu/model"
export RIGO_ALPHAGYM_TRAINED_CHECKPOINT="$PWD/outputs/rigo-v1-tiny-cpu/sft/checkpoint-000001"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --no-sync pytest \
  --fail-on-skip tests/sim/test_harness_rpent_relay.py
```

The separate native LIBERO CPU smoke admitted one replay-verified 10-turn demonstration, wrote SFT checkpoint 1, matched the two parallel rollout episodes with journal replay, and evaluated the checkpoint. Both GRPO runs reported `insufficient_mixed_reward_groups` and performed zero optimizer updates. CPU fixture tests exercised mixed-reward updates and resume. The native artifacts are in `outputs/rigo-r3-training-check.TlbD6r/native`. [Training smoke](../scripts/smoke_training.py)

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --no-sync python scripts/smoke_training.py \
  --parity-run outputs/recheck-libero --output outputs/recheck-libero-training
```

## Execution consolidation checks

The verified AlphaGym Relay oracle matched the legacy episode on eight native cases across the training and development splits, both handover directions, and nominal and forced-miss resets. The comparison checked native outcomes and control counts, each tool call and receipt, and the public observations including image arrays. The compatibility projection records the original tool-profile digest. The forced-miss regression also checks the legacy demonstration export digest and replay. [Native projection test](../tests/sim/test_rigo_legacy_projection.py)

The official BEHAVIOR websocket candidate was compared with the legacy runner using the same fixture action and native score. Fixtures also cover cancellation, timeout, evaluator failure, and mismatched instance identity. The official route remains on the legacy runner until the pinned Isaac development comparison passes. [Websocket tests](../tests/integration/test_agent_transfer.py)

## Native T08 qualification on December 14, 2026

The original Darwin arm64 run lacked MPlib 0.1.1. The Linux x86-64 rerun used Python 3.11, MPlib 0.1.1, PyBullet 3.2.7, NumPy 1.26.4 and a clean AlphaGym checkout at `d7abbc5803aa47a8ebc10ece09efde90f7059ab1`. All three audited GSO assets were present. The planner used the locked PDDLStream revision with the upstream patch and the locked Fast Downward release build.

The first Linux runs exposed a second scene reset after AlphaGym had already settled the world. This changed joint measurements and contact history. Rigo now uses the freshly constructed world, as AlphaGym's native runner does. The reset digest includes measured joint positions and velocities and the drawer state alongside object poses. Compare older recordings separately because the digest inputs changed.

Both profiles passed three consecutive invocations of the [native tests](../tests/sim/test_rigo_native_qualification.py) for development seed 0. Each reached native success after eight physical skills and 29,670 controls. Only the planner profile called `plan_task`, which consumed zero controls. Both episode bundles passed validation. The [SSH deployment check](rigo-extensions.md) used a separate arm64 Linux worker.

After [setting up T08](rigo-v1-runbook.md#round-2-console-and-recordings), set `RIGO_SIM_ALPHAGYM_V2_ROOT` and `RIGO_SIM_ALPHAGYM_V2_PYTHON` on the Linux worker. Leave the commit override unset so the packaged revision is checked.

```bash
unset RIGO_SIM_ALPHAGYM_V2_COMMIT
export RIGO_SIM_ALPHAGYM_V2_ALLOW_DIRTY=0
uv run --no-sync pytest --strict-markers --fail-on-skip tests/sim/test_rigo_native_qualification.py
```

The wider lab gate also requires the legacy AlphaGym and LIBERO environments.

```bash
uv run --no-sync pytest --strict-markers --fail-on-skip -m 'sim and not gpu and not rpent'
```
