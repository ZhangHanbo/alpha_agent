# Rigo simulation evaluation V3

A Task fixes the goal and admissible initial conditions. A Trial starts at one actual initialization. The host scores and closes it before issuing another initialization. Code changes, new plans and recovery on the current scene share one trial and one resource budget.

## Plan and run

Start with [the AlphaGym matrix config](../examples/evaluation/task_trials.json). Replace `research` with an installed inference profile before execution. Planning reads the catalog and does not start a simulator.

```bash
rigo eval --config examples/evaluation/task_trials.json --dry-run
rigo matrix --config examples/evaluation/task_trials.json --output outputs/aspire-matrix
```

`rigo eval` and `rigo matrix --config` both accept one V3 file containing one or more tasks. Use a fresh output directory. Legacy deployment configs and `matrix --groups` keep the original implementation. V2 preparation and paired schedules remain available through the SDK and `/api/v2`.

```python
from alpha_agent_sdk import Rigo

service = Rigo().evaluation
plan = service.plan("examples/evaluation/task_trials.json")
print(plan.harness.settings, plan.evaluation, plan.tasks[0].test_cases)
report = service.evaluate("examples/evaluation/task_trials.json")
for group in report.groups:
    print(group.budget, group.summary.overall_sr, group.summary.test_sr)
```

Inspect installed methods with `service.harnesses()`. Generate a Draft 2020-12 config schema with `ExperimentConfigV3.schema()` or a method-specific schema with `ExperimentConfigV3.schema(spec)`.

Use `profile: method_default` or omit evaluation fields to inherit each implementation's settings. `profile: direct` fixes the debug budget at zero. `profile: budget_matched` accepts a distinct list of nonnegative budgets. Each group runs the same independent test population with its own debug history and experience. An undelivered candidate leaves an incomplete group and missing coverage. A method with no debugging routine can leave its allowance unused.

Specify `test_case_ids` and `debug_case_ids` on AlphaGym tasks to freeze exact layouts, or use `test_seeds` and `debug_seeds` when a seed uniquely identifies a case. Keep independent layouts disjoint. Repeating an authorized debug layout consumes another opportunity. Preserve mandatory benchmark populations, including the full final composition split. The trial limits default to 900 seconds, 1000 controls and 64 calls. Optional cumulative limits are `limits.max_task_wall_s`, `limits.max_task_controls` and `limits.max_task_model_calls`.

## Register a method

[InspectTrial](../examples/evaluation/trials.py) is an observation-only example using public SDK types. It exercises scheduling and records no artificial success. Run the file directly for a plan, or call the SDK with an installed simulator.

```python
from alpha_agent_sdk import Rigo
from examples.evaluation.trials import InspectTrial, example

_, config = example()
rigo = Rigo()
rigo.evaluation.registry.register(InspectTrial)
report = rigo.evaluation.evaluate(config)
print(report.summary)
```

Implement `describe()` and `run_trial()`. The optional `debug_task()` can call `task.run_debug_trial(callback, initialization="next")` or repeat the preceding authorized layout with `initialization="repeat"`. Each callback receives a restricted trial port. Inspect `task.remaining` before requesting another attempt. Call `task.apply_experience(trial_id)` to reuse an authorized successful debug update on this task. Return a frozen program or tool sequence from debugging when the method needs one. Use `trial.observe()`, `trial.call(..., observation_id=...)`, `trial.run_policy(artifact)` and `trial.finish()` in a continuous scene. An optional `trial.recovery(cause=request_id, goal=...)` context records corrective actions. Local effect evidence and the native final score remain separate.

General-purpose, target-independent preparation can be implemented in `prepare()` and invoked with `registry.develop(name, {"settings": ...}, development=..., model=..., tools=..., experience=...)` against trusted offline ports. Work on a target task uses the host's charged debug trials.

For a trusted installed method, declare a package entry point in the `rigo.harness.v3` group. The entry-point name must match the returned spec. Enable names explicitly in the host's comma-separated `RIGO_TRUSTED_HARNESSES_V3`. This imports trusted Python in the host process. External wheels use the existing `rigo.plugin/v1` worker and the enabled digest in the local plugin catalog. Select an enabled compatible wheel by its manifest ID. The worker can propose authorized actions and sequences but has no reset operation.

## Studio

Use a loopback Studio server for `libero-pro` and `robocasa`. The Rigo SDK automatically selects this backend for these environments, or you can set `backend` to `studio`. Configure `studio_url` in the machine's Rigo local JSON. Use `StudioClient(..., version="v3")` to monitor or stop a job.

```python
from alpha_agent_sdk import HARNESS_V3, StudioClient

client = StudioClient("http://127.0.0.1:8766", version="v3")
config = {
    "contract": HARNESS_V3, "harness": {"name": "cap"},
    "tasks": [{"environment": "libero-pro", "task": "libero_object_swap:0"}],
    "evaluation": {"profile": "direct", "num_test_trials": 1},
}
print(client.plan(config))
job = client.evaluate(config)
for event in job.events():
    print(event["type"])
print(job.wait().summary())
```

Resume event reads with `client.experiment(id).events(after=seq)`. Inspect `job.tasks()`, `client.trials(task_id)` and `client.trial(trial_id)`. Reuse an explicit experiment ID only to reconnect to the same submission. On native hosts the working directory's `outputs/evaluation/.requests` reserves explicit IDs across restarts. Reusing a finished ID verifies and returns its existing report. An interrupted ID retains the output and blocks a new dispatch.

## Evidence and experience

The native output contains `experiment.json`, `events.jsonl`, per-trial bundles and `report.json`. Single-budget reports expose `summary`. Matrix reports expose `groups` and matching evidence. Overall success counts successful autonomous debug and test trials over all actual trials. Independent success uses test trials only. Missing scores or unknown preparation history prevent a full ranking.

For native AlphaGym, the machine-local `v3_experience` object maps names to JSON entry maps. An optional `library_digest` pins the snapshot. The `v3_artifacts` object maps names to frozen JSON bundles under an earlier run's `artifacts/` directory. Relative paths resolve against the local configuration directory. Select the name with `tasks[].artifact`. Rigo checks content digest, task and method identity, and counts prior target debugging once. Keep unknown or over-budget full histories separate from deployment-only results. Studio uses its own named experience and frozen artifact catalog.

Independent evaluation is the default. With `evaluation.continual` enabled, compatible methods may forward authorized debug updates to the next task on the same private budget branch. Set `evaluation.sequential` explicitly to study updates from independent deployments. Keep these results separate. Public library promotion stays outside the evaluation loop.

To measure negative transfer, use `from alpha_agent.rigo.evaluation.v3.reports import compare_transfer` and call `compare_transfer(continual_report, frozen_report)` with two report dictionaries. It returns frozen wins lost after transfer divided by the matched independent tests, with coverage and exclusion reasons. The first task and tasks with no transferred experience stay outside the comparison. Studio exposes the same comparison at `GET /api/v3/experiments/{id}/transfer/{control}`.
