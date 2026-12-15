# Rigo v2 simulation evaluation

A **Case** fixes one environment, task, initialization mode and seed. An **Episode**
runs one version of one harness against a Case with a fixed model, tool profile,
starting experience and budget. A **Trial** begins at each simulator reset.
Changing the program in the same scene stays in the current Trial. Changing
the seed starts a new Episode.

SDK 1.2 exposes `Rigo().evaluation.prepare` and `Rigo().evaluation.evaluate`.
See [the bilingual guide](site/en/experiments.md) and [中文说明](site/zh/experiments.md).
The lower-level entry points below remain available. Online Agentic Libero
and CaP-X default to paired runs. Frozen methods default to one run.
Requesting two limits explicitly on a frozen method is a repeatability check.

## When costs accrue

| Episode role | Work | Accounting |
|---|---|---|
| `development` | General work before learning the target task | Report offline effort separately |
| `task_debugging` | Explore, rewrite, rehearse or verify a candidate for the target task | Charge search once per comparison group, even when the candidate is frozen afterwards |
| `scoring` | Execute one fixed Case under the declared revision limit | Only this role contributes to success rate |

[ASPIRE](https://arxiv.org/html/2607.00272v2#S3.SS3) iterates on task-specific
execution feedback. [RAX](https://arxiv.org/html/2610.22496v1) spends a budget on
exploration and rehearsal before evaluating a frozen controller. Both can incur
substantial online cost while making zero changes on scoring seeds. These Rigo
adapters are research configurations. Keep their reports separate from paper
reproductions and from protocols that allow one look at each seed.

Use disjoint case partitions for target-task preparation and scoring. A preparation
job can feed several scoring seeds. Do not feed their results back into preparation.
With `N` scoring episodes, total scoring time `S`, task preparation time `P` and
`K` autonomous native successes, mean online time is `(P + S) / N`. Seconds per
success is `(P + S) / K`. Money follows the same rule when billing evidence is
available. Zero successes or missing metrics give a null result. The
`episode_*` fields retain measurements for scoring alone. A shared artifact is
charged once in each independent group comparison. Count it only once when
reconciling the actual bill across those groups. `billing_for` rejects conflicting
amounts for a single source or episode. The scoring deadline ends before final
private scoring and cleanup, recorded under `finalize_s`. Resets and teardown
between trials still consume the original episode budget.

## Prepare and score with the Python host

Pass the complete output of `run_development` to `run_experiment(prepared=...)`.
The host checks the harness version, artifact and metric digests, and source
cases before starting a scoring worker. Retain the full preparation result for
replay. Its source ID and episode IDs link the scored rows back to their search.

```python
from alpha_agent.rigo.evaluation import run_development, run_experiment
from alpha_agent.rigo.evaluation.adapters import make_harness


def score_aspire(backend_factory, model_factory, tools):
    task = dict(environment="libero-pro", suite="libero_object_swap",
                task_id=0, init_mode="seeded")
    method = dict(harness_factory=lambda: make_harness("aspire"),
                  backend_factory=backend_factory, tools=tools)
    prepared = run_development(
        {"cases": [dict(task, seed=s) for s in range(51, 66)]},
        model_factory=model_factory, **method,
    )
    return run_experiment(
        {"cases": [dict(task, seed=s) for s in range(1, 6)],
         "revision_limits": [0]},
        prepared=prepared, model_factory=lambda: None, **method,
    )
```

ASPIRE and the frozen-controller RAX workflow use `task_debugging` during
preparation. All preparation defaults to `task_debugging`. Explicitly select
`episode_role="development"` only for generic work on disjoint tasks.
The host rejects a later attempt to score on any of those development tasks. A preparation job cannot claim
`scoring`. The host reserves all assigned preparation seeds for that task,
including unused search cases and verification seeds. When source reset
digests exist, the host rejects an identical or unverifiable initial state
before the scoring policy or judge runs. Offline evidence appears
under `offline_preparation` and target-task evidence under `task_preparation`.
Trusted custom methods can use `registry.develop(name, config, **bindings)`
and `registry.evaluate(name, config, prepared=prepared, **bindings)` the same way.

The existing `artifact=...` interface still accepts a manually supplied
`task_preparation` in the evaluation configuration with `scope="target_task"`,
`artifact_id`, `seeds` and `metrics`. A raw frozen ASPIRE or RAX artifact without
a preparation record has unknown task preparation cost. Full online cost and
debug time remain null, while scoring-only metrics remain available. `elapsed_s` includes exploration, first
generation, execution and verification. `debug_s` counts the narrower intervals
spent on feedback, edits, checks and associated resets. The preparation's
`development_revisions` and the scoring Episode's `revisions` stay separate.

## Author a trusted harness

Only the host binds the simulator, model and tool capabilities. A registry is
local to its Python process. Supply fresh factories so no conversation or
simulator leaks across episodes. The test in
[the v2 integration suite](../tests/integration/test_evaluation_v2.py)
contains a complete example with deterministic bindings.

```python
from alpha_agent_sdk.harness import HarnessRegistry, HarnessSpec


class Frozen:
    def describe(self):
        return HarnessSpec("frozen", "1.0")

    def run_episode(self, episode, model, tools, *, artifact, experience, settings):
        result = episode.run_policy(artifact, request_id="execute")
        episode.finish()
        return {"program_ok": result["program_ok"], "error": result.get("error")}


registry = HarnessRegistry()
registry.register(Frozen)


def evaluate(cases, artifact, backend_factory, model_factory, tools):
    return registry.evaluate(
        "frozen", {"cases": cases, "revision_limits": [0, 2]},
        backend_factory=backend_factory, model_factory=model_factory,
        tools=tools, artifact=artifact,
    )
```

Declare optional offline work with `supports_development=True` and implement
`prepare(development, model, tools, *, experience, settings)`. Only register
trusted code in process. Third-party wheels use the pinned, isolated
[`rigo.plugin/v1` adapter](../alpha_agent/rigo/evaluation/plugins.py). Internally
unobservable revisions remain unknown and cannot support a matched comparison.

## Scoring and recovery

Use `episode.observe()` and `episode.call(tool, args, observation_id=...)`.
The public port exposes no reset or private judge. The default shared limits are
900 seconds, 1,000 controls capped by the task horizon and 64 high-level calls.
Use `episode.remaining_budget` before spending resources.

* The first executable establishes the baseline when no frozen artifact exists.
  A changed or rolled-back executable spends one revision at actual launch.
  Invalid drafts consume time. Reusing a request ID with the same payload
  retrieves its existing receipt.
* Use `episode.run_policy(artifact, mode="continue")` in the current scene or
  `mode="restart"` to rerun a changed executable from the same initial state.
  The clock, revision count and step and call limits span all Trials.
  Wrap feedback analysis and editing in `with episode.debugging():`.
* Recovery uses the existing executable and scene. A method can declare a
  recovery using `with episode.recovery(cause=failed_id, goal=goal):`.
  A successful read alone cannot establish recovery. A retry needs evidence of
  the same effect. Declared and inferred recoveries carry separate source labels.
  Unsupported recovery has a null metric.

Debug@0 and Debug@2 independently run the same Case with 0 or 2 scoring-time
revisions. Use the matched subset for paired deltas. Debug@0 can include
target-task search. To measure the effect of that search, run separate
preparations. Continual experiments opt in with `continual=True` and a
capable harness. Return a named `experience_update` dictionary to create a
private snapshot for the next Case in the same group. Shared libraries are
unchanged.

## Use a running Studio instance

```python
from alpha_agent_sdk import StudioClient

studio = StudioClient("http://127.0.0.1:8766")
print(studio.harnesses.list(), studio.environments.list())
for run in studio.experiments.list():
    print(run["id"], run["status"])
```

Use `studio.develop(...)` to prepare a frozen artifact and
`job = studio.evaluate(...)` for hosted scoring. Reconnect with
`studio.experiment(job.id)`. Consume `job.events(after=last_seq)`,
inspect `job.episodes()`, cancel with `job.stop()` or export with
`job.wait().export("results")`.
