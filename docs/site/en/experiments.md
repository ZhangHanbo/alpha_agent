# Harness v2 evaluation

Use **v2** when measuring the online cost of solving a new task in simulation. Keep [v1 deployment](rsi.md) for ordinary runs, component matrices and read-only station evidence. Neither the Studio evaluation endpoint nor a trusted harness can command a real station.

## Follow a case

A task fixes the goal. A case fixes the task, environment, initialization method and seed. A scoring episode owns one case, one method version, a model, resolved tools, initial experience and a shared budget. A different seed requires a new episode. Only scoring episodes enter the success-rate denominator.

<pre class="mermaid">
flowchart LR
    A[Offline development] --> B[Experiment]
    B --> C[Target preparation]
    C --> D[Frozen artifact]
    D --> E[Scoring episode]
    B --> E
    E --> F[Trial]
    F -->|Continue or recover| F
    F -->|Restart| G[New trial]
    F --> H[Native result]
    G --> H
</pre>

An experiment links target preparation to scoring. Keep development, debugging, verification and scoring evidence separate. Never send scoring feedback back to the preparation pool. A Studio dialog is a user interface and does not determine cost attribution.

## Run with the SDK

Run the installed Franka example with a deterministic model and a clean output directory.

```bash
python examples/evaluation/paired.py --output ../runs/paired
```

To run a task on an existing simulation Studio, save this as `aspire.json`. Supply model and tool names registered by that server. Running the Python block can incur model charges.

```json
{"contract":"rigo.harness/v2","backend":"studio","studio_url":"http://127.0.0.1:8766","environment":"libero-pro","harness":"aspire","model":"codex","tools":"local"}
```

```python
from alpha_agent_sdk import Rigo

rigo = Rigo()
prepared = rigo.evaluation.prepare(
    "aspire.json", task="libero_object_swap:0",
    seeds=range(51, 66), role="task_debugging",
)
report = rigo.evaluation.evaluate(
    "aspire.json", prepared=prepared, seeds=range(1, 51), revision_limits=[0],
)
print(report.summary, report.billing)
```

Keep the full preparation result and its source ID. All assigned seeds remain reserved, including unused ones. Studio pins its own artifact and library handles. For direct control over jobs use `StudioClient` with the same loopback origin. Use `experiment(id).events(after=cursor)` to resume reads. An interrupted run keeps its evidence. Reuse the original request ID and payload to retrieve an acknowledged result.

## Choose a method

| Method | Preparation and execution | Default limits |
| --- | --- | --- |
| `agentic_libero` | Online decisions, drafts and recovery from the current scene | 0 and 2 |
| `capx` | Revise code using public execution feedback | 0 and 2, frozen input 0 |
| `cap` | Generate once or run a frozen script | 0 |
| `aspire` | Task debugging, independent verification, frozen scoring | 0 |
| `rax` | Explore, compile, rehearse and freeze | 0 |
| `rax-online` | Rigo variant of the exploration loop on scoring observations | 0 |
| `sym-ex` | CAP-approved operator bundle | 0 |
| `rpent` | Rigo planner bridge using the registered model and tools | 0 |

These are research adapters. Record native leaderboard results separately. Two explicitly requested groups for a fixed method measure repeatability. Debug@0 allows zero executable changes during scoring. It may include extensive target preparation.

## Develop an extension

Register a **factory** with `rigo.evaluation.registry.register(Factory)`. Each instance describes itself with `HarnessSpec`. Its `run_episode(episode, model, tools, *, artifact, experience, settings)` receives a public port. For preparation implement `prepare(development, model, tools, *, experience, settings)` and declare `supports_development`. Use the <a href="reference/index.html">SDK reference</a> for signatures. Trusted registrations are local to the host. Third-party plugins retain the isolated v1 worker. The host alone owns the judge and simulator.

Call `episode.run_policy(artifact, mode="continue")` to stay in the trial. Use `mode="restart"` on a changed program after execution to restore the same measured initial state. This spends time and preserves remaining calls, controls and revisions. The first executable establishes a baseline. After a direct action, starting a new skill counts as a change. Launching a changed program or a rollback costs one revision. Drafts, rejected changes and working notes only use submission slots and time. Agentic Libero exposes `run_skill(mode)` and `recover(cause, goal, tool, args)`. Set `settings.rsi.max_submissions` independently of `revision_limits`. The default submission count follows `max_turns`.

Recovery must preserve the scene and executable. Link it to a failed request through `episode.recovery(cause=..., goal=...)`. A verified retry must establish the same effect. A read or an unverified command cannot establish it. Stop a skill at an inconclusive effect, reobserve and replan. Recovery remains available at zero revisions. A restart invalidates trial-local evidence.

## Read the report

* **Development** is explicitly selected general work before learning the target. Only disjoint tasks qualify. **Task debugging** is the default preparation role. Initial generation, exploration, verification and failed attempts all contribute online time. `debug_s` measures feedback-driven changes and their checks. Scoring time stops at the last agent decision. The private judge and final worker cleanup are tracked separately in `finalize_s`.
* Each group pays preparation P once plus scoring time S. Divide by scoring cases N for mean online time or by autonomous native successes K for time per success. An unknown cost or zero denominator yields null. Use `episode_*` for scoring alone. `rigo.evaluation.billing([report])` reconciles charges by preparation source and scoring episode.
* With `continual=True`, each group keeps a private experience branch. Agentic Libero carries forward its accepted experience note. Shared publication still requires independent review. Group summaries retain divergent branches. A paired comparison additionally requires the same actual incoming experience, reset, model, tools, artifact and control contract.

Inspect `report.json` locally in the [Experiment Explorer](episode.md). Check the termination reason independently of program execution and native task success.
