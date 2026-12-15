# Repository map

Start at the public SDK, then follow the evidence to the repository that owns the behavior. Importing the SDK does not require a source checkout next to it.

| Project | Owns | Inspect first |
| --- | --- | --- |
| `alpha_agent` | `alpha_agent_sdk`, Rigo lifecycle, tool verification, evaluation and Console | `sdk/alpha_agent_sdk`, `examples/` |
| `agentic-on-liberopro` | CAP runtime, native methods, Studio and CAP station | `cap_harness.hosted` and CAP service description |
| `alpha_gym` | Playground and benchmark APIs, task resets, native action and scoring | `alpha_gym.envs`, environment descriptor |
| `alpha_policy` | HIVE learned policy contract, replay adapters, inference service | `hive.learned`, policy metadata |

## Resolve a discrepancy

When a tool is missing, compare the registry with the bound episode view. Check the environment capability and provider identity before modifying the harness. If a tool executes and the score stays zero, inspect its postconditions and the task evaluator separately.

Third-party algorithms and benchmarks have separate assets and licenses. See [harness integrations](agents.md) and [policy integrations](policies.md) for the difference between replay support and a deployed provider.

## Trace the public API into source

| Module | Input → output | Implementation |
| --- | --- | --- |
| SDK facade | Python config or JSON path → plans, results and recordings | `sdk/alpha_agent_sdk/host/` and `recordings.py` |
| Contracts and plugins | Public view → typed proposal | `sdk/alpha_agent_sdk/{contracts,plugins}/` |
| Rigo host | Resolved components and cases → budgeted sessions | `alpha_agent/rigo/interfaces/sdk/`, `app/` and `configs/` |
| Inference | Text, images and tool definitions → decisions and usage | `alpha_agent/rigo/drivers/` and `interfaces/transports/model/` |
| Authority and actions | Request and observation ID → rejection, preview or execution receipt | `alpha_agent/rigo/runtime/{session,tools,verify,worker}/` |
| Evaluation and training | Native results and traces → partition scores and admitted samples | `alpha_agent/rigo/{eval,recording,learn,experiments}/` |
| Integrations | Ports and settings → decisions, programs or predictions | `alpha_agent/integrations/`, `cap_harness/hosted/` and `hive/learned` |
| Simulator boundary | Environment, task and action → observation and native score | `alpha_agent/rigo/backends/` and `alpha_gym/envs/` |
| Grasp debugging | Candidates and camera transform → plans and visual evidence | Separate `Visibility-Awared-Mobile-Grasping` project on personal branch `dev_hanbo` |
| Distribution | Pinned sources, locks and examples → wheelhouse and checksums | `release/`, `scripts/`, `tests/` and `.github/workflows/` |

The host keeps transport protocols in `contracts/` and provenance checks in `core/`. Import public types from the <a href="reference/index.html">SDK index</a>. Existing `alpha_agent.agent` and `alpha_agent.harness` imports remain available for compatibility.

## Follow a case to its evidence

Preview resolves component identities and case order. A campaign prepares the harness, opens a separate simulator session for each case and records native scores and receipts under directories such as `episodes/00000/`. When running the <a href="reference/api/Episode.html">manual Episode API</a>, pass its output directory directly to [validation and replay](simulation.md).
