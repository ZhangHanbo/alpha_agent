# Training-free harness workflows on AlphaGym

Archived design record. See the [Rigo runbook](../rigo-v1-runbook.md#rpent-on-alphagym-relay) for the supported RPent workflow. The later phases below describe proposed extensions.

The RPent API planner on Relay is available through `alpha-agent harness run`.
See the [runbook](../rigo-v1-runbook.md#rpent-on-alphagym-relay) for setup and input
examples. The workflow extensions below describe the remaining phases.

Alpha Agent can take a caller-supplied agent configuration and tool library
while reusing parts of ASPIRE, RPent, and RAX. The integration should run
directly on AlphaGym through RIGO. RIGO already hosts the simulator, resolves
the tools, verifies calls, scores the task, and records episodes for evaluation
and training. Give each method the same public tools and let it control
how it explores, plans, builds memory, or produces a program.

The usable reuse points differ. ASPIRE's program executor accepts an injected
registry. RPent's API planner accepts a model and a planner-facing Toolkit.
RAX's released simulator branches separate the agent and controller, but their
full launch and evaluation workflow still assumes a registered benchmark. The
first AlphaGym integration should reuse RAX's workspace, skills, and controller
convention with RIGO-owned episodes. Reusing the full RAX supervisor is a
separate integration with a larger backend contract.

## Reuse boundaries in the upstream code

| Method | What accepts injected inputs today | Work needed for AlphaGym |
| --- | --- | --- |
| ASPIRE | `ProgramExecutor(ToolRegistry(...))` runs generated Python over an allowlisted set of callables. The fix-loop scripts stage prompts and coordinate development runs. Agent choice comes from the coding-agent host, and an evolutionary-search prompt explicitly selects Opus. | Bind the executor to effective RIGO tools. Inject an author and optional verifier that can generate text and code. Adapt prompts, validation, and campaign scoring to RIGO receipts and cases. |
| RPent | `ApiAgentLoop` takes a Pydantic AI `Model`, token and timeout settings. `solve()` takes prompts and a Toolkit. RPent constructs the model's tool interface and runs the planner loop. | Supply a RIGO-backed Toolkit facade and AlphaGym prompts. Run exploration and memory publication against RIGO cases. Existing native recipes and Flash plans depend on their original tools and observations. |
| RAX | Agent launchers accept model and provider settings. Python controllers use `main(ctx)` and reach the same tool service as the coding agent. The supervisor accepts a backend factory and separately manages exploration, rehearsals, and formal runs. | Reuse the workspace conventions, research skills, and controller entry point first. The native frontend, gateway, benchmark registry, and formal workers need an AlphaGym benchmark bridge before the full supervisor can run. |

ASPIRE sources. [Registry](../../../aspire/src/cap_harness/registry.py#L151) ·
[Program executor](../../../aspire/src/cap_harness/runtime.py#L203) ·
[Prompt staging](../../../aspire/.claude/skills/iterative-debugging/scripts/dispatch.py#L210) ·
[Fix loop](../../../aspire/.claude/skills/iterative-debugging/SKILL.md#L32) ·
[Evolutionary-search agent selection](../../../aspire/.claude/skills/evosearch/main-agent-prompt.md#L131)

RPent sources. [Model and Toolkit injection](../../../RPent/rpent/planner/api_loop.py#L94) ·
[SDK model resolution](../../../RPent/rpent/planner/base.py#L209) ·
[Exploration orchestration](../../../RPent/rpent/cli/main.py#L661) ·
[Memory publication](../../../RPent/rpent/memory/manager.py#L212) ·
[Flash replay](../../../RPent/robots/libero/flash/replay.py#L450)

RAX's `main` is the release index. The executable code was checked in the
local Git refs for the LIBERO-Pro native and container branches, with the
RoboDojo/BEHAVIOR native branch used to cross-check the layout.
[Branch index](../../../rax/README.md#L39) ·
[Agent selection and model arguments](https://github.com/robot-agent-exploration/rax/blob/1767412c5300b9358059ae6a39740c3c28d2b8b9/harness/codex_cli/auto_research.py#L680) ·
[Controller client](https://github.com/robot-agent-exploration/rax/blob/1767412c5300b9358059ae6a39740c3c28d2b8b9/auto_research_agent/api/runtime.py#L48) ·
[Backend factory and supervisor](https://github.com/robot-agent-exploration/rax/blob/1767412c5300b9358059ae6a39740c3c28d2b8b9/services/controller/supervisor.py#L132) ·
[Benchmark hooks](https://github.com/robot-agent-exploration/rax/blob/1767412c5300b9358059ae6a39740c3c28d2b8b9/services/benchmarks.py#L90) ·
[Formal worker](https://github.com/robot-agent-exploration/rax/blob/1767412c5300b9358059ae6a39740c3c28d2b8b9/services/controller/formal_worker.py#L160)

## One hosted wrapper

Keep `HarnessWrapper.run(spec)` and the proposed `alpha-agent harness run`
entry point. The wrapper resolves a RIGO configuration and case partition,
binds the requested agent and tools, and runs the chosen method. An optional
`harness design` entry point runs a method's development workflow and returns
a versioned artifact. A replay-only adapter needs only the runtime entry point.

```python
class MethodAdapter(Protocol):
    def run_episode(
        self, tools: EpisodeTools, *, agent: AgentBinding | None,
        artifact: FrozenArtifact | None,
    ) -> MethodOutcome: ...
```

`EpisodeTools` provides public observe, describe, dispatch, and finish
operations using RIGO's existing schemas. `MethodOutcome` reports workflow
status and artifact references. The host takes the episode score directly
from RIGO. An optional design adapter requests bounded development trials
through the same host and receives only the public evidence allowed by its
protocol. The wrapper resolves the agent binding once and creates fresh
episode state on every reset.

```mermaid
flowchart LR
    Config[Method, agent, tools and cases] --> Wrapper[HarnessWrapper]
    Wrapper --> Workflow[ASPIRE, RPent or RAX adapter]
    Training[Trainable Alpha Agent model] --> Python[Python driver]
    Workflow --> Port[Public episode tools via Python or MCP]
    Python --> Session[RIGO EpisodeSession]
    Port --> Session
    Session --> Gym[AlphaGym Runtime V2]
    Gym --> Evidence[Native evaluator and episode bundle]
    Evidence --> Reports[Evaluation and qualified training data]
```

The current working tree already provides `hosted_episode()`, which owns one
simulator worker, `EpisodeSession`, and episode bundle. CLI evaluation and
GRPO use it. Reuse that function, the case catalog, and the evaluation
provenance code. Extract the host into a runtime module only if needed to
keep the wrapper independent of CLI parsing. An upstream adapter receives
the public episode port for one reset. The host retains raw simulator state,
the evaluator annex, result publication, and worker stop and cleanup.
[Hosted episode](../../alpha_agent/rigo/app/episodes.py#L58) ·
[GRPO hosted rollout](../../alpha_agent/rigo/learn/rollouts.py#L164) ·
[Case selection](../../alpha_agent/rigo/eval/catalog.py#L67) ·
[Realized reset identity](../../alpha_agent/rigo/eval/protocol.py#L99)

The proposed config keeps three independent choices. `method` selects the
workflow and optional frozen artifact. `agent` selects the client or model,
with optional role overrides for authors and verifiers. `tools` selects the
RIGO profile and providers. This example configures a Relay design run from
the repository's `configs/` directory.

```json
{
  "rigo_config": "../alpha_agent/rigo/configs/alphagym_relay_v2.json",
  "method": {"kind": "aspire", "variant": "fix_loop"},
  "agent": {
    "kind": "coding_cli",
    "driver": "codex",
    "model": "<configured model ID>"
  },
  "tools": {"profile": "manipulation", "disable_providers": ["sam3"]},
  "partition": "development"
}
```

This is the proposed schema. Resolve paths against the file that declares
them. An explicit `tools` block replaces the base config's profile block.
The base RIGO file supplies the environment and runtime settings. The method
uses the injected agent or frozen artifact even when the base config names a
scripted policy or oracle for its own CLI. A frozen program can omit `agent`
at evaluation when it needs no model. Preflight checks model capabilities
against the workflow. RPent's API loop needs a compatible tool-calling SDK
model. ASPIRE authoring and RAX compilation need a code-capable client. A
trained RIGO checkpoint can drive canonical calls through the local VLM
driver. Using it as an RPent planner model or code author requires a model
binding with the appropriate response format. Store credential references
separately from provenance.

## The shared tool interface

Use RIGO's effective tool specs from the bound session. The base registry
already resolves profiles, capability availability, and provider dependencies.
RIGO applies additional backend overrides. For example, the same `grasp`
name uses different arguments on Franka Relay and T08, and T08's planner
profile can add `plan_task` and `plan_motion`. An adapter may expose a subset
required by a method. Validate that subset against the effective schema at
preflight and record it in the comparison inputs.
[Profile resolution](../../alpha_agent/agent/tools.py#L149) ·
[RIGO tool specs](../../alpha_agent/rigo/runtime/tools/registry.py) ·
[T08 tool overrides](../../alpha_agent/rigo/backends/t08.py#L43)

- **Public observations.** Reuse RIGO context and the same authorized camera
  and robot-state evidence. MCP already returns RGB PNGs, calibration
  metadata, and a depth availability flag.
  Use the canonical `project_target` tool first. Add a bounded public depth
  accessor only if an integration requires arrays and the experiment can
  offer equivalent evidence to its control.
- **Actions.** Keep the canonical `ToolCall` envelope and receipt. Preserve
  the observation ID used for the decision, unique request IDs, tool args,
  declared intent, preview/commit phases and proposal IDs. Serialize motion
  through RIGO. Stale requests and unsupported capabilities must fail on
  all drivers in the same way. Each driver can render the schema in its
  own protocol.
- **Caller-supplied libraries.** Start with existing RIGO profiles and
  provider configs for executable tools, plus portable skill files and
  code macros that compose those tools. Run generated code, macros, and
  coding agents in scoped workspaces with access only to the public episode
  channel and their permitted inputs. If users need a new executable
  primitive, register it as a trusted RIGO backend capability or provider
  with a schema, effect class, units, limits, and verification semantics.
  Expose it to external and trainable actors through the same resolver.
  The resolver currently has an explicit catalog. Extending that catalog is
  a separate change from passing an existing tool library.
- **Results.** A call's success, a program finishing, and the task's native
  success are separate signals. Only the host writes the scored result and
  controls the simulator clock. Record method-level turns, tokens, and
  design attempts separately from RIGO calls and controls. A timeout stops
  admission, requests a stop through the host, and drains or retires the
  worker before a new reset.

[RIGO MCP schema and dispatch](../../alpha_agent/rigo/interfaces/transports/mcp/bridge.py#L94) ·
[MCP observation payload](../../alpha_agent/rigo/interfaces/transports/mcp/bridge.py#L38) ·
[RIGO session finalization](../../alpha_agent/rigo/runtime/session/__init__.py#L270) ·
[Host stop](../../alpha_agent/rigo/app/episodes.py#L36)

## Method adapters

### RPent's API planner and memory workflow

Start with `ApiAgentLoop.solve()` over a small planner-facing Toolkit
facade backed by RIGO. Project the tool declarations from the bound session.
Reuse RIGO's serialized MCP bridge in-process, or keep one authenticated
MCP connection alive when RPent runs in its own environment. Preserve the
canonical call IDs and public receipts even when RPent schedules parallel
tool calls. RPent's `finish(status, summary)` can end the episode. Its text
remains planner metadata, and the RIGO evaluator determines success.

The base Toolkit installs file tools and expects memory and environment
capture. RPent's API loop also registers `read_image`. Provide a narrow public
image cache keyed by this episode, or make the image reader injectable.
Keep file access confined to explicitly injected memory and scratch assets.
A read-only corpus by itself does not confine RPent's default file tools.
Keep RPent's planner budget and cancellation semantics while enforcing RIGO's
control lease and stop path. The first test should use an injected fake SDK
model to verify the sequence through `solve()` and a real RIGO session.
[Toolkit creation](../../../RPent/rpent/tools/toolkit.py#L192) ·
[Image and finish tools](../../../RPent/rpent/planner/api_loop.py#L338) ·
[Toolkit cancellation](../../../RPent/rpent/planner/base.py#L113) ·
[Native file authorization](../../../RPent/rpent/memory/manager.py#L183)

Then add RPent-style exploration and memory. Run fresh development
episodes on AlphaGym, carry public evidence and notes between authorized
attempts, and freeze a compatible corpus before evaluation. Test the same
planner and model with and without the added memory. The first milestone
is RPent's planner loop on RIGO. The memory experiment is complete once
AlphaGym-generated memory can be selected and reused across fresh cases.

### ASPIRE's executor and fix loop

Use the actual CAP `ProgramExecutor` in an isolated child. Construct a
`ToolRegistry` from an explicit public name allowlist and register callables
that forward the resolved RIGO tool semantics. Pass JSON-safe arguments and
return public receipts with status and evidence. Use RIGO receipts for
action metrics since CAP's trace defaults a return without an `ok` attribute
to successful execution. `cap-harness run` and `run_program_with_api` bind the
CAP stack or a real `CapApi`. The direct executor seam lets AlphaGym keep its
own controller and evaluator. Existing CAP programs can be reused only when
their arguments and semantics are compatible. CAP pose, gripper, and
point-cloud operations may require reauthoring against the selected tools.
[CAP runner seams](../../../aspire/src/cap_harness/run.py#L36) ·
[Registry registration](../../../aspire/src/cap_harness/registry.py#L242) ·
[CAP trace result](../../../aspire/src/cap_harness/runtime.py#L356)

Implement the first fix loop as public scene inspection, generation, a
development rollout, repair from receipts and images, candidate selection,
and frozen replay. Use the injected author for text/code generation. Render
tool guidance from RIGO's effective schema and replace CAP-specific case
commands with a hosted trial callback. Keep the optional verifier and
evolutionary search as later extensions. Store the selected source hash,
tool digest, author settings, used reset identities, and design budget.
Show that a plain generated program and a repaired one replay under the
same AlphaGym protocol.

### RAX's exploration and compiled controllers

Reuse the workspace and robot-neutral skills from a pinned RAX simulator
branch. Render a RIGO-backed robot-interface skill with the available tools,
frames, units, limits, and evidence. Bind development commands and the
controller's `main(ctx)` to the same canonical calls through a narrow
`Context.call` adapter. RAX's current Python client expects its Unix socket
or inherited JSON-RPC streams, so add a transport adapter for the RIGO
channel. Avoid copying the LIBERO-Pro command names into the tool library.
[Workspace skill layers](https://github.com/robot-agent-exploration/rax/blob/1767412c5300b9358059ae6a39740c3c28d2b8b9/services/workspace/recipes.py#L10) ·
[Robot-interface template](../../../rax/skills/templates/robot-interface/SKILL.md#L32) ·
[RAX Python context](https://github.com/robot-agent-exploration/rax/blob/1767412c5300b9358059ae6a39740c3c28d2b8b9/auto_research_agent/api/runtime.py#L48)

Preserve the code workflow. Let an injected coding agent explore a bounded
set of development scenes, register a controller snapshot, and rehearse the
exact hash from a fresh development reset. Run a single frozen submission
over held-out RIGO cases with no author in the loop. Keep exploratory score
feedback an explicit protocol choice and withhold formal results from the
author. Use separate workspaces for each formal episode. The first hosted
milestone is the workspace, exploration, rehearsal, and compiled playback
workflow. RAX's live-agent formal mode, multi-environment routing, and full
supervisor are later options. Full supervisor reuse would require replacing
the benchmark registry's definitions and hooks, providing a RIGO-backed
backend to the gateway, and making the formal workers use the same binding.
[Lifecycle tools](https://github.com/robot-agent-exploration/rax/blob/1767412c5300b9358059ae6a39740c3c28d2b8b9/services/controller/frontend.py#L279) ·
[Exact-bundle submission](https://github.com/robot-agent-exploration/rax/blob/1767412c5300b9358059ae6a39740c3c28d2b8b9/services/controller/supervisor.py#L518) ·
[Gateway routing](https://github.com/robot-agent-exploration/rax/blob/1767412c5300b9358059ae6a39740c3c28d2b8b9/services/controller/gateway.py#L167)

## AlphaGym environments and training

| Environment | First use | Qualification |
| --- | --- | --- |
| Dual Franka Relay Runtime V2 | Initial development pilot. Use both transfer directions and the nominal and forced-miss cases. Use the same public camera, projected targets, motion and grasp tools across drivers. | Compare effective tool digest, realized reset, native score, control counts, and forced-miss recovery. Keep legacy Relay runs as a distinct runtime. |
| Dual Franka Composition | Next pilot for multi-step workflows, using the catalog's validation cases before its explicit test partitions. | Use the native program scorer and collateral-motion check. The current catalog materializes one replica per program. Pin a clean AlphaGym revision containing the composition scorer before formal comparison. |
| Dual Flexiv T08 | Run a tool/profile compatibility smoke after the Franka pilots. Test the manipulation and planner profiles separately. | Use the Linux x86-64 worker, MPlib, and canonical assets. The planner profile has additional solver dependencies. Count the existing seed labels as one geometry in a generalization report. |

[AlphaGym Runtime V2 dispatch](../../alpha_agent/rigo/backends/alphagym/__init__.py#L50) ·
[Direct AlphaGym Relay reset](../../alpha_agent/rigo/backends/alphagym/relay.py#L11) ·
[Composition scorer](../../../alpha_gym/alpha_gym/benchmarks/causal_dual_franka_composition/episode.py#L31) ·
[Composition catalog](../../alpha_agent/rigo/eval/catalog.py#L23) ·
[T08 setup](../../docs/rigo-v1-runbook.md#L15)

Six existing Runtime V2 tests passed against the local AlphaGym working
tree. They cover the four Relay cells, control-tick stop, and Composition
Python/MCP replay with native score parity. This verifies the host path on
the development tree. The new method adapters require their own tests, and
formal qualification requires clean simulator pins.
[Runtime V2 tests](../../tests/sim/test_rigo_alphagym_v2.py#L32)

The trainable model should consume the same effective schemas, public
observation projection, and verified action receipts as the workflow
drivers. The local VLM already emits canonical tool actions. Its driver
adds request and observation IDs and retains the actual model samples.
Version a shared public projection before claiming observation parity.
For example, T08 fixture telemetry reaches MCP today while the local VLM's
prompt omits it.
GRPO already runs actor samples in hosted RIGO episodes. Continue using
the trainable actor's own inputs, tokens, log probabilities, and native
rewards for its optimizer updates. [Local driver](../../alpha_agent/rigo/runtime/drive.py#L98) ·
[Tool action parser](../../alpha_agent/rigo/drivers/vlm/parsing.py#L36) ·
[Local VLM prompt](../../alpha_agent/rigo/drivers/vlm/prompt.py#L22) ·
[MCP fixture telemetry](../../alpha_agent/rigo/interfaces/transports/mcp/bridge.py#L38) ·
[GRPO provenance and samples](../../alpha_agent/rigo/learn/rollouts.py#L119)

Using workflow traces as SFT demonstrations is an optional second step.
Current bundle admission allows oracle and scripted demonstrators. If
enabled, admit only complete, checksum-verified, replay-verified train
episodes with native success, explicitly recorded targets, and a public
observation projection shared with the student. Record the actual tool call
the method dispatched and the receipt that came back. Include reasoning or
terminal labels only when the source emitted them. Keep validation and
final traces outside the demonstration builder.
[Current demonstration admission](../../alpha_agent/rigo/learn/prepare.py#L163) ·
[Prepared public turn](../../alpha_agent/rigo/learn/prepare.py#L123) ·
[SFT training](../../alpha_agent/rigo/learn/sft.py#L14)

## Implementation order

1. **Host and parity.** Add the thin wrapper, agent resolution, and method
   registry over the current RIGO host, catalog, and bundle. Test the same
   scripted Relay sequence through the local driver and the method-facing
   port. Match schemas and reset identity, verify receipts and control
   counts, and assert that stale, denied, and duplicate calls have the
   same effects. Assert that raw simulator stepping and private scoring
   artifacts are inaccessible from the method.
2. **RPent live planner.** Inject the model and Toolkit facade. Exercise
   public images, language, action calls, finish, timeout, and worker stop
   with a deterministic model, then run the four Relay development cases
   with a configured planner. The planner and checkpoint evaluations should
   use the same RIGO tool profile.
3. **ASPIRE program design.** Connect the isolated CAP executor and the
   authoring/revision loop. Demonstrate a failed candidate, a trace-driven
   repair, and frozen replay. Check that the artifact's tool digest and
   reset partition are enforced. Add optional skill verification after
   the basic loop works.
4. **RAX exploration and playback.** Bind a pinned skill workspace and
   `main(ctx)` controller. Test exploration limits, exact-hash rehearsal,
   one formal submission, and isolated per-case replay. In parallel,
   qualify RPent's frozen memory workflow on the same Relay setup.
5. **Composition, T08, and training.** Expand the capability tests to
   Composition and T08. Run matched method and trainable-checkpoint
   evaluations through the same host. Add SFT admission for selected
   method traces only after public projection and replay checks pass.

Use the existing comparison input and runtime/reset provenance. Add
separate method, agent, prompt, tool-subset, and artifact identity. Pair on
the same realized reset, scorer, observations, effectful tool contract,
limits, and provider configuration. Record capability or evidence changes
as part of the treatment when they are intentional. Report evaluator
coverage, success, and costs for design and evaluation. Freeze design
artifacts before final evaluation, including any skills, memories, generated
code, or controller snapshot used by the method.

## Native reproduction

The wrapper can still offer separate native ASPIRE and RPent adapters for
upstream benchmark reproduction. In that mode the selected project owns the
simulator, tools, and evaluator. Use pinned executables and validate
structured native evidence. CAP's exit code describes program execution,
and RPent's exit status also differs from native task success. Report native
reproduction under its own benchmark and tool protocol. The AlphaGym
integration and trainable-model comparisons use the hosted path.
[CAP CLI](../../../aspire/src/cap_harness/cli.py#L386) ·
[CAP artifact format](../../../aspire/docs/run-artifacts.md#L25) ·
[RPent RoboCasa result](../../../RPent/robots/robocasa/eval/result.py#L57)

Source scope. Alpha Agent and AlphaGym working trees, ASPIRE
`fa00f0ef2bc1d91d594b9aa502c22133c9f538f7`, RPent
`6b7255bf86dfdd7fc2feece5ff5605b949441a89`, and RAX's local
`origin/libero-pro/native` at `1767412c5300b9358059ae6a39740c3c28d2b8b9`.
Sibling source links resolve against the local checkouts.
