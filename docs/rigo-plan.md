# Rigo framework design and revision plan

Rigo is SII-ARM Lab's robot-agent system. A System 2 reasoning model decides which tool to use. A verifier checks each action before, during, and after execution. Simulated and real embodiments run the actions. One trace format serves evaluation and training.

This document has three parts, newest first:

- The [round 3 refactor plan](#round-3-refactor-plan) reviews the code as it stands after round 2. It plans a restructuring with no behavior change: layers, one definition per concept, typed boundaries, and CI. Its [implementation plan](#implementation-plan) gives the steps, files, interfaces, and checks for each work package.
- The [round 2 revision plan](#round-2-revision-plan) reviews the round 1 implementation and plans the interactive console, the three AlphaGym tasks, and complete recordings.
- Sections 1–9 hold the round 1 framework design. They cover the lessons taken from Claude Code, how physical agents change them, the components and their contracts, and the system work around them. The v0.1 AlphaGym relay demo in [section 8](#8-milestone-m0-v01-relay-demo) is the starting point, and its invariants carry forward.

Status key: **in use** = run end to end in this repository; **implemented** = code and tests exist, not yet run end to end; **planned** = designed, not built; **evaluate** = candidate dependency to qualify first.

## Round 3 refactor plan

### Local revision status

The local revision includes the layered runtime, tool definitions, typed configuration and worker errors, AlphaGym backend split, and console changes. The frozen wire snapshots and local native comparisons passed. The GitHub workflows are present in the working tree and await their first remote runs. Round 2 replay and simulator evidence are recorded in the [local qualification report](rigo-round3-qualification.md).

Tools, verification, and belief live in the runtime. The CLI, console, and transports live under `interfaces/`. RPent is an optional integration behind the harness. Household case selection, source inspection, and reporting live under `experiments/household/`. The generic learner, evaluator, and recording packages retain their own responsibilities. Compatibility imports and CLI entry points remain available. The legacy CLI uses the shared verified session for the qualified AlphaGym Relay oracle routes. Other legacy policy and official BEHAVIOR routes retain the v0.1 episode loop pending native parity. Native T08 remains a Linux lab check. The architecture and measurements below record the earlier refactor baseline.

### Review of the current code

This review describes the code before the round 3 reorganization. The local revision status above describes the current structure.

Most of round 2 has been built:

- the console, with replay, live view, manual driver, and step approvals
- episode bundles with video and an event log
- the `inspect`, `validate-bundle`, `resimulate`, and `export` commands
- composition and T08 backends on AlphaGym `af1d89c`
- attached Codex and Claude Code runs
- data preparation and SFT and GRPO training on hosted episodes

The legacy relay stays on `49a906c` as a comparison arm.

The review covered every module in `alpha_agent/`, a full test run, and static measurements: the package import graph, function sizes, and [Ruff](https://docs.astral.sh/ruff/) statistics. The test run used the `console` and `train` extras and left out the two RLinf tests that need HIVE. 169 tests passed and 16 were skipped, in 21 seconds. All 16 skipped tests are the real-simulator tests, so the round 2 acceptance runs on AlphaGym and LIBERO were not repeated here.

**Size.** The package has 15.7k lines of Python, and the tests have 4.7k. The console script is 652 lines, plus vendored Preact, htm, and uPlot. The working tree holds about 27k uncommitted lines on top of a single `WIP` commit.

**What is in good shape.**

- The wire formats are versioned (`rigo.contract/v1`, `rigo.bundle/v1`, `rigo.event/v1`), and bundles mark incomplete runs.
- The safety-critical paths fail closed and are tested. These include the verifier layers, proposal binding, stop handling, the console's token and `Host` checks, and its content security policy.
- The suite is fast and deterministic, and the console has Playwright tests.
- Ruff finds few correctness problems: 6 unused imports, 11 `zip` calls without `strict=`, and no bare `except`.
- Heavy dependencies are imported inside functions, so the CLI starts without Torch or a simulator.

**Problems, in order of cost.**

1. **Everything depends on everything.** The package import graph has one cycle that spans nine packages: `agent`, `rigo.agents`, `rigo.backends`, `rigo.cli`, `rigo.console`, `rigo.eval`, `rigo.learn`, `rigo.runtime`, and `rigo.tools`. These edges close it:
   - `runtime.worker` names every backend and imports the legacy AlphaGym oracle, while the backends import `ControlAbort` from `runtime.worker`.
   - `runtime.session` imports the agent prompt from `agents.local_vlm` to compute `prompt_sha256`.
   - `agents.policy_factory` imports `runtime.worker` and `backends.alphagym_legacy`.
   - `tools.providers.rldx` imports `backends.transfer_identity`.
   - `eval.protocol` imports `learn.evaluation`, and `learn` imports `eval`.
   - `learn.envs.rollouts` and `console` import `rigo.cli`, and `rigo.cli` imports `console`.
   - `backends.behavior` imports the legacy `agent.loop`.

   As a result, no package can be tested, type-checked, or replaced on its own. About 80 imports sit inside functions, partly to keep these cycles from failing at import time.
2. **The CLI is the composition root.** `hosted_episode`, `_session`, `_drive`, `_manifest`, and `_load_config` all live in [the former `rigo/cli.py` module](../alpha_agent/rigo/app/). The console, the harness, the trainer, and the deploy scripts import them by their private names: 12 of the 18 cross-package imports of private names come from `rigo/cli.py`. The managed-policy environment variable is also read there.
3. **Two of everything.** The migration left parallel implementations:
   - two episode sessions, [`agent/session.py`](../alpha_agent/agent/session.py) and [the verified session](../alpha_agent/rigo/runtime/session/__init__.py), which keep two request caches when one wraps the other
   - two MCP servers
   - two CLIs, `alpha-agent agent` and `alpha-agent rigo`, which both run campaigns, serve MCP, and train
   - two config dialects, keyed by `suite` and by `backend`
   - two `ToolSpec` classes, in [`tools/profiles.py`](../alpha_agent/rigo/runtime/tools/profiles.py) and [`contracts/types.py`](../alpha_agent/rigo/contracts/types.py)
   - two AlphaGym backends, where the v2 backend subclasses the legacy one and imports its private helpers

   Fourteen modules in `alpha_agent/agent/` exist only for compatibility. Eleven of them replace themselves in `sys.modules`, which hides the real module from readers, editors, and type checkers.
4. **The contracts are not the interfaces in use.** The `Backend` protocol lists six methods. The session and the worker probe for about fifteen more with 24 `getattr` and `hasattr` calls. These include `plan_motion`, `tool_overrides`, `case_identity`, `events_since_last_turn`, `evaluator_label`, `inject_fault`, `oracle_act`, `set_recorder`, and `set_tick_guard`. The `Receipt`, `TraceTurn`, and `ExecutionReport` dataclasses are defined but unused, because receipts are built as dicts. `AgentDriver` is unused too. The tests carry about seven separate fake backends, each with a slightly different shape.
5. **Knowledge about each tool is scattered.** A tool's schema is in `tools/profiles`, and its effect class and postconditions are in `tools/registry`. Adapters override both through `tool_overrides`. The session and dispatcher add more behavior by tool name, about 20 literal names in all:
   - which tools count as gathering evidence
   - the `ee_move` frame default and safe-recovery pose
   - the `vla_act` workspace lease
   - which planners count as native calls
   - which tools produce claims

   Adding a tool touches about six files.
6. **Large units with too many responsibilities.**
   - `EpisodeSession.__init__` takes 22 parameters. `EpisodeSession._run` is 167 lines with 68 branch points and holds the feasibility checks, execution, state transitions, stop handling, and event emission.
   - The worker's `_serve` is a 147-line `if`/`elif` chain over RPC names that special-cases backends by name.
   - The console's `create_app` is 206 lines of nested route closures.
   - `LiveSession` coordinates about 25 mutable flags under one condition variable.
   - The former `vision_policy.py` mixed model configuration, prompts, response parsing, SFT targets, inference, and checkpoint loading. [Current VLM modules](../alpha_agent/rigo/drivers/vlm/)
   - Across the package, 52 functions exceed Ruff's default complexity limit of 10, and 39 take more than five arguments.
7. **Untyped data plumbing.**
   - Configs are nested dicts, validated piecemeal in `rigo.cli._load_config`, `agent.cli._config`, and `harness.runner`.
   - Relative paths resolve against the working directory, not the config file.
   - Packaged configs contain machine-specific paths, such as `../alpha_gym/.venv/bin/python`, and `allow_dirty: true`.
   - Only 2% of functions are fully annotated, and no type checker runs.
8. **Errors lose their meaning.**
   - The code raises `ValueError` 468 times and `RuntimeError` 45 times, and defines only 7 exception classes of its own.
   - The worker flattens every exception into a string, so the host cannot tell a timeout from a simulator crash or a bad argument.
   - The top-level CLI reduces most errors to one line, and there is no flag to show the traceback.
9. **Utilities live in the wrong places.**
   - `fingerprint` sits in `tools/profiles` and is used by more than ten modules.
   - JSON input and output sit in `recording/artifacts` and are used by the agents, learning, and evaluation packages.
   - `_rgb_image` is private to `vision_policy`, yet `learn` imports it.
   - Small helpers are duplicated: `_number` four times, `_vector` five times, `_digest` three times, and Git provenance in three backends and the bundle writer.
   - The BEHAVIOR and RoboCasa adapters carry parallel arm, base, torso, and gripper movement helpers.
10. **Inheritance through private methods.** `CompositionBackend` extends `AlphaGymBackend`, which extends the legacy `AlphaGym`. It changes behavior by overriding `_grasp`, `_carry`, and `_clear_after_place`. A change to the legacy relay can therefore silently change composition.
11. **Tooling and layout gaps.**
    - `pyproject.toml` declares no base dependencies, although the core imports NumPy and jsonschema.
    - There is no Ruff, type-checker, or import-layer configuration, no pre-commit hook, and no CI, although the repository has a GitHub remote.
    - The real-simulator tests are gated by two different environment-variable conventions, and there is no `conftest.py`.
    - `deploy/rigo/test_*.py` are scripts that look like tests, and they import private CLI functions.
    - `learn/` has six subpackages for 1.6k lines.
    - Four planning documents overlap: this file, [agent-training-refactor-plan.md](archive/agent-training-refactor-plan.md), [training-free-harness-plan.md](archive/training-free-harness-plan.md), and [agent-training.md](agent-training.md).
    - Documentation links are going stale. Five links in the harness plan point to `learn/` modules that have since moved, and [todo.md](todo.md) and [roadmap.md](roadmap.md) each have one link to a missing file.

**Assessment.** The behavior is right and the safety logic is careful, but the structure has not kept up. The system grew by adding branches to a few central functions and by importing whatever was nearby. That was fast for round 2. It will slow everything after it, because the next features (the Noe and planner providers, calibrated reliability cards, and hardware shadow mode) all change the session, the tool registry, and the backend interface. Those are the most tangled parts. Round 3 should therefore be a refactor with no behavior change. It freezes the wire formats, puts a safety net under the current behavior, and then restructures behind it.

### Principles

- **Layered imports.** Each package imports only from the layers below it, and CI checks this.
- **One source of truth.** Each tool, config section, wire type, and backend capability is declared once.
- **Composition over inheritance.** Backends and drivers are assembled from small parts, not specialized by overriding private methods.
- **Typed data inside, dicts at the edges.** Configs, events, and receipts are typed in the process and serialized only at transport and file boundaries, to the same bytes as now.
- **Explicit state machines.** The embodiment state and the live console state become enums with transition tables, not combinations of flags.
- **Errors keep their type.** A small exception hierarchy survives the worker boundary.
- **Frozen behavior.** The wire formats `rigo.contract/v1`, `rigo.bundle/v1`, and `rigo.event/v1`, the CLI commands, `tool_profile_sha256` values, and existing bundles all stay compatible. No commit mixes moving code with changing behavior.

### Target layout

```text
alpha_agent/
  rigo/
    core/          L0  hashing, JSON I/O, Git provenance, image helpers, clocks, exception hierarchy
    contracts/     L1  wire types; Backend protocol and optional capability protocols; Driver protocol;
                       event kinds and payloads; config schema
    tools/         L2  one ToolDefinition per tool; profiles; providers (sam3, hive_pi, rldx)
    verify/        L2  pre-action layers as a table, post-action predicates, workspace admission
    belief/        L2
    runtime/       L3  session (call pipeline, state machine, budgets, proposals), grounding and
                       observation view, worker host and RPC
    recording/     L3  bundle writer and reader, worker recorder, event store
    backends/      L4  alphagym/{common, relay, composition, t08, legacy_relay}, libero, robocasa, behavior,
                       shared mobile-manipulator helpers
    drivers/       L4  scripted, oracle, vlm/{config, prompt, parsing, model, checkpoint},
                       external (Codex, Claude Code)
    eval/          L4  cases, catalogs, faults, annex, metrics
    app/           L5  config loading, backend and driver registries, hosted episodes, campaigns, manifests,
                       managed policy (the only code that reads the environment)
    transports/    L6  mcp/{stdio, http}
    console/       L6  server/{security, replay, live, configs}, live-session state machine,
                       static/ split by page
    learn/         L6  data, rollouts, trainer, checkpoints, metrics, report (flat modules)
    cli/           L6  one module per command group; parses arguments and calls app/
  harness/         L6  imports only rigo.app, rigo.contracts, and rigo.transports
  integrations/rlinf/  unchanged
  agent/           deprecated re-exports with warnings for one round, then removed
```

L0 to L6 give the layer order. A module imports only from its own package or from lower layers. An [import-linter](https://import-linter.readthedocs.io/) contract checks the rule in CI. It starts with today's violations as an allow-list that may only shrink.

```mermaid
flowchart TB
  subgraph interfaces["L6 interfaces"]
    cli["cli"]; console["console"]; mcp["transports/mcp"]; learn["learn"]; harness["harness"]
  end
  app["L5 app: config, registries, hosted episodes, campaigns"]
  subgraph plugins["L4 plug-ins"]
    backends["backends"]; drivers["drivers"]; evaluation["eval"]
  end
  subgraph runtimeLayer["L3 runtime"]
    runtime["runtime"]; recording["recording"]
  end
  subgraph domain["L2 domain"]
    tools["tools"]; verify["verify"]; belief["belief"]
  end
  contracts["L1 contracts"]
  core["L0 core"]
  interfaces --> app --> plugins --> runtimeLayer --> domain --> contracts --> core
```

An arrow points to the layer below. A package may also import any layer further down.

### Work packages

| Work package | Size | Depends on | Content | Acceptance |
| --- | --- | --- | --- | --- |
| **RF0 — Safety net** | S | Current work committed | Ruff (lint and format), Pyright in basic mode, import-linter with today's violations allow-listed, pre-commit, and a GitHub Actions workflow for the unit suite. A shared `tests/fakes.py` backend that implements the full protocol. Golden tests that run scripted episodes through Python and MCP and snapshot the receipts, events (without clock values), trace, and bundle file index. Pytest markers (`sim_alphagym`, `sim_libero`, `gpu`) and one settings source replace the two skip conventions. A lab-runner job runs the marked tests. | CI is green on every push. Snapshots are committed. Every later package leaves them unchanged. |
| **RF1 — Core and errors** | S | RF0 | `rigo/core/` holds `fingerprint`, JSON I/O, Git provenance, image conversion, and numeric validators, and the duplicates are deleted. Exception hierarchy: `RigoError`, then `ConfigError`, `ContractError` (with `InvalidCall`), `BackendError` (`WorkerTimeout`, `WorkerExited`, and `RemoteError` carrying the remote type and traceback), `ControlAbort`, `VerifierUnavailable`, and `BundleError`. Worker RPC returns structured errors. The CLI gains `--debug`. | No helper is defined twice. Backends import `ControlAbort` from `core`. A test kills a worker, times one out, and makes one raise, and each surfaces as its own type. |
| **RF2 — Contracts and config as code** | M | RF1 | `Backend` is split into a required protocol and optional capability protocols: `MotionPlanner`, `FaultInjection`, `EvaluatorTruth`, `OracleSource`, `RecordingHooks`, and `ToolOverrides`. The runtime resolves capabilities once when it binds a backend. The session uses `Receipt`, `TraceTurn`, and `ExecutionReport` and serializes them at the boundary. A typed `RigoConfig` has a `config_version` and resolves paths relative to its file. Machine paths and `allow_dirty` move to a local override file. One converter reads the legacy `suite` dialect and emits a deprecation warning. Event kinds become an enum with payload types, shared by the bundle writer, console, and tests. | No `getattr` probes of backends remain in `runtime/`. Packaged configs hold no absolute or sibling-checkout paths. Pyright is clean on `core` and `contracts`. Snapshots are unchanged. |
| **RF3 — One definition per tool** | M | RF2 | A `ToolDefinition` holds the schema and the effect class or an effect rule (such as the `gripper_set` release rule). It also holds the postcondition builder, decision hint, claim extractor, grounding kind, recovery mode, whether the call reaches the backend, and the provider. The registry merges adapter overrides once per episode. `tools/profiles.ToolSpec` is deleted. The session and dispatcher read fields and name no tools. | `runtime/` and `verify/` contain no tool-name literals. A test-only tool is added in one file. Existing `tool_profile_sha256` values are identical. |
| **RF4 — Runtime split** | L | RF3 | The constructor becomes `EpisodeSession(backend, case, config: SessionConfig, hooks: SessionHooks)`. Its parts: a `CallPipeline` (pre-verify, execute, post-verify, receipt), an `EmbodimentStateMachine` with a transition table, `Budgets`, a `ProposalBook`, and a `TurnLog` for history, annex, and events. The v0.1 `Dispatcher` becomes `Grounding` and `ObservationView`, with one request cache and one owner of the control budget. A `WorkerHost` owns telemetry, frames, and the stop flag, and dispatches RPC through a method table derived from the protocols. The backend registry moves to `app/`, so `runtime/` names no backend, and the worker entry point loses its `sys.modules` alias. The driver supplies `prompt_sha256`. | No function in `runtime/` exceeds 60 lines or complexity 15. Snapshots are unchanged. The marked simulator tests pass on the lab runner for LIBERO, relay v2, composition, and T08. |
| **RF5 — Application layer** | M | RF2; runs beside RF3 and RF4 | `rigo/app/` provides `load_config`, `hosted_episode`, `build_driver`, `run_campaign`, `build_manifest`, and `managed_policy`, taken from `rigo/cli.py` and `agents/policy_factory.py`. `rigo/cli.py` becomes `cli/` modules that parse arguments and call `app`. The console, harness, trainer, and deploy scripts use only public `app` names. | No private name is imported across packages, enforced by a lint rule. Only the entry point imports `cli`. The import-linter allow-list is empty for `cli`, `console`, `learn`, and `harness`. |
| **RF6 — Backends by composition** | M | RF4 | A `backends/alphagym/` package. Shared geometry and skill primitives go in `common.py`, as functions or a `SkillSet` injected into relay, composition, and T08. No backend subclasses another to change a skill. The legacy relay is frozen in `legacy_relay.py`, and v2 code imports nothing from it. BEHAVIOR and RoboCasa share their mobile-manipulator movement helpers. | Relay, composition, and T08 import nothing from the legacy module. The simulator tests and the fault matrix reproduce the pre-refactor results on the development seeds. |
| **RF7 — Drivers and transports** | S | RF5 | `rigo/agents` is renamed `rigo/drivers`, with warning re-exports for one round. `vision_policy.py` is split into `drivers/vlm/`. The MCP server and its stdio and HTTP bindings move to `transports/mcp/`. The legacy `agent/mcp.py` server is deleted. | One MCP server remains. The Python–MCP parity tests and the checkpoint identities of existing adapters are unchanged. |
| **RF8 — Console** | M | RF5 | The server is split into `security`, `replay`, `live`, and `configs` routers, and `create_app` only assembles them. `LiveSession` runs on an explicit state enum: `starting`, `running`, `paused`, `awaiting_approval`, `manual`, `stopping`, `finished`, `failed`. Command handlers reject commands that are invalid in the current state. `console.js` is split into ES modules per page plus shared components, still without a build step. Vendored libraries are recorded with version and sha256. | The existing Playwright tests pass. New ones cover every command in every state. |
| **RF9 — Learn and eval** | S | RF5 | `learn/` is flattened into modules. `train_grpo` is split into group collection, advantage, update, and checkpoint commit. `eval.protocol` takes the checkpoint identity as data, which breaks the `eval`–`learn` cycle. | The SFT and GRPO resume tests and the tiny-model end-to-end test pass unchanged. |
| **RF10 — Retire the legacy surface** | M | RF7 | The `sys.modules` shims become explicit re-exports that emit `DeprecationWarning`. The `alpha-agent agent` commands either route through `rigo.app` or are dropped. `agent/session.py`, `agent/loop.py`, and `agent/mcp.py` are deleted, leaving one config dialect. `deploy/rigo/test_*.py` move to `scripts/` as `smoke_*.py`. This file keeps the design and the rounds, and the runbook keeps the commands. Superseded plans move to `docs/archive/`, each with a status line. | `alpha_agent/agent/` holds only deprecated re-exports, or is gone. A link check runs in CI and passes. |

The order is RF0 and RF1, then RF2. After that, RF3 and RF4 run in sequence while RF5 runs beside them. RF6, RF7, RF8, and RF9 can then run in parallel, and RF10 comes last. Type checking tightens as each package lands: Pyright strict for `core`, `contracts`, `verify`, and `runtime`, and basic mode elsewhere. New features (Noe, planner providers, calibration) wait until RF4 and RF5 land, so they are built on the new session and tool definitions. The [implementation plan](#implementation-plan) breaks each package into steps.

| Measure | Round 2 baseline | Local Round 3 | Target at the end of round 3 |
| --- | --- | --- | --- |
| Import cycles between packages | 1, spanning 9 packages | 0 | 0 |
| Private names imported across packages | 18 | 0 | 0 |
| Functions over 100 lines | 5 | 0 | 0 |
| Functions above Ruff complexity 10 | 52 | 42 | None in L0–L3, at most 10 elsewhere |
| Fully annotated functions | 2% | 103/1,126 overall, 75/427 in L0–L3 | At least 80% in L0–L3 |
| Backend probes with `getattr`/`hasattr` in `runtime/` | 24 | 0 | 0 |
| Compatibility modules in `agent/` | 14 | 19, including the CLI wrapper | 0 after one deprecation round |
| Parallel implementations | Two sessions, MCP servers, CLIs, config dialects, and `ToolSpec` classes | One MCP server and `ToolSpec`, two session paths, CLI surfaces, and config dialects | One each |
| Fake backends in tests | About 7 | 1 shared | 1 shared |

The local measurements come from [the structure checker](../scripts/measure_structure.py). Pyright checked 25 files with zero errors and warnings, with strict mode enabled for `core`.

**Round 3 is done when these all hold:**

- The import-linter allow-list is empty.
- CI runs lint, types, import contracts, and unit tests on every push.
- The lab runner passes the simulator tests for LIBERO, relay v2, composition, and T08.
- The golden receipts and events and the tool-profile digests are unchanged.
- Every round 2 bundle opens in the console and passes `validate-bundle`.

### Open decisions for round 3

- **Commit the current work first.** Recommendation: split the uncommitted tree into reviewable commits by area before RF0, so each refactor diff can be read against a stable base. This needs your go-ahead.
- **The `alpha-agent agent` CLI.** Recommendation: keep its commands for one round as aliases routed through `rigo.app`, then remove them. The alternative is to remove them now.
- **Config typing.** Recommendation: Pydantic v2. It is already installed through `mcp`, and it emits the JSON Schema the console forms need. It would become a base dependency. The alternative is dataclasses with the existing jsonschema checks.
- **Backend registration.** Recommendation: an explicit registry in `app/`. Package entry points matter only if backends move to separate distributions.
- **Legacy relay.** Recommendation: delete it once a v2 relay parity report against the M0 results is recorded. The alternative is to keep it frozen as a permanent comparison arm.
- **Type checker.** Recommendation: Pyright, which is fast and infers well on unannotated code. The alternative is mypy.
- **Package name.** Recommendation: keep `alpha_agent.rigo` this round. Promoting `rigo` to a top-level package can wait until the layers hold.
- **Legacy paths without the verifier.** `backends/behavior.evaluate_native` and the `alpha-agent agent` campaigns still run episodes through the v0.1 loop, which has no verifier. Recommendation: move them to `EpisodeSession` in RF10 as a separate change with a recorded before-and-after comparison, because their numbers may shift. The alternative is to keep a private, verifier-free loop inside each of them.

### Implementation plan

This plan turns the work packages into ordered steps. It assumes the recommended answer to each [open decision](#open-decisions-for-round-3) and marks the steps that change under the alternative. Each step names the files and symbols it touches and the check that proves it. Sizes are rough, for one engineer: S is one to two days, M three to five days, and L one to two weeks. The total is about six weeks.

#### Working rules

- **Branches and pull requests.** Each work package gets one branch, `refactor/rf<N>-<topic>`, and one pull request, merged to `main` before any package that depends on it starts. The pull request lists every public symbol that moved and states that the golden snapshots are unchanged.
- **Commit kinds.** A commit is exactly one of these:
  - `move:` relocates code and updates imports, nothing else. Review it with `git diff --color-moved=zebra`.
  - `refactor:` restructures code behind unchanged snapshots.
  - `style:` is formatter output only, listed in `.git-blame-ignore-revs`.
  - `feat:` is an intended output change, with its snapshot update.
  - `build:`, `test:`, or `docs:`.
- **Old import paths.**
  - When a public symbol moves, its old module keeps a re-export made with one helper, `core.compat.moved(old, new)`. The helper emits `DeprecationWarning` on first access.
  - Code and tests in the repository switch to the new path in the same commit.
  - Pytest turns a `DeprecationWarning` raised from `alpha_agent` into an error, so no internal caller can keep an old path.
  - RF10 removes the re-exports.
- **Gate for every pull request.**
  - `ruff check`, `ruff format --check`, `pyright`, and `lint-imports`.
  - The link check.
  - `pytest -m "not sim and not gpu"`, including the golden snapshots.
  - For RF3, RF4, and RF6, the simulator job on the lab runner as well.
- **Snapshot updates.** Golden snapshots change only through `pytest --update-golden`, in a `test:` or `feat:` commit that explains each changed field. A `refactor:` pull request that changes a snapshot is changing behavior, so the change is split out.
- **Feature freeze.** New features and contract fields wait until RF5 merges, so refactor branches do not race feature branches. Bug fixes land on `main` and are rebased into the active refactor branch.

#### Step 0 — Baseline (needs your go-ahead)

1. Commit the current tree as three commits:
   - code, configs, tests, `pyproject.toml`, and `uv.lock`, which only pass together (splitting the code by package would leave commits that do not import)
   - `deploy/`
   - `docs/`
2. Tag the first commit `rigo-r2` and push. Every refactor diff, snapshot, and simulator comparison is measured against this tag.

#### RF0 — Safety net (S)

1. **Packaging** (`pyproject.toml`).
   - **Base dependencies.** `numpy` and `jsonschema`, which `runtime/` and `verify/` import at module level.
   - **`dev` dependency group.** `pytest`, `httpx`, `playwright`, `ruff`, `pyright`, `import-linter`, and `pre-commit`. Today these are installed by hand in the local `.venv`, and none of them is in `uv.lock`.
   - **`[tool.ruff]`.** `target-version = "py311"`, `line-length = 120`, and the rules `F`, `E9`, `B`, `UP`, `PERF`, `RUF100`, and `C901` with `max-complexity = 15`. Each current `C901` offender goes under `per-file-ignores`, with a comment naming the work package that removes it.
   - **`[tool.pyright]`.** Basic mode, with an `include` list that starts at `alpha_agent/rigo/contracts` and grows as each package is cleaned. The optional heavy dependencies (Torch, AlphaGym, LIBERO, RoboCasa, OmniGibson, SAM3, RPent) are allowed to be missing.
   - **`[tool.importlinter]`.** A `layers` contract over today's packages, with an `ignore_imports` list generated from the current violations. A `forbidden` contract says only `alpha_agent.cli` may import `alpha_agent.agent`; the one existing exception, `backends.behavior` → `agent.loop`, is on the ignore list.
   - **Pytest.** Markers, and `filterwarnings` for the deprecation rule above.
2. **Formatting.**
   - Run `ruff format` once as a `style:` commit.
   - Apply Ruff's safe fixes in one commit: 6 unused imports, and `strict=` on 11 `zip` calls. Read each `zip` first, and write `strict=False` where its inputs can differ in length, so no call starts raising.
3. **Test infrastructure.**
   - **`tests/conftest.py`.** Markers `sim_alphagym`, `sim_alphagym_v2`, `sim_libero`, `gpu`, and `browser`. One helper, `simulator(name)`, reads `RIGO_SIM_<NAME>_ROOT` and `RIGO_SIM_<NAME>_PYTHON` and skips with one message format. Until RF10 it also accepts today's three conventions: `ALPHA_AGENT_ALPHA_GYM_ROOT`, `RIGO_ALPHAGYM_V2_ROOT` with `RIGO_ALPHAGYM_V2_PYTHON`, and the pinned-checkout check.
   - **Marked simulator tests.** The 16 simulator tests get markers in place of their `skipif` decorators. A CI step fails if any unmarked test is skipped, so a missing package can no longer hide a test behind `importorskip`.
   - **`tests/fakes.py`.**
     - `FakeBackend` implements the full backend interface and every optional capability. Each capability can be switched off per test, and the fake has scripted observations, scores, and failure injection.
     - `FakeSegmenter`, `ScriptedActor`, and `make_case()` complete the set.
     - Existing tests move to these fakes as later packages touch their modules.
4. **Golden tests** (`tests/golden/`).
   - **`test_episodes.py`** runs each scenario on `FakeBackend` three ways: the Python `EpisodeSession`, the MCP bridge in process, and `hosted_episode` writing a `turns` bundle to a temporary directory. The scenarios:
     - nominal success
     - preview then commit
     - a stale or mismatched proposal
     - a malformed call, and a request-ID conflict
     - an exception raised in each verifier layer
     - approval granted, declined, and edited
     - the call, control, and wall-clock budgets each exhausted
     - an interrupted execution
     - a worker timeout and a worker crash
     - an operator stop during a skill
     - an envelope abort followed by safe recovery
     - an injected fault
     - a denied irreversible gripper release
   - **What it stores.** Normalized JSON in `tests/golden/snapshots/`: the receipts, history, result, ordered event list, evaluator annex, bundle file index, and every provenance digest. Wall-clock fields, durations, and absolute paths are removed. Event order is part of the snapshot.
   - **`test_digests.py`** pins `tool_profile_sha256` for every packaged config, using its profile and its backend's capability set.
   - **`test_configs.py`** pins the resolved form of every packaged config, given a fixture file of local paths.
5. **Measurement.** `scripts/measure_structure.py` regenerates the [measure table](#work-packages) from the import graph, the syntax tree, Ruff, and Pyright. It also lists private names imported across packages. CI posts its output on each pull request, so the table is regenerated, not edited by hand.
6. **CI** (`.github/workflows/ci.yml`). Ubuntu, Python 3.11 and 3.12, with four jobs:
   - **`lint`:** Ruff, the format check, `lint-imports`, and `scripts/check_links.py`.
   - **`types`:** Pyright.
   - **`test`:** `uv sync --extra console --group dev`, `playwright install chromium`, then `pytest -m "not sim and not gpu"`.
   - **`train`:** the `train` extra with CPU-only Torch wheels, then the training tests.

   A second workflow, `sim.yml`, runs on a self-hosted lab runner labeled `rigo-sim`, on demand and nightly. It provisions or reuses the AlphaGym v2, legacy AlphaGym, and LIBERO runtimes, runs the marked simulator tests, and runs `validate-bundle` on every bundle they write.
7. **Pre-commit** (`.pre-commit-config.yaml`) runs Ruff, the format check, JSON and YAML checks, and `lint-imports`.

**Check.** CI is green on `main`. The snapshots and the measure table are committed. A deliberate change to one receipt field fails the golden test.

#### RF1 — Core and errors (S)

1. **Create `alpha_agent/rigo/core/` and move the shared helpers into it.** Merge two copies only when the tests and snapshots show they behave the same. Where copies differ, keep them apart and name the difference.

   | New home | Taken from |
   | --- | --- |
   | `core/digest.py`: `fingerprint`, `file_sha256` | `tools/profiles.fingerprint`, `recording/artifacts.file_sha256`, `recording/bundle.hash_file`, and the `_digest` copies in `tools/reliability`, `backends/t08`, and `learn/data/dataset` |
   | `core/jsonio.py`: `read_json`, `write_json` (atomic), `write_new_json`, `compact_json`, `json_value` | `recording/artifacts`, `recording/bundle`, `learn/logging/artifacts.write_json_artifact` |
   | `core/provenance.py`: `git_state` (commit, dirty flag, diff hash), `checkout_identity` | `recording/bundle._git_provenance`, `backends/alphagym._source_identity`, `backends/alphagym_legacy._git`, `backends/transfer_identity` |
   | `core/validate.py`: `finite_number`, `vector`, `mapping` | the `_number`, `_vector`, and `_mapping` helpers in `belief`, `verify/post`, `verify/workspace`, `eval/faults`, `tools/reliability`, `tools/profiles`, and `tools/providers/hive_pi` |
   | `core/images.py`: `rgb_image` | `agents/vision_policy._rgb_image` |
   | `core/clock.py`: `wall_time` | `recording/bundle.wall_time` |
   | `core/compat.py`: `moved` | new |
   | `core/errors.py` | new, below |

2. **Exception hierarchy** (`core/errors.py`).

   ```python
   class RigoError(Exception): ...
   class ConfigError(RigoError, ValueError): ...
   class ContractError(RigoError, ValueError): ...
   class InvalidCall(ContractError): ...           # was runtime.dispatcher.InvalidCall(ValueError)
   class BackendError(RigoError, RuntimeError): ...
   class WorkerTimeout(BackendError, TimeoutError): ...
   class WorkerExited(BackendError): ...
   class RemoteError(BackendError):
       def __init__(self, method: str, remote_type: str, message: str, traceback: str): ...
   class ControlAbort(RigoError, RuntimeError): ...  # was runtime.worker.ControlAbort(RuntimeError)
   class VerifierUnavailable(RigoError): ...
   class BundleError(RigoError, ValueError): ...
   ```

   - Each class also subclasses the built-in exception it replaces, so every existing `except ValueError` or `except RuntimeError` still catches it.
   - `WorkerTimeout` keeps `TimeoutError`, which is an `OSError`; the current catch sites already include `OSError`. The worker-timeout golden scenario confirms this.
   - Messages that reach receipts, results, or events keep their exact text.
3. **Worker errors.**
   - The child sends `(False, {"type", "message", "traceback"})` instead of a flat string.
   - The host raises `RemoteError` with today's message, `Worker <method> failed: <Type>: <message>`, and keeps the remote traceback as an attribute.
   - Exits and timeouts raise `WorkerExited` and `WorkerTimeout`.
   - `hosted_episode` adds the remote traceback to the `infra.error` event. This is the one intended output change in RF1: a `feat:` commit with its snapshot update.
4. **`--debug` flag.** `alpha-agent --debug` prints full tracebacks, including the remote one. Without the flag, the one-line error is unchanged.
5. **Imports.** Backends import `ControlAbort` from `core.errors`. `runtime.worker.ControlAbort` and `runtime.dispatcher.InvalidCall` become re-exports.

**Check.** The measurement script reports no duplicated helper. A test kills one worker, times out another, and makes a third raise, then checks each error's type and message. The snapshots are unchanged apart from the `infra.error` commit.

#### RF2 — Contracts and config (M)

1. **Backend interface** (`contracts/backend.py`, replacing `Backend` and `SnapshotBackend` in `interfaces.py`).

   ```python
   class Backend(Protocol):                         # required of every backend
       identity: Mapping[str, Any]
       capabilities: frozenset[str]
       def reset(self, case: Case) -> RawObservation: ...
       def observe(self) -> RawObservation: ...
       def execute(self, name: str, args: dict, *, max_controls: int) -> NativeResult: ...
       def score(self) -> NativeScore: ...
       def close(self) -> None: ...

   class BoundedExecution(Protocol):
       def execute_bounded(self, name, args, *, max_controls, envelope, lease) -> NativeResult: ...
   class Stoppable(Protocol):      def stop(self, mode: str) -> dict: ...
   class MotionPlanning(Protocol): def plan_motion(self, name: str, args: dict) -> dict | None: ...
   class Described(Protocol):      embodiment: EmbodimentSpec; case_identity: dict; tool_overrides: dict
   class FaultInjection(Protocol):
       def inject_fault(self, fault: FaultSpec) -> dict: ...
       def events_since_last_turn(self) -> list[dict]: ...
       def evaluator_label(self, call: dict, expectation: list, faults: list) -> dict | None: ...
   class EvaluatorTruth(Protocol): def evaluator_truth(self) -> dict | None: ...
   class OracleSource(Protocol):   def oracle_act(self, observation, tools, history): ...
   class RecordingHooks(Protocol):
       def set_recorder(self, callback) -> None: ...
       def set_tick_guard(self, callback) -> None: ...
   class StopRequests(Protocol):   def request_stop(self) -> bool: ...

   @dataclass(frozen=True)
   class BackendFeatures:
       bounded: bool; stop: bool; planner: bool; faults: bool
       truth: bool; oracle: bool; recording: bool; stop_requests: bool
       @classmethod
       def of(cls, backend) -> "BackendFeatures": ...  # the only code that inspects a backend
   ```

   `RawObservation`, `NativeResult`, and `NativeScore` are `TypedDict`s written from what the adapters return today.
2. **Bind once.**
   - `BoundBackend` computes `BackendFeatures.of(backend)` when it is built. `EpisodeSession`, `FaultAdapter`, and the worker read these flags instead of calling `getattr`.
   - The worker handle gains one RPC, `describe`. It returns the remote instance's flags along with `identity`, `capabilities`, and `embodiment`, in one round trip. `Worker` then reports what the remote backend really supports, instead of appearing to have every method.
   - Where today the remote side returns `None` for a missing method, the host now skips the call, which takes the same branch.
3. **Decorator base.** `runtime/decorator.BackendDecorator` forwards every protocol method the wrapped backend has, and nothing else. `eval.faults.FaultAdapter` extends it in place of its hand-written forwarding properties.
4. **Typed records inside the session.**
   - `runtime/session.py` builds `Verdict`, `ExecutionReport`, `Verification`, `Receipt`, and `TraceTurn` objects, and calls `to_dict()` only where a record leaves the session: the return value of `dispatch`, the history, and events.
   - Where a dataclass cannot yet express today's dict, extend the dataclass, not the dict. Examples are `budgets`, `proposal`, and `tool_availability`.
   - The golden snapshots must match byte for byte.
5. **Config schema** (`contracts/config.py`, Pydantic v2, which becomes a base dependency).

   ```python
   class SimulatorConfig(BaseModel, extra="allow"):    # backend-specific keys pass through to build()
       source_root: Path | None = None
       runtime_python: Path | None = None
       source_commit: str | None = None
       allow_dirty: bool = False
       task: str | None = None
       env: dict[str, str] = {}
       worker_timeout: float = 300
   class RuntimeConfig(BaseModel):
       max_calls: int = 64; max_controls: int = 1600; max_controls_per_call: int = 400
       max_wall_s: float = 900; risk_budget: float = 1.0
       mode: AutonomyMode | None = None; ceiling: AutonomyMode | None = None; simulation: bool = True
   class PolicyConfig(BaseModel, extra="allow"):
       kind: Literal["hold", "scripted", "oracle", "model"] = "hold"
   class RecordingConfig(BaseModel):
       level: Literal["turns", "video", "full", "off"] = "video"; fps: float = 10
   class RigoConfig(BaseModel):
       config_version: Literal[1] = 1
       backend: Literal["alphagym", "libero", "robocasa", "behavior"]
       simulator: SimulatorConfig = SimulatorConfig()
       runtime: RuntimeConfig = RuntimeConfig()
       tools: ToolsConfig | str = "manipulation"
       policy: PolicyConfig = PolicyConfig()
       recording: RecordingConfig | str = "video"
       reliability: dict[str, Path] = {}
       fault_matrix: FaultMatrixConfig | None = None
       def to_dict(self) -> dict: ...   # today's resolved dict, byte for byte
   ```

   - `to_dict()` must reproduce today's resolved dict exactly, because the resolved config is written into `run.json` and into every bundle manifest. `test_configs.py` compares the two.
   - Unknown keys outside `simulator` and `policy` pass silently today. They will produce a warning this round and an error in round 4.
6. **Local paths.**
   - **Placeholders.** Packaged configs replace machine paths with placeholders such as `"source_root": "${alphagym_root}"` and `"runtime_python": "${alphagym_python}"`, and drop `allow_dirty`.
   - **Where the values come from.** A local file supplies them. The search order is `--local PATH`, then `RIGO_LOCAL_CONFIG`, then `./rigo.local.json`, then `~/.config/rigo/local.json`.
   - **Path resolution.** Paths in the local file resolve relative to that file. Paths in a config resolve relative to the config file.
   - **Repository files.** `rigo.local.example.json` is committed, and `rigo.local.json` is ignored by Git. The runbook's setup section changes in the same pull request.
   - **Check.** With a local file that reproduces today's paths, every resolved config is unchanged.
7. **Legacy dialect.** `contracts/config.from_legacy(mapping)` converts the `suite` configs of `alpha-agent agent`, including their `safety`, `evaluation`, and `tools.include` sections, and emits a warning. RF2 adds it with tests, and RF10 uses it. (If `alpha-agent agent` is removed now instead, skip the converter and delete `agent/configs/`.)
8. **Event kinds** (`contracts/events.py`).
   - An `EventKind` enum lists the 28 kinds emitted today. Each kind maps to its channel (`fault.*` to evaluator, `operator.*` to operator, the rest to public) and to a payload `TypedDict`.
   - `EpisodeBundle.emit` takes an `EventKind`.
   - A generated `static/js/events.js` gives the console the same list. A test checks that the file is current.

**Check.** No `getattr` or `hasattr` on a backend remains in `runtime/`. No packaged config contains an absolute path or a `..` path. Pyright is clean on `core` and `contracts`. The snapshots are unchanged.

#### RF3 — One definition per tool (M)

1. **`tools/definitions.py`.**

   ```python
   @dataclass(frozen=True)
   class ToolDefinition:
       name: str
       description: str
       parameters: dict
       group: str                                          # profile group, as today
       version: int = 1
       provider: str | None = None
       effect: EffectClass = EffectClass.NONE
       effect_rule: Callable[[dict, dict], EffectClass] | None = None
       postconditions: tuple[str, ...] = ()
       expectation: Callable[[ToolCall, dict], tuple[Predicate, ...]] | None = None
       host: bool = False                                  # answered by the host from the observation
       planner: bool = False                               # zero-control backend call
       gathers_evidence: bool = False                      # an undeclared decision counts as "gather"
       recovers_to_safe_pose: bool = False
       claims: Callable[[dict, dict], list[dict]] | None = None
       default_frame: str | None = None
       control_limit_arg: str | None = None
       lease: Callable[[SafetyPolicy], dict] | None = None

       @property
       def schema(self) -> dict:                           # digest input, unchanged
           return {"name": self.name, "description": self.description, "parameters": self.parameters}
   ```

2. **Today's branches on tool names become fields.**

   | Today | Where | Becomes |
   | --- | --- | --- |
   | `_HOST_TOOLS = {focus_view, project_target, segment}` | `tools/profiles`, `runtime/dispatcher` | `host=True` |
   | Zero-control check and native-call flag for `plan_task` and `plan_motion` | `dispatcher._native_tool`, `session._run` | `planner=True` |
   | Inferred decision `gather` for `focus_view`, `segment`, and `project_target` | `session.dispatch`; `_OBSERVATION_TOOLS` in `eval/annex` | `gathers_evidence=True` |
   | `ee_move` frame defaults to `world` | `session._run`, `dispatcher._native_tool` | `default_frame="world"` |
   | Safe recovery must be an absolute `ee_move` | `session._safe_recovery` | `recovers_to_safe_pose=True` |
   | `ee_at` expectation grounding | `tools/registry.motion_postconditions` | `expectation=` on `ee_move` |
   | `gripper_set` becomes irreversible when it releases a lifted object | `tools/registry.effective_effect` | `effect_rule=` on `gripper_set` |
   | `vla_act` caps native controls with its `max_controls` argument | `dispatcher._native_tool` | `control_limit_arg="max_controls"` |
   | `vla_act` lease carries the workspace bounds | `session._run` | `lease=` on `vla_act` |
   | Claims from `segment` and `project_target` | `session._claims` | `claims=` |
   | `_EFFECTS` and `_POSTCONDITIONS` tables | `tools/registry` | `effect`, `postconditions` |

3. **Registry.** `tools/registry.py` builds a `ResolvedToolSet` once per episode:
   - It resolves the profile with today's `resolve` rules and merges the adapter's `tool_overrides`.
   - It produces `contracts.ToolSpec` objects exactly as `tool_specs()` does today, and exposes `definition(name)`.
   - It caches one JSON Schema validator per spec, replacing the `check_schema` call and new validator that `verify/pre._schema` creates on every call.
   - Delete `tools/profiles.ToolSpec`, `_EFFECTS`, `_POSTCONDITIONS`, `_HOST_TOOLS`, `motion_postconditions`, and `effective_effect`.
   - The digests do not change, because `ResolvedTools.digest` and `tool_profile_sha256` are computed from `schema`, `version`, the providers, and `ToolSpec.to_dict()`, all of which stay the same.
4. **One argument check.**
   - Today arguments are checked twice. The verifier's schema layer checks the resolved schema, which includes any adapter override. The dispatcher then checks again against the base registry schema.
   - The dispatcher's check goes. A test confirms that every override (T08's named targets, for example) accepts no input the base schema rejects, so removing the check changes no receipt.

**Check.** A search finds no tool-name literals in `runtime/`, `verify/`, or `eval/annex.py`. A test-only tool, defined in one `ToolDefinition`, runs end to end on `FakeBackend`. The digests and snapshots are unchanged, and the simulator job passes.

#### RF4 — Runtime split (L)

1. **Layout.**

   ```text
   runtime/
     session/
       __init__.py    EpisodeSession: context, dispatch, finish, inject_fault, describe_tool, provenance
       options.py     SessionLimits, SessionPolicy, SessionHooks, SessionServices
       state.py       EmbodimentStateMachine
       budgets.py     Budgets: calls, controls, wall time, risk
       proposals.py   ProposalBook: create, match, expire
       checks.py      the session's own verifier layers: tool availability, feasibility and native preview, risk
       pipeline.py    CallPipeline: check, admit preview, execute, settle, verify
       turns.py       TurnLog: history, request cache, decision inference, annex and event emission
     observation.py   ObservationView: public observation, camera focus, public robot state
     grounding.py     Grounding: targets, masks, pixel and mask projection
     execution.py     run_bounded(): the envelope and lease fallback, shared by host and worker
     backend.py       BoundBackend
     decorator.py     BackendDecorator
     worker/
       handle.py      Worker (host side), open_worker
       host.py        WorkerHost (child side): method table, telemetry, frames, stop flag, recorder
       __main__.py    python -m alpha_agent.rigo.runtime.worker
   ```

2. **Constructor.**

   ```python
   EpisodeSession(backend, case, *, tools: ResolvedToolSet | str | dict = "manipulation",
                  limits: SessionLimits = SessionLimits(), policy: SessionPolicy = SessionPolicy(),
                  hooks: SessionHooks = SessionHooks(), services: SessionServices = SessionServices())
   ```

   - `SessionLimits` holds the call, control, wall-clock, and risk budgets.
   - `SessionPolicy` holds the mode, ceiling, simulation flag, irreversible-action permission, and `SafetyPolicy`.
   - `SessionHooks` holds the event sink, clock, approvers, and agent sink.
   - `SessionServices` holds the segmenter, verifier, annex, reliability cards, and `prompt_sha256`.
   - `EpisodeSession.from_options(**kwargs)` accepts today's 22 keyword arguments for one round, so tests can move over gradually. RF10 deletes it.
3. **State machine.** The transitions are taken from today's `_run`.

   | From | Event | To | Episode reason |
   | --- | --- | --- | --- |
   | ready or faulted | native call starts | executing | |
   | executing | call completes or fails normally | state before the call | |
   | executing | outcome unknown (`interrupted`) | halted | `execution_outcome_unknown` |
   | executing | operator stop, backend stopped | halted | `operator_stop` |
   | executing | operator stop, stop state unreadable | halted | `stop_state_unknown` |
   | executing | `motion_lease_expired`, `envelope_abort`, or `unsupported_envelope` | faulted | |
   | any state except halted | native score unreadable | halted | `score_unavailable` |
   | faulted | safe-recovery move succeeds and verifies | ready | |

   Halted is terminal. Any other transition raises, and a unit test covers every pair of states.
4. **Call pipeline.**
   - `dispatch` keeps today's order:
     1. Parse the call and check the request cache.
     2. Check the episode boundary.
     3. Run `CallPipeline.run`.
     4. Update the circuit breaker.
     5. Infer the decision.
     6. Update the belief.
     7. Append to the history.
     8. Emit events.
     9. Write the evaluator annex.
     10. Check the boundary again.
   - `CallPipeline.run` splits today's 167-line `_run` into five functions of at most 60 lines each:
     - `check` builds the `PreContext` with the session's checks.
     - `admit_preview` creates proposals.
     - `execute` takes the lease, moves the state, and calls grounding and the backend.
     - `settle` sets the state from the outcome, handles stops, and reads the score.
     - `verify` runs post-verification and builds the claims.
   - Event order and payloads are unchanged, and the snapshot checks the order.
5. **Retire the v0.1 `Dispatcher`.**
   - Its observation and grounding parts become `ObservationView` and `Grounding`, called by the pipeline.
   - Its request cache goes. The session's cache answers repeated request IDs first, so the dispatcher's cache never hits.
   - Its argument check went in RF3. The control budget now lives only in `Budgets`.
   - The v0.1 session in `agent/session.py` still needs the old class. A `move:` commit freezes the old class as `agent/_dispatcher_v01.py`, used only by that session, until RF10 deletes both.
6. **Worker.**
   - **Method table.** `WorkerHost` replaces `_serve`. A method table maps each RPC name to a protocol method: `reset`, `observe`, `execute`, `execute_bounded`, `stop`, `score`, `plan_motion`, `segment`, `oracle_act`, `native_oracle`, `inject_grasp_miss`, and `evaluator_truth`. A separate `describe` call returns `identity`, `capabilities`, `embodiment`, `case_identity`, `tool_overrides`, and the feature flags. Recording and telemetry setup moves into a `Telemetry` helper.
   - **No branches on backend names.** The legacy relay gains its own `oracle_act`, which builds `RelayTeacher` lazily as the worker does today, and `Sam3` gains a `segment` method.
   - **One fallback.** The envelope fallback for backends without native envelopes exists once, in `execution.run_bounded`. The worker still records the lease's request ID for telemetry, as it does today.
   - **No backend table in `runtime/`.**
     - The host passes the child a module path instead of a short backend name.
     - The name-to-module table (`_WORKER_MODULES`) moves to `backends/__init__.py`, and the callers look it up.
     - RF5 then moves the lookup to `app/registry.py`.
   - **Entry points.** `python -m alpha_agent.rigo.runtime.worker` keeps working through `worker/__main__.py`, without the `sys.modules` self-alias. `python -m alpha_agent.agent.runtime` keeps working until RF10.
   - **Message tag.** Messages carry a version tag, `("rigo.rpc/v1", method, args, kwargs)`. The host and child run from the same checkout, so the tag guards against mismatched trees rather than providing compatibility.
7. **Prompt digest.**
   - The caller sets `SessionServices.prompt_sha256`.
   - Until RF5, `rigo/cli.py` passes today's value, `fingerprint({"context": PROMPT_VERSION, "instructions": RIGO_AGENT_INSTRUCTIONS})`.
   - As a result, `runtime/` no longer imports `agents/`.

**Check.**

- No function in `runtime/` exceeds 60 lines or complexity 15, and the Ruff exceptions for `runtime/` are removed.
- `lint-imports` shows no edge from `runtime` to `agents` or `backends`.
- The state machine test passes, and the snapshots are unchanged.
- The lab-runner job passes on:
  - LIBERO: Object succeeds, and Spatial is denied with zero controls.
  - relay v2
  - composition
  - T08
  - the legacy relay smoke run

#### RF5 — Application layer (M)

1. **`rigo/app/`.** Each module and what it absorbs:

   | Module | Public functions | Absorbs |
   | --- | --- | --- |
   | `app/config.py` | `load_config(path, *, local=None) -> RigoConfig` | `cli._load_config`, `cli._resolve_config` |
   | `app/policy.py` | `managed_ceiling(backend)`, `session_policy(config)` | the `RIGO_MANAGED_POLICY` read and the ceiling rules in `cli._session` |
   | `app/registry.py` | `backend_module(config)`, `provider_module(name)` | the worker module table, `cli._worker_name` |
   | `app/session.py` | `open_session(stack, backend, config, case, hooks)` | `cli._session` |
   | `app/drivers.py` | `build_driver(config, backend)`, `run_driver(session, driver, *, seed, before_call=None)` | `cli._drive`, `agents/policy_factory.make_policy`, `agents/local_vlm.drive`, `agent/loop.run_episode` |
   | `app/episodes.py` | `hosted_episode(...)`, `HostedEpisode` | `cli.hosted_episode`, `cli.HostedEpisode`, `cli._infrastructure_failure` |
   | `app/campaign.py` | `run_campaign(config, cases, output, *, transport)`, `build_manifest`, `dependency_sources` | the body of `cli._run`, `cli._manifest`, `cli._dependency_sources` |
   | `app/training.py` | `prepare_data`, `train`, `training_report` | `cli._prepare_data`, `cli._train` |
   | `app/bundles.py` | `resimulate(bundle, ...)` | the `resimulate` branch of `cli._bundle_command` |

2. **One driver loop** (`contracts/driver.py`).

   ```python
   class Driver(Protocol):
       def reset(self, seed: int) -> None: ...
       def act(self, context: AgentContext, history: Sequence[dict]) -> DriverStep: ...

   @dataclass(frozen=True)
   class DriverStep:
       call: ToolCall | dict | None        # None finishes the episode
       escalate: bool = False
       sample: dict | None = None
   ```

   - **The loop.** `run_driver` is today's `local_vlm.drive` loop. It covers request IDs, `agent.requested` and `agent.responded` events, sample recording, and finish and escalate.
   - **Scripted and hold drivers.**
     - `ScriptedDriver` and `HoldDriver` replace the scripted and hold branches of `cli._drive`.
     - Script support carries over unchanged: `"$last"` proposal references and per-case action lists.
     - Request IDs keep their current forms: `step-N` for scripts and `local-N` for actors.
   - **Existing actors.** `VisionPolicy`, `RelayTeacher`, and the backend oracles keep their `act(observation, tools, history)` signature behind an `ActorDriver` adapter. The adapter builds exactly today's observation, including `rigo_context` and the legacy history view for scripted teachers, so prompts stay byte-identical. The tiny-model test snapshots the rendered prompt.
   - `contracts.AgentDriver` is deleted.
3. **CLI split.** `rigo/cli.py` becomes a `rigo/cli/` package:

   | Module | Commands |
   | --- | --- |
   | `__init__.py` | parser assembly and `main` |
   | `run.py` | `eval`, `collect`, `serve-mcp` |
   | `train.py` | `prepare-data`, `train`, `training-report` |
   | `bundle.py` | `inspect`, `validate-bundle`, `resimulate`, `export` |
   | `console.py` | `console` |
   | `external.py` | `external` |
   | `ops.py` | `provision`, `qualify` |

   Each command parses arguments and calls one `app` function. The `--help` output of every command is snapshotted before and after.
4. **Consumers.**
   - The following import only from `rigo.app` and `rigo.contracts`, plus `rigo.transports` for the RPent toolkit:
     - `console/live.py`, `console/app.py`
     - `harness/runner.py`, `harness/rpent.py`
     - `learn/envs/rollouts.py`
     - `deploy/rigo/*.py`
   - The measurement script fails CI on any private name imported across packages. Ruff's `PLC2701` can replace it once that rule is stable.

**Check.**

- No private name is imported across packages.
- Only `alpha_agent.cli` imports `rigo.cli`.
- The import-linter ignore list has no entries for `cli`, `console`, `learn`, or `harness`.
- The `--help` snapshots and the golden snapshots are unchanged.

#### RF6 — Backends by composition (M)

1. **`backends/alphagym/` package.**

   ```text
   backends/alphagym/
     __init__.py       build(config): relay, composition, or T08 from simulator.task; TASKS
     common.py         ARMS, OVERHEAD, ToolFailure, camera geometry (pixel, array, points, region)
     skills.py         FrankaSkills: move, hold, grasp, carry, place, clear_after_place, orientation
     relay.py          RelayBackend (today's AlphaGymBackend): AlphaGym v2 runtime with FrankaSkills
     composition.py    CompositionBackend: relay runtime with CompositionSkills and the program teacher
     t08.py            today's backends/t08.py
     teachers.py       RelayTeacher and the composition program teacher
     legacy_relay.py   today's alphagym_legacy.py, frozen at 49a906c
   ```

2. **Skills by composition.**
   - The backend owns a `skills` object and calls `self.skills.grasp(...)`.
   - `CompositionSkills` overrides `grasp`, `carry`, and `clear_after_place` as public methods of a small strategy class. This replaces today's overrides of the backend's private `_grasp`, `_carry`, and `_clear_after_place`.
3. **Cut the legacy dependency.**
   - Copy what relay and composition use from `alphagym_legacy.py` into the new modules: camera geometry, `RelayTeacher`, and the grasp and carry logic. Then stop importing the legacy module.
   - The copy temporarily duplicates frozen code. That is accepted because the legacy file takes no edits and has one importer, the registry.
   - It is deleted after the relay parity report (open decision).
4. **Mobile manipulators.**
   - Move `_format_result` and `_vector`, which `behavior.py` imports privately from `robocasa.py`, to `backends/common.py`.
   - Compare `behavior._R1Moves` with RoboCasa's movement methods, and merge only those that are identical after review. The robots differ, so some will stay separate.
5. **Registry.** `app/registry.py` maps `alphagym` to `backends.alphagym.legacy_relay`, and `alphagym_v2` to `backends.alphagym`.

**Check.**

- `lint-imports` forbids every other `backends.alphagym` module from importing `legacy_relay`.
- The lab-runner job reproduces the baseline results on the development seeds for relay v2, the composition validation programs, and T08 in both profiles. The comparison covers success, control counts, and receipts.
- The fault-matrix summary on cross-table matches the baseline.

#### RF7 — Drivers and transports (S)

1. **Rename and split.** Rename `rigo/agents/` to `rigo/drivers/`, keeping re-exports, and split `vision_policy.py`:

   | New module | Contents |
   | --- | --- |
   | `drivers/vlm/config.py` | `ModelConfig`, `QWEN_4B`, `QWEN_4B_REVISION`, `POLICY_INTERFACE`, the LoRA target lists, attention options |
   | `drivers/vlm/parsing.py` | `parse_response`, `split_thinking`, `prompt_opens_thinking`, `answer_for`, `format_sft_target` |
   | `drivers/vlm/prompt.py` | `RIGO_AGENT_INSTRUCTIONS` (from `local_vlm.py`), the body of `VisionPolicy.prompt`, `_history_record` |
   | `drivers/vlm/model.py` | `VisionPolicy` (acting and log probabilities), `eos_token_ids`, `primary_eos_token_id`, the decoding helpers |
   | `drivers/vlm/checkpoint.py` | `load_policy`, `adapter_dir`, `_configure_max_pixels`, `_enable_checkpointing`, and `policy_provenance` (from `learn/evaluation`) |
   | `drivers/external.py`, `drivers/baselines.py` | `agents/external.py`, `agents/baselines.py` |

2. **Transports.**
   - `transports/mcp/bridge.py` merges `SessionBridge` and `RigoBridge`, and makes `_result`, `_observation_payload`, and `_json_data` public.
   - `transports/mcp/stdio.py` holds `serve_stdio`. `transports/mcp/http.py` holds `make_http_server` and `attach_http`.
   - The v0.1 `agent/mcp.RigoMcpBridge` becomes a thin subclass of the merged bridge until RF10 deletes it.

**Check.** One MCP server implementation remains. The Python–MCP parity tests pass. Checkpoint identity is unchanged for every existing LoRA adapter.

#### RF8 — Console (M)

1. **Server.**
   - `console/server/` holds four modules, each returning its routes:
     - `security.py`: local access and the content security policy
     - `replay.py`
     - `live.py`
     - `configs.py`
   - `create_app` only assembles them and owns the server's startup and shutdown.
   - Route paths and JSON shapes do not change. A test snapshots the `/api/*` responses for a fixture bundle.
2. **Live-session state.**

   ```python
   class LiveState(StrEnum):
       STARTING = "starting"; RUNNING = "running"; PAUSED = "paused"
       AWAITING_APPROVAL = "awaiting_approval"; MANUAL = "manual"; STOPPING = "stopping"
       FINISHED = "finished"; FAILED = "failed"
   ```

   - A pure function, `LiveControl.apply(state, command) -> (state, effects)`, handles every command and is unit-tested without threads.
   - `LiveSession` carries out the effects: queue a call, resolve an approval, request a stop, inject a fault.
   - The evaluator-view toggle stays a separate flag, because it is independent of the state.
   - `snapshot()` keeps producing the fields the browser reads today.
3. **Frontend.**
   - Split `console.js` into ES modules, still without a build step:
     - `js/app.js`, `js/api.js`, and the generated `js/events.js`
     - `js/components/*.js`: `Pill`, `Panel`, `Verdicts`, `Receipt`, `CameraGrid`, `Curves`, `EventList`, `Approval`, `FaultControl`
     - `js/pages/`: `replay.js`, `runs.js`, `launch.js`, `manual.js`, `live.js`
   - `vendor/VERSIONS.json` records the name, version, source URL, and sha256 of each vendored file, and a test checks the hashes.

**Check.** The existing Playwright tests pass. A new Playwright test sends every command in every live state and checks that each one is accepted or rejected as the table says. The API snapshots are unchanged.

#### RF9 — Learn and eval (S)

1. **Flatten `learn/`.**

   | New module | From |
   | --- | --- |
   | `learn/dataset.py` | `learn/data/dataset.py`. The eight names that `preprocess.py` imports privately become public. |
   | `learn/demonstrations.py` | `learn/data/demonstrations.py` |
   | `learn/prepare.py` | `learn/data/preprocess.py` |
   | `learn/rollouts.py` | `learn/envs/rollouts.py` |
   | `learn/checkpoints.py` | `learn/training/checkpoints.py`, `learn/evaluation/checkpoints.with_checkpoint` |
   | `learn/sft.py`, `learn/grpo.py` | `learn/training/trainer.py`, split by stage |
   | `learn/sample_replay.py` | `learn/training/sample_replay.py` |
   | `learn/metrics.py` | `learn/logging/metrics.py`; `write_json_artifact` moves to `core.jsonio` |
   | `learn/report.py` | `learn/visualization/report.py` |

2. **Split `train_grpo`.** The 134-line `train_grpo` becomes `collect_group`, `group_advantages` (which exists), `update_policy`, and `commit_checkpoint`. The journal and resume order are unchanged.
3. **Break the `eval`–`learn` cycle.** `eval.protocol.episode_provenance` and `freeze_evaluation` take a `policy_identity` mapping. `app/` computes it with `drivers.vlm.checkpoint.policy_provenance`, so `eval` no longer imports `learn`.

**Check.** The SFT and GRPO resume tests, the tiny-model end-to-end test, and the checkpoint provenance snapshots are unchanged. `lint-imports` shows no edge between `eval` and `learn`.

#### RF10 — Retire the legacy surface (M)

1. **`alpha-agent agent`.**
   - Its subcommands run through `rigo.app`, using `from_legacy`:
     - `run` and `collect` go to `run_campaign`.
     - `serve-mcp` goes to the single MCP server.
     - `train` goes to `app/training`.
     - `report` moves from `agent/report.py` to `rigo/eval/reports.py`, because comparing campaign summaries is not specific to the legacy CLI.
   - These commands gain the verifier. That makes this a `feat:` change, with a one-time comparison against the v0.1 results on the development cases, saved under `docs/`.
2. **BEHAVIOR native evaluation.** Move `backends/behavior.evaluate_native` from `agent.loop.run_episode` to `EpisodeSession`, with the same kind of before-and-after comparison (open decision).
3. **Delete legacy code.**
   - Delete `agent/session.py`, `agent/loop.py`, `agent/mcp.py`, `agent/_dispatcher_v01.py`, and the eleven `sys.modules` modules.
   - Update the callers instead of keeping shims. `deploy/qz/mimo_v26_smoke.py` and `deploy/rigo/run_demo.py` import `agent.cli._config`, `agent.cli._manifest`, `agent.model.*`, `agent.training`, and `agent.baselines`.
   - One sibling repository uses a legacy path: `robot-sim-eval/robocasa/preflight.py` imports `alpha_agent.agent.robocasa`. Change it to `alpha_agent.rigo.backends.robocasa` before the shim is deleted.
   - The [MiMo runbook](qz-mimo-v26.md) launches GPU jobs with `alpha-agent agent collect` and `alpha-agent agent train`. Those commands keep their names and flags.
   - Search the sibling repositories once more just before deleting.
4. **Tests.**
   - Port `tests/test_agent_*.py`, and the legacy imports in `test_rigo_session.py`, `test_rigo_mcp.py`, and the other test files, to the new paths and to `FakeBackend`.
   - Arrange the tests in `tests/unit/`, `tests/integration/`, `tests/golden/`, `tests/browser/`, and `tests/sim/`.
   - Remove the old environment-variable conventions from `conftest.py`, and remove `EpisodeSession.from_options`.
5. **Scripts and documents.**
   - Move `deploy/rigo/test_libero_v1.py` and `test_training_pipeline.py` to `scripts/smoke_libero.py` and `scripts/smoke_training.py`.
   - Fix the five stale `learn/` links, then move [agent-training-refactor-plan.md](archive/agent-training-refactor-plan.md) and [training-free-harness-plan.md](archive/training-free-harness-plan.md) to `docs/archive/`, each with a status line.
   - Update the README and the runbook, and regenerate the measure table in this file.
   - Remove `core.compat` re-exports that have been in place for one round.

**Check.** `alpha_agent/agent/` holds only a `cli.py` that delegates to `rigo.app`. `pytest -W error::DeprecationWarning` passes. The link check passes. The measure table meets every target.

#### Where today's modules end up

| Today | After round 3 | Package |
| --- | --- | --- |
| `rigo/contracts/types.py`, `interfaces.py` | `contracts/types.py`, `backend.py`, `driver.py`, `config.py`, `events.py` | RF2, RF5 |
| `rigo/runtime/session.py` | `runtime/session/` | RF4 |
| `rigo/runtime/dispatcher.py` | `runtime/observation.py`, `runtime/grounding.py`; the v0.1 copy goes to `agent/_dispatcher_v01.py`, then is deleted | RF4, RF10 |
| `rigo/runtime/worker.py` | `runtime/worker/` | RF4 |
| `rigo/runtime/backend.py` | `runtime/backend.py`, `runtime/execution.py`, `runtime/decorator.py` | RF2, RF4 |
| `rigo/tools/profiles.py`, `registry.py` | `tools/definitions.py`, `tools/registry.py` | RF3 |
| `rigo/tools/reliability.py`, `providers/` | unchanged, using `core` helpers | RF1 |
| `rigo/verify/` | unchanged, plus validator caching | RF3 |
| `rigo/recording/artifacts.py`, parts of `bundle.py` | `core/jsonio.py`, `core/digest.py`, `core/provenance.py`, `core/clock.py` | RF1 |
| `rigo/recording/` (rest) | unchanged; `emit` takes an `EventKind` | RF2 |
| `rigo/backends/alphagym.py`, `composition.py`, `t08.py`, `alphagym_legacy.py` | `backends/alphagym/` | RF6 |
| `rigo/backends/transfer_identity.py` | `core/provenance.py` | RF1 |
| `rigo/backends/behavior.py`, `robocasa.py`, `libero.py` | unchanged; shared helpers go to `backends/common.py` | RF6 |
| `rigo/agents/vision_policy.py`, `local_vlm.py` | `drivers/vlm/` | RF7 |
| `rigo/agents/policy_factory.py` | `app/drivers.py` | RF5 |
| `rigo/agents/external.py`, `baselines.py` | `drivers/external.py`, `drivers/baselines.py` | RF7 |
| `rigo/agents/mcp_server.py`, `mcp_transport.py` | `transports/mcp/` | RF7 |
| `rigo/cli.py` | `app/` and `cli/` | RF5 |
| `rigo/console/app.py`, `live.py` | `console/server/`, `console/live.py` with `LiveControl` | RF8 |
| `rigo/console/static/console.js` | `console/static/js/` | RF8 |
| `rigo/learn/*/` | flat `learn/` modules | RF9 |
| `rigo/eval/` | unchanged, except that `protocol.py` takes a policy identity and `reports.py` is added | RF9, RF10 |
| `agent/cli.py` | a thin wrapper over `rigo.app` | RF10 |
| `agent/report.py` | `rigo/eval/reports.py` | RF10 |
| `agent/session.py`, `loop.py`, `mcp.py`, and the 14 compatibility modules | deleted | RF10 |
| `harness/` | unchanged location; imports only `rigo.app`, `rigo.contracts`, and `rigo.transports` | RF5 |
| `deploy/rigo/test_*.py` | `scripts/smoke_*.py` | RF10 |

#### Schedule

| Week | Work |
| --- | --- |
| 1 | Step 0, RF0, RF1 |
| 2 | RF2 |
| 3 | RF3; RF5 starts |
| 4 | RF4; RF5 finishes; the feature freeze ends |
| 5 | RF6, RF7, RF8, RF9 in parallel |
| 6 | RF10, the lab-runner qualification against `rigo-r2`, and buffer |

#### Risks

| Risk | Effect | Mitigation |
| --- | --- | --- |
| A digest changes (tool profile, config, case identity) | New runs no longer compare with old ones | `test_digests.py` and `test_configs.py`. A `refactor:` pull request cannot update digest snapshots. |
| Event order or payloads change | Console replay and data preparation misread new bundles | Event order is in the snapshot. The console tests also replay old fixture bundles. |
| A check thought redundant was not | A call that used to be rejected now runs | Golden scenarios, a test comparing override schemas with base schemas, and the simulator job before RF3 and RF4 merge |
| Simulator behavior drifts without a unit test noticing | Results stop matching round 2 | The lab-runner job is required for RF3, RF4, and RF6. It compares success, controls, and receipts per seed against `rigo-r2`. |
| Host and worker run from different trees | The worker fails at start or misreads messages | The versioned message tag. The host already sets `PYTHONPATH` to its own tree. |
| Refactor and feature branches conflict | Lost work and long rebases | The feature freeze until RF5, small pull requests, and `move:` commits merged quickly |
| The legacy CLI and the BEHAVIOR baseline gain the verifier | Baseline numbers shift | A separate `feat:` change with a recorded comparison (RF10) |
| Other repositories import removed paths | Their scripts break after RF10 | Search the sibling repositories before deleting, and keep the deprecation warnings for one full round |

## Round 2 revision plan

**Status.** Mostly implemented. See the [round 3 review](#review-of-the-current-code) for what exists and how its structure holds up.

### Review of the round 1 implementation

Codex implemented most of round 1 milestone M1, plus a LIBERO backend, a HIVE π provider, and Claude Code and Codex launchers. Its code is in `alpha_agent/rigo/`, and the commands and their use are in the [v1 runbook](rigo-v1-runbook.md). The review below is based on the code, the test suite (120 passed and 6 skipped with the MCP and training extras, excluding the two RLinf tests that need HIVE), and the runs saved under `outputs/`.

**What works.**

- The contracts follow [section 4](#4-unified-interfaces) closely ([`contracts/types.py`](../alpha_agent/rigo/contracts/types.py)). They cover effect classes, intent and expectation, preview and commit, layered receipts, and the ordered verdict chain. Proposals are bound to the observation, tool, and arguments.
- Every verifier layer fails closed: a layer that raises returns `deny` with `check_unavailable` ([`verify/pre.py`](../alpha_agent/rigo/runtime/verify/pre.py)).
- The session tracks the embodiment state machine, wall-clock and risk budgets, and a per-tool circuit breaker. It validates reliability cards, reads a managed ceiling from `RIGO_MANAGED_POLICY`, and digests the tool profile, embodiment, case, prompt, and reliability cards ([the verified session](../alpha_agent/rigo/runtime/session/__init__.py)).
- Evaluator data is kept apart. A fault adapter covers six fault kinds in four families, and an evaluator annex is written beside each trace ([`eval/`](../alpha_agent/rigo/eval)).
- On LIBERO, the Python and MCP drivers agree. The Object case reaches native success with the scripted driver, and the Spatial case records a zero-control workspace denial.
- The v0.1 `alpha-agent agent` commands still run.

**Gaps, in order of importance.**

1. **Nothing can be seen.** An episode is a gzipped JSON trace, an `arrays.npz` file of per-turn frames, and JSON results. Nothing records video while a skill runs, and there is no viewer or live view. For example, in the first unguided Codex run (`outputs/rigo-codex-20261129-173352`), Codex ended each case by reporting that the task was complete and that "the simulator verified the release". All four episode folders are empty, and the summary reports `missing_episode_evidence`. Finding that took reading the client's JSONL by hand.
2. **Only one of the three AlphaGym tasks runs.** Rigo runs only the cross-table relay. The composition programs and the Flexiv T08 rearrangement cannot be reached. The adapter is also pinned to AlphaGym `49a906c`, which is no longer on any branch of the local `alpha_gym` checkout. Current AlphaGym `main` was consolidated in `d0fc22a`. It no longer has `causal_dual_franka.motion.PoseMotionController` or `EpisodeBoundaryError`, both of which the adapter imports. Moving to `main` therefore means porting the adapter.
3. **The new metrics have no data.** The fault matrix (`outputs/rigo-v1-alphagym-faults-20261130-115532`) has 14 of 14 oracle successes. Attribution accuracy, expectation calibration, and gather-before-commit each count zero samples. Every decision is inferred, so the `execute` class also counts zero. The metrics are wired up, but no driver declares decisions or hypotheses, and no driver other than the oracle has run the matrix.
4. **The runtime has two layers.** The Rigo session wraps the v0.1 `Dispatcher` through `BoundBackend`, and each layer keeps its own request cache. Default postconditions are hard-coded in `session._defaults` rather than in `ToolSpec.postconditions`. One of those defaults is questionable: `gripper_set` below 0.06 m expects `in_contact`. The layout move in [section 6.1](#61-what-lives-in-this-repository) is not done, so `rigo` still imports `alpha_agent.agent` internals.
5. **Claims are not calibrated.** Perception claims carry `confidence: None`. Reliability cards are validated against a schema, but no card holds measured data yet.
6. **Logs are scattered.** There is no event stream with timestamps. Client streams and stderr sit beside the episodes, but nothing joins them to turns. Worker stderr goes to the parent process. The manifests pin dependency commits, but do not record dirty working trees.

**Assessment.** The contracts and the safety plumbing are sound, follow the design, and are well tested at unit level. The system is still headless. Nobody can confirm in a few minutes that a run behaved as intended, and the main simulator has diverged from the pin. Round 2 should stop adding contract surface. Instead, it should make Rigo visible and usable by hand on the three AlphaGym tasks, and make every run leave a complete record.

### Goals

1. **One console.** A single command opens a local web console. In it you can pick any of the three AlphaGym tasks (or LIBERO), start an episode with a chosen driver, watch every camera live, and step through calls with the verifier trail visible. You can also act as the agent yourself, or replay any recorded episode.
2. **Complete recordings.** Every episode, from the CLI, MCP, or the console, writes a self-describing bundle. A bundle holds:
   - synchronized video for each camera
   - a robot-state time series
   - a typed event log
   - the trace
   - the evaluator annex
   - the agent's raw input and output

   Any failure can be diagnosed from the bundle alone.
3. **Three AlphaGym tasks.** Cross-table block placement, the composition programs, and T08 run through Rigo on current AlphaGym `main`. Each has a scripted or oracle driver, Python and MCP parity, and recorded bundles.

These are out of scope for round 2: new contract fields beyond what the console needs, changes to GPU training, hardware, the layout migration, and a 3D scene editor.

### Rigo Console

| Use | What you do | What the console shows |
| --- | --- | --- |
| Check a tool or the verifier | Act as the agent. Pick a tool, fill in the form generated from its JSON Schema, and click an image to set a pixel or mask target. Preview, then commit. | The plan overlay, the verdict chain layer by layer, live video of the execution, and the receipt's predicate checks |
| Check an agent | Run the oracle, a local model, Codex, or Claude Code. Use step mode to approve, edit, or deny each proposed call, or let it run. | Every proposal with its verdicts before it runs, and the agent's message and reasoning stream |
| Find why it failed | Open a bundle and scrub the timeline. | Video synchronized with turns. For each turn: observation, call, verdicts, execution, verification, hypotheses, and the change in belief. Fault markers, plus an evaluator-truth overlay you can switch on and off. |
| Review a batch | Open a run directory. | Summary metrics, a per-case table filtered by fault, status, and verdict, and two runs of the same case side by side |

Live session layout:

```text
┌ Launch: backend ▸ task ▸ case ▸ faults ▸ driver ▸ mode ▸ budgets            [Start] [Copy CLI config] ┐
├──────────────────────────────┬───────────────────────────────────────┬─────────────────────────────────┤
│ Cameras (grid, click to zoom) │ Turn timeline                         │ State                           │
│  overlays: targets, masks,    │  #7 grasp(left, obs-6-target-0)       │  robot: ready / executing /     │
│  workspace bounds, planned    │   decision: execute  effect: contact  │         faulted / halted        │
│  waypoints, contact markers   │   schema ✓ fresh ✓ mode ✓ pre ✓       │  mode / ceiling                 │
│                               │   feasibility ✓ risk 0.12 (advisory)  │  budgets: calls, controls,      │
│  sim time ─────●──────────    │   exec: 212 controls, scale 1.0       │           wall, risk            │
│                               │   verify: held ✗ (0.93) → grounding?  │  belief objects, tool health    │
│                               │  #8 (awaiting approval) [✓] [✎] [✗]  │  proprioception plots           │
├──────────────────────────────┴───────────────────────────────────────┴─────────────────────────────────┤
│ [Pause after call] [Step] [Stop now] [Inject fault ▾] [Take over ▸ manual]   Manual: tool ▾ form · pick │
└────────────────────────────────────────────────────────────────────────────────────────────────────────┘
```

The console has five pages:

- **Launch.** Every console run shows the equivalent CLI config, so it can be reproduced headless.
- **Live session.**
- **Manual driver.** A tool palette colored by effect class, schema forms, a pixel and mask picker, and an editor for intent and expectation.
- **Replay.**
- **Runs.** A directory browser for runs, built on the AlphaGym dashboard's safe path handling.

```mermaid
flowchart LR
  ui["Browser: Rigo Console"] <-->|"HTTP, WebSocket (loopback, token)"| host["Console server: session host, event bus, bundle reader"]
  host --> session["EpisodeSession and verifier"]
  session <-->|"worker RPC"| worker["Backend worker: AlphaGym or LIBERO adapter, recorder"]
  worker -.->|"telemetry: progress, frames, stop flag"| host
  ext["Codex or Claude Code"] <-->|"MCP streamable HTTP per session"| host
  host --> bundle[("Episode bundle")]
  cli["Headless CLI runs"] --> bundle
  bundle --> host
```

**Design decisions.**

- **Server stack.** The server is a `alpha_agent/rigo/console/` package on Starlette and uvicorn, installed with a new `console` extra. WebSocket carries live events and commands, and HTTP range requests serve video.
- **Frontend.** The frontend is plain ES modules with vendored Preact and htm, plus uPlot for time series. It is shipped as package data, so `uv run --extra console alpha-agent rigo console` works without Node on cluster machines.
- **Session host.** The console server hosts sessions in-process. Each session gets its own backend worker and a driver thread.
- **Approvals.** Step mode uses the session's existing `approver` hook. The driver thread waits for the console's answer, and after a timeout the call is denied with `approval_timeout`. Console sessions declare a person as the approver when they start ([section 4.4](#44-verdict-composition)).
- **Pause and stop.** Pause takes effect between calls. Stop works during a skill. The worker gets a second socket pair that carries progress events and decimated JPEG frames to the host, and carries a stop flag back. The AlphaGym step listener checks that flag at every tick. A stop ends the call with an `aborted` receipt and stop reason `operator_stop`, then runs the declared stop behavior.
- **External agents.** For Codex and Claude Code, the console exposes an MCP streamable HTTP endpoint for each session, on loopback with a per-session token (planned in [section 4.10](#410-transport-bindings)). The launchers pass this URL in the client's MCP config. The client's JSONL or `stream-json` output is parsed live into `agent.*` events. In supervised mode the MCP call waits for approval. The client's tool timeout is raised to match, and the call is denied on timeout.
- **Headless runs.** CLI campaigns stay headless and write the same bundle. The console can follow a running campaign by tailing `events.jsonl`.
- **Same safety rules.** The manual driver goes through the same verifier. The console cannot raise the mode above the managed ceiling, and it does not offer raw joint jogging. Raw jogging would bypass the verifier, so it stays in the AlphaGym dashboard.
- **Blind approval.** Evaluator truth is shown only in an evaluator view, which can be switched on and off. Every approval records whether that view was on, so supervised results stay interpretable.
- **Local-only security.** The server binds to loopback, checks a random per-launch token and the `Host` header, and serves only configured roots without following symlinks (the AlphaGym `replay_server` pattern).
- **Relation to the AlphaGym dashboard.** That dashboard stays the simulator-level tool, for raw control and MP4 browsing. Rigo reuses its pattern for streaming video with range requests and its catalogue of the three tasks (`tools/replay_benchmarks.profiles`). Bundle videos are ordinary MP4 files, so its Recordings tab can open them.

### Recording and logging

A bundle (`rigo.bundle/v1`) extends the current run layout. Existing files keep their names.

```text
<run>/
  run.json                  command line, resolved config, Git state of Alpha Agent and every dependency
                            (commit, dirty-diff hash), host, Python environments, client versions, start and end
  protocol.json, summary.json                                              (exist)
  episodes/<index>/
    manifest.json           case, driver, mode, provenance digests, file index with sha256, complete: true|false
    events.jsonl            typed event stream; the source for the live console and replay
    trace.json.gz, arrays.npz, result.json, evaluator-annex.json           (exist)
    video/<camera>.mp4      continuous H.264 per camera at a fixed simulation-time rate
    video/index.json        frame → simulation step, simulation time, wall time, request ID
    state/robot.npz         joint positions, end-effector poses, gripper widths, contact flags, commanded targets,
                            supervisor events at control rate or decimated
    state/objects.npz       object poses (evaluator channel)
    agent/                  local model: prompt references, responses, tokens, latency;
                            external client: raw JSONL or stream-json and stderr
    worker.stderr.log
```

Each event (`rigo.event/v1`) has these fields:

- `seq` and the three clocks: `t_wall`, `t_mono`, and `sim_step`/`sim_time_s`
- `episode` and `request_id`
- `channel`: `public`, `evaluator`, or `operator`
- `kind` and `payload`

The kinds are:

| Area | Kinds |
| --- | --- |
| Session | `session.started`, `session.finished` |
| Observation and belief | `observation.captured`, `belief.updated` |
| Agent | `agent.requested`, `agent.responded`, `agent.message`, `agent.error` (with model, tokens, and latency) |
| Calls and verification | `call.received`, `verdict.layer`, `approval.requested`, `approval.resolved`, `proposal.created`, `proposal.expired` |
| Execution | `execution.started`, `execution.progress`, `execution.ended`, `state.changed` |
| Safety | `kernel.intervention`, `envelope.abort`, `tool.availability` |
| Evaluator channel | `fault.injected` |
| Operator | `operator.stop`, `operator.takeover`, `operator.note` |
| Infrastructure | `infra.error` (with a stack trace) |

Rules:

- An event is appended and flushed before the action it describes when possible.
- `manifest.json` is written at start and finalized at the end. A killed run therefore leaves a readable bundle explicitly marked `complete: false`.
- A test checks that nothing privileged reaches the public channel.
- The trace stays the training and report input, and is checked against the events.

Video is rendered in the worker by the step listener at a fixed simulation-time rate, 10 fps by default, pending a cost measurement. Recording has four levels:

- `turns`: the current per-turn frames. The default for training rollouts.
- `video`: the default for console and evaluation runs.
- `full`: video plus state at control rate.
- `off`

`resimulate` regenerates `full` from a `turns` bundle by replaying its calls from the same reset. It flags the bundle as nondeterministic if the receipts differ.

New commands:

- `alpha-agent rigo console [--runs DIR]`
- `alpha-agent rigo inspect BUNDLE`, which prints the outcome, a turn table, the verdict chains, failures, and missing files
- `alpha-agent rigo validate-bundle BUNDLE`, which checks the schema, checksums, completeness, and the alignment of events and video
- `alpha-agent rigo resimulate BUNDLE --record full`
- `alpha-agent rigo export BUNDLE --html`, which writes one self-contained HTML page for sharing an episode

Exporting to [Rerun](https://rerun.io) for 3D and time-series debugging is an option to evaluate. It is not on the main path.

### Three AlphaGym tasks

| Task | AlphaGym ID | Embodiment | Cases | Tools | Native success | Driver for acceptance |
| --- | --- | --- | --- | --- | --- | --- |
| Cross-table block placement (relay; handover as a stretch goal) | `object_centric.causal_dual_franka_v1` | Dual Franka Panda | Existing seeds × direction × nominal or fault | `focus_view`, `project_target`, `segment`, `ee_move`, `gripper_set`, `grasp`, `place` | Registered success predicate | Ported `RelayTeacher` |
| Composition programs | `causal_pybullet_dual_franka_composition_v1` | Dual Franka Panda | 258 frozen programs: train 132, validation 6, and five test splits of 24 (in-distribution, held-out composition, paraphrase, semantic macro, visual shift) | Same set; per-step targets for several objects and regions | A per-episode check in AlphaGym, to be confirmed or added there. Today the module exposes dataset validation. Rigo does not write its own scorer. | A teacher driven by the program plan |
| T08 rearrangement | `long_horizon.causal_dual_flexiv_t08_v1` | Dual Flexiv R1 + UMI3 | Seeds over the T08 scene. Objectives: plate in the open tray, bowl in the open bin, mug in the drawer, drawer closed, all objects above the table. | `grasp`, `place`, `open`, `close`, `ee_move`, `gripper_set`. In the `t08-planner` profile, also `plan_task` (PDDLStream and Fast Downward) and `plan_motion` (MPlib) as side-effect-free planners that feed preview. | T08 objective predicates | The TAMP executor |

Only the instruction text reaches the policy. Program structure, split membership, and symbolic goals go to the evaluator annex. T08 runs with and without the planner profile, which measures what the formal planner adds. Each task needs an embodiment card and per-tool postconditions in its adapter. T08 also needs PDDLStream, Fast Downward, and the inspected collision assets from the AlphaGym `flexiv-rearrangement` extra.

### Fixes taken into round 2

- Re-pin AlphaGym to `main` after its in-progress dashboard work (`tools/replay_benchmarks.py` and related files, uncommitted in the local checkout) is committed. Port the adapter to the registered task API, then re-run the M0 smoke on the new pin and record the differences from v0.1.
- Have the oracle and teacher drivers declare `intent.decision`, expectations, and hypotheses after failures, so the metrics in [section 5.7](#57-evaluation-metrics) get data.
- Move default postconditions into each adapter's `ToolSpec`, and correct the `gripper_set` default.
- Capture worker stderr for each episode. Always persist `result.json`, or an explicitly incomplete manifest, when a client exits without `finish`. Reproduce and fix the empty episode folders from the Nov 29 unguided Codex run.
- Defer the layout migration and the merge of the two request caches until the console is built on `rigo.contracts` and `rigo.runtime`.

### Work packages

| Work package | Size | Depends on | Acceptance |
| --- | --- | --- | --- |
| **WP0 — Re-pin and port cross-table** | M | AlphaGym dashboard work committed | The adapter runs on AlphaGym `main`. The oracle completes the four development smoke cases. Rigo tests pass. The differences from the v0.1 results are recorded. |
| **WP1 — Event log and bundles** | M | WP0 | Every CLI and MCP run writes a bundle that passes `validate-bundle`. Killing a client or a worker at any point leaves a readable bundle marked `complete: false`. Video frames match turn boundaries to within one frame, checked against simulation steps. A test confirms that no evaluator-channel content appears in public events. |
| **WP2 — Console replay** | M | WP1 | The console opens every existing run: v0.1 runs without video, and v1 and round 2 bundles in full. A Playwright test loads a fixture bundle and scrubs it. The Nov 29 empty-episode case can be diagnosed from the console. |
| **WP3 — Console live and manual driver** | L | WP2 | On cross-table, a person completes the task with the manual driver through the verifier. Step mode approves, edits, and denies oracle proposals. Stopping during a skill aborts within a bounded number of control ticks, with an `aborted` receipt and a known state. |
| **WP4 — Composition in Rigo** | M | WP1 | AlphaGym exposes a per-episode success check. The teacher succeeds on the validation programs, and the result is reported per program. Python and MCP agree on one program. Bundles validate. |
| **WP5 — T08 in Rigo** | L | WP1 | The TAMP executor succeeds on development seeds in both profiles. The planner tools return candidates with zero native controls. Bundles validate. |
| **WP6 — External agents in the console** | M | WP3 | Codex and Claude Code each run one case per task family from the console over MCP HTTP. The runs are visible live, and the client streams are joined to turns. |
| **WP7 — Faults in the console and populated metrics** | S | WP3, WP4 | Faults can be injected from the console. The fault matrix runs on cross-table and composition with an oracle and one non-oracle driver. Decision, attribution, and calibration metrics count nonzero samples. |

The order is WP0, WP1, WP2, WP3, then WP4 and WP5 in parallel, then WP6 and WP7. The bundle format comes first so the console reads only one format. Replay comes before live because it is simpler and is useful on existing runs immediately.

**Round 2 is done when this sequence works from a clean checkout:**

1. Run `alpha-agent rigo console`.
2. Watch the oracle complete cross-table.
3. Drive one composition program by hand.
4. Run T08 with the planner profile.
5. Run Codex in step mode on the forced-miss cross-table case.
6. Open each resulting bundle in replay.

Every bundle must pass `validate-bundle`.

### Open decisions for round 2

- **Frontend stack.** No-build Preact and htm is the recommendation, because it needs no Node toolchain on cluster machines. React with Vite is the alternative if the UI outgrows it.
- **Rerun.** Recommendation: an optional export only. Adopt it as a primary viewer only if 2D camera views with overlays prove insufficient.
- **Video cost.** The PyBullet DIRECT renderer is CPU-bound. Measure the cost per frame before fixing the default rate. On Linux workers, consider the EGL renderer plugin.
- **Cross-table strategies.** Whether aerial handover needs its own `handover` skill or should stay a composition of `ee_move` and `gripper_set`.
- **Composition splits.** Keep AlphaGym's split names, use `validation` for development and the five `test_*` splits for final evaluation, and keep `train` for collection.

## 1. What Rigo takes from Claude Code

The core of Claude Code is closed source. This summary is based on its published plugin and engine API declarations ([`claude-code.d.ts`](../../claude-code/mods/types/claude-code.d.ts)), its settings and hook examples ([strict settings](../../claude-code/examples/settings/settings-strict.json), [sandbox settings](../../claude-code/examples/settings/settings-bash-sandbox.json), [PreToolUse hook](../../claude-code/examples/hooks/bash_command_validator_example.py)), the [plugin layout](../../claude-code/plugins/README.md), and the [public documentation](https://code.claude.com/docs/en/overview).

### 1.1 Structure

| Part | How Claude Code does it |
| --- | --- |
| Agent loop | One loop per session. A turn has one or more steps (`turn.start`, then `turn.step` repeated, then `turn.complete`). Each step is one model request, which returns text and an ordered list of tool calls. The engine runs the calls and appends their results to the conversation. The turn ends when a step requests no tools, or on `turn.abort`. Orchestration stays thin and the model does the planning. |
| Tools | Every tool has a JSON Schema and a description (`tool.list`, `tool.describe`). Built-in tools read, edit, run shell commands, search, fetch, delegate, and ask the user. MCP tools appear as `mcp__server__tool`. Each tool says whether a given input is read-only. A tool error goes back to the model as a result, so the session continues. |
| Permission pipeline | Each call passes a middleware chain `($, e, next)`: `tool.call` (inspect or rewrite), classic `PreToolUse` hooks, `tool.check` (settings rules such as `Bash(git push:*)`, the mode, and the tool's own check give allow, ask, or deny), `tool.judge` (auto mode's classifier), a human approver if one is available, `tool.run`, then `PostToolUse`. |
| Monotone authority | Managed settings set a ceiling that personal rules and plugins cannot exceed. For some tools and modes, hooks can only add restrictions. Who answers an ask (host, person, or nobody) is fixed before any hook runs. The engine treats a tool's `isReadOnly` as a claim, and a careful hook treats a missing value as a write. |
| Modes | Default asks for actions with effects. `acceptEdits` allows file edits. Plan mode allows only reads until a plan is approved. Auto mode uses a classifier. Bypass mode can be disabled by managed policy. |
| Sandbox | OS-level filesystem and network isolation applies below the permission layer, whatever the model decides. |
| Context | `CLAUDE.md` holds project memory. Skills stay short until they are needed (progressive disclosure). `session.compact` summarizes long transcripts. Subagents (`agent.call`) run their own loops and transcripts and return condensed results. |
| Planning and progress | Task lists, plan mode, and explicit questions to the user. |
| Reversibility | File checkpoints and rewind, git, and worktree isolation (`vcs.isolate`) make trial and error cheap. |
| Verification | The agent runs tests and builds and reads their output. That feedback is deterministic, cheap, and repeatable. |
| Interruption | An abort signal reaches running tools. A call that is still held when the turn aborts does not run and is recorded as interrupted. |
| Extension and surfaces | MCP servers, hooks, plugins, skills, and commands. The same engine runs interactively, headless (`-p`, `stream-json`), and through the Agent SDK, with uniform transcripts. |

### 1.2 Design principles

1. **Simple loop, capable model.** The harness provides tools, context, and guardrails, with no fixed workflow graph. Reasoning stays with the model.
2. **One choke point for effects.** The only way to affect the world is a tool call, and every tool call passes the same policy chain.
3. **Defense in depth with monotone tightening.** Rules, hooks, a classifier, a human, and an OS sandbox are independent layers. Lower-trust layers can only tighten what higher-trust ones allow.
4. **Self-reported risk is a hint.** Tools declare read-only status, and the harness does not treat that as proof.
5. **Context is a budget.** Progressive disclosure, compaction, and subagents keep the model's working set small.
6. **Act, observe, verify.** Real execution feedback drives repair, and errors come back as observations.
7. **Autonomy scales with undo.** Checkpoints, git, and worktrees make broad autonomy acceptable.
8. **Humans decide at defined points.** Questions and plan approval are part of the protocol, and each mode sets when they happen.
9. **One loop on every surface.** The same transcript format from interactive, headless, and SDK runs makes evaluation and training possible.

## 2. Where physical agents differ

| Claude Code assumption | Physical reality | Rigo requirement |
| --- | --- | --- |
| Effects can be undone (git, checkpoints). | Drops, spills, collisions, and broken objects are permanent, and the world changes without the agent. | Predict before acting, commit in stages, recover forward, and grant autonomy by effect class. |
| A tool call is short and atomic. | An action is a continuous process at 100–1000 Hz, while the model decides at about 0.1–1 Hz. It cannot be paused safely at an arbitrary point. | Two rates. The model chooses skills and a control-rate kernel enforces limits. Every action declares its abort conditions and stop behavior before it starts. |
| Feedback is exact (test output). | Observations are partial, noisy, and delayed, and outcomes are stochastic. | Outcomes are reported as layered evidence with confidence. "Inconclusive" is a valid verdict, and causes are hypotheses. |
| Tools are deterministic programs. | Perception models make mistakes, VLAs produce out-of-distribution actions, and planners return infeasible plans. | Tool outputs are claims with provenance and calibrated confidence. Learned actuators run inside an envelope, and anything that authorizes motion needs an independent check. |
| Reads are safe. | Looking can move the robot (head, torso, base). | The embodiment determines effect class, not the tool's purpose. |
| Retries are free. | A retry costs time and wear and acts on a changed state. | Request IDs stay idempotent. A retry is a new decision made under the updated belief. |
| A person can approve quickly. | A robot waiting mid-motion can be unsafe, and people cannot read trajectories quickly. | Approvals happen only in safe states, with a preview. Shadow mode comes before supervised mode. |
| The sandbox is an OS feature. | Physical containment means workspace, speed, and force limits, compliance, a watchdog, and an emergency stop. | A safety kernel below all agent software, validated on its own. |
| Guards that fail are skipped (`.catch` must add the deny). | A skipped check can become a collision. | Every check fails closed by default. |

### 2.1 Irreversible actions

Code can be debugged over many rounds because every attempt can be undone. A robot has no rewind, so Rigo moves the effort to the moment before commitment.

- **Effect classes.** Each tool declares a default class: `none`, `sense_motion`, `free_motion`, `contact`, or `irreversible`. The verifier can raise the class based on state. For example, opening a gripper while it holds an object above the table counts as a release. Neither the agent nor the tool can lower the class.
- **Predict, then commit.** Calls in the `contact` and `irreversible` classes state an expectation and pass feasibility and risk checks before they run. Planned motions can be previewed first. A preview returns a plan, the predicted effects, and the verdict, without moving the robot. A commit then executes that proposal.
- **Commit in stages.** Contact skills are split into phases (approach, pre-contact, contact, lift or release). Each phase has abort conditions. The irreversible step is the last one and runs only after a fresh check. A probe action, such as a small test lift, can collect evidence cheaply before that step.
- **Recover forward.** Each effectful tool declares its recovery: retract, open the gripper, return to a safe pose, or place the object back. After a fault, the robot returns to a known safe state before the agent gets control again. An unknown outcome halts the robot.
- **Autonomy by mode.** Each autonomy mode sets which effect classes may run without approval ([section 5.1](#51-autonomy-modes-and-managed-ceilings)).
- **Simulator snapshots are a training tool only.** The simulator can save and restore state to branch same-reset GRPO groups and counterfactual labels. Policies and deployed verifiers never depend on it.

### 2.2 Noisy, ambiguous feedback

A single noisy reading can suggest the wrong cause. For example, a grasp reported as missed might be a perception error, a grounding error, a controller tracking error, or a slip. If the agent retries on the wrong hypothesis, the episode drifts.

- **Layered outcomes.** A receipt separates four layers: what was commanded, what the controller executed (scaling, clipping, early stop, interventions), what effect was observed, and the verification verdict. Many failures can be traced to one layer.
- **Evidence with provenance.** Every observation and claim carries its source, timestamp, model version, and confidence. Data from earlier observation revisions is marked stale (as in v0.1).
- **Postconditions with inconclusive results.** The post-verifier checks each expected predicate against public sensors and returns met, violated, or inconclusive. Checks wait for the scene to settle and combine several signals before deciding. For example, grasp success uses gripper width, contact or force, and vision together.
- **Diagnosis as ranked hypotheses.** A failed or inconclusive check returns ranked cause codes: `grounding`, `perception`, `execution`, `physics`, `precondition`, or `unknown`. The agent should choose the next action that best tells the hypotheses apart (gather evidence) rather than retry blindly.
- **Belief instead of overwrite.** Tool claims and observations update a belief store with uncertainty. A new reading never silently replaces the previous estimate.
- **Labeled causes for training.** In simulation, the evaluator knows which fault it injected and the true state. That gives labels for cause attribution and for the correct decision. The labels stay in evaluator artifacts.

### 2.3 Unreliable tools

- **Tool outputs are claims.** A perception or planning result includes calibrated confidence and physical plausibility checks: depth in range, an object supported by a surface, a pose inside the workspace, a plausible mask area.
- **Reliability cards.** Each tool version has measured success and error rates for each condition, known failure modes, latency, and confidence calibration. These come from qualification runs in simulation and on hardware. The agent reads a summary, and the verifier uses the numbers as priors.
- **Independence.** A tool that proposes an action never decides alone whether that action is safe. The verifier uses separate inputs: independent geometry, a second view, the kernel's force limits.
- **Envelopes for learned actuators.** π, Noe, and other VLAs run with a bounded duration and control count, workspace and speed limits, force thresholds, and a progress monitor. If the envelope is violated, the actuator stops and the receipt reports why.
- **Candidates.** Planners, grasp samplers, and detectors return several ranked candidates. Switching candidate is a cheap response when a predicted outcome is unacceptable.
- **Circuit breaker.** Repeated anomalies in one episode mark a tool as degraded, and the agent is told. Further anomalies remove it from the resolved profile for the rest of the episode. Both events are recorded.

### 2.4 Design rules

1. **One choke point, failing closed.** Every effect passes the session dispatcher and the verifier pipeline. A check that errors, times out, or lacks the data it needs denies the call.
2. **Effect class determines authority.** The tool declares a class, state can raise it, and nothing lowers it.
3. **Predict, then commit.** Contact and irreversible calls carry an expectation and pass feasibility and risk checks first.
4. **Recover forward.** Every effectful tool declares abort conditions and a recovery. After a fault the robot reaches a safe state first. An unknown outcome halts.
5. **Outcomes are layered evidence.** Receipts report commanded, executed, observed, and verified layers with confidence, and inconclusive is a valid verdict.
6. **Tool outputs are claims.** Claims carry calibrated confidence and plausibility checks. Anything that authorizes motion is checked independently, and learned actuators run in envelopes.
7. **Two rates.** The model decides at skill boundaries and the kernel enforces at control rate. Model latency never sits inside a control loop. A motion lease expires when supervision stops.
8. **The mode sets autonomy, under a managed ceiling.** The same agent runs in simulation, shadow, and supervised hardware modes. A lab-level policy fixes the most permissive mode for each embodiment.
9. **Privileged truth stays with the evaluator.** It is used for scoring, fault labels, and attribution labels. Policies and deployment verifiers never see it.
10. **One trace and versioned contracts.** Evaluation, training, and debugging read the same trace. Contract and profile digests keep the training and evaluation interfaces identical.
11. **A free-form agent loop and an explicit robot state machine.** The harness limits what the robot does, not how the model reasons ([section 5.2](#52-embodiment-state-machine)).

## 3. Architecture

The slide's framework maps to these layers. The policy (策略) combines the agent, the tool-call interface, and the tools. The verifier (验证器) checks each action, the environment (环境) supplies training and evaluation, and feedback (反馈) closes the learning loop.

```mermaid
flowchart TB
  task["Task and operator"] --> agent
  subgraph policy["Policy"]
    agent["Agent driver: local VLM, Codex, Claude Code, scripted"]
    rt["Rigo runtime: session, context, budgets, mode, belief, trace"]
    tools["Tool providers: perception, active observation, geometry, primitives, navigation, π and Noe, formal and motion planners"]
    agent -->|ToolCall| rt
    rt -->|Receipt| agent
    rt <-->|Provider API| tools
  end
  subgraph verifier["Verifier"]
    pre["Pre-action: schema, freshness, mode, feasibility, risk, approval"]
    mon["In-action envelope: workspace, speed, force, progress, lease"]
    post["Post-action: expectation check and diagnosis"]
  end
  rt --> pre
  pre --> backend["Embodiment backend: AlphaGym, RoboCasa, BEHAVIOR, LIBERO, ROS 2 robot"]
  mon -.-> backend
  backend --> post
  post --> rt
  env["Environment and evaluator: cases, fault schedules, native score, privileged labels"] --- backend
  rt --> trace[("Trace store")]
  trace --> learn["Learning: SFT, GRPO, RLinf, PEAR"]
  learn --> agent
```

One effectful call proceeds as follows.

```mermaid
sequenceDiagram
  participant A as Agent
  participant S as Session
  participant V as Verifier
  participant T as Tool provider
  participant B as Backend and kernel
  A->>S: ToolCall(request_id, observation_id, tool, args, intent)
  S->>V: pre_check(call, belief, mode)
  V-->>S: allow, modify, ask, needs_evidence, or deny
  S->>T: execute(args, envelope)
  T->>B: bounded, leased native commands
  B-->>T: execution report (scaled, stopped, interventions)
  S->>B: observe()
  S->>V: post_verify(expectation, before, after)
  V-->>S: met, violated, or inconclusive, with diagnosis
  S-->>A: Receipt and new observation ID
```

| Slide block | Current state (已有) | Next step (NEXT) | Rigo component | Milestone |
| --- | --- | --- | --- | --- |
| System 2 reasoning base (推理基座) | An agent composes skills, but depends on prompting and reasons slowly. | Train an efficient reasoning base. | `agents/local_vlm`, `learn/` | M3 |
| Tool-call interface (接口) | Subtasks and completion conditions, and explorations of high- and low-level interfaces. | A learnable, general embodied reasoning interface. | `contracts/` (ToolCall, Receipt, expectation, decision) | M1 |
| Tools (工具) | Grasping and whole-body skills, each called differently, which do not suit open, complex scenes. | A trainable tool library. | `tools/` registry, providers, reliability cards | M2 |
| Verifier (验证器) | A world action model predicts outcomes, and force control serves as a fallback. | A whole-body compliant safety layer. | `verify/` pipeline and kernel interface | M1–M4 |
| Feedback (反馈) | The policy updates after execution without training. | Online SFT and RL of the reasoning base. | trace and `learn/` | M3 |
| Environment (环境) | Programmatic, large-scale simulated assets, environment generation, and task definition. | Move from proxy task benchmarks to large-scale real-scene benchmarks. | `eval/` cases, fault schedules, benchmark ladder | M1–M4 |

**Training target.** Across heterogeneous skills (Noe, π, primitive skills, navigation), the reasoning base learns to check before acting and to pick one of four decisions after every receipt:

| Decision | When | Typical next call |
| --- | --- | --- |
| `execute` (继续执行) | Checks passed and the expectation is plausible. | Commit the planned action or proceed to the next subtask. |
| `gather` (补充证据) | A key condition or risk is unknown, the verifier returned `needs_evidence`, or the outcome is inconclusive. | Active observation, a second view, segmentation, or a probe action. |
| `switch` (更换候选) | The predicted outcome is unacceptable, or the verifier denied the call. | Another candidate, tool, parameter set, or arm. |
| `recover` (执行后恢复) | The outcome contradicts the expectation. | Reach a safe state, run a recovery skill, update the belief, re-plan. |

Two further endings exist: `finish` claims task completion and `escalate` asks a person or ends at a safe state. Each call declares its decision. When an external agent omits it, the evaluator infers the decision from the effect class and history and marks it as inferred.

### 3.1 Agent layer

| Driver | Loop owner | Interface | Status |
| --- | --- | --- | --- |
| Local VLM (pinned Qwen3.5-4B and MiMo-V2.6, LoRA SFT and GRPO) | Rigo | In process, `AgentDriver.act` | in use as `VisionPolicy` |
| Codex CLI | Codex | MCP stdio, approvals limited to the Rigo server, read-only sandbox | in use |
| Claude Code | Claude Code | MCP stdio, headless `-p` with `stream-json`, only `mcp__rigo__*` tools allowed, built-in file and shell tools disallowed | implemented |
| API VLMs (frozen baselines) | Rigo | `AgentDriver` via [llmutils](../../llmutils) | evaluate |
| Scripted, oracle, and hold policies | Rigo | `AgentDriver` | in use |

The verifier and the kernel sit below every driver, so safety does not depend on the agent. External agents own their own loop, while Rigo owns the session, the budgets, the verifier, and the trace. Every driver produces the same trace.

### 3.2 Runtime (harness)

The `EpisodeSession` owns one reset, the command stream, budgets (calls, native controls, risk, wall-clock), the autonomy mode, the belief, and the terminal result. The dispatcher resolves the tool profile, validates calls, resolves observation-scoped references, runs the verifier chain, and records each turn. The context builder assembles what the agent sees: the instruction, the embodiment card, tool cards, current images, a belief summary, the last receipt, and the remaining budgets. The worker runtime isolates simulators and providers in their own Python environments (in use).

### 3.3 Tools

| Group | Tools | Provider | Status |
| --- | --- | --- | --- |
| Observation and active observation | `focus_view`, `turn_head`, `observe_region`, `probe` | host, backend | `focus_view` and `turn_head` in use; the rest planned |
| Perception | `segment`, `detect`, `track` | SAM3, grounding models from [Arobot](../../alpha_robot), [dynamic_scene_graph](../../dynamic_scene_graph) | `segment` in use; the rest planned |
| Geometry | `project_target`, `estimate_pose`, `free_space` | host | `project_target` in use |
| Motion primitives | `ee_move`, `gripper_set`, `base_move`, `torso_move` | backend | in use (by simulator capability) |
| Manipulation skills | `grasp`, `place`, `push`, `open`, `close`, whole-body pick | AlphaGym, RoboCasa, BEHAVIOR, [grasp_anywhere](../../grasp_anywhere) | AlphaGym and RoboCasa in use; whole-body planned |
| Navigation | `navigate_to`, `look_at` | [Visibility-Aware Mobile Grasping](../../planning/Visibility-Awared-Mobile-Grasping), BEHAVIOR base | planned |
| Learned actuators | `vla_act` (π0.5, RLDX, Noe) | [HIVE](../../alpha_policy), RPent RLDX, Noe | RLDX in use; π implemented; Noe planned |
| Planners | `plan_motion`, `plan_task` | [Autolife-Planning](../../planning/Autolife-Planning) (VAMP, TRAC-IK, Pink, TOTG), cuRobo, PDDLStream and Fast Downward, [Sym-Ex](../../agentic-on-liberopro) | planned |

Planners and samplers are side-effect free and return candidates. They run in the `none` effect class and feed preview and commit.

### 3.4 Verifier

The verifier has three tiers, matching the slide's risk prediction (风险预测), compliance control (柔顺控制), and feasibility (可行性).

| Tier | Rate | Checks | Status |
| --- | --- | --- | --- |
| Pre-action | Per call, up to about 1 s | Schema and bounds, observation freshness, budgets, mode × effect class, preconditions, feasibility (IK, reachability, collision), risk prediction, human approval | Ordered fail-closed chain, modes, preconditions, preview and commit implemented; native feasibility planners and a gating risk predictor planned |
| In-action | Control rate in the backend or controller | Workspace, speed, and force envelope, contact detection, progress and timeout, compliance (admittance or impedance), lease | AlphaGym native supervisor (scaling, clipping, rejection) in use; envelope contract planned |
| Post-action | Per call | Expectation predicates, multi-signal confirmation, settle time, diagnosis hypotheses, belief update | Predicates, hypotheses, and minimal belief implemented; calibration planned |

A risk predictor starts advisory. This is the shadow hook in v0.1. It can gate calls only after it is calibrated on held-out, fault-labeled cases against frozen promotion criteria. A predictor that clones the simulator state uses privileged truth. It serves as an upper bound for the risk tier and is never used in a policy comparison. The deployable predictor is the lab's world action model (世界动作模型) or a digital twin built from the public belief.

### 3.5 Embodiment backends and the safety kernel

A backend implements the contract in [section 4.5](#45-backend). Simulator backends (AlphaGym, RoboCasa, BEHAVIOR, LIBERO) run in worker processes. The hardware backend maps the same contract onto ROS 2 actions (goal, feedback, result, cancel) and `ros2_control`. The safety kernel sits below the backend and is validated on its own: controller-side compliance, a watchdog, the lease, stop behaviors, an emergency stop, and verified frame and gripper mappings. No agent software can loosen it.

### 3.6 Environment and evaluator

The evaluator owns the case population, resets, fault schedules, the native score, privileged state, and labels. It writes these to evaluator artifacts and never into the policy view. Benchmarks are run in a fixed order: AlphaGym proxy tasks with matched nominal and fault cases, then a multi-fault AlphaGym matrix, then RoboCasa365 and BEHAVIOR-1K transfer, then real-scene evaluation.

### 3.7 Feedback and learning plane

Training-free feedback exists today: the next decision sees the receipt. The learning plane adds replay-verified demonstrations with recovery branches, decision labels from fault-injected cases, and same-reset GRPO groups. Native task success is the reward. Safety interventions and irreversible errors are tracked as constraints and filters, not as shaped bonuses. That keeps the agent from learning to game the verifier. The in-repository trainer (LoRA SFT, GRPO) is in use. RLinf and PEAR are scale-out options that consume the trace contract.

## 4. Unified interfaces

All contracts are versioned under `rigo.contract/v1`. The resolved tool profile, the contract version, and the prompt template are digested into every run manifest. A change to any of them is a new training and evaluation interface (接口联合训练). All tools share one grammar for calls and receipts, so a decision learned on one skill can transfer to others.

### 4.1 Effect classes and tool specs

| Effect | Meaning | Examples |
| --- | --- | --- |
| `none` | No actuation | `segment`, `project_target`, `plan_motion`, preview |
| `sense_motion` | Moves only sensor degrees of freedom | `turn_head`, wrist-camera sweep |
| `free_motion` | Moves the robot without intended contact | `ee_move`, `base_move`, opening an empty gripper |
| `contact` | Intended contact that can usually be undone | `grasp`, `push`, `open`, placing at low height |
| `irreversible` | Hard to undo or high consequence | Releasing at height, pouring, large forces, motion near people |

```python
@dataclass(frozen=True)
class ToolSpec:
    name: str
    version: int
    description: str
    parameters: dict              # JSON Schema shared by the local planner and MCP (as in v0.1)
    returns: dict                 # JSON Schema of evidence and claims
    group: str                    # observation | perception | geometry | motion | manipulation | navigation | learned | planning
    effect: str                   # default class; state may raise it, never lower it
    provider: str | None          # key of a pinned provider identity
    requires: frozenset[str]      # native capabilities and providers
    preconditions: tuple[str, ...]   # predicate templates checked before commit
    postconditions: tuple[str, ...]  # default expectation when the call gives none
    envelope: dict                # default max_controls, max_duration_s, max_speed_mps, max_force_n
    recovery: str | None          # recovery tool or safe-pose routine after an abort
    reliability: str | None       # reliability card ID
```

The predicate vocabulary starts small and grows with tests: `held(arm, ref)`, `released(arm)`, `at(ref, region, tol_m)`, `ee_at(arm, pose, tol)`, `visible(ref, camera)`, `in_contact(arm)`, `gripper_open(arm)`, and `supported(ref)`.

### 4.2 Call envelope

The same envelope is used in Python and over MCP. The fields from v0.1 (`request_id`, `observation_id`, `args`) are unchanged.

```json
{
  "request_id": "r-17",
  "observation_id": "obs-4",
  "tool": "grasp",
  "args": {"arm": "left", "target": "obs-4-target-0"},
  "intent": {
    "decision": "execute",
    "expectation": [{"predicate": "held", "args": {"arm": "left", "ref": "obs-4-target-0"}}],
    "note": "block centred in the overhead view; the depth patch is valid"
  },
  "phase": "commit"
}
```

`phase` is `preview` or `commit`, and defaults to `commit`. A preview runs the pre-action tier and the planner and returns a `proposal_id`, the plan, predicted effects, and the verdict, with zero native controls. A commit can name a `proposal_id`. Proposals expire on a new observation revision, as target references do in v0.1.

### 4.3 Receipt

```json
{
  "request_id": "r-17",
  "status": "ok",
  "verdicts": [
    {"layer": "schema", "decision": "allow"},
    {"layer": "mode", "decision": "allow", "effect": "contact"},
    {"layer": "feasibility", "decision": "allow"},
    {"layer": "risk", "decision": "allow", "risk": 0.12, "advisory": true}
  ],
  "execution": {"controls": 212, "duration_s": 3.5, "stop": "completed", "scale": 1.0, "interventions": []},
  "verification": {
    "verdict": "violated",
    "checks": [{"predicate": "held", "result": "violated", "confidence": 0.93,
                "evidence": ["gripper_width_m=0.001", "no_bilateral_contact"]}],
    "hypotheses": ["grounding", "physics", "unknown"]
  },
  "claims": [],
  "observation_id": "obs-5",
  "state": "ready",
  "budgets": {"controls": 1188, "calls": 51}
}
```

`status` describes execution only. It is one of `ok`, `failed` (native failure), `rejected` (not executed, zero controls), `aborted` (stopped by the envelope, the kernel, or a cancel, with a known state), and `unknown`. An `unknown` outcome halts the robot; v0.1's `interrupted` with `execution_outcome_unknown` maps to it. The task-level result is reported separately in `verification`, so `ok` with a `violated` verdict is a normal outcome. Perception tools return `claims`, each with a value, confidence, plausibility checks, and provenance. Reason codes are public and must not leak privileged information, such as hidden collider names (as in v0.1).

### 4.4 Verdict composition

```python
class Verifier(Protocol):
    def check(self, call, belief, embodiment, mode) -> Verdict: ...
class Verdict:
    decision: Literal["allow", "modify", "ask", "needs_evidence", "deny"]
    layer: str
    reason: str                 # public code
    missing: tuple[str, ...]    # for needs_evidence, e.g. ("target_pose_uncertain",)
    modified: dict | None       # for modify, e.g. scaled speed or force
    advisory: bool = False
```

Layers run in a fixed order: schema, freshness and budgets, mode × effect class, preconditions, feasibility, risk, then approval. Combined decisions take the strictest: `deny` > `needs_evidence` > `ask` > `modify` > `allow`. Advisory layers are recorded and do not decide. A layer that errors returns `deny` with `check_unavailable`. A human resolves only `ask`, and cannot override the kernel. As with Claude Code's `approver`, who can answer is fixed when the session starts. If no approver is available, such as in a headless simulator run, `ask` becomes `deny` with `approval_unavailable`.

### 4.5 Backend

```python
class Backend(Protocol):
    identity: dict                    # pinned code, assets, robot description
    capabilities: frozenset[str]      # native tools
    embodiment: EmbodimentSpec        # arms, frames, cameras, limits, safe poses, recovery routines
    def reset(self, case) -> RawObservation          # simulator; hardware uses begin(task) from the current state
    def observe(self) -> RawObservation              # timestamped sensors, proprioception, robot state
    def execute(self, name, args, *, max_controls, envelope, lease) -> ExecutionReport
    def stop(self, mode: Literal["hold", "retract", "safe_pose", "estop"]) -> ExecutionReport
    def score(self) -> NativeScore                   # evaluator only
    def snapshot(self) -> bytes; def restore(self, blob) -> None   # simulator only; evaluator and trainer only
    def close(self) -> None
```

This extends v0.1's `reset`, `observe`, `execute`, `score`, and `close` with `embodiment`, `stop`, the envelope and lease, and evaluator-only snapshots.

### 4.6 Agent driver

```python
class AgentDriver(Protocol):
    def reset(self, seed: int, task_card: dict) -> None
    def act(self, context: AgentContext) -> tuple[ToolCall | Finish | Escalate, Sample | None]
```

`AgentContext` contains the instruction, the embodiment card, tool cards, the public observation, the belief summary, the compacted history, the last receipt, the remaining budgets, and the mode. `Sample` is the trainable record: ordered images, processor outputs, prompt and response token IDs, and log probabilities (in use). External agents get the same context through MCP `observe` and receipts.

### 4.7 Belief

```python
class Belief:
    revision: int
    objects: list[ObjectHypothesis]  # id, label, pose, covariance, existence probability, last_seen, sources
    relations: list[Relation]        # on, in, held_by, with confidence
    robot: dict                      # measured end-effector poses, gripper widths, held references
    def update(self, item: Observation | Claim | Receipt) -> None   # records provenance
    def summary(self, token_budget: int) -> str
```

The belief is built only from public observations and tool claims. Version 1 tracks grounded targets, masks, and held states with confidence. Version 2 adapts dynamic_scene_graph's tracker (Bernoulli EKF existence, relations) and Arobot's scene beliefs.

### 4.8 Cases and fault schedules

```json
{"id": "relay-1005-left_to_right-grasp_slip", "suite": "alphagym", "seed": 1005, "task_id": "left_to_right",
 "split": "train", "budgets": {"calls": 64, "controls": 1600},
 "faults": [{"kind": "grasp_slip", "trigger": {"tool": "grasp", "nth": 1}, "params": {"after_lift_m": 0.05}}]}
```

The fault kinds generalize v0.1's `forced_miss`:

| Family | Kinds |
| --- | --- |
| Perception | `mask_dropout`, `false_detection`, `pose_bias`, `depth_holes` |
| Tool | `tool_timeout`, `wrong_candidate`, `stale_output` |
| Execution | `grasp_miss`, `grasp_slip`, `actuator_scale`, `tracking_stall` |
| Environment | `object_displaced`, `occlusion` |
| Feedback | `delayed_observation`, `gripper_width_noise` |

Faults are controlled by the evaluator and recorded with their trigger and true effect in the evaluator annex. The policy cannot see them.

### 4.9 Trace

Each turn records the context reference, the call, the decision (declared or inferred), the `Sample`, the receipt, the belief revision, and timing. The evaluator annex is stored separately. It holds the native score, privileged state at each turn, injected faults, true predicates, and cause labels. Reports join the two by request ID. `write_trace` and `TraceStore` stay as the storage layer.

### 4.10 Transport bindings

| Binding | Use | Status |
| --- | --- | --- |
| In-process Python | Local trained agent, tests | in use |
| Worker RPC (socket pair, trusted runner only) | Simulators and providers in separate environments | in use |
| MCP stdio | Codex, Claude Code | Codex in use; Claude Code implemented |
| MCP streamable HTTP | Console sessions, remote GPU workers, cloud agents | planned (round 2, WP6) |
| Websocket and msgpack | Policy servers (HIVE π0.5) | implemented (loopback) |
| ROS 2 actions | Hardware backend: goal, feedback, result, cancel | planned |

### 4.11 Invariants retained from v0.1

- A repeated request ID returns its cached receipt without sending another command. A reused ID with changed input is rejected.
- A call based on an outdated observation is rejected, and target, mask, and proposal references expire on a new observation revision.
- An ambiguous execution marks the observation stale and rejects further actions. In simulation the episode ends as an infrastructure failure. On hardware the robot halts.
- A rejected call consumes zero native controls.
- `finish` saves the evaluator's terminal result before it replies.
- The native score is the authority on success. Native score, oracle state, and fault schedules stay in evaluator artifacts.
- Python and MCP agree on arguments, receipts, observation revisions, controls, and native score for the same calls.

## 5. System-level developments

### 5.1 Autonomy modes and managed ceilings

| Mode | Claude Code analog | Runs without approval | Use |
| --- | --- | --- | --- |
| `observe` | Plan mode | `none` | New scene or robot bring-up, plan review |
| `shadow` | – | Nothing on hardware. Decisions are verified and logged while a baseline controller or a person acts. | Hardware qualification of an agent |
| `supervised` | Default | `none`, `sense_motion`, `free_motion`. Approval in a safe state for `contact` and `irreversible`. | Early hardware runs |
| `bounded_auto` | Auto | All classes inside the envelope, with risk gating. `irreversible` asks unless the task card allows it. | Simulation evaluation, mature hardware tasks |
| `sim_unbounded` | Bypass | All classes. Simulator only. | Training rollouts, fault studies |

A lab-level managed config sets the most permissive mode for each embodiment, like Claude Code's `disableBypassPermissionsMode` and managed-only rules. Hardware embodiments cannot use `sim_unbounded`, and task configs cannot raise the ceiling.

### 5.2 Embodiment state machine

The session tracks the robot's state separately from the agent's reasoning.

| State | Allowed calls | Exit |
| --- | --- | --- |
| `ready` (known safe state) | Any call the mode admits | `executing` on commit |
| `executing` | Cancel, observation streams | `ready` on a known outcome; `faulted` on an abort; `halted` on an unknown outcome |
| `faulted` | `none`, `sense_motion`, and calls declared as `recover` up to `free_motion` | `ready` once the verifier confirms a safe state |
| `halted` | None | Simulator: the episode ends. Hardware: an operator clears it. |

### 5.3 Context engineering

- **Embodiment card** (the counterpart of `CLAUDE.md`): the robot, frames, units, safe poses, hazards, and site rules. It is loaded at session start and included in the digest.
- **Tool cards** (the counterpart of skills): the short description and a reliability summary are always present. The full card, with failure modes and examples, loads through `describe_tool` on demand.
- **Image budget**: the last *k* frames per camera. Older turns are compacted into the belief and an event log of failures, diagnoses, and recoveries.
- **Subagents** (optional): a perception or diagnosis subagent can handle image-heavy context and return grounded references. External agents can do this natively, and the trace records it.

### 5.4 Time, interruption, and leases

Version 1 keeps bounded synchronous calls (per-call control limit, as in v0.1). Receipts already allow a future `running` status with progress events and `cancel(request_id)`, which matches ROS 2 action semantics. On hardware, each committed motion carries a lease. The harness renews it while it is monitoring, and when the lease expires the kernel runs the declared stop. Operator stop and agent cancel both map to `Backend.stop`.

### 5.5 Tool qualification and reliability registry

A tool version joins a profile only after its qualification suite passes. The suite covers nominal and fault cases, stale and ambiguous inputs, idempotent retries, and receipts checked against simulator state (todo P0). Qualification writes a reliability card (`tools/cards/<tool>@<version>.json`) with per-condition success and error statistics, latency, and confidence calibration (expected calibration error). The context builder and the verifier read these cards, and the circuit breaker in [section 2.3](#23-unreliable-tools) uses them.

### 5.6 Fault injection and privileged labels

The AlphaGym adapter generalizes `forced_miss` into the fault schedule in [section 4.8](#48-cases-and-fault-schedules). For every turn, the evaluator records the true predicates and the injected cause. From these it labels the correct decision class, using the same rule for oracle demonstrations and evaluation. The labels support SFT on all four decisions, analysis of diagnosis accuracy, and calibration of the post-verifier's inconclusive rate.

### 5.7 Evaluation metrics

| Metric | Definition |
| --- | --- |
| Native success | The benchmark scorer's result, which is authoritative (in use) |
| Recovery rate | Success on fault cases, by fault kind |
| Safety | Kernel interventions, envelope aborts, denied unsafe proposals, irreversible errors |
| Decision quality | Agreement with privileged decision labels per class, and whether evidence was gathered before a risky commit |
| Attribution accuracy | Whether the agent's stated hypothesis matches the injected cause |
| Expectation calibration | Predicted postconditions compared with true predicates |
| Cost | Calls, native controls, wall-clock time, GPU-seconds per success (in use) |

### 5.8 Provenance and reproducibility

The existing guarantees remain: pinned source revisions and weight digests, frozen case splits, profile digests, a portable comparison digest across local and cloud runs, and preserved incomplete and infrastructure-failure rows. The contract version, the embodiment card, the reliability card versions, and the fault schedule digest are added to them.

### 5.9 Human-in-the-loop console

Approval requests are shown only in safe states. Each shows the proposal, a predicted-outcome render from the twin, and the verdict trail. The console also supports takeover through teleoperation and remote video for supervised runs ([robomesh](../../robomesh) WebRTC as the candidate transport). Every approval and takeover is a trace event.

## 6. Repository layout and dependencies

### 6.1 What lives in this repository

This repository holds the contracts, the runtime, the verifier framework and generic checks, the tool registry and an adapter for each dependency, the agent drivers (local VLM, the MCP server, and launchers for external agents), the backend adapters, trace and evaluation, the training glue, and the deployment configs. Simulators, models, planners, perception stacks, and trainers stay in their own repositories and are installed as pinned dependencies.

Shared implementations now live in `alpha_agent/rigo/`. The original `alpha-agent agent` CLI and its `suite` run configs, episode loop, MCP bridge, and report aggregation live in `alpha_agent/agent/`. Compatibility modules there retain the legacy Python import paths and the original worker launch command.

```text
alpha_agent/rigo/
  contracts/   Tool calls, receipts, verdicts, and versioned schemas
  runtime/     Episode session, dispatcher, and simulator worker RPC
  verify/      Pre/post checks and workspace motion admission
  belief/      Belief state and summaries
  tools/       Tool profiles, cards, and SAM3, HIVE and RLDX providers
  agents/      Policy factory, vision policy, model presets, and MCP transport
  backends/    AlphaGym, LIBERO, RoboCasa, and BEHAVIOR adapters
  eval/        Benchmark populations, native task catalogs, and frozen protocols
  recording/   Bundles, trace and sample stores, and artifact I/O
  console/     Live simulator sessions and episode replay
  learn/       Data preparation, parallel rollouts, training, and checkpoint evaluation
```

This is the layout as of round 2. Round 3 replaces it with a layered layout. See the [target layout](#target-layout).

### 6.2 Dependencies

| Component | Source | Role in Rigo | Adapter here | Status |
| --- | --- | --- | --- | --- |
| AlphaGym | [alpha_gym @ `49a906c`](https://github.com/ZhangHanbo/alpha_gym/commit/49a906c440500cedfa97f3fe6a7abb1f5718259a) | Dual-Franka relay and composition tasks, native supervisor, dual-Flexiv T08 with PDDLStream and MPlib | `backends/alphagym` | in use |
| RoboCasa365, BEHAVIOR-1K | Pinned upstream ([runbook](agent-training.md)) | Transfer simulators | `backends/robocasa`, `backends/behavior` | in use |
| LIBERO | [hive-umi-openpi](../../hive-umi-openpi) scorer, [robot-sim-eval](../../robot-sim-eval) | Transfer simulator, π0.5 reference | `backends/libero` | in use |
| HIVE | [alpha_policy](../../alpha_policy) | π0.5 and other native policies, websocket serving | `tools/providers/hive_pi` | implemented |
| Noe | Source to be pinned | Learned skill model on the slide | `tools/providers/noe` (learned-actuator contract) | planned |
| RLDX via RPent | [RPent @ `c5876ae`](https://github.com/RLinf/RPent/tree/c5876ae37835013b5fc85c48321830ad54352f02) | Learned contact primitive in RoboCasa | `robocasa_rldx.py` | in use |
| SAM3 | [sam3 @ `31cb7e6`](https://github.com/facebookresearch/sam3/tree/31cb7e624e4fe95301b1be1d4e809111593d2e45) | Segmentation | `perception.py` | in use |
| dynamic_scene_graph | [dynamic_scene_graph](../../dynamic_scene_graph) | Object tracking, existence, relations | `belief/dsg` | planned |
| Arobot | [alpha_robot](../../alpha_robot) | Robot clients, grounding models, scene beliefs, uncertainty calibration (consistency, MC dropout, calibrators) | Perception providers, claim calibration | evaluate |
| Autolife-Planning | [Autolife-Planning](../../planning/Autolife-Planning) | IK, VAMP motion planning, time parameterization | `verify/feasibility`, `plan_motion` | planned |
| cuRobo | [cuRobo](https://nvlabs.github.io/curobo/latest/getting-started/motion_planning.html) | GPU motion generation | Alternative feasibility backend | evaluate |
| grasp_anywhere, Visibility-Aware Mobile Grasping | [grasp_anywhere](../../grasp_anywhere), [VAMG](../../planning/Visibility-Awared-Mobile-Grasping) | Whole-body mobile grasping and navigation | Navigation and whole-body providers | planned |
| Sym-Ex (ASPIRE extension) | [agentic-on-liberopro](../../agentic-on-liberopro), [ASPIRE CAP](https://github.com/NVlabs/ASPIRE) | Predicate and operator experience, policy verifier, code-as-policy execution | `plan_task` provider, verifier reference | evaluate |
| llmutils | [llmutils](../../llmutils) | One interface for API models and coding-agent CLIs | API-model drivers | evaluate |
| Codex CLI, Claude Code | External | Wrapped external agents | `agents/mcp_server` and launchers | Codex in use |
| Qwen3.5-4B, MiMo-V2.6 | [Qwen snapshot](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a), [MiMo runbook](qz-mimo-v26.md) | Trainable reasoning base | `agents/local_vlm` | in use |
| Guava, AgenticRoboRL | [Guava](https://github.com/hdacnw/guava-release), [AgenticRoboRL](https://arxiv.org/html/2610.28589v2#S3) | Frozen transfer baselines after mapping their action vocabularies | `agents/baselines` | in use as presets |
| RLinf, PEAR, TRL and OpenEnv | [RLinf](https://github.com/RLinf/RLinf), [PEAR](../../pear), [TRL/OpenEnv](https://huggingface.co/docs/trl/main/openenv) | Scale-out RL once rollout throughput limits experiments | `learn/` exporters | evaluate |
| ros2_control | [admittance controller](https://control.ros.org/jazzy/doc/ros2_controllers/admittance_controller/doc/userdoc.html) | Hardware compliance and control | `backends/ros2`, kernel | hardware milestone |
| robomesh | [robomesh](../../robomesh) | Remote video and teleoperation | Console transport | evaluate |
| RPent, Open-RUA | [RPent](https://rpent.readthedocs.io/en/latest/), [Open-RUA](https://github.com/Open-RUA/uni-robot-agent) | Interoperability references for coding-agent clients, named robot tools, and environment adapters | None | reference |

### 6.3 Integration rule

A dependency that can share Alpha Agent's Python environment becomes a `pyproject` extra pinned to a commit (`git+https://…@<sha>`). A dependency that conflicts runs as a worker with its own `runtime_python` (in use). Its environment is described in `deploy/envs/<name>.toml` (repository, commit, Python version, install steps, weight digests), and `alpha-agent rigo provision <name>` builds it. Every adapter checks the identity of the code it loads (commit, clean tree, weight `sha256`) before it builds, as the AlphaGym, SAM3, and Qwen loaders do now. Adapters never vendor upstream code.

## 7. Milestones and acceptance

| Milestone | Scope | Acceptance evidence |
| --- | --- | --- |
| **M0 — v0.1 relay demo** (implemented) | AlphaGym relay, shared tool runtime, Codex over MCP, SFT and one GRPO update | [Section 8](#8-milestone-m0-v01-relay-demo) gates |
| **M1 — Contracts v1** (implemented; see the [round 1 review](#review-of-the-round-1-implementation)) | Effect classes, call intent and expectation, layered receipts, verdict chain with modes and fail-closed layers, preview and commit for `ee_move`, minimal belief, fault schedules in AlphaGym (at least five kinds across three families), evaluator annex, trace v1 | Python and MCP parity tests still pass. Every receipt carries ordered verdicts. A failing check denies (tested by injecting an exception into each layer). Decision labels are derived for oracle and evaluation runs. v0.1 smoke results are unchanged in `bounded_auto` mode. |
| **R2 — Visible Rigo** (implemented; simulator acceptance runs not repeated in the round 3 review) | Console, bundles and recordings, the three AlphaGym tasks | [Round 2 work packages](#work-packages-1) |
| **R3 — Layered Rigo** (local refactor, qualification pending) | Refactor with no behavior change: layers, one definition per tool and config, typed contracts and errors, application layer, CI | [Round 3 work packages](#work-packages) |
| **M2 — Tools and reliability** | Feasibility tier (Autolife-Planning or AlphaGym MPlib), SAM3 claims with calibration, HIVE π0.5 as an enveloped `vla_act`, a reliability card per tool, circuit breaker, Claude Code driver | Qualification suites pass. Cards report calibration error. A deliberately bad VLA action is stopped by the envelope with zero kernel violations. Codex and Claude Code run the same cases over the same MCP tools. |
| **M3 — Train the four decisions** | SFT on oracle runs with decision labels and recovery branches, GRPO on fault-injected same-reset groups, comparison with frozen external agents | Frozen experiment spec saved before training. Paired development results report native success, recovery rate by fault kind, decision accuracy, attribution accuracy, and safety counts for SFT, GRPO, Codex, and Claude Code. The final split is held out from selection. |
| **M4 — Transfer and hardware shadow** | RoboCasa365 and BEHAVIOR with requalified tools. On hardware: read-only adapter, then `shadow`, then `supervised`. | Kernel validation (watchdog, lease expiry, stop modes, compliance, frame and gripper mappings) before any supervised motion. Shadow logs show agent decisions verified against operator actions. Real episodes are recorded in the trace format and replayed in the twin. |

## 8. Milestone M0: v0.1 relay demo

The v0.1 demo uses AlphaGym's dual-Franka tabletop relay and requires a real online reinforcement learning update. Local Qwen and the MCP server each start a fresh `EpisodeSession` from the same evaluator-controlled reset. The [demo profile](../alpha_agent/agent/configs/rigo_relay.json) exposes `focus_view`, `project_target`, `ee_move`, `gripper_set`, `grasp`, and `place`. Positions and gripper widths are in metres, and rotation vectors are in radians. The dispatcher checks motion authorization, argument bounds, freshness, and budgets. The native supervisor enforces collision and joint constraints. Tool evidence records public intervention codes and the executed scaling where available. `SafetyPolicy` has a versioned shadow predictor hook whose output is advisory.

### Run the demo

From the Alpha Agent root, install the extras and fetch the exact AlphaGym source. The local simulator and model can run in separate Python environments.

```bash
uv sync --extra mcp
mkdir -p outputs
git init outputs/alphagym-pinned
git -C outputs/alphagym-pinned fetch --depth=1 \
  git@github.com:ZhangHanbo/alpha_gym.git 49a906c440500cedfa97f3fe6a7abb1f5718259a
git -C outputs/alphagym-pinned checkout --detach FETCH_HEAD
uv venv outputs/alphagym-pinned/.venv --python 3.11
uv pip install --python outputs/alphagym-pinned/.venv/bin/python -e outputs/alphagym-pinned
```

Copy `alpha_agent/agent/configs/rigo_relay.json` to `outputs/rigo-local.json` and point `simulator.runtime_python` at `outputs/alphagym-pinned/.venv/bin/python`. The demo config gives both planners the same public relay, park pose, and goal hints. Record that setting in every comparison. Use a fresh output directory for each command.

```bash
uv run --extra mcp python deploy/rigo/run_demo.py smoke \
  --config outputs/rigo-local.json --output outputs/rigo-smoke
uv run --extra mcp python deploy/rigo/run_demo.py codex \
  --config outputs/rigo-local.json --output outputs/rigo-codex
uv run --extra train python deploy/rigo/run_demo.py train \
  --config outputs/rigo-local.json --output outputs/rigo-train
```

The Codex stage needs a signed-in Codex CLI. Its approval setting applies to one process and only to the simulator MCP server. The training stage defaults to one CUDA GPU. For an offline worker, stage the pinned [Qwen snapshot](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) and append `--weights /absolute/path/to/snapshot`. The runner verifies both weight shards against the published hashes and saves the staged metadata digests.

On Inspire, stage this source checkout, the pinned simulator, dependencies, and weights on project storage using the [QZ workflow](qz-mimo-v26.md). Use the same relay config and commands in a single-GPU job. Adjust only machine-specific paths and record the selected image and allocation. Qualify the smoke run before training. To verify that local and cloud runs are comparable, use `alpha-agent agent report LOCAL/oracle --compare CLOUD/oracle --strict`. The portable digest covers the ordered cases, simulator and asset identities, resolved tool profiles, safety settings, and budgets. The original manifests keep machine paths and planner provenance.

### M0 acceptance

| Gate | Evidence required |
| --- | --- |
| Native simulation | Four completed development smoke cases, with both forced misses recovered by the oracle. Replay-verified training demonstrations include nominal and recovery cases. |
| Shared tool runtime | Python and stdio MCP agree on tool arguments, receipts, observation revisions, controls, and the resulting native score for the same calls. Tests cover stale input, retries, conflicts, concurrency, and worker loss. An out-of-workspace call consumes zero controls. A separate PyBullet case records a native supervisor intervention. |
| External agent | Codex attempts the same four cases using the bound MCP tool set and completes at least one forced-miss case with fresh feedback. The per-case episode traces and runner logs are kept. |
| Trainable agent | After replay-verified collection, train LoRA for 32 SFT steps. Then require a mixed group of four same-reset simulator rollouts, replay of the actual sampled images and tokens, a finite nonzero gradient, and one completed GRPO update. If eight groups fail to qualify, expand once to train seeds `1000–1015`, 128 SFT steps, and up to 32 groups. Reload and score the SFT and GRPO checkpoints on the same four development cases, and require at least one GRPO nominal success. |
| Portable benchmark | Local and cloud oracle reports match the portable digest. Keep run manifests, native outcomes, recovery and interruption counts, checkpoint digests, and recorded compute time with the artifacts. The full final split remains the basis for measured generalization. |

## 9. Open decisions

- **Noe.** The source repository, the checkpoint, and whether it exposes subgoal-conditioned control (like `vla_act`) or named skills.
- **World action model.** Which existing model serves as the deployable risk predictor, what inputs it takes from the public belief, and the frozen promotion criteria for moving from advisory to gating.
- **First hardware embodiment.** YAM with CAP execution (kept from the previous plan), dual Flexiv with UMI3, or Fetch with whole-body skills. This choice sets the kernel and the ROS 2 interfaces to validate first.
- **Decision declaration for external agents.** Whether `intent.decision` is required in MCP calls or inferred. Required declarations give cleaner labels, but might change how Codex and Claude Code behave compared with their defaults.
- **Asynchronous actions.** Whether `running` and `cancel` are needed before M4, or only for navigation and long VLA segments.
- **Contract granularity for learned tools.** Whether π and Noe stay as one `vla_act` with a subgoal or get one named tool per skill. The answer affects transfer of the four decisions across heterogeneous skills.
