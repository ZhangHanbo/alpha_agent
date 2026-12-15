# Three replaceable components

An experiment fixes the environment, case order and budgets. It can then change a harness, model or tool set. Save the resolved identities before running.

<pre class="mermaid">
flowchart LR
  O[Public view] --> H[Harness]
  H -->|messages| M[Model]
  M -->|proposal| H
  H --> T[Bound tools]
  T --> V[Verifier]
  V --> E[Environment]
  E -->|receipt| O
</pre>

## What stays fixed

| Replace | Inputs to preserve | Output to compare |
| --- | --- | --- |
| Harness | Model revision, permitted tools, case and budgets | Decisions, receipts and outcome |
| Model | Harness settings, view and tool schemas | Parsed proposals, latency and usage |
| Tools | Harness, model and environment revision | Resolved bindings, execution counts and effect checks |

Changing both a tool wrapper and the model prompt makes attribution ambiguous. Compare `preview(...).components` and the final run provenance. The tool digest includes bindings and provider identity.

## Keep the environment independent

The host decides whether it may dispatch a proposal. The simulator owns reset, stepping and task truth. The harness only sees the current public observation, capabilities and feedback. [Compare matched runs](evaluate.md).
