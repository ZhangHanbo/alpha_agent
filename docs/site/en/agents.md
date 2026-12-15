# Harness adapters

The examples below use **v1 deployment**. For simulator research, follow [Harness v2 evaluation](experiments.md) for preparation, scoring and experience management.

Select an installed adapter with `harness.kind` and inspect `registry.describe_harness(kind)` first. These are Rigo ports of the decision loops. Reproducing a paper also requires matching data, prompts, tools and budgets.

| Adapter | Workflow | Example profile |
| --- | --- | --- |
| Agentic Libero · `agentic_libero` | Propose structured calls from live views and receipts. Optional [RSI](rsi.md) stays inside the attempt. | `matched-arm` on Franka |
| CaP · `cap` | Generate a Python policy and recursively supply missing helpers. | `cap.franka` |
| CaP-X · `capx` | Repair code from RGB and execution feedback on the same reset. | `capx.m2` |
| RAX · `rax` | Explore with tool calls, compile a program, rehearse it separately. | `rax.libero-pro` |
| ASPIRE · `aspire` | Revise across development trials, verify separately and freeze. | `aspire.cap` |

## Optional RPent path

RPent retains its planner and model lifecycle. Use its `rigo_config` and `method` spec with `rigo eval --config`. It has a separate adapter and cannot be selected as one of the five `harness.kind` values.

## Check before comparing

Program adapters require an OS sandbox and a bounded tool channel. Confirm that the selected environment supplies the profile. Inspect preparation evidence and hashes for frozen methods. Record preparation cost separately from evaluation turns.
