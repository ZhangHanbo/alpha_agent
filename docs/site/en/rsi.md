# Episode-local RSI

The examples below use **v1 deployment**. For simulator research, follow [Harness v2 evaluation](experiments.md) for preparation, scoring and experience management.

The default harness can revise a bounded part of its own decision state during a simulation. The default revision limit is zero. Place this object under `harness` for an explicit two-submission trial.

```json
{
  "kind": "agentic_libero",
  "settings": {
    "rsi": {
      "max_revisions_per_episode": 2,
      "editable": ["task_plan", "experience_prompt", "skill_program"],
      "promotion": "independent_review"
    }
  }
}
```

## What costs a revision

A submission records its supporting failure receipts, candidate content, digest and decision in method evidence. Rejected edits, malformed edits and rollbacks each consume a submission. With a limit of two, one rejection and one accepted edit leave no rollback allowance.

## What may become active

A skill program is a declarative sequence of one to eight approved tool calls. The validator checks the program in isolation against bindings and budgets. A verified candidate in simulation still requires an explicit `run_skill` decision to execute. Rollback references a previous digest within this episode.

The harness cannot edit safety checks, evaluation, model weights or budgets. A new episode needs independent review before adopting experience. Real-mode activation remains blocked. Compare `method.json` with tool receipts to distinguish a candidate from an executed action.
