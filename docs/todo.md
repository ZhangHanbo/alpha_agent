# Robot tool policy research priorities

These issues track proposed experiments and the evidence needed to interpret them. [Research roadmap](roadmap.md) · [Source review](literature/robot-tool-policy-rl.md)

## P0 — Qualify the AlphaGym tools and feedback

**Open.** The AlphaGym table-relay expert binds a task and reads simulator object poses. The composition runtime uses task-derived contact permissions and keeps the program state for scoring. A learned planner needs explicit tool targets grounded in its current observations. [AlphaGym expert](../../alpha_gym/alpha_gym/benchmarks/causal_dual_franka/expert.py) · [Composition runtime](../../alpha_gym/alpha_gym/benchmarks/causal_dual_franka_composition/runtime.py)

- Extract and qualify bounded pick and place operations with explicit targets. Reuse motion execution and native control accounting. Start with one-arm pick/place and table relay from pick and place calls. Keep the native scorer authoritative for episode success.
- Run matched nominal and forced first-grasp-miss cases through the scripted policy. Verify post-action observations, physical postconditions, stable failure categories, and stopping behavior at the control budget. Check stale, ambiguous, and unreachable targets. Confirm that repeated request IDs cause at most one execution and that recoverable failures return the current state.
- Check for leakage through allowed-contact rejections and returned status fields. Keep task identifiers, object truth, and progress bookkeeping within the evaluator. Use matched cases to distinguish perception errors, wrong calls, and executor failures. Qualify the executor before interpreting a model ranking.

## P0 — Verify multimodal rollout replay and log probabilities

**Open.** At the pinned RLinf revision, the SGLang agentic `generate_and_send` call forwards prompt IDs to the engine as its input. The inspected Agent Lightning rollout path forwards IDs, lengths, rewards, and optional token log probabilities. The learner also needs the exact images and vision processor outputs used to sample each action. [SGLang worker](https://github.com/RLinf/RLinf/blob/2348ece3df113874671478be1360ae3115b346e3/rlinf/workers/rollout/sglang/sglang_worker.py#L518-L545) · [Agent Lightning worker](https://github.com/RLinf/RLinf/blob/2348ece3df113874671478be1360ae3115b346e3/rlinf/workers/agent/agentlightning_rollout_worker.py#L344-L411)

- Replay a real trace containing an initial image, a typed call, a physical failure, and a fresh image followed by a corrective call. Preserve ordered image inputs and processor outputs, rendered template, prompt and response token IDs, sampled-token log probabilities, stop boundaries, and model and runtime revisions.
- Check exact token and image alignment, response-only loss masks, and finite log probabilities against the same frozen actor on the learner. Freeze numeric comparison tolerances before the check. Exercise a malformed or truncated response, and retain the full disposition in the accounting. If serving and learner scores disagree, test tokenizer/template drift, image preprocessing, sampling transforms, and parser truncation independently.
- Profile a full rollout–recompute cycle with the intended model and runtime before sizing a GPU run. A model with usable frozen inference can enter the paired screen once the observation and tool contracts work. Training requires the replay gate.

## P1 — Compare frozen planners on paired cases

**Proposed.** General agent scores, static spatial scores, and robot results under different executors measure different capabilities. A higher published score leaves the AlphaGym ordering open. [Source review](literature/robot-tool-policy-rl.md)

- Freeze the development and held-out case manifests, task language, observation recipe, and tool budgets. Run the roadmap’s model shortlist and a scripted tool baseline on matched reset cases. Record native completion, valid calls, grounding and executor failures, recovery, and simulator, model, and wall-clock costs.
- Choose one trainable initializer from the development results under the agreed resource envelope. Report paired differences and keep final holdouts out of model selection. Use replay and a feedback ablation to distinguish weak recovery from a weak executor or ambiguous observations.

## P2 — Validate the runtime, then isolate the effect of RL

**Proposed.** The existing π0.5 LIBERO-Spatial smoke completed two PPO updates with a learner resume. Its SFT and step-two checkpoints each succeeded on **4/4** matched cases. This evidence supports the launch, resume, serving, and scoring path for the smoke recipe. Robot-tool planner updates and effect sizes remain unmeasured. [Smoke specification](experiments/rlinf_libero_pilot/spec.md) · [Execution record](experiments/rlinf_libero_pilot/record.md) · [Paired results](experiments/rlinf_libero_pilot/evidence/paired_eval/comparison.json)

- After the replay gate, verify a bounded planner update, checkpoint restore, and rollout from the updated weights. Calibrate GPU-hours, rollout throughput, and mixed-reward groups before committing the training allocation. Account for reservations, evaluation, and recoverable retries within the accepted cap.
- Use the selected released SFT checkpoint as the initializer if it supports the tool interface. If it needs adaptation, collect simulator-verified demonstrations and recovery branches for one SFT stage. Compare the frozen initializer with one RL continuation scored by native environment success. Pin the simulator, tools, feedback, and evaluation budgets across both arms. Group attempts by task and reset and record how many groups have mixed rewards. Preserve tool failures and timeouts as outcomes and account for infrastructure failures separately.

## P3 — Assess simulator and hardware transfer

**Proposed.** Follow a valid AlphaGym result with RoboCasa365 and BEHAVIOR-1K. Use RoboDojo as a frozen reference with its own protocol. Requalify each tool against the simulator’s supported skills and native score before a transfer claim. Hardware qualification remains a future experiment for a specified robot and controller. [Research roadmap](roadmap.md)
