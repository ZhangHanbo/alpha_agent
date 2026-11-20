# Robot tool policy research map

Updated 2026-11-20.

**Research question.** Can a 4B–9B vision-language model learn to select, verify, and recover from robot tool calls using simulator feedback in under 1,000 aggregate H100-hours per experiment? Start with closed-loop tabletop manipulation in AlphaGym. Keep the robot controller fixed so changes in task success can be attributed to the planner and its inputs.

## Questions, evidence, and decisions

| Priority and question | Hypothesis and proposed experiment | Evidence and current decision |
| --- | --- | --- |
| P0. Can we attribute a failure to the planner? | Run a scripted nominal episode and a matched episode with a forced first-grasp miss. Check the controller receipt against simulator state, then verify that the new image and receipt reach both the rollout and the learner. | Guava, Pigey, and Show-Harness support verified action results and new observations near contact. The inspected RLinf v0.4 SGLang agentic generation call forwards prompt IDs only. Verify tool and observation behavior before the frozen comparison, and learner replay before training. [Source review](literature/robot-tool-policy-rl.md) · [Pinned worker](https://github.com/RLinf/RLinf/blob/2348ece3df113874671478be1360ae3115b346e3/rlinf/workers/rollout/sglang/sglang_worker.py#L518-L545) |
| P1. Which released planner transfers to our tools at acceptable cost? | Compare frozen Guava-4B, AgenticRoboRL 9B SFT, and MiMo 9B on matched AlphaGym resets with a common tool contract. The hypothesis is that robot SFT transfers to recovery and that 4B may retain enough of that benefit to merit training. Measure native task success, recovery after the forced miss, and GPU-seconds per successful episode. | Guava uses semantic tools, AgenticRoboRL was trained through RPent, and MiMo is the general-purpose control. Cross-paper scores use different executors and populations. Keep 4B as the lower-cost candidate and defer checkpoint selection until matched results are available. [Source review](literature/robot-tool-policy-rl.md) |
| P2. What does online RL add after SFT? | Compare one starting SFT checkpoint with its online-RL descendant on held-out resets. Group rollouts by task and reset, use native terminal success, and train on sampled planner tokens. Count allocated GPUs across rollout and learning toward the budget and freeze the comparison before training. | AgenticRoboRL reports a within-harness RL gain following a larger SFT gain. Guava reports two targeted GRPO gains. PEAR supports simulation RL with a sparse reward at a substantially larger scale. Fund one arm after the tool and rollout checks and the frozen comparison. [Source review](literature/robot-tool-policy-rl.md) |
| P3. Does any gain transfer beyond AlphaGym? | Evaluate selected checkpoints in RoboCasa365 and then BEHAVIOR-1K using each benchmark's native success criteria and a documented adapter. Use RoboDojo as a frozen evaluation reference with its own protocol. | Published simulator results motivate transfer tests. Carry the benchmark-specific populations, input privileges, and controller assumptions into each evaluation record. [Priorities and open issues](todo.md) |

## Local evidence

The π0.5 LIBERO-Spatial pilot on 2026-11-18 used RLinf v0.4 at `2348ece3df113874671478be1360ae3115b346e3`. The retry completed step 1 and resumed to step 2 on one RTX 5090. The paired evaluation completed all eight rollouts across four shared resets. The published SFT checkpoint and the step-2 PPO checkpoint each scored 4/4. The ceiling tie leaves the performance effect unresolved. This is a smoke test of the continuous-action launch, resume, and evaluation path. [Pilot spec](experiments/rlinf_libero_pilot/spec.md) · [Execution record](experiments/rlinf_libero_pilot/record.md) · [Paired comparison](experiments/rlinf_libero_pilot/evidence/paired_eval/comparison.json)

The local starting points are AlphaGym's PyBullet world and grasp tracking, and Alpha Agent's RLinf launcher and paired evaluator. The tool-policy experiments above are proposed. Save a frozen experiment specification with population, metrics, inputs, code and checkpoint revisions, selection rules, and budget before launching each accepted experiment. [AlphaGym world](../../alpha_gym/alpha_gym/simulations/pybullet/world.py) · [Grasp tracking](../../alpha_gym/alpha_gym/simulations/pybullet/grasp.py) · [Launcher](../alpha_agent/integrations/rlinf/launch.py) · [Evaluator](../alpha_agent/integrations/rlinf/evaluate.py)

## Project records

- [Open issues and next actions](todo.md)
- [Literature index](literature/README.md)
- [Source review and claim anchors](literature/robot-tool-policy-rl.md)
- [Local source cache manifest](../.cache/robot-learn/literature/manifest.json)
