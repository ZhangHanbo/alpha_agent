# RLinf LIBERO-Spatial pilot execution

The accepted protocol, case population, and acceptance criteria are in the [pilot specification](spec.md). The run took place in the HIVE checkout before the launcher moved to Alpha Agent. The evidence files preserve the original commands and absolute paths as provenance. The original isolated runtime and checkpoint files are still in HIVE's local ignored outputs.

## Runtime and verification

- Host on 2026-11-18 SGT. One NVIDIA GeForce RTX 5090 with 32 GB VRAM. Relaunched the same smoke recipe after reducing local Ray and BLAS threads.
- The isolated runtime used RLinf revision `2348ece3df113874671478be1360ae3115b346e3`. The successful installation used verified local wheels, a Torch override for CUDA 12.8, and RLinf LIBERO 0.1.3 with 585 byte-matched simulator assets from HIVE's vendored tree. [Pinned RLinf source](https://github.com/RLinf/RLinf/tree/2348ece3df113874671478be1360ae3115b346e3) · [Install transcript](evidence/runtime/install-third.log)
- The pinned supervised weights `45ccfcc4e28634f1576ebf78cab0fbe2fd82432d` and normalization assets were verified. The exact runtime passed a CUDA kernel and EGL simulation preflight. Both simulator installations used `NUMBA_DISABLE_JIT=1` on this host.
- Native RLinf composition through the HIVE CLI succeeded. HIVE reset, rendered, and stepped all four cases. The HIVE suite ran in an OpenPI-based dependency overlay after the locked install timed out fetching LeRobot. With CUDA hidden, 136 tests passed and 2 skipped. The integration-specific CPU suite passed 15 tests.

## Attempts

- The first training attempt stopped at Ray startup after worker thread creation failed. [Attempt status](evidence/attempts/failed-001/status.json) · [Ray error log](evidence/attempts/failed-001/raylet.err)
- The retry reused the pinned SFT checkpoint and smoke recipe. Its `status.json` records the executed upstream command and target step. [Retry status](evidence/attempts/001/status.json) · [Resolved native dry run](evidence/runtime/native-dry-run.yaml)
- Step 1 completed on the RTX 5090. It saved a 9.18 GB DCP shard and 6.96 GB serving weights. The training subprocess ran for 251.3 s with a sampled device peak of 29,177 MiB. The finite actor gradient norm was 132.28. The rollout and actor update took 32.06 s and 15.36 s. [Step 1 metrics](evidence/attempts/001/metrics.json) · [Resolved configuration](evidence/attempts/001/resolved.yaml) · [Training log](evidence/attempts/001/train.log)
- RLinf restored learner state from step 1 and completed step 2. The resumed subprocess ran for 175.3 s with a sampled device peak of 29,158 MiB and finite actor gradient norm of 79.67. The rollout and actor update took 22.52 s and 9.86 s. [Resume status](evidence/attempts/002/status.json) · [Step 2 metrics](evidence/attempts/002/metrics.json) · [Resolved configuration](evidence/attempts/002/resolved.yaml) · [Training log](evidence/attempts/002/train.log)

## Paired evaluation

The comparison used the same isolated RLinf environment and pinned SFT snapshot, with the resumed `global_step_2` checkpoint as the PPO arm. HIVE evaluated both through the OpenPI-based simulator overlay with a separate LIBERO config. [Executed case manifest](evidence/paired_eval/cases.jsonl)

All eight rollouts completed validly. The published SFT and step 2 PPO checkpoints each succeeded on all four cases. There were no discordant pairs. The result establishes the post-training, resume, and deployment path for this bounded pilot. [Paired outcome](evidence/paired_eval/comparison.json) · [SFT rollouts](evidence/paired_eval/sft/rollouts/summary.json) · [PPO rollouts](evidence/paired_eval/ppo/rollouts/summary.json)
