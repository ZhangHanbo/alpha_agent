# Robot-learning literature

The [robot tool policy RL review](robot-tool-policy-rl.md) records what these works support and how they inform the project’s experiments. The [local cache manifest](../../.cache/robot-learn/literature/manifest.json) records cached paper HTML, author documentation, and an RLinf source file. The cache is ignored by Git. If it is absent in another checkout, reconstruct it using the versioned paper HTML and pinned sources below. The cache contains documentation and source code only.

## Papers

| Cache key | Work and revision | Reading scope | Sources |
| --- | --- | --- | --- |
| `guava` | Guava: Distilling Frontier VLMs into a Compact Agent through a Robotic Manipulation Harness · `2606.18363v3` | Harness, trajectory distillation, and manipulation experiments, §§2–3 | [arXiv record](https://arxiv.org/abs/2606.18363v3), [paper HTML](https://arxiv.org/html/2606.18363v3#S2), [project](https://guava-harness.github.io/) |
| `agenticroborl` | AgenticRoboRL: Bringing Coding-Agent Post-Training to Agentic Robotics · `2610.28589v2` | Planner post-training, robot harness, and experimental comparisons, §§3–4 | [arXiv record](https://arxiv.org/abs/2610.28589v2), [paper HTML](https://arxiv.org/html/2610.28589v2#S3), [project](https://l-codingspace.github.io/AgenticRoboRL/) |
| `pigey` | Addressing the Orchestration Gap in Generalist Robots via Physical Agency · `2607.21725v1` | Physical agency, task design, and orchestration results, §§3–5 | [arXiv record](https://arxiv.org/abs/2607.21725v1), [paper HTML](https://arxiv.org/html/2607.21725v1#S3), [project](https://lianegalanti.github.io/Pigey/) |
| `show-harness` | Show-Harness: Just a VLM Agent Can Play Robots · `2609.10522v1` | Harness, GUMI interaction interface, and experiments, §§3–5 | [arXiv record](https://arxiv.org/abs/2609.10522v1), [paper HTML](https://arxiv.org/html/2609.10522v1#S3), [project](https://showlab.github.io/Show-Harness/) |
| `pear` | Training Reasoning Models in Simulation to Natively Use Real Robots · `2611.18562v1` | Robot-use RL, simulation and physical evaluations, and limitations, §§3–5 | [arXiv record](https://arxiv.org/abs/2611.18562v1), [paper HTML](https://arxiv.org/html/2611.18562v1#S3), [authors’ repository](https://github.com/mit-han-lab/pear) |
| `rlinf-vla` | RLinf-VLA: A Unified and Efficient Framework for Reinforcement Learning of Vision-Language-Action Models · `2510.06710v3` | Simulation RL system, benchmark results, and implementation, §§IV–V and VIII–IX | [arXiv record](https://arxiv.org/abs/2510.06710v3), [paper HTML](https://arxiv.org/html/2510.06710v3#S4), [project](https://rlinf-vla.github.io/), [RLinf v0.4 release](https://github.com/RLinf/RLinf/releases/tag/v0.4) |
| `mimo` | MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Improvement · `2610.11959v1` | The released MiMo distill and the authors’ downstream agentic RL experiments, §7 | [arXiv record](https://arxiv.org/abs/2610.11959v1), [paper HTML](https://arxiv.org/html/2610.11959v1#S7), [Xiaomi training dashboard](https://mimo.xiaomi.com/rl/mimo-v26/) |

## Project documentation and source

| Cache key | Repository | Revision | Source |
| --- | --- | --- | --- |
| `guava` | `hdacnw/guava-release` | `8eeed908bef4fb63c8bfc7c4e2fa2f5684eb067f` | [README](https://raw.githubusercontent.com/hdacnw/guava-release/8eeed908bef4fb63c8bfc7c4e2fa2f5684eb067f/README.md) |
| `agenticroborl` | `L-CodingSpace/AgenticRoboRL` | `ca9eaaf7f6b7cda4c6be30c12e0381e6531d17b7` | [README](https://raw.githubusercontent.com/L-CodingSpace/AgenticRoboRL/ca9eaaf7f6b7cda4c6be30c12e0381e6531d17b7/README.md) |
| `pigey` | `lianegalanti/Pigey` | `002cbda2797500b5cc18625f29dab206fc549922` | [README](https://raw.githubusercontent.com/lianegalanti/Pigey/002cbda2797500b5cc18625f29dab206fc549922/README.md) |
| `show-harness` | `showlab/Show-Harness` | `b46017a3b9e4e551503c70dc72aed4b6ee848d8d` | [README](https://raw.githubusercontent.com/showlab/Show-Harness/b46017a3b9e4e551503c70dc72aed4b6ee848d8d/README.md) |
| `pear` | `mit-han-lab/pear` | `faff47472fe2a4f66ed6503e9a711fa239ced223` | [README](https://raw.githubusercontent.com/mit-han-lab/pear/faff47472fe2a4f66ed6503e9a711fa239ced223/README.md) |
| `rlinf-vla` | `RLinf/RLinf` | `2348ece3df113874671478be1360ae3115b346e3` | [README](https://raw.githubusercontent.com/RLinf/RLinf/2348ece3df113874671478be1360ae3115b346e3/README.md), [SGLang rollout worker](https://raw.githubusercontent.com/RLinf/RLinf/2348ece3df113874671478be1360ae3115b346e3/rlinf/workers/rollout/sglang/sglang_worker.py) |

## Model cards

| Cache key | Repository | Revision | Source |
| --- | --- | --- | --- |
| `guava` | `AIcell/Guava-4B` | `11bae581163ebcd77cd6f5ea6b1b03b7f3db952c` | [Pinned model card](https://huggingface.co/AIcell/Guava-4B/raw/11bae581163ebcd77cd6f5ea6b1b03b7f3db952c/README.md) |
| `agenticroborl` | `ciciciciliu/AgenticRoboRL-Qwen3.5-9B` | `d2afc0eece65fab27d2f08d062de9c71ef342fc3` | [Pinned model card](https://huggingface.co/ciciciciliu/AgenticRoboRL-Qwen3.5-9B/raw/d2afc0eece65fab27d2f08d062de9c71ef342fc3/README.md) |
| `show-harness` | `showlab/Show-Harness-VLMs` | `c1c94dfa0f5f1e8827acbc9698ba5f765f1605e5` | [Pinned adapter model card](https://huggingface.co/showlab/Show-Harness-VLMs/raw/c1c94dfa0f5f1e8827acbc9698ba5f765f1605e5/README.md) |
| `mimo` | `XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B` | `1f09ddcc1a0ea45751ae0dfe2af20d533168c46f` | [Pinned model card](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B/raw/1f09ddcc1a0ea45751ae0dfe2af20d533168c46f/README.md) |
