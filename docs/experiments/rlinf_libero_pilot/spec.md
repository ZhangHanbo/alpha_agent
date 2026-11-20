# RLinf LIBERO-Spatial pilot

The pilot checks the Alpha Agent launcher for π0.5 PPO in RLinf, restoration of model and optimizer state, and paired evaluation through HIVE. It compares RLinf's published supervised checkpoint with the step 2 PPO checkpoint across four matched cases. Training uses the upstream PPO recipe and its native simulator rewards. [Original execution record](record.md)

## Runtime setup

Run from the Alpha Agent repository root alongside a HIVE checkout with the LIBERO assets and submodules present. Set `hive_root` to the HIVE checkout when it lives elsewhere. Use an isolated RLinf checkout and a CUDA backend compatible with the selected GPU. On an RTX 5090, use a CUDA 12.8 or newer build. The launcher checks one visible CUDA device, a CUDA kernel, and an offscreen MuJoCo context before starting workers.

```bash
agent_root="$(pwd -P)"
hive_root="$agent_root/../hive-umi-openpi"
rlinf_root="$agent_root/outputs/rlinf_runtime/RLinf"
sft_dir="$agent_root/outputs/rlinf_runtime/libero-sft"
run_dir="$agent_root/outputs/rlinf_libero_pilot"
recipe="$agent_root/alpha_agent/integrations/rlinf/configs/pi05_libero_spatial_smoke.json"

git clone https://github.com/RLinf/RLinf.git "$rlinf_root"
git -C "$rlinf_root" checkout 2348ece3df113874671478be1360ae3115b346e3
(
  cd "$rlinf_root"
  export LIBERO_CONFIG_PATH="$(dirname "$rlinf_root")/libero-rlinf"
  UV_TORCH_BACKEND=cu128 bash requirements/install.sh --no-flash-attn embodied --model openpi --env libero
)
"$rlinf_root/.venv/bin/python" - "$sft_dir" <<'PY'
import sys
from huggingface_hub import snapshot_download

snapshot_download(
    "RLinf/RLinf-Pi05-LIBERO-SFT",
    revision="45ccfcc4e28634f1576ebf78cab0fbe2fd82432d",
    allow_patterns=["model.safetensors", "physical-intelligence/libero/norm_stats.json"],
    local_dir=sys.argv[1],
)
PY
```

The install and launch commands use a dedicated RLinf LIBERO configuration. The paired evaluator writes a separate configuration with HIVE's LIBERO asset paths. Use `CUDA_VISIBLE_DEVICES` to select a different GPU and `MUJOCO_GL=osmesa` for an installed OSMesa renderer. EGL is the default.

To reuse the original local runtime, set `rlinf_root` to `$hive_root/outputs/rlinf_runtime/RLinf` and `sft_dir` to `$hive_root/outputs/rlinf_runtime/checkpoints/45ccfcc4e28634f1576ebf78cab0fbe2fd82432d`. Keep `run_dir` under Alpha Agent for new attempts.

The validated RTX 5090 setup supplied a `UV_OVERRIDE` file with `torch==2.11.0+cu128`, `torchvision==0.26.0+cu128`, and `torchaudio==2.11.0+cu128` to retain CUDA 12.8 packages through OpenPI installation. The local run used `NUMBA_DISABLE_JIT=1` after a Numba crash during simulator reset. [RLinf installation guide](https://github.com/RLinf/RLinf/blob/v0.4/docs/source-en/rst_source/start/installation.rst)

## Launch and resume

The smoke recipe uses collocated workers, one pipeline stage, and CPU offload between phases. The launcher starts a local Ray instance with four CPU slots by default. Two environments start at Spatial task 0, initial state 0, and collect 40 controls each. Five controls per chunk give 16 chunk samples. One optimizer update uses a global batch of 16 with a microbatch of 1. The two attempts target one PPO step each. Each attempt has a 30-minute wall-time limit by default.

```bash
uv run alpha-agent post-train --config "$recipe" --rlinf-root "$rlinf_root" --sft "$sft_dir" --output "$run_dir" --dry-run
uv run alpha-agent post-train --config "$recipe" --rlinf-root "$rlinf_root" --sft "$sft_dir" --output "$run_dir"

checkpoint_dir="$run_dir/libero_spatial_ppo_openpi_pi05/checkpoints"
uv run alpha-agent post-train --config "$recipe" --rlinf-root "$rlinf_root" --sft "$sft_dir" --output "$run_dir" \
  --resume "$checkpoint_dir/global_step_1" --steps 2
```

Each attempt records its resolved config, preflight and training logs, wall time, sampled device-wide VRAM, and PPO metrics. Checkpoint acceptance requires the distributed training state, consolidated inference weights, and finite training and timing metrics. Resume restores the learner through RLinf's native checkpoint path. The rollout workers start fresh. Use `--runtime-python` if the RLinf interpreter lives outside its default virtual environment. [Upstream PPO recipe](https://github.com/RLinf/RLinf/blob/v0.4/examples/embodiment/config/libero_spatial_ppo_openpi_pi05.yaml)

## Paired evaluation

```bash
uv run --project "$hive_root" --extra torch --extra sim --with-editable "$agent_root" \
  alpha-agent evaluate --rlinf-root "$rlinf_root" --sft "$sft_dir" \
  --checkpoint "$checkpoint_dir/global_step_2" --output "$run_dir/paired_eval"
```

The evaluator loads one checkpoint at a time and scores the four committed cases with one HIVE worker. Spatial tasks 0 and 1 each use initial states 1 and 2, which are outside the smoke PPO training reset. Both checkpoints receive the same cameras, proprioception, prompt, simulator settings, normalization, and per-case sampling seed. The policy predicts 10 actions with three denoising steps, executes five per call, and records raw and bounded commands. HIVE's Spatial evaluator uses 10 settle steps and a 220-control episode budget.

The acceptance condition is eight completed rollouts across the two checkpoints, with success reported for each pair. A completed timeout without success counts as a task failure. Invalid or missing rollouts leave acceptance open and appear in `paired_eval/comparison.json`. The two optimizer steps and four cases are sized to test infrastructure. An out-of-memory run retains its logs and can be repeated with the same recipe on a single larger GPU. [Case manifest](../../../alpha_agent/integrations/rlinf/configs/libero_spatial_cases.jsonl)
