# MiMo-V2.6 Training & Testing on the QZ (Inspire) Platform

This runbook documents how to verify and train **`XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B`** (pinned at `1f09ddcc1a0ea45751ae0dfe2af20d533168c46f`) with `alpha_agent`, starting with zero-download local smoke tests and scaling up to formal GPU tests on QZ via `inspire`.

## What MiMo-V2.6 Training Support Adds

1. **Hybrid Qwen3.5 LoRA targets (`"lora_target_modules": "qwen3_5"`):** Targets both full-attention layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`), Gated DeltaNet `linear_attn` layers (`in_proj_qkv`, `in_proj_a`, `in_proj_b`, `in_proj_z`, `out_proj`), and language MLPs (`gate_proj`, `up_proj`, `down_proj`) while leaving `model.visual` frozen.
2. **Thinking-trace support (`enable_thinking: true`):** Preserves `<think>...</think>` during decoding, extracts the JSON tool call after `</think>` (including when the chat template opens `<think>\n` in the prompt), records `thinking` in sampled traces, and closes `<think>` properly during SFT on oracle demos without CoT.
3. **Multi-EOS & memory controls:** Supports list `eos_token_id` values in rollout/replay/SFT, enables `activation_checkpointing_enable` / `gradient_checkpointing` with `.train()` / `.eval()` mode toggling, adds `torchvision` to the `train` extra (required by `Qwen3VLProcessor`), and exposes `--learning-rate`, `--grad-accum`, `--save-every`, `--clip`, `--beta`, and `--no-recovery-replay` in `alpha-agent agent train`.
4. **Packaged config:** [alphagym_mimo_v26.json](../alpha_agent/agent/configs/alphagym_mimo_v26.json).

## Step 1 — Local Smoke Test (No Weight Downloads)

Run locally without downloading or loading MiMo weights:

```bash
PYTHON_BIN=.venv/bin/python bash deploy/qz/run_qz_smoke.sh tiny
```

This builds a tiny random `Qwen3_5ForConditionalGeneration` + `Qwen3VLProcessor` with a MiMo-V2.6-style `<think>` template and dual EOS tokens, validates `alphagym_mimo_v26.json`, checks hybrid LoRA coverage, verifies multimodal logprob replay (`verify_sample`), and exercises `train_sft` (+ `grad_accum=2` + resume) and `train_grpo` (+ recovery replay gate + resume).

## Step 2 — Stage Weights, Code, and Image on QZ (`inspire`)

Because `分布式训练空间` has no outbound public internet, follow the `InspireSkill` two-workspace workflow:

### A. Stage code and MiMo-V2.6 weights in `CPU资源空间`

1. Query live account/project/quota/image state:
   ```bash
   inspire account check
   inspire project list
   inspire notebook quota --workspace CPU资源空间
   inspire image list --workspace CPU资源空间
   ```
2. Start a CPU Notebook in `CPU资源空间`, clone `alpha_agent` and pinned `alpha_gym` (`49a906c440500cedfa97f3fe6a7abb1f5718259a`) onto shared project storage (`/inspire/<tier>/project/<topic>/<user>/...`), and snapshot MiMo-V2.6:
   ```bash
   export REMOTE_ROOT=/inspire/qb-ilm2/project/<topic>/<path-user>
   python3 -c '
   from huggingface_hub import snapshot_download
   snapshot_download(
       "XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B",
       revision="1f09ddcc1a0ea45751ae0dfe2af20d533168c46f",
       local_dir="'"$REMOTE_ROOT"'/weights/MiMo-V2.6-Distill-Qwen-9B",
   )
   '
   ```

### B. Provision the QZ Testing Docker Image

Either register and push [deploy/qz/Dockerfile](../deploy/qz/Dockerfile):

```bash
inspire image register --name alpha-agent-mimo-v26 --version v1 --workspace 分布式训练空间
# Build with QZ internal mirrors if building inside the cluster network, then docker tag & docker push
inspire image sync alpha-agent-mimo-v26:v1 --workspace 分布式训练空间 --wait
```

Or install `alpha-agent[train]` (plus optional `causal-conv1d` and `flash-linear-attention` for faster Gated DeltaNet kernels) using QZ's internal PyPI/PyTorch Nexus mirrors inside a running Notebook, clean caches, and snapshot with:

```bash
inspire notebook save-image <notebook-name> --workspace 分布式训练空间 --name alpha-agent-mimo-v26-v1 --flatten
```

## Step 3 — Formal GPU Smoke & Training in `分布式训练空间`

1. Query live GPU quotas and availability first:
   ```bash
   inspire job quota --workspace 分布式训练空间
   inspire resources availability --workspace 分布式训练空间
   inspire image list --workspace 分布式训练空间 --keyword alpha-agent-mimo
   ```
2. Run a single-GPU formal smoke Job (`--dry-run` first; keep `--shm-size` ≤ quota memory):
   ```bash
   inspire job create --dry-run \
     --name mimo-v26-smoke \
     --workspace 分布式训练空间 \
     --project <project> \
     --group <compute-group> \
     --quota <1-gpu,cpu,mem> \
     --shm-size <gib> \
     --image <ready-image-name> \
     --command "cd $REMOTE_ROOT/alpha_agent && bash deploy/qz/run_qz_smoke.sh formal $REMOTE_ROOT/weights/MiMo-V2.6-Distill-Qwen-9B"
   ```
   *(If debugging interactively in an H100/H200 Notebook, remember `JupyterTerminal` rejects local `--stdin` / pipes on `inspire notebook exec`; stage scripts on `/inspire/...` and invoke them by path.)*
3. After the formal smoke passes (`probe_replay_error <= 0.05`, SFT + resume, GRPO + recovery replay + resume), create a local-path AlphaGym config pointing `policy.model.source` to `$REMOTE_ROOT/weights/MiMo-V2.6-Distill-Qwen-9B` with `"local_files_only": true` (omitting `baseline`), and launch `alpha-agent agent collect`, `train sft`, and `train grpo` as GPU Jobs.
