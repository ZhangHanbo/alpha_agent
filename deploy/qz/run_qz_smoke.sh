#!/usr/bin/env bash
set -euo pipefail

# Entrypoint for local or QZ container smoke testing of MiMo-V2.6 training.
# Usage:
#   bash deploy/qz/run_qz_smoke.sh tiny
#   bash deploy/qz/run_qz_smoke.sh formal /inspire/.../MiMo-V2.6-Distill-Qwen-9B

MODE="${1:-tiny}"
MODEL_PATH="${2:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1

echo "[mimo-v26-smoke] python=$(command -v "${PYTHON_BIN}") mode=${MODE}"

"${PYTHON_BIN}" -m pytest tests/integration/test_agent_training.py tests/integration/test_agent_core.py -q

if [ "${MODE}" = "tiny" ]; then
  "${PYTHON_BIN}" deploy/qz/mimo_v26_smoke.py --mode tiny --device cpu --dtype float32
elif [ "${MODE}" = "formal" ]; then
  if [ -z "${MODEL_PATH}" ]; then
    echo "Usage: $0 formal /inspire/.../MiMo-V2.6-Distill-Qwen-9B" >&2
    exit 2
  fi
  "${PYTHON_BIN}" -c "import torch, torchvision, transformers, peft; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), 'torch', torch.__version__, 'transformers', transformers.__version__)"
  "${PYTHON_BIN}" deploy/qz/mimo_v26_smoke.py --mode formal --model-path "${MODEL_PATH}" --device cuda:0 --dtype bfloat16
else
  echo "Unknown mode: ${MODE} (expected tiny or formal)" >&2
  exit 2
fi
