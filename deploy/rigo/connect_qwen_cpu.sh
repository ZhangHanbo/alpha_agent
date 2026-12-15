#!/usr/bin/env bash
# Reconnect to a pre-staged Qwen CPU instance. Never fetch weights on the client.
# Example: deploy/rigo/connect_qwen_cpu.sh lab-5090 rigo-20261214/qwen
set -euo pipefail
if [[ $# != 2 || ! $1 =~ ^[a-zA-Z0-9_][a-zA-Z0-9_@.-]*$ ||
    ! $2 =~ ^[a-zA-Z0-9_-]+(/[a-zA-Z0-9_-]+)*$ ]]; then
    echo "Usage: $0 SSH_HOST DIRECTORY_RELATIVE_TO_REMOTE_HOME" >&2
    exit 2
fi
exec ssh -o BatchMode=yes -o ConnectTimeout=15 -o ExitOnForwardFailure=yes \
    -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
    -L 127.0.0.1:18751:127.0.0.1:18751 "$1" "bash -s -- $2" <<'LINUX'
set -euo pipefail
umask 077
[[ $(uname -s) == Linux ]]
cd "$HOME/$1"
[[ -f serve_qwen_cpu.py && -d model && -s source.json && -x .venv/bin/python ]]
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
if ! ss -ltnH 'sport = :18751' | grep -q .; then
    # The lock covers the lifetime of this environment's server, including startup.
    nohup flock -n .cpu.lock nice -n 10 .venv/bin/python -u serve_qwen_cpu.py \
        --weights model --port 18751 --threads 8 </dev/null >>service.log 2>&1 &
fi
for attempt in {1..60}; do
    if curl -fs --max-time 2 http://127.0.0.1:18751/v1/models | .venv/bin/python -c '
import json, sys
from serve_qwen_cpu import MODEL, REVISION
data = sys.stdin.read()
expected = [{"id": MODEL, "revision": REVISION, "engine": "transformers_cpu_bf16"}]
sys.exit(0 if data and json.loads(data).get("data") == expected else 1)
'; then
        echo "Verified Qwen3.5-4B transformers_cpu_bf16 at http://127.0.0.1:18751/v1"
        echo "Keep this terminal open and run the Rigo image and tool preflight."
        exec tail --pid="$PPID" -f /dev/null
    fi
    sleep 2
done
echo "CPU model unavailable. Check service.log in the remote staging directory." >&2
exit 1
LINUX
