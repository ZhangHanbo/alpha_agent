#!/usr/bin/env bash
# Stage only on the Linux inference server. Rerunning resumes an interrupted curl download.
set -euo pipefail
umask 077
if [[ $(uname -s) != Linux || $# != 1 ]]; then
    echo "Usage on Linux: $0 /absolute/path/to/qwen" >&2
    exit 2
fi
destination=$1
if [[ $destination != /* ]]; then
    echo "Pass an absolute staging directory" >&2
    exit 2
fi
server=$(cd "$(dirname "$0")" && pwd)/serve_qwen_cpu.py
revision=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
mirror=${HF_ENDPOINT:-https://huggingface.co}
mkdir -p "$destination/model"
cd "$destination"
exec 9>.stage.lock
flock -n 9 || { echo "Staging is already active" >&2; exit 1; }
if [[ ! -s source.json ]]; then
    curl -fsSL --proto '=https' --retry 3 --connect-timeout 10 --max-time 60 \
        "$mirror/api/models/Qwen/Qwen3.5-4B/revision/$revision?blobs=true" -o source.tmp
    mv source.tmp source.json
fi
python3 - "$revision" <<'PY'
import json
import sys
from pathlib import Path

data = json.loads(Path("source.json").read_text())
if data.get("sha") != sys.argv[1] or data.get("id") != "Qwen/Qwen3.5-4B":
    raise ValueError("Unexpected snapshot revision")
PY
for filename in config.json chat_template.jinja tokenizer.json tokenizer_config.json \
    preprocessor_config.json video_preprocessor_config.json merges.txt vocab.json \
    model.safetensors.index.json model.safetensors-0000{1,2}-of-00002.safetensors; do
    file=model/$filename
    size=$(python3 -c 'import json,sys; print(next(f["size"] for f in json.load(open("source.json"))["siblings"] if f["rfilename"]==sys.argv[1]))' "$filename")
    if [[ -f $file && $(stat -c %s "$file") == "$size" ]]; then
        continue
    fi
    if [[ -e $file ]] && fuser -s "$file"; then
        echo "$filename is already in use. Wait for its writer to finish." >&2
        exit 1
    fi
    curl -fsSL --proto '=https' --retry 3 --connect-timeout 15 --max-time 3600 -C - \
        "$mirror/Qwen/Qwen3.5-4B/resolve/$revision/$filename" -o "$file"
done
exec nice -n 10 "${QWEN_PYTHON:-$destination/.venv/bin/python}" -u "$server" --weights model
