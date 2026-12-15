#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
run_root="${1:-$project_root/outputs}"
mkdir -p "$run_root"
run_root="$(cd "$run_root" && pwd)"
source_root="$run_root/rigo-libero-source"
python_root="$run_root/rigo-libero-venv"
config_root="$run_root/rigo-libero-config"
revision=f78abd68ee283de9f9be3c8f7e2a9ad60246e95c

if [[ ! -d "$source_root/.git" ]]; then
    git init "$source_root"
fi
if ! git -C "$source_root" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$source_root" fetch --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git "$revision"
    git -C "$source_root" checkout --detach "$revision"
fi
if [[ "$(git -C "$source_root" rev-parse HEAD)" != "$revision" ]] \
   || [[ -n "$(git -C "$source_root" status --porcelain -- libero)" ]]; then
    echo "Expected a clean LIBERO checkout at $revision in $source_root" >&2
    exit 1
fi

rigo_uv="${RIGO_UV:-$(command -v uv || true)}"
if [[ -z "$rigo_uv" && -x "$HOME/.local/bin/uv" ]]; then
    rigo_uv="$HOME/.local/bin/uv"
fi
if [[ -z "$rigo_uv" ]]; then
    echo "Install uv or set RIGO_UV to its executable." >&2
    exit 1
fi
if [[ ! -x "$python_root/bin/python" ]]; then
    "$rigo_uv" venv --python 3.11 "$python_root"
fi
"$rigo_uv" pip install --python "$python_root/bin/python" \
    numpy==1.26.4 scipy==1.17.1 mujoco==2.3.7 robosuite==1.4.1 bddl==1.0.1 \
    torch==2.8.0 easydict==1.13 gym==0.25.2 future==1.0.0 opencv-python==4.11.0.86 \
    Pillow==12.1.1 PyYAML==6.0.3 h5py==3.15.1 matplotlib==3.11.2

"$python_root/bin/python" - "$source_root" "$config_root" <<'PY'
import json
from pathlib import Path
import sys

source, config = map(Path, sys.argv[1:])
package = source / "libero" / "libero"
datasets = config / "datasets"
datasets.mkdir(parents=True, exist_ok=True)
paths = {
    "benchmark_root": package,
    "bddl_files": package / "bddl_files",
    "init_states": package / "init_files",
    "datasets": datasets,
    "assets": package / "assets",
}
settings = config / "config.yaml"
expected = {key: str(value) for key, value in paths.items()}
if settings.exists():
    import yaml

    if yaml.safe_load(settings.read_text()) != expected:
        raise SystemExit(f"Existing configuration differs from {paths}")
else:
    settings.write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8")
PY

printf '%s\n' "LIBERO source $source_root" "LIBERO worker $python_root/bin/python" "LIBERO config $config_root"
