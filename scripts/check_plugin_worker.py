"""Exercise the production Linux extension worker with the repository's text-only agent."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "plugins" / "agent"


def build_fixture(root):
    from alpha_agent.rigo.app.plugins.catalog import inspect_wheel

    if not shutil.which("uv"):
        raise RuntimeError("Install uv and cache the example's setuptools build dependency first")
    source = root / "agent"
    source.mkdir()
    (source / "lab_agent").mkdir()
    for name in ("pyproject.toml", "lab_agent/__init__.py", "lab_agent/rigo.json"):
        shutil.copyfile(EXAMPLE / name, source / name)
    result = subprocess.run(
        ["uv", "build", "--offline", "--no-python-downloads", "--wheel", "--out-dir", str(root), str(source)],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"Offline fixture build failed. Cache setuptools>=80.9 in uv first. {result.stderr.strip()}")
    wheels = list(root.glob("*.whl"))
    if len(wheels) != 1:
        raise RuntimeError("Expected one agent wheel from examples/plugins/agent")
    package = inspect_wheel(wheels[0])
    spec = package.spec
    if (
        spec.id != "lab.agent"
        or spec.kind != "agent"
        or set(spec.permissions) != {"observation", "propose"}
        or spec.tools != ["focus_view"]
    ):
        raise RuntimeError("Expected the text-only lab.agent fixture with only the focus_view tool")
    return package


def check_worker(root, ssh_host, timeout, ssh_config=None):
    if not ssh_host and not sys.platform.startswith("linux"):
        raise RuntimeError(
            "Local execution requires a Linux worker. Use --ssh-host <trusted-linux-alias> from this host."
        )

    from alpha_agent.rigo.app.plugins import PluginDriver, transport
    from alpha_agent.rigo.contracts.plugins import PluginWorker

    worker = PluginWorker(directory=str(root), ssh_host=ssh_host, timeout_s=timeout, ssh_config=ssh_config)
    executable = transport.command(worker)[0]
    if not shutil.which(executable):
        raise RuntimeError(f"Missing {executable} executable. Check your controller PATH")
    package = build_fixture(root)
    end = monotonic() + worker.timeout_s

    def check():
        if monotonic() >= end:
            raise TimeoutError("Linux worker did not complete both decisions before the deadline")

    context = {
        "observation": {"id": "check-0", "instruction": "Select the wrist camera."},
        "embodiment": {"cameras": ["main", "wrist"]},
        "tools": [{"name": "focus_view"}],
    }
    options = package.spec.options({"camera": "wrist"})
    with transport.connect(package, worker, options, 0, check, end, wall_s=worker.timeout_s) as pipe:
        driver = PluginDriver(pipe, package, worker, None, lambda: end, check)
        driver.reset(0)
        first = driver.act(context, [])
        if first.call != {"tool": "focus_view", "args": {"camera": "wrist"}}:
            raise RuntimeError("Unexpected camera proposal from the agent")
        context["observation"]["id"] = "check-1"
        if driver.act(context, []).call is not None:
            raise RuntimeError("The agent did not finish after one proposal")
    return {"ok": True, "worker": ssh_host or "local-linux", "package": package.identity, "proposal": first.call}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="""The Linux worker needs Docker with runsc and RIGO_PLUGIN_IMAGE set to a local sha256 image ID.
SSH requires an already trusted host alias and rigo plugin-worker on its PATH.
The controller builds a temporary example wheel offline with uv. No model or simulator is used.

Examples from the checkout
  uv run --no-sync python scripts/check_plugin_worker.py
  uv run --no-sync python scripts/check_plugin_worker.py --ssh-host linux-lab --timeout 45""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--ssh-host", help="Trusted SSH alias for a Linux worker. Default runs locally on Linux.")
    parser.add_argument("--ssh-config", help="Controller SSH configuration for this worker alias")
    parser.add_argument("--timeout", type=float, default=30.0, help="Worker deadline in seconds (default 30, max 600)")
    args = parser.parse_args()
    try:
        with TemporaryDirectory(prefix="rigo-acceptance-") as directory:
            result = check_worker(Path(directory), args.ssh_host, args.timeout, args.ssh_config)
    except (ImportError, OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Plugin worker check failed. {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
