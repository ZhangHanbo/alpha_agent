"""Install locked test dependencies and the matching CPU-only PyTorch wheels."""

from pathlib import Path
import subprocess
import tomllib


def main():
    root = Path(__file__).resolve().parents[1]
    lock = tomllib.loads((root / "uv.lock").read_text(encoding="utf-8"))
    versions = {entry["name"]: entry["version"] for entry in lock["package"]}
    torch = ("torch", "torchvision")
    excluded = sorted(name for name in versions if name in torch or name.startswith(("cuda-", "nvidia-", "triton")))
    sync = ["uv", "sync", "--locked", "--extra", "console", "--extra", "train", "--group", "dev"]
    for name in excluded:
        sync.extend(("--no-install-package", name))
    subprocess.run(sync, cwd=root, check=True)
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--no-deps",
            "--default-index",
            "https://download.pytorch.org/whl/cpu",
            *(f"{name}=={versions[name]}+cpu" for name in torch),
        ],
        cwd=root,
        check=True,
    )


if __name__ == "__main__":
    main()
