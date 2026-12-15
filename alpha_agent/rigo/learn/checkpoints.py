"""Save and restore adapter, optimizer, and RNG state."""

from pathlib import Path
from tempfile import TemporaryDirectory

from ..drivers.vlm.checkpoint import with_checkpoint as with_checkpoint
from ..recording.artifacts import compact_json, file_sha256, read_json


def save_checkpoint(root, policy, optimizer, progress, run):
    import torch

    path = root / f"checkpoint-{progress['step']:06d}"
    with TemporaryDirectory(prefix=".save-", dir=root) as work:
        staging = Path(work) / "checkpoint"
        staging.mkdir()
        policy.model.save_pretrained(staging / "adapter", selected_adapters=["default"])
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "cpu_rng": torch.random.get_rng_state(),
                "cuda_rng": (
                    torch.cuda.get_rng_state(policy.config.device)
                    if str(policy.config.device).startswith("cuda")
                    else None
                ),
            },
            staging / "trainer.pt",
        )
        artifacts = {
            file.relative_to(staging).as_posix(): file_sha256(file) for file in staging.rglob("*") if file.is_file()
        }
        (staging / "checkpoint.json").write_text(
            compact_json(
                {
                    "version": 1,
                    "run": run,
                    "progress": progress,
                    "artifacts": artifacts,
                }
            )
            + "\n"
        )
        staging.rename(path)
    return path


def restore_checkpoint(path, policy, optimizer, run):
    import torch

    if path is None:
        return {"step": 0, "position": 0}
    path = Path(path)
    metadata = read_json(path / "checkpoint.json")
    if metadata["version"] != 1 or compact_json(metadata["run"]) != compact_json(run):
        raise ValueError("Resume requires the original model, trainer settings, and training data")
    trainer_state = path / "trainer.pt"
    if file_sha256(trainer_state) != metadata["artifacts"]["trainer.pt"]:
        raise ValueError("Trainer checkpoint checksum failed")
    state = torch.load(trainer_state, map_location="cpu", weights_only=True)
    optimizer.load_state_dict(state["optimizer"])
    torch.random.set_rng_state(state["cpu_rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"], policy.config.device)
    return metadata["progress"].copy()
