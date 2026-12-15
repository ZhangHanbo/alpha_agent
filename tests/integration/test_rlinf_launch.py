import json
from pathlib import Path
import subprocess
import sys

import pytest

from alpha_agent.cli import main
from alpha_agent.integrations.rlinf import launch, runtime


_FAKE_ENTRY = """
import json
import os
from pathlib import Path
import sys

values = dict((key, json.loads(value)) for key, value in (
    arg.split("=", 1) for arg in sys.argv[1:] if "=" in arg
))
if "--cfg" in sys.argv:
    print(json.dumps(values))
    sys.exit(0)
if os.getenv("TEST_RLINF_EXIT"):
    print("unexpected worker exit")
    sys.exit(int(os.environ["TEST_RLINF_EXIT"]))
resume = values["runner.resume_dir"]
if resume:
    assert (Path(resume) / "actor/dcp_checkpoint/.metadata").is_file()
checkpoint = (
    Path(values["runner.logger.log_path"]) / values["runner.logger.experiment_name"]
    / "checkpoints" / ("global_step_" + str(values["runner.max_steps"])) / "actor"
)
(checkpoint / "dcp_checkpoint").mkdir(parents=True)
(checkpoint / "dcp_checkpoint/.metadata").write_text("optimizer state")
(checkpoint / "dcp_checkpoint/__0_0.distcp").write_text("shard")
(checkpoint / "model_state_dict").mkdir()
(checkpoint / "model_state_dict/full_weights.pt").write_text("weights")
"""


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    root = tmp_path / "pinned RLinf"
    entry = root / "examples/embodiment/train_embodied_agent.py"
    entry.parent.mkdir(parents=True)
    entry.write_text(_FAKE_ENTRY)
    subprocess.run(["git", "init", "-q", root], check=True)
    subprocess.run(["git", "-C", root, "add", "examples"], check=True)
    subprocess.run(
        ["git", "-C", root, "-c", "user.name=CI", "-c", "user.email=ci@example.test", "commit", "-qm", "fixture"],
        check=True,
    )
    pin = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    monkeypatch.setattr(runtime, "RLINF_COMMIT", pin)
    snapshot = tmp_path / "SFT, pinned"
    stats = snapshot / runtime.LIBERO_ASSET
    stats.parent.mkdir(parents=True)
    stats.write_text("{}")
    weights = snapshot / "model.safetensors"
    weights.write_text("weights")
    monkeypatch.setattr(launch, "SFT_WEIGHTS_SHA256", launch._file_sha256(weights))
    monkeypatch.setattr(launch, "SFT_STATS_SHA256", launch._file_sha256(stats))
    monkeypatch.setattr(launch, "_PREFLIGHT", "print('CUDA and EGL fixture')")
    monkeypatch.setattr(launch, "_READ_METRICS", "print('{\"train/actor/grad_norm\": 1}')")
    monkeypatch.setattr(launch, "_sample_vram", lambda _: 10)
    output = tmp_path / "run, result"
    python = tmp_path / "python-link"
    python.symlink_to(sys.executable)
    command = [
        "post-train", "--rlinf-root", str(root), "--runtime-python", str(python),
        "--sft", str(snapshot), "--output", str(output),
    ]
    return command, output, stats


def test_dry_run_composes_the_pinned_smoke_config_without_creating_output(pilot, capfd):
    command, output, stats = pilot
    assert main([*command, "--dry-run"]) == 0
    config = json.loads(capfd.readouterr().out)
    assert config["env.train.total_num_envs"] == 2
    assert config["env.train.max_steps_per_rollout_epoch"] == 40
    assert config["actor.global_batch_size"] == 16
    assert config["++actor.model.openpi_data.norm_stats_path"] == str(stats)
    assert config["runner.max_steps"] == 1
    assert not output.exists()


def test_cli_launches_then_resumes_training_state(pilot, capsys):
    command, output, _ = pilot
    assert main(command) == 0
    checkpoint1 = Path(json.loads(capsys.readouterr().out)["checkpoint"])
    assert checkpoint1.name == "global_step_1"
    assert main([*command, "--steps", "2", "--resume", str(checkpoint1)]) == 0
    checkpoint2 = Path(json.loads(capsys.readouterr().out)["checkpoint"])
    assert checkpoint2.name == "global_step_2"
    status = json.loads((output / "attempts/002/status.json").read_text())
    assert status["resume"] == str(checkpoint1)
    assert status["status"] == "completed"
    assert status["peak_device_vram_mib"] == 10
    assert status["argv"][0].endswith("/python-link")
    assert (output / "attempts/002/resolved.yaml").is_file()
    assert (output / "attempts/002/metrics.json").is_file()


def test_worker_failure_propagates_and_preserves_log(pilot, monkeypatch):
    command, output, _ = pilot
    monkeypatch.setenv("TEST_RLINF_EXIT", "7")
    assert main(command) == 7
    attempt = output / "attempts/001"
    status = json.loads((attempt / "status.json").read_text())
    assert (status["status"], status["failed_stage"], status["exit_code"]) == ("failed", "training", 7)
    assert "unexpected worker exit" in (attempt / "train.log").read_text()


def test_resume_rejects_missing_optimizer_and_changed_inputs(pilot, capsys):
    command, output, stats = pilot
    assert main(command) == 0
    checkpoint = Path(json.loads(capsys.readouterr().out)["checkpoint"])
    resume = [*command, "--steps", "2", "--resume", str(checkpoint)]
    metadata = checkpoint / "actor/dcp_checkpoint/.metadata"
    metadata.unlink()
    with pytest.raises(SystemExit, match="2"):
        main(resume)
    assert "training state is incomplete" in capsys.readouterr().err
    metadata.write_text("optimizer state")
    stats.write_text('{"changed": true}')
    with pytest.raises(SystemExit, match="2"):
        main(resume)
    assert "normalization do not match" in capsys.readouterr().err
    assert not (output / "attempts/002").exists()


def test_runtime_validates_checkout_and_snapshot(tmp_path, pilot, capsys):
    command, output, _ = pilot
    with pytest.raises(SystemExit, match="2"):
        main([*command, "--rlinf-root", str(tmp_path / "missing"), "--dry-run"])
    assert "checkout is missing" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="2"):
        main([*command, "--sft", str(tmp_path / "missing"), "--dry-run"])
    assert "snapshot file is missing" in capsys.readouterr().err
    assert not output.exists()
