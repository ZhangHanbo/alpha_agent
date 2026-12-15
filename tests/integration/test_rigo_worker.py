from importlib import import_module
from multiprocessing.connection import Connection
import os
from pathlib import Path
import socket
import subprocess
import sys
import warnings

import pytest


@pytest.mark.parametrize(
    ("legacy", "canonical", "symbol"),
    [
        ("runtime", "runtime.worker", "ControlAbort"),
        ("alphagym", "backends.alphagym_legacy", "_pixel"),
        ("behavior", "backends.behavior", "_msgpack_numpy"),
        ("robocasa", "backends.robocasa", "_format_result"),
        ("transfer_identity", "backends.transfer_identity", "loaded_checkout"),
        ("perception", "tools.providers.sam3", "Sam3"),
        ("robocasa_rldx", "tools.providers.rldx", "RLDXProvider"),
        ("baselines", "drivers.baselines", "FROZEN_MODELS"),
        ("model", "drivers.vlm.config", "ModelConfig"),
        ("model", "drivers.vlm.model", "VisionPolicy"),
        ("model", "recording.sample_store", "TraceStore"),
        ("model", "drivers.vlm.config", "POLICY_INTERFACE"),
        ("model", "drivers.vlm.config", "QWEN_4B"),
        ("model", "drivers.vlm.config", "QWEN_4B_REVISION"),
        ("model", "drivers.vlm.config", "DEFAULT_LORA_TARGETS"),
        ("model", "drivers.vlm.config", "QWEN35_LORA_TARGETS"),
        ("model", "drivers.vlm.checkpoint", "adapter_dir"),
        ("model", "drivers.vlm.parsing", "answer_for"),
        ("model", "drivers.vlm.model", "eos_token_ids"),
        ("model", "drivers.vlm.parsing", "format_sft_target"),
        ("model", "drivers.vlm.checkpoint", "load_policy"),
        ("model", "drivers.vlm.parsing", "parse_response"),
        ("model", "drivers.vlm.model", "primary_eos_token_id"),
        ("model", "drivers.vlm.parsing", "prompt_opens_thinking"),
        ("model", "drivers.vlm.parsing", "split_thinking"),
        ("safety", "verify.workspace", "SafetyPolicy"),
        ("training", "learn.grpo", "train_grpo"),
    ],
)
def test_legacy_modules_alias_canonical_worker_components(legacy, canonical, symbol):
    old = import_module(f"alpha_agent.agent.{legacy}")
    new = import_module(f"alpha_agent.rigo.{canonical}")
    if legacy == "runtime":
        value = getattr(old, symbol)
    else:
        with pytest.warns(DeprecationWarning, match="moved to") as caught:
            value = getattr(old, symbol)
        if legacy == "model":
            assert caught[0].filename == __file__
            assert str(caught[0].message).endswith(f"alpha_agent.rigo.{canonical}.{symbol}")
    assert value is getattr(new, symbol)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert getattr(old, symbol) is value


@pytest.mark.parametrize("module", ["alpha_agent.agent.runtime", "alpha_agent.rigo.runtime.worker"])
def test_worker_module_entrypoints_dispatch_the_same_rpc(tmp_path, module):
    repo = Path(__file__).resolve().parents[2]
    checkpoint = tmp_path / "missing.safetensors"
    config = {"source_root": str(tmp_path), "checkpoint": str(checkpoint)}
    host, worker = socket.socketpair()
    legacy = module == "alpha_agent.agent.runtime"
    worker_module = "perception" if legacy else "alpha_agent.rigo.runtime.tools.providers.sam3"
    tag = () if legacy else ("rigo.rpc/v1",)
    with (
        host,
        worker,
        subprocess.Popen(
            [sys.executable, "-m", module, str(worker.fileno()), worker_module],
            cwd=tmp_path,
            env={**os.environ, "PYTHONPATH": str(repo)},
            pass_fds=(worker.fileno(),),
        ) as child,
    ):
        worker.close()
        with Connection(host.detach()) as connection:
            connection.send((*tag, "build", (config,), {}))
            assert connection.poll(10)
            success, error = connection.recv()
            assert not success
            assert error["type"] == "FileNotFoundError"
            assert error["message"] == f"Missing SAM3 checkpoint: {checkpoint}"
            assert str(checkpoint) in error["traceback"]
            connection.send((*tag, "close", (), {}))
        assert child.wait(timeout=10) == 0
