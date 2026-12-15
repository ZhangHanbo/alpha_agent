"""The distribution and worker surface must import with Python's standard library alone."""

from pathlib import Path
import shutil
import subprocess
import sys

import pytest

import alpha_agent_sdk as sdk
from alpha_agent_sdk import contracts, plugins

ROOT = Path(__file__).resolve().parents[2]


def test_typed_result_snapshots_preserve_nested_extension_fields():
    raw = {
        "complete": True,
        "episodes": [
            {
                "episode_id": "e",
                "task_success": False,
                "controls": 5,
                "score": {"success": False},
                "verification": {"verdict": "inconclusive"},
            }
        ],
        "components": {"model": {"name": "selected", "revision": {"commit": "123"}}},
        "extension": {"items": [{"n": 7}]},
    }
    result = sdk.RunResult.from_dict(raw)
    assert result.complete and not result.episodes[0].task_success
    assert isinstance(result.episodes[0], sdk.EpisodeResult)
    assert isinstance(result.episodes[0].verification, sdk.Verification)
    assert isinstance(result.components.model, sdk.ComponentIdentity)
    assert isinstance(result.components.model.revision, sdk.Revision)
    assert result.extension["items"][0].n == 7
    assert result["episodes"][0].score.success is False
    assert result.to_dict() == raw
    raw["episodes"][0]["score"]["success"] = True
    assert result.to_dict()["episodes"][0]["score"]["success"] is False
    with pytest.raises(AttributeError):
        _ = result.nonexistent
    with pytest.raises(TypeError):
        sdk.RunResult.from_dict(None)


def test_view_and_turn_use_typed_nested_contracts():
    turn = sdk.TurnResult(
        request={"tool": "focus_view", "args": {"camera": "base"}},
        receipt={"status": "ok", "verification": {"verdict": "met"}},
        view={
            "observation": {"cameras": {"base": {"freshness": "current"}}},
            "tools": [{"name": "focus_view"}],
            "budgets": {"calls": 1},
        },
    )
    assert isinstance(turn.view.observation.cameras.base, sdk.CameraFrame)
    assert isinstance(turn.view.budgets, sdk.RemainingBudget)
    assert isinstance(turn.request, sdk.ToolCall)
    assert isinstance(turn.receipt, sdk.ToolReceipt)
    assert isinstance(turn.view.tools[0], sdk.ToolSpec)
    assert turn.request.args.camera == "base"
    assert turn.receipt.verification.verdict == "met"


def test_every_public_contract_and_plugin_is_available_at_root():
    for module in (contracts, plugins):
        for name in module.__all__:
            assert name in sdk.__all__
            assert getattr(sdk, name) is getattr(module, name)
    assert sdk.CONTRACT == "rigo.plugin/v1"
    assert sdk.propose("focus_view", camera="wrist") == {"tool": "focus_view", "args": {"camera": "wrist"}}


@pytest.mark.parametrize("worker", [False, True])
def test_import_without_site_packages_or_host_dependencies(tmp_path, worker):
    source = ROOT / "sdk/alpha_agent_sdk"
    if worker:
        target = tmp_path / "alpha_agent_sdk"
        target.mkdir()
        shutil.copyfile(source / "__init__.py", target / "__init__.py")
        for name in ("contracts", "plugins"):
            shutil.copytree(source / name, target / name)
    program = """
import sys
sys.path.insert(0, sys.argv[1])
from alpha_agent_sdk import *
assert CONTRACT == 'rigo.plugin/v1'
assert propose('focus_view')['tool'] == 'focus_view'
assert not {'numpy', 'websockets', 'alpha_agent', 'alpha_gym', 'hive', 'msgpack'} & sys.modules.keys()
if sys.argv[2] == 'worker':
    assert 'Rigo' not in globals()
else:
    from alpha_agent_sdk import recordings, policies, environments
    assert Rigo and policies.connect and recordings.replay
    try:
        environments.list_envs()
    except MissingDependencyError as error:
        assert "alpha_gym" in str(error)
    else:
        raise AssertionError("alpha_gym unavailable in isolated Python")
"""
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-B",
            "-c",
            program,
            tmp_path if worker else source.parent,
            "worker" if worker else "client",
        ],
        check=True,
        cwd=tmp_path,
    )


def test_model_completion_preserves_identity_and_cost():
    completion = sdk.ModelCompletion(
        identity={"kind": "remote", "fingerprint": "x"},
        text="done",
        model="fixture",
        tool_calls=[{"name": "focus_view"}],
        usage={"tokens": 1},
        latency_s=0.1,
        cost=0.0,
    )
    assert isinstance(completion.identity, sdk.ModelIdentity)
    assert completion.identity.fingerprint == "x"
    assert completion.tool_calls[0].name == "focus_view"
    assert completion.cost == 0 and completion.usage.tokens == 1


def test_environment_binds_native_constructor_without_reset(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from alpha_agent_sdk import environments

    make_env = Mock()
    env_id = "dual_franka"
    task = "block_transfer"
    gym = SimpleNamespace(
        list_envs=lambda: [env_id],
        list_tasks=lambda name: [task],
        list_benchmarks=lambda: ["franka_dual_pnp_compose/v1"],
        list_instances=lambda name, task: [0, 1],
        resolve_case=lambda name, task, **opts: (name, task, opts),
        describe=lambda name: {"env_id": name},
        preflight=lambda name, task: {"env_id": name, "task_id": task, "checked": "catalog"},
        make_env=make_env,
    )
    monkeypatch.setitem(sys.modules, "alpha_gym", gym)
    assert environments.list_envs() == [env_id]
    assert environments.list_tasks(env_id) == [task]
    assert environments.list_benchmarks() == ["franka_dual_pnp_compose/v1"]
    assert environments.list_instances(env_id, task=task) == [0, 1]
    assert environments.resolve_case(env_id, task=task, instance=1) == (env_id, task, {"instance": 1})
    assert environments.describe(env_id).env_id == env_id
    assert environments.preflight(env_id, task=task).checked == "catalog"
    make_env.assert_not_called()
    native = environments.make(env_id, task=task, control_mode="cartesian")
    assert native is make_env.return_value
    native.reset.assert_not_called()
    make_env.assert_called_once_with(env_id, task=task, control_mode="cartesian")


def test_offline_legacy_gym_accepts_canonical_sdk_calls(monkeypatch):
    from types import SimpleNamespace
    from alpha_agent_sdk import environments

    old = SimpleNamespace(
        list_envs=lambda: ["playground.franka", "benchmark.libero"],
        make_env=lambda name, task: (name, task),
    )
    monkeypatch.setitem(sys.modules, "alpha_gym", old)
    assert environments.list_envs() == ["dual_franka", "libero_classic"]
    assert environments.list_envs(legacy=True) == old.list_envs()
    assert environments.make("dual_franka", task="block_transfer") == ("playground.franka", "block_transfer")
