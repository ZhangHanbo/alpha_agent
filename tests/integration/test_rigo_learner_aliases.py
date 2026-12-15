"""Keep the earlier nested learner imports working without physical packages."""

from importlib import import_module, reload
from subprocess import run
import sys
from warnings import catch_warnings, simplefilter

import pytest


_LEARN = "alpha_agent.rigo.learn."


@pytest.mark.parametrize(
    ("name", "exports"),
    [
        (
            "data",
            [
                "ADMISSION_VERSION",
                "DATASET_VERSION",
                "export_demonstration",
                "pack_observation",
                "prepare_data",
                "read_demonstrations",
                "replay_success",
                "unpack_observation",
                "write_demonstration",
                "write_replay_admission",
            ],
        ),
        ("envs", ["ParallelRollouts"]),
        ("evaluation", ["with_checkpoint"]),
        ("logging", ["RunMetrics"]),
        ("training", ["group_advantages", "train_grpo", "train_sft", "verify_sample", "write_demonstration"]),
        ("visualization", ["write_training_report"]),
    ],
)
def test_historical_learner_aggregate_packages(name, exports):
    alias = import_module(_LEARN + name)
    assert alias.__name__ == alias.__package__ == _LEARN + name
    assert alias.__spec__.submodule_search_locations is not None
    assert alias.__all__ == exports


@pytest.mark.parametrize(
    ("name", "target", "symbol", "warns"),
    [
        ("data.dataset", _LEARN + "dataset", "read_demonstrations", True),
        ("data.demonstrations", _LEARN + "demonstrations", "replay_success", True),
        ("data.preprocess", _LEARN + "prepare", "prepare_data", True),
        ("envs.rollouts", "alpha_agent.rigo.app.rollouts", "ParallelRollouts", True),
        ("evaluation.checkpoints", "alpha_agent.rigo.drivers.vlm.checkpoint", "policy_provenance", True),
        ("logging.artifacts", "alpha_agent.rigo.core.jsonio", "write_json_artifact", False),
        ("logging.metrics", _LEARN + "metrics", "RunMetrics", True),
        ("training.checkpoints", _LEARN + "checkpoints", "restore_checkpoint", True),
        ("training.sample_replay", _LEARN + "sample_replay", "verify_sample", True),
        ("training.trainer", _LEARN + "grpo", "train_grpo", False),
        ("visualization.report", _LEARN + "report", "write_training_report", True),
    ],
)
def test_historical_learner_leaves_keep_objects_and_warning_behavior(name, target, symbol, warns):
    alias = reload(import_module(_LEARN + name))
    assert alias.__spec__.submodule_search_locations is None
    assert alias is not import_module(target)
    expected = getattr(import_module(target), symbol)
    with catch_warnings(record=True) as warnings:
        simplefilter("always")
        assert getattr(alias, symbol) is expected
        assert getattr(alias, symbol) is expected
    assert [str(warning.message) for warning in warnings] == (
        [f"{_LEARN}{name}.{symbol} moved to {target}.{symbol}"] if warns else []
    )
    assert all(warning.category is DeprecationWarning for warning in warnings)


def test_legacy_rollouts_load_lazily_and_use_the_app_episode_host():
    run(
        [
            sys.executable,
            "-c",
            """
import warnings
from sys import modules

from alpha_agent.rigo.learn import envs
from alpha_agent.rigo.learn.envs import rollouts

assert "alpha_agent.rigo.app.rollouts" not in modules
with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter("always")
    from alpha_agent.rigo.learn.envs import ParallelRollouts
    from alpha_agent.rigo.learn.envs.rollouts import ParallelRollouts as child_rollouts
    assert envs.ParallelRollouts is rollouts.ParallelRollouts
assert [item.category for item in seen] == [DeprecationWarning, DeprecationWarning]

from alpha_agent.rigo.app.episodes import hosted_episode
from alpha_agent.rigo.app.rollouts import ParallelRollouts as application_rollouts

assert ParallelRollouts is child_rollouts is application_rollouts
assert ParallelRollouts({}).host is hosted_episode
""",
        ],
        check=True,
    )
