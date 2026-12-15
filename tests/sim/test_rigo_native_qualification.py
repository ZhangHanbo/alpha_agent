"""Lab-runner acceptance for packaged simulator profiles and their bundles."""

import json
from pathlib import Path

import pytest

from alpha_agent.rigo.app.drivers import drive_episode
from alpha_agent.rigo.recording import validate_bundle


_CONFIGS = Path(__file__).resolve().parents[2] / "alpha_agent" / "rigo" / "configs"


@pytest.mark.sim_alphagym_v2
@pytest.mark.parametrize("profile", ["alphagym_t08", "alphagym_t08_planner"])
def test_t08_profiles_complete_native_goals_and_validate_bundle(alphagym_v2, profile, tmp_path):
    from alpha_agent.rigo.app.episodes import hosted_episode

    config = json.loads((_CONFIGS / f"{profile}.json").read_text(encoding="utf-8"))
    config["simulator"].update(alphagym_v2)
    config["recording"] = "turns"
    case = {
        "id": "t08-0",
        "suite": "alphagym",
        "split": "development",
        "task_id": "long_horizon.causal_dual_flexiv_t08_v1",
        "seed": 0,
    }
    directory = tmp_path / "episode"
    with hosted_episode(config, case, directory, driver="oracle") as episode:
        result = episode.save(drive_episode(episode.session, config, episode.adapter, case))
    assert result["score"]["success"] is True
    calls = result["history"]
    if profile == "alphagym_t08_planner":
        assert calls[0]["call"]["tool"] == "plan_task"
        assert calls[0]["receipt"]["execution"]["controls"] == 0
    else:
        assert all(turn["call"]["tool"] not in {"plan_task", "plan_motion"} for turn in calls)
    assert validate_bundle(directory)["valid"] is True
