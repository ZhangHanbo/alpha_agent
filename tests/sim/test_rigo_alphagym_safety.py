import pytest


@pytest.mark.sim_alphagym
def test_native_supervisor_interventions_reach_the_tool_receipt(legacy_alphagym):
    from alpha_agent.rigo.app.registry import open_registered_worker as open_worker
    from alpha_agent.rigo.runtime.dispatcher import Dispatcher

    with open_worker("alphagym", legacy_alphagym) as adapter:
        dispatcher = Dispatcher(adapter, "motion", max_controls=200, max_controls_per_call=100)
        case = {"id": "supervisor-probe", "seed": 10000, "direction": "left_to_right"}
        dispatcher.reset(case)
        limited = dispatcher.dispatch(
            {
                "id": "approach-boundary",
                "tool": "ee_move",
                "args": {"arm": "left", "frame": "world", "position": [-0.0315, 0, 0.168]},
            }
        )
        assert limited["status"] == "ok"
        assert limited["evidence"].keys() == {"ee_pose_wxyz", "supervisor_interventions"}
        (scaled,) = limited["evidence"]["supervisor_interventions"]
        assert scaled.keys() == {"code", "executed_scale"}
        assert scaled["code"] == "ACTION_SCALED"
        assert 0 < scaled["executed_scale"] < 1

        dispatcher.reset(case)
        receipt = dispatcher.dispatch(
            {
                "id": "approach-center",
                "tool": "ee_move",
                "args": {"arm": "left", "frame": "world", "position": [0, 0, 0.026]},
            }
        )
        assert receipt["status"] == "failed"
        assert receipt["reason"] == "motion_blocked"
        assert 0 < receipt["controls"] == adapter.score()["control_steps"] < 100
        assert receipt["evidence"].keys() == {"supervisor_interventions"}
        interventions = receipt["evidence"]["supervisor_interventions"]
        assert len(interventions) == 2
        assert all(event.keys() == {"code", "executed_scale"} for event in interventions)
        scales = {event["code"]: event["executed_scale"] for event in interventions}
        assert scales["SAFETY_REJECT"] == 0
        assert 0 < scales["ACTION_SCALED"] < 1

        recovered = dispatcher.dispatch(
            {
                "id": "retreat-left",
                "tool": "ee_move",
                "args": {"arm": "left", "frame": "world", "position": [-0.46, -0.04, 0.39]},
            }
        )
        assert recovered["status"] == "ok"
        assert recovered["evidence"].keys() == {"ee_pose_wxyz"}
