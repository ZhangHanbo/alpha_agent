"""A failed debug trial and a scored test incur one shared cross-trial overhead."""

from alpha_agent.rigo.evaluation.evidence import _research_stats
from alpha_agent.rigo.evaluation.v3.reports import summarize


def test_research_totals_include_search_and_update_once():
    rows = [
        dict(role=role, task_success=role == "test", status="completed", autonomous=True, online_s=3.0, cost_usd=0.5)
        for role in ("debug", "test")
    ]
    task = {"overhead_s": 4.0, "overhead_usd": 2.0, "experience_update_s": 1.0}
    raw = summarize(rows, 1, overhead_s=4.0, overhead_usd=2.0)
    portable = _research_stats([task], rows)
    assert raw["overall_sr"] == 0.5 and raw["test_sr"] == 1
    assert raw["online_s"] == 5.0
    for result in (raw, portable):
        assert result["trial_execution_s"] == 6
        assert result["trial_execution_usd"] == 1
        assert result["total_online_s"] == 10
        assert result["total_online_usd"] == 3
        assert result["mean_online_s_per_trial"] == 5
    assert portable["experience_update_s"] == 1
    assert _research_stats([{**task, "overhead_usd": None}], rows)["total_online_usd"] is None
    assert _research_stats([{**task, "history_status": "unknown"}], rows)["total_online_s"] is None


def test_historical_source_charged_once_for_two_budget_groups():
    history = dict(id="prior", historical=True, role="debug", online_s=3, cost_usd=1)
    active = dict(role="test", online_s=2, cost_usd=0)
    tasks = [dict(deployment=dict(task_overhead_s=1, task_overhead_usd=0), experience_update_s=0)] * 2
    rows = [history, active, history, active]
    assert _research_stats(tasks, rows)["total_online_s"] is None
    history.update(debug_overhead_s=1, debug_overhead_usd=2)
    result = _research_stats(tasks, rows)
    assert result["trial_execution_s"] == 7
    assert result["task_overhead_s"] == 3
    assert result["total_online_s"] == 10
    assert result["total_online_usd"] == 3
    assert result["mean_online_s_per_trial"] == 10 / 3
