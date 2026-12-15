from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import sys

import pytest

from alpha_agent.cli import main
from alpha_agent.integrations.rlinf import evaluate


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    case_manifest = tmp_path / "cases.jsonl"
    cases = [
        {
            "id": f"spatial-{task}-{state}",
            "suite": "libero_spatial",
            "seed": 0,
            "task_id": task,
            "initial_state_index": state,
        }
        for task in (0, 1)
        for state in (1, 2)
    ]
    case_manifest.write_text("".join(json.dumps(case) + "\n" for case in cases))
    sft = tmp_path / "published"
    sft.mkdir()
    stats = sft / "norm_stats.json"
    stats.write_text("{}\n")
    checkpoint = tmp_path / "global_step_2"
    weights = checkpoint / "actor/model_state_dict/full_weights.pt"
    weights.parent.mkdir(parents=True)
    weights.touch()
    monkeypatch.setattr(evaluate, "runtime_paths", lambda root, python: (root, Path(sys.executable)))
    monkeypatch.setattr(evaluate, "sft_paths", lambda path: (path, stats))
    monkeypatch.setattr(evaluate, "_hive_env", lambda path: {"LIBERO_CONFIG_PATH": str(path / "hive_libero")})
    return {
        "rlinf_root": tmp_path,
        "runtime_python": None,
        "sft": sft,
        "checkpoint": checkpoint,
        "output": tmp_path / "evaluation",
        "cases": case_manifest,
    }


@pytest.mark.policy_wire
@pytest.mark.parametrize("invalid", [False, True])
def test_compare_uses_same_cases_and_reports_only_valid_pairs(pilot, monkeypatch, invalid):
    pytest.importorskip("hive.eval.metrics")
    calls = []

    def evaluate_arm(checkpoint, norm_stats, output, cases, **options):
        calls.append((checkpoint, norm_stats, cases, options["hive_env"]))
        rows = [
            {"case_id": case["id"], "status": "completed", "success": output.name == "ppo"}
            for case in evaluate._pilot_cases(cases)
        ]
        if invalid and output.name == "ppo":
            rows[0].update(status="invalid", error="bad action")
        rollouts = output / "rollouts"
        rollouts.mkdir(parents=True)
        # Ordering differs across arms. Pair by case identity.
        (rollouts / "summary.json").write_text(json.dumps({"results": rows[::-1] if output.name == "ppo" else rows}))

    monkeypatch.setattr(evaluate, "_evaluate_arm", evaluate_arm)
    evidence = evaluate.compare(**pilot)
    assert [call[0] for call in calls] == [
        pilot["sft"],
        pilot["checkpoint"] / "actor/model_state_dict/full_weights.pt",
    ]
    assert calls[0][1:] == calls[1][1:]
    assert calls[0][2] == pilot["output"] / "cases.jsonl"
    assert evidence == json.loads((pilot["output"] / "comparison.json").read_text())
    assert evidence["status"] == ("incomplete" if invalid else "completed")
    assert len(evidence["paired"]["case_ids"]) == 4 - int(invalid)
    assert evidence["paired"]["ppo_only"] == 4 - int(invalid)
    assert evidence["paired"]["ppo_minus_sft_success_rate"] == 1.0
    if invalid:
        assert evidence["arms"]["ppo"]["cases"]["spatial-0-1"] == {"status": "invalid", "error": "bad action"}


def test_evaluate_cli_uses_packaged_cases(pilot, monkeypatch, capsys):
    def compare(**options):
        assert options["cases"] == evaluate.CASES
        assert len(options["cases"].read_text(encoding="utf-8").splitlines()) == 4
        assert options["output"] == pilot["output"]
        return {"status": "completed"}

    monkeypatch.setattr(evaluate, "compare", compare)
    command = [
        "--rlinf-root",
        str(pilot["rlinf_root"]),
        "--sft",
        str(pilot["sft"]),
        "--checkpoint",
        str(pilot["checkpoint"]),
        "--output",
        str(pilot["output"]),
    ]
    for cli, args in ((main, ["evaluate", *command]), (evaluate.main, command)):
        assert cli(args) == 0
        assert json.loads(capsys.readouterr().out) == {"status": "completed"}


def test_arm_wraps_existing_evaluator_with_server_health_and_cleanup(pilot, monkeypatch):
    events = []
    hive_root = pilot["rlinf_root"] / "hive checkout"

    @contextmanager
    def child(command, **kwargs):
        kind = "server" if Path(command[2]).name == "serve.py" else "evaluator"
        events.append((f"{kind} start", command, kwargs))
        try:
            yield kind
        finally:
            events.append((f"{kind} stop",))

    monkeypatch.setattr(evaluate, "_child", child)
    monkeypatch.setattr(evaluate, "_loopback_port", lambda: 8634)
    monkeypatch.setattr(evaluate, "_hive_root", lambda: hive_root)
    monkeypatch.setattr(evaluate, "runtime_env", lambda _: {})
    monkeypatch.setattr(evaluate, "_wait_for_server", lambda *args: events.append(("health", *args)))
    monkeypatch.setattr(evaluate, "_wait_for_evaluation", lambda *args: events.append(("poll", *args)))
    evaluate._evaluate_arm(
        pilot["sft"],
        pilot["sft"] / "norm_stats.json",
        pilot["output"],
        pilot["cases"],
        root=pilot["rlinf_root"],
        python=Path(sys.executable),
        hive_env={"LIBERO_CONFIG_PATH": "test"},
        startup_timeout=5,
        eval_timeout=30,
    )
    assert [event[0] for event in events] == [
        "server start",
        "health",
        "evaluator start",
        "poll",
        "evaluator stop",
        "server stop",
    ]
    assert events[1][1:] == ("server", 8634, 5)
    assert events[3][1:] == ("evaluator", "server", 30)
    server_args = events[0][1]
    eval_args = events[2][1]
    assert Path(server_args[2]) == Path(evaluate.__file__).with_name("serve.py")
    assert events[0][2]["env"]["PYTHONPATH"].split(os.pathsep) == [
        str(hive_root),
        str(hive_root / "third_party/openpi/packages/openpi-client/src"),
        str(pilot["rlinf_root"]),
    ]
    assert events[2][2]["cwd"] == hive_root
    assert eval_args[eval_args.index("--config") + 1] == str(hive_root / "configs/pi05_libero.json")
    assert server_args[server_args.index("--port") + 1] == "8634"
    assert eval_args[eval_args.index("--remote") + 1] == "ws://127.0.0.1:8634"
    assert eval_args[eval_args.index("--cases") + 1] == str(pilot["cases"])
    assert eval_args[eval_args.index("--workers") + 1] == "1"
    assert events[2][2]["stop_signal"] == signal.SIGINT


def test_health_check_is_bounded_and_aborts_on_child_failure(monkeypatch):
    class Failed:
        def poll(self):
            return 9

    with pytest.raises(RuntimeError, match="exited with status 9"):
        evaluate._wait_for_server(Failed(), 1234, 1)

    class Unready:
        def poll(self):
            return None

    def offline(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(evaluate, "HTTPConnection", offline)
    with pytest.raises(TimeoutError, match="did not become ready"):
        evaluate._wait_for_server(Unready(), 1234, 0.01)


def test_health_check_reaches_the_loopback_endpoint(tmp_path):
    server = """
import http.server
import sys

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == '/healthz' else 404)
        self.end_headers()

http.server.HTTPServer(('127.0.0.1', int(sys.argv[1])), Handler).serve_forever()
"""
    port = evaluate._loopback_port()
    with evaluate._child(
        [sys.executable, "-c", server, str(port)],
        cwd=tmp_path,
        env={},
        log_path=tmp_path / "server.log",
        stop_signal=signal.SIGTERM,
    ) as child:
        evaluate._wait_for_server(child, port, 2)
    assert "GET /healthz" in (tmp_path / "server.log").read_text()


def test_child_cleanup_after_error(tmp_path):
    with pytest.raises(ValueError, match="test failure"):
        with evaluate._child(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            cwd=tmp_path,
            env={},
            log_path=tmp_path / "log",
            stop_signal=signal.SIGTERM,
        ) as child:
            raise ValueError("test failure")
    assert child.returncode == -signal.SIGTERM
