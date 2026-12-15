"""Exercise the installed host with a loopback model and PyBullet Franka physics."""

import argparse
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
from threading import Thread

from alpha_agent_sdk import ModelConfig, Rigo, RunConfig

CASE = "relay-10005-left_to_right-nominal"


class DemoModel(BaseHTTPRequestHandler):
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        names = {t["function"]["name"] for t in request["tools"]}
        if "acknowledge" in names:
            name, args = "acknowledge", {"color": "blue"}
        elif "harness-00001" in json.dumps(request["messages"]):
            name, args = "finish", {}
        elif "harness-00000" in json.dumps(request["messages"]):
            name, args = "gripper_set", {"arm": "left", "width_m": 0.045}
        else:
            name, args = "project_target", {"camera": "base_0_rgb", "pixel": [144, 100]}
        if name not in names:
            self.send_error(400)
            return
        call = {"id": "diagnostic", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        payload = json.dumps(
            {
                "model": request["model"],
                "choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [call]}}],
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


@contextmanager
def loopback(directory, checkout):
    values = {}
    if checkout:
        settings = json.loads(checkout.read_text())
        for key in ("alphagym_root", "alphagym_python"):
            values[key] = str((checkout.absolute().parent / settings[key]).absolute())
        values["alphagym_source_commit"] = settings["alphagym_source_commit"]
    with ThreadingHTTPServer(("127.0.0.1", 0), DemoModel) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            profile = dict(
                model="diagnostic",
                revision="v1",
                images=True,
                tool_calls=True,
                base_url=f"http://127.0.0.1:{server.server_port}",
            )
            path = directory / "loopback.json"
            path.write_text(json.dumps({**values, "api_models": {"loopback": profile}}))
            yield path
        finally:
            server.shutdown()
            thread.join()


def parity(rigo, local, config, root):
    config_path = root / "config.json"
    config_path.write_text(json.dumps(config.to_dict()))
    command = [
        sys.executable,
        "-m",
        "alpha_agent.cli",
        "rigo",
        "--local",
        local,
        "eval",
        "--config",
        config_path,
        "--case-id",
        CASE,
        "--output",
        root / "cli",
    ]
    plan = rigo.preview(config, case_ids=[CASE])
    assert not plan.blockers, plan.blockers
    dry = subprocess.run([*command, "--dry-run"], check=True, stdout=subprocess.PIPE)
    cli = json.loads(dry.stdout)["episodes"][0]
    assert cli["case_id"] == plan.cases[0].id and cli["budgets"] == plan.episodes[0].budgets.to_dict()
    result = rigo.run(config, output=root / "sdk", case_ids=[CASE])
    assert result.complete and len(result.episodes) == 1, result.summary
    subprocess.run(command, check=True, stdout=subprocess.PIPE)
    bundle = root / "sdk/episodes/00000"
    other = root / "cli/episodes/00000"
    assert (bundle / "tool-bindings.json").read_bytes() == (other / "tool-bindings.json").read_bytes()
    checked = rigo.validate(bundle)
    assert checked.valid and checked.complete, checked
    trial = rigo.inspect(bundle)
    assert trial.turns[0].call.tool == "project_target" and trial.turns[0].receipt.status == "ok", trial.turns
    assert result.episodes[0].task_success is not None and result.episodes[0].calls == 2
    assert result.episodes[0].controls > 0, trial.turns[1].receipt
    for field in ("case_id", "controls", "calls", "task_success", "score", "termination_reason"):
        assert trial.result[field] == rigo.inspect(other).result[field], field
    assert Path(rigo.replay(bundle, output=root / "replay.html").output).is_file()
    restored = rigo.resimulate(bundle, output=root / "resimulated")
    assert restored.deterministic and restored.replay_calls == 2, restored
    return {
        "resimulated": True,
        "case": CASE,
        "parity": True,
        "bundle_valid": True,
        "calls": trial.result.calls,
        "controls": trial.result.controls,
        "native_score": trial.result.score.to_dict(),
    }


def manual(rigo, config, root):
    with rigo.episode(config, case_id=CASE, output=root / "manual") as episode:
        view = episode.observe()
        turn = episode.call(
            "project_target", {"camera": "base_0_rgb", "pixel": [144, 100]}, observation_id=view.observation.id
        )
        assert turn.receipt.status == "ok"
        assert turn.view.budgets.calls == view.budgets.calls - 1
        result = episode.finish(reason="operator_stop")
        assert episode.finish() is result and episode.finished
    assert rigo.validate(root / "manual").valid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local", type=Path, help="Optional AlphaGym checkout paths and commit only")
    args = parser.parse_args()
    root = args.output.absolute()
    root.mkdir(parents=True)
    with loopback(root, args.local) as local:
        rigo = Rigo(local=local)
        config = RunConfig(model=ModelConfig("loopback"))
        report = parity(rigo, local, config, root)
        manual(rigo, config, root)
    script = Path(__file__).resolve().parents[1] / "policies/diagnostic.py"
    policy = subprocess.run([sys.executable, script], check=True, stdout=subprocess.PIPE)
    report.update(manual=True, policy=json.loads(policy.stdout))
    (root / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
