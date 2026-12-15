from contextlib import contextmanager
import json
from pathlib import Path
import sys
from threading import Thread
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np
import pytest


from starlette.testclient import TestClient

from alpha_agent.rigo.recording.trace import write_trace
from alpha_agent.rigo.app import episodes
from alpha_agent.rigo.interfaces.console import create_app
from alpha_agent.rigo.interfaces.console.control import AfterCall, Effect, LiveControl, LiveState
from alpha_agent.rigo.interfaces.console.live import LiveSession
from alpha_agent.rigo.eval import EvaluatorAnnex
from alpha_agent.rigo.recording import EpisodeBundle, validate_bundle
from alpha_agent.rigo.runtime.session import EpisodeSession
from tests.fakes import FakeBackend, make_case


TOKEN = "test-console-token"
BASE = "http://127.0.0.1:8765"
SAFETY = {"workspace": {"frame": "world", "lower_m": [-1, -1, 0.1], "upper_m": [1, 1, 1.5]}}


def _client(root, **kwargs):
    return TestClient(create_app(root, token=TOKEN, **kwargs), base_url=BASE)


def _json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def renderable_runs(tmp_path):
    root = tmp_path / "runs"
    for name in ("historical", "versioned"):
        run = root / name
        directory = run / "episodes" / "00000"
        directory.mkdir(parents=True)
        write_trace(
            directory,
            [
                {
                    "observation": {
                        "id": f"obs-{index}",
                        "instruction": "Move the cup.",
                        "cameras": {"cam": {"rgb": np.full((32, 32, 3), 70 * index, dtype=np.uint8)}},
                    },
                    "call": {"tool": tool, "request_id": f"turn-{index}"},
                    "receipt": {"status": "ok"},
                }
                for index, tool in enumerate(("focus_view", "grasp"))
            ],
        )
        result = {"case_id": "cup", "status": "completed", "score": {"success": True}, "controls": 2}
        _json(directory / "result.json", result)
        _json(run / "summary.json", {"native_success": {"count": 1, "rate": 1}})
        if name == "versioned":
            _json(directory / "manifest.json", {"complete": True, "version": "rigo.bundle/v1"})
            _json(directory / "evaluator-annex.json", {"secret_truth": 1})
            (directory / "events.jsonl").write_text(
                "\n".join(
                    json.dumps(row)
                    for row in [
                        {"seq": 0, "kind": "call.received", "channel": "public"},
                        {"seq": 1, "kind": "fault.injected", "channel": "evaluator"},
                    ]
                )
                + '\n{"seq": 2',
                encoding="utf-8",
            )
    return root


def test_replay_auth_containment_and_evaluator_visibility(renderable_runs, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (renderable_runs / "linked").symlink_to(outside, target_is_directory=True)
    with _client(renderable_runs) as client:
        assert client.get("/api/runs").status_code == 403
        assert client.get(f"/?token={TOKEN}", headers={"Host": "outside.test"}).status_code == 403
        assert client.get(f"/?token={TOKEN}").status_code == 200
        assert client.get("/api/runs", headers={"Origin": "http://outside.test"}).status_code == 403
        assert {row["run"] for row in client.get("/api/runs").json()} == {"historical", "versioned"}
        for run in ("linked", "../outside"):
            assert client.get("/api/run", params={"run": run}).status_code == 404
        params = {"run": "versioned", "episode": "00000"}
        value = client.get("/api/episode", params=params).json()
        assert [row["call"]["tool"] for row in value["turns"]] == ["focus_view", "grasp"]
        assert [row["seq"] for row in value["events"]] == [0]
        assert value["evaluator"] is None
        assert client.get(value["turns"][0]["frames"]["cam"]).headers["content-type"] == "image/jpeg"
        value = client.get("/api/episode", params={**params, "evaluator": 1}).json()
        assert value["evaluator"] == {"secret_truth": 1}
        assert [row["seq"] for row in value["events"]] == [0, 1]
        assert client.get("/api/events", params={**params, "after": 0}).json() == []
        assert client.get("/api/episode", params={**params, "run": "historical"}).json()["videos"] == {}


def test_replay_serves_mp4_range_and_legacy_empty_case(renderable_runs):
    one = renderable_runs / "versioned" / "episodes" / "00000" / "video"
    one.mkdir()
    (one / "cam.mp4").write_bytes(b"0123456789")
    legacy = renderable_runs / "campaign"
    episode = legacy / "relay" / "episodes" / "00000"
    episode.mkdir(parents=True)
    _json(legacy / "summary.json", {"cases": [{"case_id": "relay", "status": "missing_episode_evidence"}]})
    (legacy / "relay.jsonl").write_text(
        '{"type":"item.completed","item":{"type":"agent_message","text":"Claimed success"}}\n'
    )
    with _client(renderable_runs) as client:
        client.get(f"/?token={TOKEN}")
        ranged = client.get(
            "/api/video",
            params={"run": "versioned", "episode": "00000", "camera": "cam"},
            headers={"Range": "bytes=2-5"},
        )
        assert ranged.status_code == 206 and ranged.content == b"2345"
        assert client.get("/api/run", params={"run": "campaign"}).json()["missing_cases"][0]["run_suffix"] == "relay"
        value = client.get("/api/episode", params={"run": "campaign/relay", "episode": "00000"}).json()
        assert value["turns"] == [] and value["legacy_messages"][0]["text"] == "Claimed success"


def _eventually(fetch, predicate):
    deadline = monotonic() + 5
    while monotonic() < deadline:
        value = fetch()
        if predicate(value):
            return value
        sleep(0.025)
    raise AssertionError(f"Condition not reached: {value}")


def test_console_manual_approval_edit_denial_and_bundle(tmp_path, monkeypatch):
    config = tmp_path / "fixture.json"
    case = make_case()
    backend = FakeBackend(capabilities={"ee_move", "gripper_set"})
    _json(config, {"backend": "alphagym", "cases": [case]})

    @contextmanager
    def hosted(config, case, directory, *, driver, approver, event_sink, step_mode, frame_sink):
        bundle = EpisodeBundle(directory, case, driver=driver, mode="bounded_auto", recording="turns")

        def emit(kind, payload, **kwargs):
            event_sink(bundle.emit(kind, payload, **kwargs))

        session = EpisodeSession(
            backend,
            case,
            safety=SAFETY,
            annex=EvaluatorAnnex(case),
            event_sink=emit,
            step_approver=approver if step_mode else None,
        )
        hosted_episode = episodes.HostedEpisode(session, backend, bundle)
        try:
            yield hosted_episode
        finally:
            bundle.finalize(complete=hosted_episode.complete)

    monkeypatch.setattr(episodes, "hosted_episode", hosted)
    root = tmp_path / "runs"
    with _client(root, config_paths=[config]) as client:
        client.get(f"/?token={TOKEN}")
        response = client.post(
            "/api/live", json={"config": "fixture", "case_id": "fixture", "driver": "manual", "step_mode": True}
        )
        assert response.status_code == 201, response.text
        session_id = response.json()["id"]
        url = f"/api/live/{session_id}"
        fetch = lambda: client.get(url).json()
        ready = _eventually(fetch, lambda value: "observation" in value["context"])
        sessions = client.get("/api/live").json()
        assert sessions[0]["id"] == session_id and sessions[0]["stage"] == "manual"
        assert "context" not in sessions[0] and "events" not in sessions[0]
        assert client.get(f"{url}/frame/main").status_code == 200
        version = ready["frames"]["main"]["version"]
        assert client.get(f"{url}/frame/main?version={version}").status_code == 200
        assert client.get(f"{url}/frame/main?version={version - 1}").status_code == 409
        observation_id = ready["context"]["observation"]["id"]
        move = {"tool": "ee_move", "observation_id": observation_id, "args": {"arm": "arm", "position": [0.2, 0, 1]}}

        def command(**kwargs):
            result = client.post(f"{url}/command", json=kwargs)
            assert result.status_code == 202, result.text

        frame = {"camera": "main", "version": version}
        invalid = {"kind": "dispatch", "call": move, "frame": {**frame, "version": version - 1}}
        assert client.post(f"{url}/command", json=invalid).status_code == 400
        command(kind="dispatch", call={**move, "phase": "preview"}, frame=frame)
        preview = _eventually(fetch, lambda value: bool((value["context"].get("last_receipt") or {}).get("proposal")))
        assert not backend.commands
        proposal = preview["context"]["last_receipt"]["proposal"]["proposal_id"]
        command(kind="dispatch", call={**move, "proposal_id": proposal})
        pending = _eventually(fetch, lambda value: value["approval"] is not None)
        assert pending["approval"]["deadline_ms"] > 0
        assert pending["approval"]["call"]["args"] == move["args"]
        command(kind="evaluator_view", enabled=True)
        command(
            kind="edit",
            request_id=pending["approval"]["call"]["request_id"],
            args={"arm": "arm", "position": [0.3, 0, 1]},
        )
        after = _eventually(fetch, lambda value: value["context"]["observation"]["id"] != observation_id)
        assert len(backend.commands) == 1 and backend.position == [0.3, 0, 1]
        assert client.post(f"{url}/command", json={"kind": "dispatch", "call": move}).status_code == 400
        command(kind="dispatch", call={**move, "observation_id": after["context"]["observation"]["id"]})
        pending = _eventually(fetch, lambda value: value["approval"] is not None)
        command(kind="deny", request_id=pending["approval"]["call"]["request_id"])
        _eventually(fetch, lambda value: value["context"]["last_receipt"].get("reason") == "approval_declined")
        assert len(backend.commands) == 1
        command(kind="finish")
        done = _eventually(fetch, lambda value: value["status"] == "finished")
        result = client.get("/api/episode", params={"run": done["run"], "episode": done["episode"]}).json()
        assert result["manifest"]["complete"] and result["result"]["controls"] == 1
        assert len(result["turns"]) == 4
        assert any(
            event["kind"] == "operator.note"
            and event["payload"].get("action") == "edit"
            and event["payload"]["evaluator_view"]
            for event in result["events"]
        )


@pytest.fixture
def browser_page(renderable_runs, tmp_path):
    playwright = pytest.importorskip("playwright.sync_api")
    uvicorn = pytest.importorskip("uvicorn")
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        states = tmp_path / "state-fixtures.json"
        _json(states, {"backend": "alphagym", "cases": [{"id": state, "split": "development"} for state in LiveState]})
        settings = tmp_path / "browser-local.json"
        _json(
            settings,
            {
                "alphagym_root": str(tmp_path),
                "alphagym_python": sys.executable,
                "libero_root": str(tmp_path),
                "libero_python": sys.executable,
            },
        )
        app = create_app(renderable_runs, token=TOKEN, port=port, config_paths=[states], local_config=settings)
        server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            _eventually(lambda: server.started, bool)
            with playwright.sync_playwright() as browser_tools:
                path = Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge")
                options = {"executable_path": str(path)} if path.exists() else {}
                browser = browser_tools.chromium.launch(**options)
                try:
                    page = browser.new_page()
                    page.set_default_timeout(8_000)
                    yield page, playwright.expect, f"http://127.0.0.1:{port}/?token={TOKEN}"
                finally:
                    browser.close()
        finally:
            server.should_exit = True
            thread.join(timeout=5)


@pytest.mark.browser
def test_playwright_scrubs_legacy_turns(browser_page):
    page, expect, url = browser_page
    page.goto(url)
    page.get_by_role("button", name="Runs", exact=True).click()
    page.get_by_label("Run", exact=True).select_option("historical")
    page.get_by_role("button", name="Open replay").click()
    page.get_by_role("slider", name="Turn").press("ArrowRight")
    expect(page.locator(".receipt-title strong")).to_have_text("grasp")
    expect(page.get_by_role("img", name="cam")).to_be_visible()


@pytest.mark.browser
def test_playwright_manual_accepts_t08_schema_constants_and_arm_choices(browser_page):
    from alpha_agent.rigo.backends.t08 import T08

    page, expect, url = browser_page
    tools = [
        {"name": name, "description": name, "parameters": spec["parameters"], "effect": "contact"}
        for name, spec in T08.tool_overrides.items()
    ]
    snapshot = {
        "id": "fake",
        "status": "running",
        "driver": "manual",
        "frames": {},
        "events": [],
        "context": {"observation": {"id": "obs-0"}, "tools": tools},
    }
    calls = []

    def command(route):
        calls.append(route.request.post_data_json)
        route.fulfill(json={"accepted": True}, status=202)

    page.route(
        "**/api/launch/catalog",
        lambda route: route.fulfill(
            json={
                "environments": [
                    {
                        "id": "alphagym",
                        "label": "AlphaGym",
                        "tasks": [
                            {
                                "id": "t08",
                                "environment": "alphagym",
                                "status": "ready",
                                "label": "T08",
                                "input": "case",
                                "modes": ["bounded_auto"],
                                "methods": ["manual"],
                                "splits": ["development"],
                            },
                        ],
                    }
                ],
                "models": [],
            }
        ),
    )
    page.route("**/api/launch/tasks/t08/cases?*", lambda route: route.fulfill(json=[{"id": "t08-0", "label": "T08"}]))
    page.route("**/api/live", lambda route: route.fulfill(json=snapshot, status=201))
    page.route("**/api/live/fake", lambda route: route.fulfill(json=snapshot))
    page.route("**/api/live/fake/command", command)
    page.goto(url)
    page.get_by_label("Method", exact=True).select_option("manual")
    page.get_by_role("button", name="Start episode").click()
    page.get_by_label("arm", exact=True).select_option("left")
    expect(page.get_by_label("target", exact=True).locator("option")).to_have_text(["Select target", "bowl_0"])
    page.get_by_label("Tool", exact=True).select_option("open")
    expect(page.get_by_label("arm", exact=True)).to_have_value("left")
    expect(page.get_by_label("direction", exact=True)).to_have_value("[0,1,0]")
    page.get_by_label("target", exact=True).select_option("drawer")
    with page.expect_response("**/api/live/fake/command"):
        page.get_by_role("button", name="Commit", exact=True).click()
    assert calls[0]["call"]["args"] == {"arm": "left", "target": "drawer", "direction": [0, 1, 0], "distance_m": 0.12}


def test_vendor_hashes_match_packaged_sources():
    from hashlib import sha256

    from importlib.resources import files

    vendor = files("alpha_agent.rigo.interfaces.console").joinpath("static", "vendor")
    versions = json.loads((vendor / "VERSIONS.json").read_text(encoding="utf-8"))
    assert set(versions) == {file.name for file in vendor.iterdir() if file.name != "VERSIONS.json"}
    for name, entry in versions.items():
        assert entry["name"] and entry["version"] and entry["url"].startswith("https://")
        assert sha256((vendor / name).read_bytes()).hexdigest() == entry["sha256"]


def test_live_control_defers_takeover_and_resumes_after_one_step():
    control = LiveControl("oracle").opened()
    paused, effect = control.apply("pause")
    assert effect is None and paused.stage == LiveState.PAUSED and not paused.may_advance
    step, effect = paused.apply("step")
    assert effect is None and step.after_call == AfterCall.STEP and step.may_advance
    assert step.consume_step() == paused
    waiting = paused.awaiting_approval()
    edit, effect = waiting.apply("edit")
    assert edit == waiting and effect == Effect.RESOLVE_APPROVAL
    resume, effect = waiting.apply("resume")
    assert effect is None and resume.stage == LiveState.AWAITING_APPROVAL
    assert resume.approved() == control
    takeover, effect = resume.apply("takeover")
    assert effect == Effect.TAKEOVER and takeover.taking_over and takeover.driver == "oracle"
    assert takeover.as_manual().stage == LiveState.MANUAL and takeover.as_manual().driver == "manual"
    stopped, effect = waiting.apply("stop")
    assert effect == Effect.STOP and stopped.approved().stopping
    assert stopped.finished().status == "finished"


_COMMANDS = [
    "approve",
    "deny",
    "edit",
    "pause",
    "resume",
    "step",
    "takeover",
    "stop",
    "dispatch",
    "finish",
    "fault",
    "evaluator_view",
    "unknown",
]
_COMMON_COMMANDS = {"pause", "resume", "step", "takeover", "stop", "evaluator_view"}
_ADMISSION = {
    LiveState.STARTING: _COMMON_COMMANDS,
    LiveState.RUNNING: _COMMON_COMMANDS | {"fault"},
    LiveState.PAUSED: _COMMON_COMMANDS | {"fault"},
    LiveState.AWAITING_APPROVAL: _COMMON_COMMANDS | {"fault", "approve", "deny", "edit"},
    LiveState.MANUAL: _COMMON_COMMANDS | {"fault", "dispatch", "finish"},
    LiveState.STOPPING: _COMMON_COMMANDS | {"fault"},
    LiveState.FINISHED: set(),
    LiveState.FAILED: set(),
}


@pytest.mark.browser
def test_playwright_commands_match_live_state_table(browser_page, monkeypatch):
    from alpha_agent.rigo.interfaces.console.server import live as live_routes

    class StateFixture(LiveSession):
        def start(self):
            stage = LiveState(self.case["id"])
            self._control = LiveControl(
                self.driver, stage, AfterCall.PAUSE if stage == LiveState.PAUSED else AfterCall.RUN
            )
            if stage == LiveState.AWAITING_APPROVAL:
                self._approval = {"call": {"request_id": "pending", "args": {}}}
            if stage != LiveState.STARTING:
                self._episode = SimpleNamespace(
                    stop=lambda: True,
                    inject_fault=lambda _: None,
                    bundle=SimpleNamespace(emit=lambda *_args, **_kwargs: None),
                )

        def join(self, timeout=None):
            pass

    monkeypatch.setattr(live_routes, "LiveSession", StateFixture)
    page, _, url = browser_page
    page.goto(url)
    origin = page.url.rstrip("/")
    for state, accepted in _ADMISSION.items():
        for command in _COMMANDS:
            session = page.request.post(
                f"{origin}/api/live",
                data={
                    "config": "state-fixtures",
                    "case_id": state,
                    "driver": "manual" if state == LiveState.MANUAL else "oracle",
                },
            )
            assert session.status == 201, session.text()
            response = page.request.post(
                f"{origin}/api/live/{session.json()['id']}/command",
                data={
                    "kind": command,
                    "request_id": "pending",
                    "args": {},
                    "fault": {},
                    "call": {"observation_id": "obs-0"},
                },
            )
            assert response.status == (202 if command in accepted else 400), (state, command, response.text())


def test_replay_api_matches_round_two_snapshot(renderable_runs):
    with _client(renderable_runs) as client:
        client.get(f"/?token={TOKEN}")
        params = {"run": "versioned", "episode": "00000"}
        runs = client.get("/api/runs").json()
        for row in runs:
            row.pop("updated_ns")
        snapshot = {
            "runs": sorted(runs, key=lambda row: row["run"]),
            "run": client.get("/api/run", params={"run": "versioned"}).json(),
            "episode": client.get("/api/episode", params=params).json(),
            "events": client.get("/api/events", params=params).json(),
            "state": client.get("/api/state", params=params).json(),
        }
    expected = Path(__file__).resolve().parents[1] / "fixtures" / "rigo_console_api.json"
    assert snapshot == json.loads(expected.read_text(encoding="utf-8"))


def test_console_resolves_paths_from_explicit_local_config(tmp_path):
    config = tmp_path / "custom.json"
    local = tmp_path / "private-local.json"
    _json(
        config,
        {
            "backend": "alphagym",
            "simulator": {"source_root": "${alphagym_root}"},
            "cases": [{"id": "fixture", "split": "development"}],
        },
    )
    _json(local, {"alphagym_root": "source"})
    with _client(tmp_path / "runs", config_paths=[config], local_config=local) as client:
        client.get(f"/?token={TOKEN}")
        response = client.post(
            "/api/config/resolve", json={"config": "custom", "case_id": "fixture", "driver": "manual"}
        )
        assert response.status_code == 200, response.text
        assert response.json()["simulator"]["source_root"] == str(tmp_path / "source")


def test_catalog_reports_unavailable_tasks_and_rejects_incompatible_selections(tmp_path, monkeypatch):
    config = tmp_path / "script.yaml.json"
    missing = tmp_path / "missing-worker.json"
    local = tmp_path / "settings.json"
    _json(local, {"alphagym_root": str(tmp_path), "alphagym_python": sys.executable})
    _json(missing, {"backend": "libero", "simulator": {"runtime_python": str(tmp_path / "missing")}})
    _json(
        config,
        {
            "backend": "libero",
            "cases": [{"id": "scripted"}, {"id": "unscripted"}],
            "policy": {"kind": "scripted", "actions": {"scripted": [{"finish": True}]}},
        },
    )
    monkeypatch.delenv("RIGO_MANAGED_POLICY", raising=False)
    with _client(tmp_path / "runs", config_paths=[config, missing], local_config=local) as client:
        client.get(f"/?token={TOKEN}")
        value = client.get("/api/launch/catalog").json()
        environments = {row["id"]: {task["id"]: task for task in row["tasks"]} for row in value["environments"]}
        assert environments["libero"]["missing-worker"]["status"] == "unavailable"
        assert "oracle" not in environments["libero"]["script.yaml"]["methods"]
        open_task = environments["open_tabletop"]["alphagym_tabletop_open"]
        assert open_task["input"] == "instruction"
        assert open_task["methods"] == ["manual", "codex", "claude"]
        rows = client.get("/api/launch/tasks/script.yaml/cases").json()
        assert ["scripted" in row["methods"] for row in rows] == [True, False]
        payload = {"environment": "libero", "task": "script.yaml", "case_id": "unscripted", "method": "scripted"}
        assert client.post("/api/config/resolve", json=payload).status_code == 400
        assert client.post("/api/config/resolve", json={**payload, "case_id": "scripted"}).status_code == 200
        assert client.post("/api/config/resolve", json={**payload, "instruction": "Move a block"}).status_code == 400
        assert client.post("/api/config/resolve", json={**payload, "environment": "alphagym"}).status_code == 400


def test_named_model_profiles_export_without_connection_settings(tmp_path, monkeypatch):
    config = tmp_path / "benchmark.json"
    local = tmp_path / "settings.json"
    checkpoint = tmp_path / "staged-local"
    checkpoint.mkdir()
    _json(checkpoint / "checkpoint.json", {})
    _json(config, {"backend": "libero", "cases": [{"id": "test-case"}]})
    _json(
        local,
        {
            "model_servers": {
                "lab": {"transport": "ssh", "ssh_host": "internal-lab-host", "token_env": "RIGO_LAUNCH_TEST_TOKEN"}
            },
            "model_profiles": {
                "local-sft": {
                    "method": "model",
                    "label": "Local checkpoint",
                    "stage": "sft",
                    "checkpoint": checkpoint.name,
                },
                "remote-grpo": {
                    "method": "remote_model",
                    "label": "Remote checkpoint",
                    "stage": "grpo",
                    "server": "lab",
                    "model_id": "internal-model-name",
                    "expected_model_sha256": "a" * 64,
                },
            },
        },
    )
    monkeypatch.delenv("RIGO_LAUNCH_TEST_TOKEN", raising=False)
    with _client(tmp_path / "runs", config_paths=[config], local_config=local) as client:
        client.get(f"/?token={TOKEN}")
        response = client.get("/api/launch/catalog")
        models = {model["id"]: model for model in response.json()["models"]}
        assert models["local-sft"]["status"] == "ready" and models["remote-grpo"]["status"] == "unchecked"
        assert all(
            field not in response.text for field in ("internal-lab-host", "internal-model-name", checkpoint.name)
        )
        payload = {
            "environment": "libero",
            "task": "benchmark",
            "case_id": "test-case",
            "method": "remote_model",
            "profile": "remote-grpo",
        }
        response = client.post("/api/config/resolve", json=payload)
        assert response.status_code == 200, response.text
        assert response.json()["policy"] == {"kind": "remote_model", "profile": "remote-grpo"}
        assert all(field not in response.text for field in ("internal-lab-host", "internal-model-name", "token_env"))
        assert client.post("/api/config/resolve", json={**payload, "profile": "local-sft"}).status_code == 400


@pytest.mark.browser
def test_playwright_catalog_offline_model_keeps_manual_launch_available(browser_page):
    page, expect, url = browser_page
    requests = []
    model = {"id": "sft-cup", "label": "Cup policy", "method": "remote_model", "stage": "sft"}

    def catalog(route):
        requests.append(route.request.url)
        checked = "check_model=" in route.request.url
        tasks = [
            {
                "id": "relay",
                "environment": "alphagym",
                "status": "ready",
                "label": "Relay",
                "input": "case",
                "modes": ["bounded_auto"],
                "methods": ["manual", "oracle", "remote_model"],
                "splits": ["development"],
            },
            {
                "id": "setup-needed",
                "environment": "alphagym",
                "status": "unavailable",
                "label": "Missing worker",
                "input": "case",
                "detail": "The configured simulator checkout is missing",
            },
        ]
        route.fulfill(
            json={
                "environments": [{"id": "alphagym", "label": "AlphaGym", "tasks": tasks}],
                "models": [{**model, "status": "offline" if checked else "unchecked"}],
            }
        )

    page.route("**/api/launch/catalog*", catalog)
    page.route(
        "**/api/launch/tasks/relay/cases?*",
        lambda route: route.fulfill(json=[{"id": "relay-0", "label": "First case"}]),
    )
    page.goto(url)
    expect(page.get_by_label("Environment", exact=True)).to_have_value("alphagym")
    expect(page.get_by_label("Task", exact=True)).to_have_value("relay")
    expect(page.get_by_label("Method", exact=True)).to_have_value("oracle")
    page.get_by_label("Method", exact=True).select_option("remote_model")
    expect(page.get_by_label("Model profile", exact=True)).to_have_value("sft-cup")
    page.get_by_role("button", name="Check connection", exact=True).click()
    expect(page.get_by_text("Offline", exact=True)).to_be_visible()
    expect(page.get_by_role("button", name="Start episode", exact=True)).to_be_disabled()
    expect(page.get_by_role("button", name="Copy launch config", exact=True)).to_be_enabled()
    page.get_by_label("Method", exact=True).select_option("manual")
    expect(page.get_by_role("button", name="Start episode", exact=True)).to_be_enabled()
    page.get_by_label("Task", exact=True).select_option("setup-needed")
    expect(page.get_by_text("The configured simulator checkout is missing")).to_be_visible()
    expect(page.get_by_role("button", name="Start episode", exact=True)).to_be_disabled()
    assert any("check_model=sft-cup" in request for request in requests)


@pytest.mark.browser
def test_playwright_open_tabletop_launch_and_review(browser_page, renderable_runs, monkeypatch):
    page, expect, url = browser_page
    instruction = "Move the front-left blue block into the left target zone."
    backend = FakeBackend(
        capabilities={"ee_move"}, observations={0: {"instruction": instruction}}, scores={0: {"scored": False}}
    )

    @contextmanager
    def hosted(config, case, directory, *, driver, approver, event_sink, step_mode, frame_sink):
        assert config["simulator"]["task"] == "open_tabletop" and step_mode
        bundle = EpisodeBundle(directory, case, driver=driver, mode="bounded_auto", recording="turns")

        def emit(kind, payload, **kwargs):
            event_sink(bundle.emit(kind, payload, **kwargs))

        session = EpisodeSession(backend, case, safety=SAFETY, annex=EvaluatorAnnex(case), event_sink=emit)
        episode = episodes.HostedEpisode(session, backend, bundle)
        try:
            yield episode
        finally:
            bundle.finalize(complete=episode.complete)

    monkeypatch.setattr(episodes, "hosted_episode", hosted)
    page.context.grant_permissions(["clipboard-read", "clipboard-write"])
    page.goto(url)
    page.get_by_label("Environment", exact=True).select_option("open_tabletop")
    expect(page.get_by_label("Scene preset", exact=True)).to_have_value("nine_block_tabletop")
    expect(page.get_by_label("Method", exact=True)).to_have_value("manual")
    expect(page.get_by_label("Method", exact=True).locator("option")).to_have_text(["Manual", "Codex", "Claude Code"])
    expect(page.get_by_label("Approve commits one at a time", exact=True)).to_be_checked()
    start = page.get_by_role("button", name="Start episode", exact=True)
    expect(start).to_be_disabled()
    page.get_by_label("Instruction", exact=True).fill(f"  {instruction}  ")
    page.get_by_role("button", name="Copy launch config", exact=True).click()
    expect(page.get_by_role("button", name="Copied", exact=True)).to_be_visible()
    exported = json.loads(page.evaluate("() => navigator.clipboard.readText()"))
    assert exported["cases"][0]["instruction"] == instruction
    assert exported["step_mode"] is True and exported["policy"]["method"] == "manual"
    start.click()
    expect(page.get_by_text(instruction, exact=True)).to_be_visible()
    assert "#live/" in page.url
    page.reload()
    expect(page.get_by_text(instruction, exact=True)).to_be_visible()
    page.get_by_role("button", name="Launch", exact=True).click()
    page.get_by_role("button", name="Reattach", exact=True).click()
    expect(page.get_by_text(instruction, exact=True)).to_be_visible()
    page.get_by_role("button", name="Finish episode", exact=True).click()
    page.get_by_role("button", name="Open replay", exact=True).click()
    expect(page.get_by_role("heading", name="Open Tabletop", exact=True)).to_be_visible()
    expect(page.get_by_text("Unscored", exact=True)).to_be_visible()
    expect(page.get_by_text(instruction, exact=True)).to_be_visible()
    page.get_by_label("Verdict", exact=True).select_option("uncertain")
    page.get_by_label("Note (optional)", exact=True).fill("Review after placement.")
    page.get_by_role("button", name="Save judgment", exact=True).click()
    expect(page.get_by_text("Saved", exact=True)).to_be_visible()
    run = next(renderable_runs.glob("console-*"))
    directory = run / "episodes/00000"
    assert validate_bundle(directory)["valid"]
    assert json.loads((run / "reviews/00000.json").read_text())["verdict"] == "uncertain"
    page.get_by_role("button", name="Back to runs", exact=True).click()
    page.get_by_label("Run", exact=True).select_option(run.name)
    page.get_by_label("Status", exact=True).select_option("failed")
    expect(page.get_by_text("No episodes match this view.")).to_be_visible()
    page.get_by_label("Status", exact=True).select_option("unscored")
    page.get_by_role("button", name="Open replay", exact=True).click()
    expect(page.get_by_label("Verdict", exact=True)).to_have_value("uncertain")


@pytest.mark.parametrize("change", ["stop", "takeover"])
def test_local_model_cannot_dispatch_after_operator_intervention(tmp_path, monkeypatch, change):
    from alpha_agent.rigo.app import drivers

    config = {"backend": "alphagym", "policy": {"kind": "model"}}
    case = make_case()
    backend = FakeBackend(capabilities={"ee_move"})
    session = EpisodeSession(backend, case, safety=SAFETY, annex=EvaluatorAnnex(case))
    live = LiveSession(config, case, tmp_path / "run" / "episodes" / "00000", driver="model", step_mode=False)
    bundle = EpisodeBundle(live.directory, case, driver="model", mode="bounded_auto", recording="turns")
    episode = episodes.HostedEpisode(session, backend, bundle)

    @contextmanager
    def hosted(*args, **kwargs):
        try:
            yield episode
        finally:
            bundle.finalize(complete=episode.complete)

    def act(*_args):
        live.command({"kind": change})
        return {"tool": "ee_move", "args": {"arm": "arm", "position": [0.2, 0, 1]}}

    monkeypatch.setattr(episodes, "hosted_episode", hosted)
    monkeypatch.setattr(drivers, "make_policy", lambda *_: SimpleNamespace(act=act))
    monkeypatch.setattr(episode, "stop", episode.operator_stop.set)
    live.start()
    try:
        if change == "takeover":
            _eventually(live.summary, lambda value: value["stage"] == "manual")
            live.command({"kind": "finish"})
        done = _eventually(live.snapshot, lambda value: value["status"] in {"finished", "failed"})
        assert done["status"] == "finished", done["error"]
        assert not backend.commands and not session.history
    finally:
        live.join(3)


def test_live_retention_only_discards_finished_sessions(tmp_path, monkeypatch):
    from alpha_agent.rigo.interfaces.console.server.live import LiveRoutes

    routes = LiveRoutes(tmp_path, None, None)
    monkeypatch.setattr(LiveSession, "start", lambda self: None)
    selection = SimpleNamespace(config={"backend": "alphagym"}, case=make_case(), driver="manual", step_mode=False)
    active = routes.start_session(selection)
    recent = [routes.start_session(selection) for _ in range(routes.RECENT_LIMIT + 1)]
    for live in recent:
        live._on_finished(live.id)
    assert active.id in routes.sessions and recent[0].id not in routes.sessions
    assert len(routes.sessions) == routes.RECENT_LIMIT + 1


def test_comparison_flags_equal_case_ids_with_different_tasks(renderable_runs):
    for name, task in (("historical", "RestockBowls"), ("versioned", "bringing_water")):
        _json(
            renderable_runs / name / "episodes" / "00000" / "manifest.json",
            {"case": {"id": "cup", "task_id": task}, "complete": True},
        )
    with _client(renderable_runs) as client:
        client.get(f"/?token={TOKEN}")
        value = client.get("/api/run", params={"run": "historical", "compare": "versioned"}).json()
        pair = value["episodes"][0]["comparison"]
        assert not pair["comparable"] and "case" in pair["differences"] and "backend" in pair["missing"]
        assert client.get("/api/run", params={"run": "historical", "compare": "../invalid"}).status_code == 404


@pytest.mark.browser
def test_playwright_extension_selection_and_experiment_preview(browser_page):
    page, expect, url = browser_page
    page.set_viewport_size({"width": 375, "height": 840})
    method = {
        "id": "lab.policy",
        "label": "Lab policy",
        "kind": "agent",
        "version": "1.0",
        "digest": "a" * 64,
        "contract": "rigo.plugin/v1",
        "permissions": ["observation", "propose"],
        "enabled": False,
        "available": True,
        "profiles": [{"id": "lab", "label": "Lab model"}],
        "settings": {
            "limit": {"label": "Decision limit", "type": "integer", "default": 5},
            "trace": {"label": "Trace", "type": "boolean", "default": False},
        },
    }
    task = {
        "id": "t",
        "environment": "alphagym",
        "status": "ready",
        "label": "Test",
        "input": "case",
        "splits": ["development"],
        "modes": ["bounded_auto"],
        "methods": ["manual", "lab.policy"],
    }
    catalog = {"environments": [{"id": "alphagym", "label": "AlphaGym", "tasks": [task]}], "methods": [method]}
    selections = []

    def enable(route):
        assert route.request.post_data_json == {"id": method["id"], "digest": method["digest"], "enabled": True}
        method["enabled"] = True
        route.fulfill(json={"plugins": [method], "errors": []})

    def preview(route):
        items = route.request.post_data_json["selections"]
        selections.append(items)
        route.fulfill(json={"id": "job1", "count": len(items), "episodes": items})

    page.route("**/api/plugins", lambda route: route.fulfill(json={"plugins": [method], "errors": []}))
    page.route("**/api/plugins/enable", enable)
    page.route("**/api/experiments", lambda route: route.fulfill(json=[]))
    page.route("**/api/experiments/preview", preview)
    page.route("**/api/experiments/start", preview)
    page.route("**/api/launch/catalog", lambda route: route.fulfill(json=catalog))
    page.route("**/api/launch/tasks/t/cases?*", lambda route: route.fulfill(json=[{"id": "c", "label": "Case"}]))
    page.goto(url)
    page.get_by_role("button", name="Extensions", exact=True).click()
    page.get_by_role("button", name="Enable", exact=True).click()
    expect(page.get_by_role("button", name="Disable", exact=True)).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.get_by_role("button", name="Experiments", exact=True).click()
    add = page.get_by_role("button", name="Add to queue")
    expect(add).to_be_disabled()
    page.get_by_label("Method", exact=True).select_option("lab.policy")
    expect(page.get_by_label("Model profile")).to_have_value("lab")
    page.get_by_label("Decision limit").fill("3")
    page.get_by_label("Trace", exact=True).check()
    add.click()
    page.get_by_role("button", name="Duplicate").click()
    page.get_by_role("button", name="Edit", exact=True).last.click()
    page.get_by_label("Decision limit").fill("4")
    page.get_by_role("button", name="Save selection").click()
    start = page.get_by_role("button", name="Start experiment")
    expect(start).to_be_disabled()
    page.get_by_role("button", name="Preview experiment").click()
    expect(start).to_be_enabled()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    start.click()
    expect(page.get_by_text("Started experiment job1")).to_be_visible()
    assert len(selections) == 2 and selections[0] == selections[1]
    assert [row["settings"] for row in selections[0]] == [{"limit": 3, "trace": True}, {"limit": 4, "trace": True}]
    assert all(row["digest"] == method["digest"] and row["profile"] == "lab" for row in selections[0])


@pytest.mark.browser
def test_playwright_reconnects_at_cursor_clears_pick_and_shows_approval(browser_page):
    from time import time

    from alpha_agent.rigo.interfaces.console.replay import jpeg

    page, expect, url = browser_page
    sockets = []
    snapshot = {
        "id": "session1",
        "driver": "manual",
        "run": "lab",
        "episode": "00000",
        "status": "running",
        "stage": "manual",
        "events": [],
        "cursor": 7,
        "frames": {"main": {"observation_id": "obs-1", "version": 5}},
        "context": {
            "observation": {"id": "obs-1"},
            "tools": [
                {
                    "name": "focus",
                    "description": "Choose pixel",
                    "effect": "read",
                    "parameters": {
                        "properties": {"pixel": {"type": "array"}},
                        "required": ["pixel"],
                    },
                }
            ],
        },
    }

    def feed(socket):
        sockets.append(socket)
        socket.send(json.dumps(snapshot))

    page.route_web_socket("**/api/live/session1/feed**", feed)
    page.route("**/api/live/session1*", lambda route: route.fulfill(json=snapshot))
    page.route(
        "**/api/live/session1/frame/main?*",
        lambda route: route.fulfill(body=jpeg(np.zeros((32, 32, 3))), content_type="image/jpeg"),
    )
    page.goto(url)
    page.goto(page.url.rstrip("/") + "/#live/session1")
    page.reload()
    image = page.get_by_role("button", name="Target on main", exact=False)
    expect(image).to_be_visible()
    page.wait_for_function(
        "document.querySelector('img.pickable')?.complete && document.querySelector('img.pickable')?.naturalWidth === 32"
    )
    image.press("ArrowRight")
    expect(page.get_by_label("pixel", exact=True)).to_have_value("[17,16]")
    snapshot["frames"]["main"].update(observation_id="obs-2", version=6)
    snapshot["context"]["observation"]["id"] = "obs-2"
    sockets[-1].send(json.dumps(snapshot))
    expect(page.get_by_label("pixel", exact=True)).to_have_value("")
    subscriptions = len(sockets)
    sockets[-1].close()
    expect(page.get_by_text("Using snapshots", exact=False)).to_be_visible()
    expect(page.get_by_text("Using snapshots", exact=False)).not_to_be_visible()
    assert len(sockets) == subscriptions + 1 and "after=7" in sockets[-1].url
    snapshot["approval"] = {
        "call": {"tool": "focus", "args": {"pixel": [4, 5]}, "request_id": "req-proposed"},
        "deadline_ms": int((time() + 30) * 1000),
        "verdicts": [],
    }
    sockets[-1].send(json.dumps(snapshot))
    expect(page.get_by_text("req-proposed")).to_be_visible()
    expect(page.locator(".approval pre")).to_contain_text("pixel")
    expect(page.get_by_role("timer")).to_contain_text("automatic denial")
    page.set_viewport_size({"width": 375, "height": 840})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


@pytest.mark.browser
def test_playwright_refreshes_current_run_and_marks_unverified_pairs(browser_page, renderable_runs):
    page, expect, url = browser_page
    page.goto(url)
    page.get_by_role("button", name="Runs", exact=True).click()
    page.get_by_label("Run", exact=True).select_option("historical")
    expect(page.get_by_role("cell", name="Yes")).to_be_visible()
    _json(
        renderable_runs / "historical" / "episodes" / "00000" / "result.json",
        {"case_id": "cup", "status": "completed", "score": {"success": False}},
    )
    page.get_by_role("button", name="Refresh", exact=True).click()
    expect(page.get_by_role("cell", name="No")).to_be_visible()
    page.get_by_label("Compare with").select_option("versioned")
    expect(page.get_by_text("Unverified pair", exact=True)).to_be_visible()
    page.get_by_role("button", name="View side by side").click()
    expect(page.locator(".comparison-note")).to_contain_text("Shared timing unavailable")
    expect(page.locator(".comparison-grid img")).to_have_count(2)


@pytest.mark.parametrize("intervention", ["stop", "stop_batch", "takeover", "failure", None])
def test_live_plugin_batch_status_and_late_replies(tmp_path, monkeypatch, intervention):
    """Exercise the HTTP launch path with real wheel metadata and a deterministic worker transport."""
    from threading import Event

    from alpha_agent.rigo.app import plugins
    from tests.unit.test_rigo_plugin_examples import _example_wheel

    package = _example_wheel(tmp_path, "agent")
    config, local = tmp_path / "fixture.json", tmp_path / "local.json"
    _json(config, {"backend": "alphagym", "cases": [make_case()], "recording": "turns", "runtime": {"safety": SAFETY}})
    _json(tmp_path / "enabled.json", {"lab.agent": package.digest})
    _json(local, {"plugin_worker": {"directory": str(tmp_path), "ssh_host": "fixture-worker"}})
    started, release = Event(), Event()

    @contextmanager
    def worker(*args, **kwargs):
        yield FakeBackend()

    class Transport:
        def send(self, message, _deadline):
            self.turn = {key: message[key] for key in ("ordinal", "turn_token", "observation_id")}

        def receive(self, _deadline):
            started.set()
            assert release.wait(5)
            if intervention == "failure":
                raise RuntimeError("Extension fixture failed")
            call = {"tool": "focus_view", "args": {"camera": "main"}} if self.turn["ordinal"] == 0 else None
            return {"op": "step", **self.turn, "call": call}

    @contextmanager
    def connect(selected, worker, options, seed, *args, **kwargs):
        assert selected.digest == package.digest and options == {"camera": "main"} and seed == make_case()["seed"]
        yield Transport()

    monkeypatch.setattr(episodes, "open_registered_worker", worker)
    monkeypatch.setattr(plugins, "connect", connect)
    item = {
        "environment": "alphagym",
        "task": "fixture",
        "case_id": "fixture",
        "method": "lab.agent",
        "mode": "bounded_auto",
        "digest": package.digest,
        "settings": {"camera": "main"},
    }
    with _client(tmp_path / "runs", config_paths=[config], local_config=local) as client:
        client.get(f"/?token={TOKEN}")
        response = client.post("/api/experiments/start", json={"selections": [item, item]})
        assert response.status_code == 202, response.text
        assert started.wait(5), client.get("/api/live").json()
        active = client.get("/api/live").json()[0]
        url = f"/api/live/{active['id']}"
        try:
            if intervention == "stop_batch":
                job_id = response.json()["id"]
                assert client.post("/api/experiments/start", json={"selections": [item]}).status_code == 409
                assert client.post(f"/api/experiments/{job_id}/stop").status_code == 202
            if intervention in {"stop", "takeover"}:
                assert client.post(url + "/command", json={"kind": intervention}).status_code == 202
        finally:
            release.set()
        if intervention == "takeover":
            _eventually(lambda: client.get(url).json(), lambda row: row["stage"] == "manual")
            assert client.post(url + "/command", json={"kind": "finish"}).status_code == 202
        job = _eventually(
            lambda: client.get("/api/experiments").json()[0], lambda row: row["status"] not in {"running", "stopping"}
        )
        result = client.get(url).json()
        assert len(job["session_ids"]) == (1 if intervention else 2), job
        assert job["completed"] == (0 if intervention else 2)
        if intervention == "failure":
            assert job["status"] == "failed" and job["errors"] == [result["error"]] == ["Extension fixture failed"]
        elif intervention:
            assert job["status"] == "stopped"
            assert result["reason"] == ("operator_finish" if intervention == "takeover" else "operator_stop")
        else:
            assert job["status"] == "completed" and not job["errors"]
        calls = [event for event in result["events"] if event["kind"] == "call.received"]
        assert len(calls) == (0 if intervention else 1)


def test_deployment_rejects_unconfigured_profiles_and_arbitrary_commands(renderable_runs):
    with _client(renderable_runs) as client:
        assert client.get("/api/deployment").status_code == 403
        client.get(f"/?token={TOKEN}")
        for body in ({"groups": "A", "mode": "motion"}, {"groups": "../outside"}, {"groups": "C"}):
            assert client.post("/api/deployment/matrix", json=body).status_code == 400


@pytest.mark.browser
def test_deployment_shows_archived_check_and_paired_profiles(browser_page, renderable_runs, tmp_path):
    page, expect, url = browser_page
    path = tmp_path / "browser-local.json"
    settings = json.loads(path.read_text())
    settings.update(
        alphagym_source_commit="a" * 40,
        api_models={"commercial-vlm": {"model": "example", "revision": "fixed", "transport": "codex_cli"}},
    )
    _json(path, settings)
    _json(
        renderable_runs / "historical/ready.json",
        {
            "schema": "rigo.station/v1",
            "station_kind": "sim",
            "status": "OBSERVE_READY",
            "ended_s": 1700000000,
            "command_rpc_delta": 0,
            "episodes": [{}, {}],
            "checks": [],
        },
    )
    page.goto(url)
    page.get_by_role("button", name="Deployment", exact=True).click()
    expect(page.get_by_role("heading", name="Franka · Block transfer")).to_be_visible()
    expect(page.get_by_text("Command delta 0", exact=False)).to_be_visible()
    expect(page.get_by_role("button", name="Run group A", exact=False)).to_be_enabled()
    page.get_by_role("radio", name="C", exact=True).check()
    expect(page.get_by_role("button", name="Run group C", exact=False)).to_be_disabled()
    page.set_viewport_size({"width": 375, "height": 840})
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
