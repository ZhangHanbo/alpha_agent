"""Exercise fail-closed attachment and policy admission without hardware or network."""

import asyncio
import json
from base64 import b64encode
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from time import time

import httpx
import pytest

from alpha_agent.rigo.app.matrix import plan
from alpha_agent.rigo.app.station import observe_station
from alpha_agent.rigo.core.jsonio import read_json, write_json
from alpha_agent.rigo.recording import validate_bundle
from alpha_agent.rigo.runtime.session import EpisodeSession
from tests.fakes import FakeBackend, make_case


def test_reset_requires_simulation():
    backend = FakeBackend()
    with pytest.raises(ValueError, match="rigo live"):
        EpisodeSession(backend, make_case(), simulation=False)
    assert backend.reset_count == 0


@pytest.mark.parametrize("mode", ["advisory", "blocking"])
@pytest.mark.parametrize("stale", [False, True])
def test_policy_admission(mode, stale):
    bounds = {"mode": mode, "state_bounds": [[0, 1], [0, 0.02]]}
    backend = FakeBackend(capabilities={"vla_act"}, tool_overrides={"vla_act": {"postconditions": ("policy_prefix",)}})
    original = backend.observe

    def observe():
        observation = original()
        observation["cameras"]["main"]["stale"] = stale
        return observation

    backend.observe = observe
    tools = {"profile": "motion", "sets": [], "include": ["vla_act"], "providers": {"vla": {"ood": bounds}}}
    session = EpisodeSession(backend, make_case(), tools=tools)
    receipt = session.dispatch(
        {
            "tool": "vla_act",
            "request_id": "test",
            "observation_id": "obs-0",
            "args": {"subgoal": "test", "max_controls": 5},
        }
    )
    assert receipt["verdicts"][-2]["reason"] == ("stale_policy_camera" if stale else "ood_outside")
    assert len(backend.commands) == (0 if stale or mode == "blocking" else 1)


def test_one_factor_plan(tmp_path):
    path = tmp_path / "local.json"
    write_json(path, {"alphagym_root": ".", "alphagym_python": "python", "alphagym_source_commit": "a" * 40})
    trial = plan(path)
    assert len(trial["cases"]) == 2
    groups = trial["cells"]
    assert len(groups) == 4 and groups["C"]["blocker"]
    assert {key: item["config"]["harness"]["kind"] for key, item in groups.items()} == {
        "A": "cap",
        "B": "capx",
        "C": "cap",
        "D": "cap",
    }
    for key, axis in zip("BCD", ("harness", "model", "tools"), strict=True):
        assert {name for name, value in groups[key]["digests"].items() if groups["A"]["digests"][name] != value} == {
            axis
        }


BASE = Path(__file__).resolve().parents[2] / "deploy/rigo/yam-sim.json"


class Session:
    def __init__(self, fault):
        self.fault = fault
        self.seq = self.reads = 0
        self.calls = []
        self.names = ("get_capability_graph", "cap_yam_real__get_controller_metadata", "observe", "motion")

    async def list_tools(self):
        return SimpleNamespace(
            tools=[SimpleNamespace(name=name, inputSchema={"properties": {"cameras": {}}}) for name in self.names]
        )

    async def call_tool(self, name, args):
        self.calls.append(name)
        expected = read_json(BASE)["expected"]
        content = []
        if name == self.names[0]:
            data = {"tools": [{"name": tool} for tool in self.names]}
        elif name == self.names[1]:
            self.reads += 1
            contract = dict(expected, gripper_action="continuous position target in [0, 1]; 0.0=closed, 1.0=open")
            if self.fault in ("station", "calibration_bundle", "config_sha256"):
                contract[self.fault] = "unexpected"
            data = {
                "result": dict(
                    expected,
                    physical_motion_authorized=self.fault == "motion",
                    runtime_id=str(self.reads) if self.fault == "restart" else "same",
                    command_rpc_count=int(self.reads == 4 and self.fault == "count"),
                    arm_names=["left", "right"],
                    control_contract=contract,
                )
            }
        else:
            assert name == "observe"
            if self.fault == "offline":
                raise ConnectionError("disconnect")
            self.seq += 1
            stamp = time() - (5 if self.fault == "stale" else 0)
            metadata = {
                camera: dict(
                    timestamp_s=stamp,
                    stale=False,
                    age_ms=0,
                    missing=False,
                    sequence=self.seq if self.fault != "repeat" else 1,
                )
                for camera in args["cameras"]
            }
            state = {
                f"{arm}_{key}": [0.0] * n
                for arm in ["left", "right"]
                for key, n in [("joint_pos", 6), ("gripper_pos", 1)]
            }
            data = {
                "image_cameras": args["cameras"],
                "observation": dict(
                    camera_metadata=metadata,
                    state=state,
                    job_id=None,
                    monitor_error=None,
                    stale=False,
                    timestamp_s=stamp,
                    observation_seq=self.seq,
                ),
            }
            from PIL import Image

            frame = BytesIO()
            Image.new("RGB", (16, 16)).save(frame, format="JPEG")
            payload = b"\xff\xd8\xff\xd9" if self.fault == "bad_jpeg" else frame.getvalue()
            content = [SimpleNamespace(type="image", mimeType="image/jpeg", data=b64encode(payload)) for _ in metadata]
        return SimpleNamespace(structuredContent={"ok": True, **data}, content=content, isError=False)


@pytest.mark.cross_repo
@pytest.mark.parametrize(
    "fault",
    [
        None,
        "station",
        "calibration_bundle",
        "config_sha256",
        "motion",
        "offline",
        "count",
        "stale",
        "restart",
        "repeat",
        "bad_jpeg",
    ],
)
def test_two_attached_episodes(fault, tmp_path):
    pytest.importorskip("alpha_gym.station")
    session = Session(fault)

    @asynccontextmanager
    async def connect(_):
        yield session

    root = tmp_path / "run"
    report = asyncio.run(observe_station(read_json(BASE), output=root, connect=connect))
    assert set(session.calls) <= set(session.names[:3])
    assert not report["motion_ready"] and not report["task_ready"]
    if fault:
        assert report["status"] == "NOT_READY" and report["blocker"]
        return
    assert report["status"] == "OBSERVE_READY" and report["command_rpc_delta"] == 0
    assert all(e["observation_rpc_s"] > 0 for e in report["episodes"])
    assert len({e["episode_id"] for e in report["episodes"]}) == 2
    assert all(e["task_success"] is None and not e["score"]["scored"] for e in report["episodes"])
    for folder in (root / "episodes").iterdir():
        assert validate_bundle(folder)["valid"]


@pytest.mark.cross_repo
def test_duplicate_read_is_a_cached_receipt():
    gym = pytest.importorskip("alpha_gym.station")

    async def run():
        session = Session(None)
        station = await gym.attach_station(session, expected=read_json(BASE)["expected"])
        first = await station.observe("x")
        second = await station.observe("x")
        assert first == second and session.calls.count("observe") == 1
        assert not hasattr(station, "step") and not hasattr(station, "reset")
        await station.close()
        with pytest.raises(gym.StationError):
            await station.observe("new")

    asyncio.run(run())


@pytest.mark.cross_repo
def test_archived_station_review_never_activates(tmp_path):
    pytest.importorskip("alpha_gym.station")
    from alpha_agent.rigo.app.station_review import review_station
    from alpha_agent.rigo.drivers.chat import ChatClient, ChatProfile

    @asynccontextmanager
    async def connect(_):
        yield Session(None)

    root = tmp_path / "station"
    asyncio.run(observe_station(read_json(BASE), output=root, connect=connect))
    requests = []
    replies = iter(["OK", "Review scene"])

    def respond(request):
        requests.append(json.loads(request.content))
        choice = {"message": {"role": "assistant", "content": next(replies)}, "finish_reason": "stop"}
        return httpx.Response(200, json={"model": "fixture", "choices": [choice]})

    model = ChatClient(ChatProfile("https://fixture.invalid", "fixture"), transport=httpx.MockTransport(respond))
    folder = root / "episodes/00000"
    outcome = review_station(folder, "Review the recorded evidence", model=model, settings={"vision": False})
    assert outcome["review_only"] and not outcome["executed_requests"]
    assert outcome["review"] == "Review scene" and len(outcome["model_completions"]) == 1
    assert len(requests) == 2 and all("tools" not in request for request in requests)
    assert "Review the recorded evidence" in requests[1]["messages"][1]["content"]
    with pytest.raises(ValueError, match="cannot revise"):
        review_station(folder, "Review", model=model, settings={"rsi": {"max_revisions_per_episode": 1}})
    assert len(requests) == 2
