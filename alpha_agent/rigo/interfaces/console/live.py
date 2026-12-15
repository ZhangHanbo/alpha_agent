"""Bridge browser controls to one verified simulator episode."""

from __future__ import annotations

from collections import deque
from contextlib import suppress
from copy import deepcopy
import json
from pathlib import Path
from queue import Empty, Queue
import secrets
from threading import Condition, Thread
from time import monotonic, time
from uuid import uuid4

from ...contracts.events import EventKind
from ...contracts.open_task import is_open_tabletop
from .control import Effect, LiveControl
from .replay import jpeg


class _ManualTakeover(Exception):
    pass


class _OperatorStop(Exception):
    pass


class LiveSession:
    def __init__(
        self,
        config,
        case,
        directory: Path,
        *,
        driver,
        step_mode,
        approval_timeout=60,
        external=None,
        models=None,
        on_finished=None,
    ):
        self.id = uuid4().hex
        self.config, self.case, self.directory = config, case, directory
        self._control = LiveControl(driver)
        self.step_mode, self.approval_timeout = step_mode, approval_timeout
        self.external = external
        self._models = models
        self._on_finished = on_finished
        self._model_profile = config.get("policy", {}).get("profile") if driver in {"model", "remote_model"} else None
        self._model = models.describe(self._model_profile) if self._model_profile and models is not None else None
        if self._model is not None:
            self._model["status"] = "connecting" if driver == "remote_model" else "loading"
        self._faults_allowed = config["backend"] == "alphagym" and not is_open_tabletop(config)
        self._condition = Condition()
        self._commands: Queue = Queue()
        self._events: deque = deque(maxlen=2000)
        self._frames: dict = {}
        self._snapshot: dict = {}
        self._version = 0
        self._event_cursor = 0
        self._event_offset = 0
        self._event_sequences = set()
        self._episode = None
        self._approval = None
        self._decision = None
        self._pending_edits: deque = deque()
        self._approved_edit = None
        self._external_inflight = False
        self._show_evaluator = False
        self._error = None
        self._reason = None
        self._thread = Thread(target=self._run, name=f"rigo-console-{self.id[:8]}", daemon=True)

    @property
    def driver(self):
        return self._control.driver

    def start(self):
        self._thread.start()

    def join(self, timeout=None):
        self._thread.join(timeout)

    def _changed(self):
        self._version += 1
        self._condition.notify_all()

    def event(self, event):
        with self._condition:
            seq = event.get("seq")
            if seq in self._event_sequences:
                return
            self._event_sequences.add(seq)
            self._event_cursor += 1
            self._events.append((self._event_cursor, event))
            if event.get("kind") == "execution.started" and self._snapshot:
                self._snapshot["state"] = "executing"
            self._changed()

    def _tail_events(self):
        try:
            with (self.directory / "events.jsonl").open("rb") as stream:
                stream.seek(self._event_offset)
                while line := stream.readline():
                    if not line.endswith(b"\n"):
                        break
                    self._event_offset = stream.tell()
                    with suppress(UnicodeError, json.JSONDecodeError):
                        self.event(json.loads(line))
        except FileNotFoundError:
            pass

    def frame(self, frame):
        with self._condition:
            camera = frame["camera"]
            previous = self._frames.get(camera, {})
            if (
                frame.get("observation_id") is not None
                and frame["observation_id"] == previous.get("observation_id")
                and frame["jpeg"] == previous.get("jpeg")
            ):
                return
            self._frames[camera] = {**frame, "version": self._version + 1}
            self._changed()

    def image(self, camera, version=None):
        with self._condition:
            frame = self._frames.get(camera)
            if frame is None:
                return None
            if version is not None and version != str(frame["version"]):
                raise ValueError("This camera frame has been superseded")
            return frame["jpeg"]

    def _capture(self):
        session = self._episode.session
        context = session.context()
        observation = dict(context.pop("observation"))
        cameras = observation.pop("cameras", {})
        with self._condition:
            self._snapshot = {
                **context,
                "observation": {key: observation[key] for key in ("id", "instruction", "robot") if key in observation},
                "managed_ceiling": session.provenance.get("managed_ceiling"),
            }
            self._snapshot["camera_geometry"] = {
                name: {
                    "intrinsics": camera["intrinsics"].tolist(),
                    "camera_to_world": camera["camera_to_world"].tolist(),
                    "size": camera["rgb"].shape[:2],
                }
                for name, camera in cameras.items()
                if {"rgb", "intrinsics", "camera_to_world"} <= camera.keys()
            }
            self._snapshot["camera_sizes"] = {
                name: camera["rgb"].shape[:2] for name, camera in cameras.items() if "rgb" in camera
            }
            self._snapshot["last_call"] = session.history[-1].get("call") if session.history else None
            self._changed()
        for name, camera in cameras.items():
            if "rgb" in camera:
                self.frame({"camera": name, "jpeg": jpeg(camera["rgb"]), "observation_id": observation["id"]})

    def summary(self):
        """Return enough information to reattach without exposing the session context."""
        with self._condition:
            return {
                "id": self.id,
                "driver": self.driver,
                "status": self._control.status,
                "stage": self._control.stage.value,
                "error": self._error,
                "reason": self._reason,
                "case_id": self.case.get("id"),
                "run": self.directory.parent.parent.name,
                "episode": self.directory.name,
            }

    def snapshot(self, after=-1, *, evaluator=False):
        with self._condition:
            self._tail_events()
            events = [
                {**event, "cursor": cursor}
                for cursor, event in self._events
                if cursor > after and (event.get("channel") in {"public", "operator"} or evaluator)
            ]
            frames = {
                name: {key: value for key, value in frame.items() if key not in {"jpeg", "camera"}}
                for name, frame in self._frames.items()
            }
            return {
                **self.summary(),
                "version": self._version,
                "cursor": self._event_cursor,
                "events": events,
                "paused": self._control.paused,
                "step_mode": self.step_mode,
                "approval": deepcopy(self._approval),
                "faults_allowed": self._faults_allowed,
                "context": deepcopy(self._snapshot),
                "frames": frames,
                **({"model": dict(self._model)} if self._model is not None else {}),
            }

    def _operator_event(self, kind, payload):
        episode = self._episode
        if episode is not None:
            event = episode.bundle.emit(kind, payload, channel="operator", request_id=payload.get("request_id"))
            if event is not None:
                self.event(event)

    def approve(self, call, context, verdicts):
        with self._condition:
            if call.request_id == self._approved_edit:
                return True
            if self._control.stopping:
                return "operator_stop"
            self._decision = None
            self._control = self._control.awaiting_approval()
            timeout = min(self.approval_timeout, self._episode.session.budgets["wall_s"])
            wait_until = monotonic() + timeout
            self._approval = {
                "call": call.to_dict(),
                "verdicts": deepcopy(verdicts),
                "plan": deepcopy(context.plan),
                "timeout_s": timeout,
                "deadline_ms": round((time() + timeout) * 1000),
            }
            self._changed()
        try:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._decision is not None or self._control.stopping,
                    timeout=max(0.0, wait_until - monotonic()),
                )
                if self._control.stopping:
                    return "operator_stop"
                if self._decision is None:
                    return "approval_timeout"
                return self._decision
        finally:
            with self._condition:
                self._approval = None
                self._control = self._control.approved()
                self._decision = None
                self._changed()

    def _before_call(self):
        self._capture()
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._control.may_advance
                    or self._pending_edits
                    or self._control.stopping
                    or self._control.taking_over,
                    timeout=self._episode.session.budgets["wall_s"],
                )
                if self._control.stopping:
                    raise _OperatorStop("operator_stop")
                if self._control.taking_over:
                    raise _ManualTakeover
                if not (self._control.may_advance or self._pending_edits):
                    raise _OperatorStop("wall_budget")
                if not self._pending_edits:
                    self._control = self._control.consume_step()
                    return True
                request = self._pending_edits.popleft()
            self._run_edit(request)
            self._capture()
            if self._episode.session.finished:
                return False

    def _before_external_call(self):
        try:
            allowed = self._before_call()
        except _OperatorStop:
            with self._condition:
                self._control = self._control.stopped()
            return False
        except _ManualTakeover:
            return False
        with self._condition:
            self._external_inflight = allowed
        return allowed

    def _inference_cancelled(self):
        with self._condition:
            return self._control.stopping or self._control.taking_over

    def _before_model_dispatch(self):
        with self._condition:
            if self._control.stopping:
                raise _OperatorStop("operator_stop")
            if self._control.taking_over:
                raise _ManualTakeover

    def _model_status(self, status):
        with self._condition:
            if self._model is not None:
                self._model["status"] = status
                self._changed()

    def _drive_model(self, episode, config):
        from ...app.drivers import drive_configured_episode
        from ...contracts.model_service import InferenceCancelled

        hooks = {
            "cancelled": self._inference_cancelled,
            "before_call": self._before_call,
            "before_dispatch": self._before_model_dispatch,
            "on_ready": lambda: self._model_status("ready"),
        }
        try:
            self._before_model_dispatch()
            remote = None
            if self.driver == "remote_model":
                if self._models is None:
                    raise ValueError("SSH model profiles are not configured")
                remote = self._models.prepare(self._model_profile, cancelled=self._inference_cancelled)
                self._model_status("loading")
            return drive_configured_episode(
                episode, config, self.case, remote=remote, local=getattr(self._models, "local_path", None), **hooks
            )
        except InferenceCancelled:
            self._before_model_dispatch()
            raise

    def _after_external_call(self, *_):
        with self._condition:
            self._external_inflight = False
        self._capture()

    def _stop_external(self):
        with self._condition:
            return self._control.stopping or (self._control.taking_over and not self._external_inflight)

    def _run_external(self, episode):
        from ...drivers.external import run_attached
        from ..transports.mcp.http import attach_http

        token = secrets.token_urlsafe(32)
        policy = self.config.get("policy", {})
        timeout = episode.session.budgets["wall_s"]
        with attach_http(
            episode.session,
            token,
            on_finish=episode.bundle.persist_result,
            before_call=self._before_external_call,
            on_turn=self._after_external_call,
        ) as (url, bridge):
            client = run_attached(
                self.driver,
                url=url,
                token=token,
                bundle=episode.bundle,
                timeout=timeout,
                should_stop=self._stop_external,
                model=policy.get("external_model"),
            )
        self._client = {"driver": self.driver, **client}
        if self._control.taking_over and not episode.session.finished:
            raise _ManualTakeover
        if self._control.stopping:
            raise _OperatorStop("operator_stop")
        status = client["status"]
        complete = bridge.explicit_finish and status == "completed"
        reason = "client_eof" if status == "completed" and not bridge.explicit_finish else status
        episode.finish(reason, complete=complete)

    def _run_edit(self, request):
        self._approved_edit = request["request_id"]
        try:
            self._episode.session.dispatch(request)
        finally:
            self._approved_edit = None

    def _manual(self):
        session = self._episode.session
        while not session.finished and session.budgets["wall_s"] > 0:
            with self._condition:
                stopping = self._control.stopping
                edit = self._pending_edits.popleft() if self._pending_edits else None
            if stopping:
                raise _OperatorStop("operator_stop")
            if edit is not None:
                self._run_edit(edit)
            else:
                try:
                    command, payload = self._commands.get(timeout=min(0.25, session.budgets["wall_s"]))
                except Empty:
                    continue
                if command == "finish":
                    return "operator_finish"
                if command == "dispatch":
                    session.dispatch(payload)
            self._capture()
        return "wall_budget" if session.budgets["wall_s"] <= 0 else "native_boundary"

    def _record_decision(self, kind, value):
        approval = self._approval
        if approval is None or value.get("request_id") != approval["call"]["request_id"] or self._decision is not None:
            raise ValueError("The approval is no longer pending")
        if kind == "edit":
            args = value.get("args")
            if not isinstance(args, dict):
                raise ValueError("Edited tool arguments must be an object")
            original = approval["call"]
            edited = {**original, "args": args, "request_id": f"console-edit-{uuid4().hex}"}
            edited.pop("proposal_id", None)
            self._pending_edits.append(edited)
            self._decision = "approval_superseded"
        else:
            self._decision = kind == "approve"
        return (
            "operator.note",
            {
                "action": kind,
                "request_id": value["request_id"],
                "evaluator_view": self._show_evaluator or value.get("evaluator_view") is True,
            },
        )

    def _queue_dispatch(self, value):
        if self._episode is None:
            raise ValueError("Start a manual run or take over an active run")
        call = value.get("call")
        if not isinstance(call, dict) or not isinstance(call.get("observation_id"), str):
            raise ValueError("Dispatch requires a call bound to the displayed observation")
        observation = self._snapshot.get("observation", {})
        if observation and call["observation_id"] != observation.get("id"):
            raise ValueError("The observation has changed. Select the target again.")
        if "frame" in value:
            picked = value["frame"]
            if not isinstance(picked, dict) or not isinstance(picked.get("camera"), str):
                raise ValueError("Select a camera frame")
            frame = self._frames.get(picked["camera"])
            if (
                not frame
                or frame["version"] != picked.get("version")
                or frame.get("observation_id") != call["observation_id"]
            ):
                raise ValueError("The camera frame has changed. Select the target again.")
        self._commands.put(("dispatch", {**call, "request_id": f"console-{uuid4().hex}"}))

    def command(self, value):
        if not isinstance(value, dict) or not isinstance(value.get("kind"), str):
            raise ValueError("A command kind is required")
        kind = value["kind"]
        event = None
        with self._condition:
            control, effect = self._control.apply(kind)
            episode = self._episode
            if effect == Effect.RESOLVE_APPROVAL:
                event = self._record_decision(kind, value)
            elif effect == Effect.TAKEOVER:
                if self._approval is not None and self._decision is None:
                    self._decision = "approval_superseded"
                event = (EventKind.OPERATOR_TAKEOVER, {})
            elif effect == Effect.DISPATCH:
                self._queue_dispatch(value)
            elif effect == Effect.FINISH:
                self._commands.put(("finish", None))
            elif effect == Effect.FAULT:
                if not self._faults_allowed:
                    raise ValueError("Fault injection is unavailable for this environment")
                if episode is None or not isinstance(value.get("fault"), dict):
                    raise ValueError("A started session and a fault are required")
            elif effect == Effect.EVALUATOR_VIEW:
                self._show_evaluator = value.get("enabled") is True
                event = (EventKind.OPERATOR_NOTE, {"action": "evaluator_view", "enabled": self._show_evaluator})
            self._control = control
            self._changed()
        if event is not None:
            self._operator_event(*event)
        if effect == Effect.STOP and episode is not None:
            episode.stop()
        if effect == Effect.FAULT:
            episode.inject_fault(value["fault"])

    def _run(self):
        from ...app.runs import build_manifest, dependency_sources, finish_run, start_run
        from ...app.episodes import hosted_episode
        from ...app.evaluation import episode_provenance, evaluation_annex, summarize_evaluations
        from ...core.jsonio import write_json

        run_dir = self.directory.parent.parent
        run = None
        self._client = None
        try:
            config = self._models.resolved_config(self.config) if self._models is not None else self.config
            run = start_run(
                run_dir,
                config,
                argv=("alpha-agent", "rigo", "console"),
                dependencies=dependency_sources(config),
                client=self.driver,
            )
            with hosted_episode(
                config,
                self.case,
                self.directory,
                driver=self.driver,
                approver=self.approve,
                event_sink=self.event,
                frame_sink=self.frame,
                step_mode=self.step_mode,
            ) as episode:
                with self._condition:
                    self._episode = episode
                    self._control = self._control.opened()
                    self._changed()
                self._capture()
                write_json(
                    run_dir / "protocol.json",
                    build_manifest(
                        config,
                        [self.case],
                        episode.adapter.identity,
                        {self.case["id"]: episode_provenance(episode)},
                        "console",
                    ),
                )
                try:
                    if self._control.stopping:
                        raise _OperatorStop("operator_stop")
                    if self.driver == "manual":
                        episode.finish(self._manual())
                    elif self.driver in {"codex", "claude"} and self.external is not None:
                        self.external(self, episode)
                    elif self.driver in {"codex", "claude"}:
                        self._run_external(episode)
                    else:
                        self._drive_model(episode, config)
                        episode.finish()
                except _ManualTakeover:
                    with self._condition:
                        self._control = self._control.as_manual()
                        self._changed()
                    try:
                        episode.finish(self._manual())
                    except _OperatorStop as error:
                        episode.finish(str(error))
                except _OperatorStop as error:
                    episode.finish(str(error))
                except Exception as error:
                    episode.finish("console_error", error=error, complete=False)
                    raise
                finally:
                    with self._condition:
                        self._reason = (episode.result or {}).get("reason")
                    with suppress(Exception):
                        self._capture()
            if (episode.result or {}).get("evaluator_annex") is not None:
                annex = evaluation_annex(episode.result, episode.complete)
                write_json(run_dir / "summary.json", summarize_evaluations([annex]))
        except Exception as error:
            self._model_status(getattr(error, "status", "offline"))
            with self._condition:
                self._error = str(error)
                self._control = self._control.finished(failed=True)
                self._changed()
        else:
            with self._condition:
                self._control = self._control.finished()
                self._changed()
        finally:
            try:
                if run is not None:
                    finish_run(run_dir, run, client=self._client)
            finally:
                with self._condition:
                    self._episode = None
                    self._approval = None
                    self._changed()
                if self._on_finished is not None:
                    self._on_finished(self.id)
