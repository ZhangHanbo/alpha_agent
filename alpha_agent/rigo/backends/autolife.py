"""Host a sensor-only tool executor inside a bounded AutoLife simulation worker."""

from collections.abc import Mapping
from copy import deepcopy
from math import ceil, isfinite

import numpy as np

from ..core.errors import ControlAbort, InvalidCall
from ..runtime.tools.definitions import AUTOLIFE_TOOLS
from .common import format_result


def endpoint_options(options, instance):
    options = dict(options)
    wait = options.pop("endpoint_wait_s", 0)
    if type(wait) not in (int, float) or not isfinite(wait) or wait < 0:
        raise ValueError("endpoint_wait_s must be a finite nonnegative number")
    if instance is not None:
        options["instance_id"] = instance
    if "instance_endpoints" in options:
        endpoints = options.pop("instance_endpoints")
        if "endpoint" in options or not isinstance(endpoints, Mapping):
            raise ValueError("Configure either endpoint or an instance_endpoints mapping")
        endpoint = endpoints.get(options.get("instance_id"))
        if not isinstance(endpoint, str) or not endpoint.strip():
            raise ValueError(f"Missing RemoteSim endpoint for instance {instance!r}")
        options["endpoint"] = endpoint
    return options


def wait_for_endpoint(endpoint, timeout):
    """Wait at reset only, before opening the native environment. Never retry a reset."""
    if timeout:
        import grpc

        with grpc.insecure_channel(endpoint) as channel:
            try:
                grpc.channel_ready_future(channel).result(timeout=timeout)
            except grpc.FutureTimeoutError as error:
                raise TimeoutError("RemoteSim endpoint did not become ready in time") from error


class _Port:
    """Expose only public sensor products and one metered control tick."""

    def __init__(self, episode, info):
        self.__episode = episode
        self.info = {
            key: deepcopy(info[key])
            for key in (
                "control_dt",
                "sim_time",
                "asset_root_pose",
                "action_limits",
                "autolife_model",
                "static_collision",
            )
        }

    def observe(self):
        return deepcopy(self.__episode.backend._raw["proprioception"])

    def render(self, name):
        if name not in {"head_camera", "left_wrist_camera", "right_wrist_camera"}:
            raise ValueError("Camera unavailable to policy")
        return deepcopy(self.__episode.backend._env.render(name))

    @property
    def remaining(self):
        return self.__episode.remaining

    def step(self, action):
        self.__episode.tick(action)
        return self.observe()


class AutoLifeEpisode:
    @staticmethod
    def capabilities():
        if not AUTOLIFE_TOOLS:
            raise ValueError("Install cap_harness.autolife in the configured worker")
        return frozenset(tool.name for tool in AUTOLIFE_TOOLS)

    def __init__(self, backend, control_limit):
        from cap_harness.autolife import AutoLifeExecutor

        self.backend = backend
        info = backend._info
        if not info.get("reset_sha256") or "autolife_model" not in info or backend._env.action_spec.shape != (72,):
            raise ValueError("AutoLife tools require the native --autolife-sensors contract")
        self.dt = float(info["control_dt"])
        self.physics_dt = float(info.get("physics_dt") or self.dt)
        # One final zero-velocity hold and the simulator's one-second stability window.
        horizon = int(info["horizon"])
        self.limit = min(horizon, control_limit or horizon) - 1 - ceil((1.0 - 1e-9) / self.dt)
        if self.limit <= 0:
            raise ValueError("Control budget does not leave room for terminal evaluation")
        self.deadline = None
        self.boundary = self.limit
        self.report = None
        self.uncertain = False
        self.executor = AutoLifeExecutor(_Port(self, info))

    @property
    def remaining(self):
        return max(0, self.boundary - self.backend._controls)

    def record(self):
        backend = self.backend
        if backend._recorder is not None:
            t = backend._controls * self.dt
            backend._recorder(
                round(t / self.physics_dt),
                t,
                {},
                None,
                lambda: {"topdown_rgb": backend._env.render("topdown_rgb")},
            )

    def tick(self, action):
        if self.deadline is None or not self.remaining:
            raise ControlAbort("control_budget")
        if any(self.backend._finished) or self.report is not None:
            raise ControlAbort("native_boundary")
        try:
            reason, _ = self.backend._native_step({"action": action}, self.deadline)
        except (ControlAbort, InvalidCall):
            raise
        except Exception:
            self.uncertain = True
            raise
        if reason:
            raise ControlAbort(reason)

    def execute(self, name, args, max_controls, envelope, lease):
        if (
            lease.get("workspace")
            or {"max_speed_mps", "max_force_n"} & envelope.keys()
            or envelope.get("abort_conditions")
        ):
            return format_result("failed", 0, "unsupported_envelope")
        start = self.backend._controls
        if self.report is not None or any(self.backend._finished) or self.executor.fault:
            return format_result("failed", 0, "native_boundary")
        read = next(tool.planner for tool in AUTOLIFE_TOOLS if tool.name == name)
        if not read:
            self.boundary = min(self.limit, start + min(max_controls, envelope.get("max_controls", max_controls)))
            self.deadline = lease["expires_monotonic"]
        try:
            result = self.executor.call(name, args)
        except (ValueError, PermissionError, RuntimeError) as error:
            if self.uncertain:
                raise
            return format_result("failed", self.backend._controls - start, str(error))
        finally:
            self.boundary = self.limit
            self.deadline = None
        return {"status": "ok", "controls": self.backend._controls - start, "evidence": result}

    def score(self):
        if self.executor.fault and not self.uncertain and self.report is None:
            # End policy access immediately. Only the evaluator may read the final snapshot.
            return {"terminated": True, "success": False, "scored": True, "requires_terminal": True}
        if self.report is None:
            return {"requires_terminal": True, "scored": False}
        return {"scored": True, "success": self.report["task_success"], "native_metrics": self.report}

    def evaluate_terminal(self):
        if self.report is not None:
            return
        backend = self.backend
        if self.uncertain:
            raise RuntimeError("Terminal hold forbidden after an unknown execution outcome")
        if self.executor.fault:
            try:
                snapshot = backend._env.evaluate_terminal(require_evaluation_ready=False, snapshot_only=True)
            except (AttributeError, KeyError, TypeError, ValueError, RuntimeError) as error:
                # Older workers may lack the read-only diagnostic. Never retry with a hold.
                snapshot = {"snapshot_error": str(error)}
            self.report = {
                **snapshot,
                "evaluation_mode": "diagnostic",
                "fault": deepcopy(self.executor.fault),
                "task_success": False,
                "task_success_evaluated": False,
                "stability_over_time_checked": False,
                "terminal_check": {"performed": False, "simulation_steps": 0, "reason": "protective_stop"},
            }
            backend._finished = (True, False)
            return
        hold = np.array(backend._raw["proprioception"]["executed_action"], dtype=np.float64, copy=True)
        hold[36:] = 0
        reason, _ = backend._native_step({"action": hold}, float("inf"))
        if reason or any(backend._finished):
            raise RuntimeError(reason or "No time remaining for terminal evaluation")
        start = backend._controls

        def on_step():
            backend._controls += 1
            if backend._guard is not None:
                backend._guard()
            self.record()

        report = backend._env.evaluate_terminal(require_evaluation_ready=False, on_step=on_step)
        if report["terminal_check"]["simulation_steps"] != backend._controls - start:
            raise RuntimeError("Terminal evaluator and recorded simulation ticks disagree")
        self.report = {**report, "evaluation_mode": "diagnostic"}
        backend._finished = (True, False)
