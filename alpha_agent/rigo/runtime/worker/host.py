"""Control one backend through an allow-listed worker RPC table."""

from dataclasses import asdict
from multiprocessing.connection import Connection
import traceback

from ...contracts.backend import bind_backend
from ..execution import run_bounded
from .rpc import load_backend, unpack
from .telemetry import Telemetry


_REQUIRED = ("observe", "execute", "score")
_OPTIONAL = ("native_oracle", "oracle_act", "segment")
_METADATA = ("identity", "embodiment", "case_identity", "tool_overrides")


class WorkerHost:
    def __init__(self, module, telemetry_fd=None, frames_fd=None, *, builder=load_backend):
        self.module = module
        self.builder = builder
        self.telemetry = Telemetry(telemetry_fd, frames_fd)
        self.instance = None
        self.operations = {"build": self.build}

    def build(self, config):
        backend = self.instance = self.builder(self.module, config)
        self.binding = bind_backend(backend)
        self.operations.update({name: method for name in _REQUIRED if (method := self.binding.describe(name))})
        self.operations.update(
            {name: self.binding.optional[name] for name in _OPTIONAL if name in self.binding.optional}
        )
        if callable(evaluate := self.binding.describe("evaluate_terminal")):
            self.operations["evaluate_terminal"] = evaluate
        self.operations.update({name: self._metadata(name) for name in _METADATA})
        self.operations.update(
            reset=self.reset,
            describe=self.describe,
            capabilities=self.capabilities,
            record=self.record,
            execute_bounded=self.execute_bounded,
            stop=self.stop,
            plan_motion=self.plan_motion,
            evaluator_truth=self.evaluator_truth,
            inject_grasp_miss=self.inject_grasp_miss,
        )

    def _metadata(self, name):
        return lambda: self.binding.describe(name) or {}

    def capabilities(self):
        return tuple(self.binding.describe("capabilities") or ())

    def describe(self):
        fields = {name: self.operations[name]() for name in _METADATA}
        return {**fields, "capabilities": self.capabilities(), "features": asdict(self.binding.features)}

    def reset(self, case):
        self.telemetry.reset_clock()
        raw = self.instance.reset(case)
        if self.telemetry.recorder is not None and not self.telemetry.clock:
            self.telemetry.capture(0, 0.0, raw.get("robot", {}), None, raw.get("cameras", {}))
        return raw

    def record(self, settings, live):
        self.telemetry.configure(settings, live, self.binding)

    def execute_bounded(self, name, args, *, max_controls, envelope, lease):
        self.telemetry.request_id = lease.get("request_id")
        return run_bounded(
            self.instance,
            self.binding.optional.get("execute_bounded"),
            name,
            args,
            max_controls=max_controls,
            envelope=envelope,
            lease=lease,
            check_deadline=False,
        )

    def _optional(self, name, *args):
        method = self.binding.optional.get(name)
        return method(*args) if method is not None else None

    def stop(self, mode):
        return self._optional("stop", mode)

    def plan_motion(self, name, args):
        return self._optional("plan_motion", name, args)

    def evaluator_truth(self):
        return self._optional("evaluator_truth")

    def inject_grasp_miss(self):
        return bool(self._optional("inject_grasp_miss"))

    def _reply(self, connection, method, args, kwargs):
        operation = self.operations.get(method)
        if operation is None:
            raise ValueError(f"Unknown worker operation {method}")
        result = operation(*args, **kwargs)
        connection.send((True, result, self.telemetry.clock))

    def serve(self, fd, *, legacy=False):
        with Connection(fd) as connection:
            try:
                while True:
                    request = connection.recv()
                    try:
                        method, args, kwargs = unpack(request, legacy=legacy)
                        if method == "close":
                            break
                        self._reply(connection, method, args, kwargs)
                    except Exception as error:
                        connection.send(
                            (
                                False,
                                {
                                    "type": type(error).__name__,
                                    "message": str(error),
                                    "traceback": traceback.format_exc(),
                                },
                            )
                        )
                    finally:
                        self.telemetry.request_id = None
            except (BrokenPipeError, EOFError):
                pass
            finally:
                try:
                    self.telemetry.close()
                finally:
                    if self.instance is not None:
                        self.instance.close()
