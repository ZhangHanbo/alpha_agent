"""Start and supervise a worker in its configured Python environment."""

from contextlib import contextmanager, nullcontext, suppress
import math
from multiprocessing.connection import Connection
import os
from pathlib import Path
import pickle
import socket
import subprocess
from threading import Lock, Thread

from ...contracts.backend import BackendFeatures
from ...core.errors import RemoteError, WorkerExited, WorkerTimeout
from .rpc import RPC_VERSION, load_backend


class Worker:
    """A child-process handle used only by the trusted experiment runner."""

    def __init__(self, module, config, *, recording=None, stderr=None, frame_sink=None, progress_sink=None):
        runtime = Path(config["runtime_python"]).expanduser().absolute()
        if not runtime.is_file() or not os.access(runtime, os.X_OK):
            raise ValueError(f"Worker Python is missing or not executable: {runtime}")
        self.timeout = float(config.get("worker_timeout", 300))
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("Worker timeout must be finite and positive")
        self.failed = False
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        roots = [str(Path(__file__).resolve().parents[4])]
        if config.get("source_root"):
            roots.append(str(Path(config["source_root"]).expanduser().resolve()))
        env["PYTHONPATH"] = os.pathsep.join(roots)
        env.update(config.get("env", {}))
        left, right = socket.socketpair()
        self.telemetry = self.telemetry_thread = None
        self.frames = self.frame_thread = None
        self._progress_lock = Lock()
        self._progress_request = None
        self.clock = {}
        self.recording = False
        children = []
        if recording is not None:
            self.telemetry, control = socket.socketpair(type=socket.SOCK_DGRAM)
            self.telemetry.settimeout(0.1)
            children.append(control)
            if frame_sink is not None:
                frame_receiver, frame_sender = socket.socketpair()
                self.frames = Connection(frame_receiver.detach())
                children.append(frame_sender)
        fds = tuple(child.fileno() for child in children)
        try:
            with open(stderr, "ab") if stderr is not None else nullcontext() as logs:
                self.process = subprocess.Popen(
                    [
                        str(runtime),
                        "-m",
                        "alpha_agent.rigo.runtime.worker",
                        str(right.fileno()),
                        module,
                        *map(str, fds),
                    ],
                    env=env,
                    stdout=logs if stderr is not None else 2,
                    stderr=logs,
                    pass_fds=(right.fileno(), *fds),
                    start_new_session=True,
                )
        except BaseException:
            left.close()
            if self.telemetry is not None:
                self.telemetry.close()
            if self.frames is not None:
                self.frames.close()
            raise
        finally:
            right.close()
            for child in children:
                child.close()
        self.connection = Connection(left.detach())
        try:
            self.rpc("build", config)
            self._describe()
            if recording is not None:
                self.telemetry_thread = Thread(target=self._read_telemetry, args=(progress_sink,), daemon=True)
                self.telemetry_thread.start()
                if self.frames is not None:
                    self.frame_thread = Thread(target=self._read_frames, args=(frame_sink,), daemon=True)
                    self.frame_thread.start()
                self.rpc("record", recording, frame_sink is not None)
                self.recording = True
        except BaseException:
            self.close()
            raise

    def _read_telemetry(self, progress_sink):
        while self.process.poll() is None:
            try:
                message = pickle.loads(self.telemetry.recv(65_536))
            except TimeoutError:
                continue
            except (OSError, EOFError, ValueError):
                return
            if message["sim_step"] >= self.clock.get("sim_step", 0):
                self.clock = {key: message[key] for key in ("sim_step", "sim_time_s")}
            if progress_sink is not None and message["request_id"] is not None:
                with self._progress_lock:
                    if self._progress_request == message["request_id"]:
                        progress_sink(message)

    def _read_frames(self, frame_sink):
        while self.process.poll() is None:
            try:
                if self.frames.poll(0.1):
                    frame_sink(self.frames.recv())
            except (OSError, EOFError):
                return

    def request_stop(self):
        if self.telemetry is None or self.failed or self.process.poll() is not None:
            return False
        try:
            self.telemetry.send(b"stop", socket.MSG_DONTWAIT)
        except OSError:
            return False
        return True

    def rpc(self, method, *args, **kwargs):
        if self.failed:
            raise WorkerExited("Worker is no longer available")
        try:
            self.connection.send((RPC_VERSION, method, args, kwargs))
            if not self.connection.poll(self.timeout):
                self.failed = True
                with suppress(ProcessLookupError):
                    self.process.terminate()
                raise WorkerTimeout(f"Worker timed out during {method}")
            success, result, *stamp = self.connection.recv()
            if stamp and stamp[0]:
                self.clock = stamp[0]
        except (BrokenPipeError, ConnectionResetError, EOFError) as error:
            self.failed = True
            raise WorkerExited(f"Worker exited during {method}") from error
        if not success:
            raise RemoteError(method, result["type"], result["message"], result["traceback"])
        return result

    @property
    def identity(self):
        return self._metadata("identity")

    @property
    def capabilities(self):
        return self._metadata("capabilities")

    @property
    def embodiment(self):
        return self._metadata("embodiment")

    @property
    def case_identity(self):
        return self._metadata("case_identity")

    @property
    def tool_overrides(self):
        return self._metadata("tool_overrides")

    def _metadata(self, name):
        cached = self.__dict__.get("_description")
        return self.rpc(name) if cached is None else cached[name]

    def _describe(self):
        self._description = self.rpc("describe")
        features = self._description["features"]
        # The worker host itself checks the envelope for simulation backends without native bounded execution.
        self.backend_features = BackendFeatures(
            **{**features, "bounded": True, "stop_requests": self.telemetry is not None}
        )

    def reset(self, case):
        observation = self.rpc("reset", case)
        if "_description" in self.__dict__:
            self._describe()
        return observation

    def observe(self):
        return self.rpc("observe")

    def execute(self, name, args, *, max_controls):
        return self.rpc("execute", name, args, max_controls=max_controls)

    def execute_bounded(self, name, args, *, max_controls, envelope, lease):
        if self.telemetry is None:
            return self.rpc("execute_bounded", name, args, max_controls=max_controls, envelope=envelope, lease=lease)
        with self._progress_lock:
            self._progress_request = lease.get("request_id")
        try:
            return self.rpc("execute_bounded", name, args, max_controls=max_controls, envelope=envelope, lease=lease)
        finally:
            with self._progress_lock:
                self._progress_request = None

    def plan_motion(self, name, args):
        return self.rpc("plan_motion", name, args)

    def stop(self, mode):
        return self.rpc("stop", mode)

    def score(self):
        return self.rpc("score")

    def evaluate_terminal(self):
        return self.rpc("evaluate_terminal")

    def __call__(self, rgb, prompt, **options):
        return self.rpc("segment", rgb, prompt, **options)

    def oracle_act(self, observation, tools, history):
        return self.rpc("oracle_act", observation, tools, history)

    def native_oracle(self, case):
        return self.rpc("native_oracle", case)

    def inject_grasp_miss(self):
        return self.rpc("inject_grasp_miss")

    def evaluator_truth(self):
        return self.rpc("evaluator_truth")

    def close(self):
        with suppress(OSError, RuntimeError):
            self.connection.send((RPC_VERSION, "close", (), {}))
        self.connection.close()
        try:
            self.process.wait(timeout=45 if self.recording else 5)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        finally:
            if self.telemetry is not None:
                self.telemetry.close()
            if self.telemetry_thread is not None:
                self.telemetry_thread.join(timeout=0.5)
            if self.frames is not None:
                self.frames.close()
            if self.frame_thread is not None:
                self.frame_thread.join(timeout=0.5)
        if self.recording and self.process.returncode:
            raise WorkerExited(f"Recording worker exited with status {self.process.returncode}")


@contextmanager
def open_worker(module, config, **worker_options):
    instance = (
        Worker(module, config, **worker_options) if config.get("runtime_python") else load_backend(module, config)
    )
    try:
        yield instance
    except BaseException:
        with suppress(RuntimeError, OSError):
            instance.close()
        raise
    else:
        instance.close()
