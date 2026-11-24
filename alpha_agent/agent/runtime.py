"""Start benchmark and perception workers in their own Python runtimes."""

from __future__ import annotations

from contextlib import contextmanager, suppress
import importlib
import math
from multiprocessing.connection import Connection
import os
from pathlib import Path
import socket
import subprocess
import sys


_ADAPTERS = {"alphagym", "robocasa", "behavior"}


def _load(name, config):
    if name not in _ADAPTERS | {"perception"}:
        raise ValueError(f"Unknown worker {name!r}")
    return importlib.import_module(f"alpha_agent.agent.{name}").build(config)


class Worker:
    """A child-process handle used only by the trusted experiment runner."""

    def __init__(self, name, config):
        runtime = Path(config["runtime_python"]).expanduser().absolute()
        if not runtime.is_file() or not os.access(runtime, os.X_OK):
            raise ValueError(f"Worker Python is missing or not executable: {runtime}")
        self.timeout = float(config.get("worker_timeout", 300))
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("Worker timeout must be finite and positive")
        self.failed = False
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        roots = [str(Path(__file__).resolve().parents[2])]
        if config.get("source_root"):
            roots.append(str(Path(config["source_root"]).expanduser().resolve()))
        env["PYTHONPATH"] = os.pathsep.join(roots)
        env.update(config.get("env", {}))
        left, right = socket.socketpair()
        try:
            self.process = subprocess.Popen(
                [str(runtime), "-m", "alpha_agent.agent.runtime", str(right.fileno()), name],
                env=env, stdout=2, pass_fds=(right.fileno(),), start_new_session=True,
            )
        except BaseException:
            left.close()
            raise
        finally:
            right.close()
        self.connection = Connection(left.detach())
        try:
            self.rpc("build", config)
        except BaseException:
            self.close()
            raise

    def rpc(self, method, *args, **kwargs):
        if self.failed:
            raise RuntimeError("Worker is no longer available")
        try:
            self.connection.send((method, args, kwargs))
            if not self.connection.poll(self.timeout):
                self.failed = True
                self.process.terminate()
                raise TimeoutError(f"Worker timed out during {method}")
            success, result = self.connection.recv()
        except (BrokenPipeError, EOFError) as error:
            self.failed = True
            raise RuntimeError(f"Worker exited during {method}") from error
        if not success:
            raise RuntimeError(f"Worker {method} failed: {result}")
        return result

    @property
    def identity(self):
        return self.rpc("identity")

    @property
    def capabilities(self):
        return self.rpc("capabilities")

    def reset(self, case):
        return self.rpc("reset", case)

    def observe(self):
        return self.rpc("observe")

    def execute(self, name, args, *, max_controls):
        return self.rpc("execute", name, args, max_controls=max_controls)

    def score(self):
        return self.rpc("score")

    def __call__(self, rgb, prompt, **options):
        return self.rpc("segment", rgb, prompt, **options)

    def oracle_act(self, observation, tools, history):
        return self.rpc("oracle_act", observation, tools, history)

    def native_oracle(self, case):
        return self.rpc("native_oracle", case)

    def close(self):
        with suppress(OSError, RuntimeError):
            self.connection.send(("close", (), {}))
        self.connection.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


@contextmanager
def open_worker(name, config):
    instance = Worker(name, config) if config.get("runtime_python") else _load(name, config)
    try:
        yield instance
    finally:
        instance.close()


def _serve(fd, name):
    with Connection(fd) as connection:
        instance = oracle = None
        try:
            while True:
                method, args, kwargs = connection.recv()
                if method == "close":
                    break
                try:
                    result = None
                    if method == "build":
                        instance = _load(name, *args)
                    elif method == "capabilities":
                        result = tuple(instance.capabilities)
                    elif method == "identity":
                        result = getattr(instance, "identity", {})
                    elif method in {"reset", "observe", "execute", "score", "native_oracle"}:
                        if method == "reset":
                            oracle = None
                        result = getattr(instance, method)(*args, **kwargs)
                    elif method == "segment" and name == "perception":
                        result = instance(*args, **kwargs)
                    elif method == "oracle_act" and name == "alphagym":
                        if oracle is None:
                            from .alphagym import oracle_policy
                            oracle = oracle_policy(instance)
                        result = oracle.act(*args, **kwargs)
                    else:
                        raise ValueError(f"Unknown worker operation {method}")
                    connection.send((True, result))
                except Exception as error:
                    connection.send((False, f"{type(error).__name__}: {error}"))
        except (BrokenPipeError, EOFError):
            pass
        finally:
            if instance is not None:
                instance.close()


if __name__ == "__main__":
    _serve(int(sys.argv[1]), sys.argv[2])
