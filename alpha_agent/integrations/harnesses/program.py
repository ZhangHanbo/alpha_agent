"""Run generated Python with only a checked, length-bounded episode pipe."""

from contextlib import suppress
from dataclasses import dataclass
import json
from math import ceil, isfinite
import os
from pathlib import Path
from queue import Empty, Full, Queue
from select import select
import shutil
import signal
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic

from ._observation import dump, public_payload


_MAX_PROGRAM = 64 << 10
_MAX_REQUEST = 128 << 10
_MAX_REPLY = 8 << 20


class ProgramIsolationError(RuntimeError):
    """The isolated worker could not be started."""


class _ProtocolError(ValueError):
    """The subprocess pipe did not carry a complete protocol frame."""


class _DeadlineError(TimeoutError):
    """The subprocess used its program deadline."""


@dataclass(frozen=True)
class ProgramResult:
    stdout: str = ""
    stderr: str = ""
    error: str | None = None

    @property
    def ok(self):
        return self.error is None


def _sandbox_command():
    python = str(Path(sys._base_executable).resolve())
    worker = Path(__file__).with_name("_program_worker.py").read_text(encoding="utf-8")
    command = [python, "-I", "-S", "-u", "-c", worker]
    if sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").is_file():
        prefix = json.dumps(str(Path(sys.base_prefix).resolve()))
        policy = (
            "(version 1) (deny default) (allow sysctl-read) "
            f"(allow process-exec (literal {json.dumps(python)})) "
            f'(allow file-read* (literal "/") (subpath {prefix}) '
            '(subpath "/System/Library") (subpath "/usr/lib"))'
        )
        return ["/usr/bin/sandbox-exec", "-p", policy, *command]
    if sys.platform.startswith("linux") and (bubblewrap := shutil.which("bwrap")):
        options = [
            bubblewrap,
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--dev",
            "/dev",
            "--dir",
            "/work",
            "--chdir",
            "/work",
        ]
        stdlib = sysconfig.get_path("stdlib")
        libdir = sysconfig.get_config_var("LIBDIR")
        library = sysconfig.get_config_var("LDLIBRARY")
        paths = ["/lib", "/lib64", "/usr/lib", "/usr/lib64", python, stdlib]
        if libdir and library:
            paths.append(str(Path(libdir) / library))
        for path in paths:
            if Path(path).exists():
                options.extend(["--ro-bind", path, path])
        for packages in ("site-packages", "dist-packages"):
            path = str(Path(stdlib) / packages)
            if Path(path).is_dir():
                options.extend(["--tmpfs", path])
        return [*options, "--", *command]
    raise ProgramIsolationError("Generated programs require sandbox-exec on macOS or bubblewrap on Linux")


def _remaining(deadline):
    seconds = deadline - monotonic()
    if seconds <= 0:
        raise _DeadlineError
    return seconds


def _send(stream, value, deadline):
    try:
        data = (dump(value) + "\n").encode()
    except (RecursionError, TypeError, ValueError) as exc:
        raise _ProtocolError("Episode reply could not be encoded for the program") from exc
    if len(data) > _MAX_REPLY:
        raise _ProtocolError("Episode reply exceeds the program transport limit")
    pending = memoryview(data)
    while pending:
        if not select([], [stream], [], _remaining(deadline))[1]:
            raise _DeadlineError
        try:
            pending = pending[os.write(stream.fileno(), pending) :]
        except BlockingIOError:
            continue
        except BrokenPipeError as exc:
            raise _ProtocolError("Isolated program closed its request pipe") from exc


def _read_frames(stream, output, done):
    while not done.is_set():
        line = stream.readline(_MAX_REQUEST + 1)
        while not done.is_set():
            try:
                output.put(line, timeout=0.1)
                break
            except Full:
                continue
        if not line or len(line) > _MAX_REQUEST:
            break


def _dispatch(episode, names, message):
    if message == {"op": "observe"}:
        return {"value": public_payload(episode.observe())}
    if set(message) != {"op", "tool", "args", "observation_id", "intent"} or message["op"] != "call":
        raise _ProtocolError("Malformed program request")
    if not isinstance(message["tool"], str) or message["tool"] not in names:
        return {"error": "Tool is outside the episode's public bindings"}
    if not isinstance(message["args"], dict):
        return {"error": "Tool arguments must be an object"}
    result = episode.call(
        message["tool"], message["args"], observation_id=message["observation_id"], intent=message["intent"]
    )
    return {"value": public_payload(result)}


def _exchange(process, episode, names, config, deadline, replies, on_start=None):
    os.set_blocking(process.stdin.fileno(), False)
    _send(process.stdin, config, deadline)
    while True:
        try:
            raw = replies.get(timeout=_remaining(deadline))
        except Empty as exc:
            raise _DeadlineError from exc
        if not raw:
            try:
                exit_code = process.wait(timeout=_remaining(deadline))
            except subprocess.TimeoutExpired as exc:
                raise _DeadlineError from exc
            if exit_code != 0:
                return ProgramResult(error="Isolated program exited before a result")
            return ProgramResult(error="Isolated program closed without a result")
        if len(raw) > _MAX_REQUEST:
            raise _ProtocolError("Program request exceeds the transport limit")
        try:
            message = json.loads(raw)
        except (RecursionError, ValueError) as exc:
            raise _ProtocolError("Malformed program request") from exc
        if not isinstance(message, dict):
            raise _ProtocolError("Malformed program request")
        if on_start is not None and message == {"op": "admit"}:
            on_start()
            on_start = None
            _send(process.stdin, {"value": True}, deadline)
            continue
        if on_start is not None and message.get("op") != "result":
            raise _ProtocolError("Expected program admission before tool dispatch")
        if message.get("op") == "result":
            if (
                set(message) != {"op", "stdout", "stderr", "error"}
                or not all(isinstance(message[key], str) for key in ("stdout", "stderr"))
                or message["error"] is not None
                and not isinstance(message["error"], str)
            ):
                raise _ProtocolError("Malformed program result")
            return ProgramResult(message["stdout"], message["stderr"], message["error"])
        _send(process.stdin, _dispatch(episode, names, message), deadline)


def run_program(episode, tools, source, *, entrypoint="script", timeout=30, on_start=None):
    """Execute a script or ``main(ctx)`` without giving the child a runtime object."""
    if not isinstance(source, str) or not source.strip() or len(source.encode()) > _MAX_PROGRAM:
        raise ValueError("Generated program must be nonempty and at most 64 KiB")
    if (
        entrypoint not in {"script", "main"}
        or type(timeout) not in {int, float}
        or not isfinite(timeout)
        or not 0 < timeout <= 120
    ):
        raise ValueError("Invalid generated program entry point or timeout")
    names = frozenset(spec["name"] for spec in tools.specs)
    config = {"program": source, "entrypoint": entrypoint, "tools": sorted(names), "cpu_seconds": ceil(timeout)}
    if on_start is not None:
        config["admission"] = True
    command = _sandbox_command()
    with TemporaryDirectory(prefix="rigo-policy-") as workspace:
        try:
            process = subprocess.Popen(
                command,
                cwd=workspace,
                env={"LANG": "C"},
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError as exc:
            raise ProgramIsolationError("Could not start the isolated program worker") from exc
        with process:
            replies, done = Queue(maxsize=1), Event()
            reader = Thread(target=_read_frames, args=(process.stdout, replies, done), daemon=True)
            reader.start()
            try:
                return _exchange(process, episode, names, config, monotonic() + timeout, replies, on_start)
            except _DeadlineError:
                return ProgramResult(error="Isolated program timed out")
            except _ProtocolError as exc:
                return ProgramResult(error=str(exc))
            finally:
                done.set()
                if process.poll() is None:
                    with suppress(ProcessLookupError):
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except PermissionError:
                            # Darwin can return EPERM for a group during the worker's final exit.
                            # Reap the child, or stop it explicitly if it is still running.
                            try:
                                process.wait(timeout=0.1)
                            except subprocess.TimeoutExpired:
                                process.kill()
                reader.join(timeout=0.2)
