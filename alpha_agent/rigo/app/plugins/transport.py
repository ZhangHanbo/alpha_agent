"""A bounded JSON channel to a Linux worker. Plugin code never runs in the controller interpreter."""

from base64 import b64encode
from contextlib import contextmanager, suppress
import json
import os
from pathlib import Path
import re
from select import select
import signal
import subprocess
import sys
from time import monotonic

from ...contracts.plugins import CONTRACT, MAX_FRAME, MAX_REPLY


def sandbox_command():
    image = os.environ.get("RIGO_PLUGIN_IMAGE", "")
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Use a Linux plugin worker. Configure plugin_worker.ssh_host on macOS")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise RuntimeError("Set RIGO_PLUGIN_IMAGE on the worker to the approved local image ID (sha256:...)")
    return [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "--runtime=runsc",
        "--network=none",
        "--read-only",
        "--user=65534:65534",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        # Docker counts runsc's own threads here. Limit sandbox processes separately.
        "--pids-limit=128",
        "--ulimit=nproc=24:24",
        "--memory=256m",
        "--memory-swap=256m",
        "--cpus=1",
        "--ulimit=nofile=64:64",
        "--tmpfs=/work:rw,noexec,nosuid,nodev,size=24m,mode=1777",
        "--log-driver=none",
        "-i",
        "--entrypoint=/usr/bin/timeout",
        image,
        "-k",
        "2",
        "900",
        "/usr/local/bin/python",
        "-I",
        "-S",
        "-B",
        "-u",
        "/opt/rigo/worker.py",
    ]


def command(worker):
    if worker.ssh_host:
        config = []
        if worker.ssh_config:
            path = Path(worker.ssh_config).expanduser().resolve()
            if not path.is_file():
                raise ValueError("Missing SSH configuration file for the plugin worker")
            config = ["-F", str(path)]
        return [
            "ssh",
            *config,
            # Avoid reusing a control connection with different authentication or forwarding.
            "-S",
            "none",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "ForwardAgent=no",
            "-o",
            "ClearAllForwardings=yes",
            "-o",
            "ConnectTimeout=8",
            "--",
            worker.ssh_host,
            "rigo",
            "plugin-worker",
        ]
    return sandbox_command()


def _wait(read, write, deadline, check):
    while True:
        check()
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("Extension exceeded its response deadline")
        readers, writers, _ = select(read, write, [], min(0.1, remaining))
        if readers or writers:
            return


def _unique_fields(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Duplicate fields in extension reply")
    return value


class Channel:
    def __init__(self, process, check):
        self.source, self.sink = process.stdout, process.stdin
        self.check = check
        os.set_blocking(self.source.fileno(), False)
        os.set_blocking(self.sink.fileno(), False)
        self.buffer = bytearray()

    def send(self, message, deadline):
        data = memoryview((json.dumps(message, allow_nan=False, separators=(",", ":")) + "\n").encode())
        if len(data) > MAX_FRAME:
            raise ValueError("Extension input exceeds its transport limit")
        while data:
            _wait([], [self.sink], deadline, self.check)
            data = data[os.write(self.sink.fileno(), data) :]

    def receive(self, deadline):
        self.check()
        if monotonic() >= deadline:
            raise TimeoutError("Extension exceeded its response deadline")
        while b"\n" not in self.buffer:
            _wait([self.source], [], deadline, self.check)
            chunk = os.read(self.source.fileno(), MAX_REPLY + 1 - len(self.buffer))
            if not chunk:
                raise RuntimeError("Extension worker disconnected. Check SSH, the pinned image and the runsc runtime")
            self.buffer.extend(chunk)
            if len(self.buffer) > MAX_REPLY:
                raise ValueError("Oversized extension reply")
        raw, _, self.buffer = self.buffer.partition(b"\n")
        try:
            value = json.loads(raw, object_pairs_hook=_unique_fields)
            json.dumps(value, allow_nan=False)
        except (RecursionError, ValueError) as exc:
            raise ValueError("Malformed extension reply") from exc
        if not isinstance(value, dict):
            raise ValueError("Expected an extension message object")
        return value


def _close(process):
    # Closing the write side lets the sandbox supervisor interrupt even a busy child.
    with suppress(OSError):
        process.stdin.close()
    try:
        process.wait(timeout=0.5)
    except subprocess.TimeoutExpired:
        # SSH and Docker can each launch helper processes in this dedicated session.
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=2)


@contextmanager
def connect(package, worker, options, seed, check, deadline, *, wall_s=900):
    check()
    with subprocess.Popen(
        command(worker),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=0,
        start_new_session=True,
    ) as process:
        try:
            pipe = Channel(process, check)
            pipe.send(
                {
                    "op": "init",
                    "contract": CONTRACT,
                    "entry": package.entry,
                    "digest": package.digest,
                    "wheel": b64encode(package.content()).decode("ascii"),
                    "settings": options,
                    "seed": seed,
                    "wall_s": min(wall_s, 900),
                },
                deadline,
            )
            if pipe.receive(deadline) != {"op": "ready", "contract": CONTRACT}:
                raise ValueError("Extension handshake failed")
            yield pipe
        finally:
            _close(process)
