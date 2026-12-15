"""Own an authenticated OpenSSH forward on local and remote loopback."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from math import ceil, isfinite
import re
import socket
from subprocess import DEVNULL, Popen, TimeoutExpired
from time import monotonic, sleep

from ....contracts.model_service import InferenceCancelled, InferenceError, InferenceTimeout


def _port(value: int) -> int:
    if type(value) is not int or not 1 <= value <= 65535:
        raise ValueError("SSH forwarding ports must be from 1 through 65535")
    return value


def _available_port(requested: int | None) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        try:
            listener.bind(("127.0.0.1", _port(requested) if requested is not None else 0))
        except OSError as error:
            raise InferenceError("The local model forwarding port is already in use") from error
        return listener.getsockname()[1]


def _ssh_args(host: str, local: int, remote: int, timeout_s: float) -> list[str]:
    return [
        "ssh",
        "-NT",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "UpdateHostKeys=no",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ControlMaster=no",
        "-o",
        "ControlPath=none",
        "-o",
        "ForkAfterAuthentication=no",
        "-o",
        "ServerAliveInterval=10",
        "-o",
        "ServerAliveCountMax=2",
        "-o",
        f"ConnectTimeout={ceil(timeout_s)}",
        "-L",
        f"127.0.0.1:{local}:127.0.0.1:{remote}",
        host,
    ]


@contextmanager
def open_tunnel(
    host: str,
    local_port: int | None,
    remote_port: int,
    timeout_s: float = 8,
    *,
    cancelled: Callable[[], bool] | None = None,
) -> Iterator[str]:
    if not isinstance(host, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", host):
        raise ValueError("The model SSH host must be a configured host alias")
    if not isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("The model SSH connection timeout must be finite and positive")
    if cancelled is not None and cancelled():
        raise InferenceCancelled("Model tunnel startup cancelled")
    local = _available_port(local_port)
    try:
        process = Popen(
            _ssh_args(host, local, _port(remote_port), timeout_s), stdin=DEVNULL, stdout=DEVNULL, stderr=DEVNULL
        )
    except OSError as error:
        raise InferenceError("Could not open the model SSH tunnel") from error
    try:
        deadline = monotonic() + timeout_s
        while monotonic() < deadline:
            if cancelled is not None and cancelled():
                raise InferenceCancelled("Model tunnel startup cancelled")
            if process.poll() is not None:
                raise InferenceError("Model SSH tunnel exited. Check the host key, SSH login, and forwarding ports.")
            try:
                with socket.create_connection(("127.0.0.1", local), timeout=0.1):
                    break
            except OSError:
                sleep(0.05)
        else:
            raise InferenceTimeout("Model SSH tunnel did not start before its deadline")
        yield f"http://127.0.0.1:{local}"
    finally:
        if process.poll() is None:
            with suppress(ProcessLookupError):
                process.terminate()
            try:
                process.wait(timeout=1)
            except TimeoutExpired:
                with suppress(ProcessLookupError):
                    process.kill()
                process.wait()
