"""Container-only entry point for self-contained Python wheels. No host-side plugin imports."""

from base64 import b64decode
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import select
import signal
import sys
from time import monotonic

sys.path.insert(0, str(Path(__file__).parent))
from alpha_agent_sdk import CONTRACT

MAX_FRAME = 8 << 20
MAX_REPLY = 128 << 10


def send(value):
    # Escape JSON control characters but preserve multibyte prompts in UTF-8.
    text = json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    frame = memoryview((text + "\n").encode("utf-8"))
    if len(frame) > MAX_REPLY:
        raise ValueError("Oversized extension reply")
    while frame:
        frame = frame[os.write(sys.stdout.fileno(), frame) :]


def receive():
    line = sys.stdin.buffer.readline(MAX_FRAME + 1)
    if not line:
        raise SystemExit
    if len(line) > MAX_FRAME or not line.endswith(b"\n"):
        raise ValueError("Invalid controller frame")
    return json.loads(line)


def _decide(plugin, request):
    view = request["view"]
    turn = {key: request[key] for key in ("ordinal", "observation_id", "turn_token")}
    if request["op"] != "act" or turn["observation_id"] != view["observation"]["id"]:
        raise ValueError("Unexpected plugin decision request")

    def infer(prompt):
        send({"op": "infer", **turn, "prompt": prompt})
        reply = receive()
        if reply.get("op") != "inference" or any(reply.get(key) != value for key, value in turn.items()):
            raise ValueError("Inference response does not match the requested turn")
        return reply["text"]

    result = plugin.act(view, infer)
    send({"op": "step", **turn, "call": result})


def _run(init):
    code = b64decode(init["wheel"], validate=True)
    if sha256(code).hexdigest() != init["digest"]:
        raise ValueError("Package digest mismatch")
    # Docker assigns each container its own empty, ephemeral /work directory.
    path = Path.cwd() / "plugin.whl"
    with path.open("xb") as stream:
        stream.write(code)
    sys.path.append(str(path))
    name, factory = init["entry"].split(":")
    plugin = getattr(import_module(name), factory)(settings=init["settings"], seed=init["seed"])
    send({"op": "ready", "contract": CONTRACT})
    while True:
        _decide(plugin, receive())


def main():
    init = receive()
    if init["op"] != "init" or init["contract"] != CONTRACT:
        raise ValueError("Incorrect extension contract")
    wall = init["wall_s"]
    if type(wall) not in (int, float) or not 0 < wall <= 900:
        raise ValueError("Invalid worker lifetime")
    deadline = monotonic() + wall
    # Watch the controller pipe independently while the child imports or runs plugin code.
    # The outer container timeout remains a backstop if the connection is lost mid-startup.
    watcher = select.poll()
    watcher.register(sys.stdin, select.POLLHUP | select.POLLERR | getattr(select, "POLLRDHUP", 0))
    child = os.fork()
    if child == 0:
        _run(init)
        return
    while True:
        pid, status = os.waitpid(child, os.WNOHANG)
        if pid:
            raise SystemExit(os.waitstatus_to_exitcode(status))
        remaining = deadline - monotonic()
        if remaining <= 0 or watcher.poll(min(100, max(1, int(remaining * 1000)))):
            os.kill(child, signal.SIGKILL)
            os.waitpid(child, 0)
            raise SystemExit(124 if remaining <= 0 else 0)


if __name__ == "__main__":
    main()
