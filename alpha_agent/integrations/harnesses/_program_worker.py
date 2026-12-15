"""Child-only implementation of the generated-program protocol."""

import contextlib
import io
import json
import keyword
import resource
import sys


WIRE_IN = sys.stdin
WIRE_OUT = sys.stdout
MAX_REPLY = 8 << 20
MAX_LOG = 16 << 10


def request(message):
    WIRE_OUT.write(json.dumps(message, allow_nan=False) + "\n")
    WIRE_OUT.flush()
    response = json.loads(WIRE_IN.readline(MAX_REPLY + 1))
    if "error" in response:
        raise RuntimeError(response["error"])
    return response["value"]


class Context:
    def observe(self):
        return request({"op": "observe"})

    def call(self, tool, args=None, *, observation_id=None, intent=None):
        return request(
            {
                "op": "call",
                "tool": tool,
                "args": {} if args is None else args,
                "observation_id": observation_id,
                "intent": intent,
            }
        )


class BoundedText(io.StringIO):
    def write(self, value):
        super().write(value[: max(0, MAX_LOG - self.tell())])
        return len(value)


def tool_function(ctx, name):
    def invoke(**args):
        return ctx.call(name, args)

    return invoke


def main():
    config = json.loads(WIRE_IN.readline(256 << 10))
    cpu_limit = config["cpu_seconds"]
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    if sys.platform.startswith("linux"):
        resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))

    ctx = Context()
    scope = {"__name__": "__robot_program__", "ctx": ctx, "observe": ctx.observe, "call": ctx.call}
    scope.update(
        {
            name: tool_function(ctx, name)
            for name in config["tools"]
            if name.isidentifier() and not name.startswith("_") and not keyword.iskeyword(name) and name not in scope
        }
    )
    stdout, stderr = BoundedText(), BoundedText()
    error = None
    try:
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = compile(config["program"], "<robot-program>", "exec")
            if config.get("admission"):
                request({"op": "admit"})
            exec(code, scope)
            if config["entrypoint"] == "main":
                scope["main"](ctx)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"[:MAX_LOG]
    WIRE_OUT.write(
        json.dumps({"op": "result", "stdout": stdout.getvalue(), "stderr": stderr.getvalue(), "error": error}) + "\n"
    )
    WIRE_OUT.flush()


if __name__ == "__main__":
    main()
