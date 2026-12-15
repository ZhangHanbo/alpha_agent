"""Display the optional local and worker tracebacks for a CLI failure."""

import sys
import traceback

from ...core.errors import RemoteError


def print_diagnostics(error):
    traceback.print_exception(error)
    if isinstance(error, RemoteError):
        print(error.remote_traceback, file=sys.stderr, end="")
