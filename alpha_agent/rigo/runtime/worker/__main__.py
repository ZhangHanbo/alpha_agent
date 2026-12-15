"""Invoke the backend host in a separately provisioned Python environment."""

import sys

from .host import WorkerHost


WorkerHost(sys.argv[2], *map(int, sys.argv[3:])).serve(int(sys.argv[1]))
