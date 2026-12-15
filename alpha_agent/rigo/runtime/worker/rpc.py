"""Private protocol between matching Rigo host and worker environments."""

from importlib import import_module

from ...core.errors import ContractError


RPC_VERSION = "rigo.rpc/v1"


def load_backend(module, config):
    return import_module(module).build(config)


def unpack(request, *, legacy=False):
    if isinstance(request, tuple):
        if len(request) == 4 and request[0] == RPC_VERSION:
            return request[1:]
        if legacy and len(request) == 3:
            return request
    raise ContractError(f"Worker expected {RPC_VERSION}")
