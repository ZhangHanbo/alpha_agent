"""Task packages are declarative. The host reads only rigo.json."""


def Factory(*, settings, seed):
    raise RuntimeError("A task package must never be instantiated")
