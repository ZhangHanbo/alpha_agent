"""A plugin factory. Each worker receives an episode-local camera iterator."""

from alpha_agent_sdk import Harness, propose


class Factory(Harness):
    def __init__(self, *, settings, seed):
        self.settings = settings

    def prepare(self, view, infer):
        return iter(view["embodiment"]["cameras"])

    def step(self, view, infer, artifact):
        camera = next(artifact, None)
        return propose("focus_view", camera=camera) if camera is not None else None
