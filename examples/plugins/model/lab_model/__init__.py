"""Translate one host inference response into a bounded camera choice."""

from alpha_agent_sdk import Adapter, propose


class Factory(Adapter):
    def __init__(self, *, settings, seed):
        self.requested = False

    def act(self, view, infer):
        self.cameras = view["embodiment"].get("cameras", [])
        if self.requested or not self.cameras:
            return None
        self.requested = True
        return super().act(view, infer)

    def prompt(self, view):
        instruction = view["observation"]["instruction"]
        return (
            f"Task: {instruction}\nChoose the best initial view from {self.cameras!r}. Reply with just one camera name."
        )

    def parse(self, response):
        camera = response.strip()
        if camera not in self.cameras:
            raise ValueError("The model did not choose an available camera")
        return propose("focus_view", camera=camera)
