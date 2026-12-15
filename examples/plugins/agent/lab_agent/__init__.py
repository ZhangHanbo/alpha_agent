"""One text-only decision using the host's camera inventory."""

from alpha_agent_sdk import propose


class Factory:
    def __init__(self, *, settings, seed):
        self.preferred = settings["camera"]
        self.requested = False

    def act(self, view, infer):
        cameras = view["embodiment"].get("cameras", [])
        if self.requested or not cameras:
            return None
        self.requested = True
        camera = self.preferred if self.preferred in cameras else cameras[0]
        return propose("focus_view", camera=camera)
