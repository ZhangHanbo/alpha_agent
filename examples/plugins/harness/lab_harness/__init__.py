"""Prepare a camera tour once and advance only after a successful receipt."""

from alpha_agent_sdk import Harness, propose


class Factory(Harness):
    def __init__(self, *, settings, seed):
        self.limit = settings["max_views"]
        if not 1 <= self.limit <= 8:
            raise ValueError("Choose a view limit between 1 and 8")

    def prepare(self, view, infer):
        return iter(view["embodiment"].get("cameras", [])[: self.limit])

    def step(self, view, infer, artifact):
        receipt = view.get("last_receipt")
        if receipt is not None and receipt["status"] != "ok":
            return None
        camera = next(artifact, None)
        return propose("focus_view", camera=camera) if camera else None
