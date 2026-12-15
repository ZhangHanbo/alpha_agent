"""Register reviewed code for one Rigo instance. The host retains control and scoring."""

from alpha_agent_sdk import HarnessConfig, Rigo, RunConfig


class InspectCamera:
    def describe(self):
        return {"vision": False, "tool_calls": False}

    def run_episode(self, episode, model, tools, *, artifact=None, settings=None):
        view = episode.observe()
        camera = next(iter(view["embodiment"]["cameras"]))
        response = episode.call("focus_view", {"camera": camera}, observation_id=view["observation"]["id"])
        episode.finish()
        return {"stop_reason": "policy_stop", "camera_receipt": response["receipt"]["status"]}


if __name__ == "__main__":
    host = Rigo()
    host.registry.register_harness("inspect_camera", InspectCamera(), version="1.0")
    config = RunConfig(harness=HarnessConfig(kind="inspect_camera"))
    print(host.preview(config).components["harness"])
