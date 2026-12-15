"""Run the registered Runtime V2 cross-table relay."""

from .common import ARMS, RELAY_TASK
from .runtime import FrankaRuntime
from .teachers import RelayTeacher, teacher_intent


class RelayBackend(FrankaRuntime):
    """A dual-Franka episode with the ordinary tabletop skills."""

    def reset(self, case):
        from alpha_gym.benchmarks import make_runtime
        from alpha_gym.benchmarks.causal_dual_franka.programs import make_cross_table_task

        self.close()
        seed = case["seed"]
        direction = case.get("direction", case.get("task_id", "left_to_right"))
        if type(seed) is not int or seed < 0 or direction not in {"left_to_right", "right_to_left"}:
            raise ValueError("AlphaGym relay requires a nonnegative seed and a known direction")
        _, env = make_runtime(RELAY_TASK, backend="pybullet", seed=seed, max_episode_steps=self.control_horizon)
        self.env = env
        try:
            self.task = make_cross_table_task(env.scene, direction=direction)
            env.reset(options={"task": self.task})
            self._donor = ARMS[direction == "right_to_left"]
            self.case_identity = {"task": RELAY_TASK, "seed": seed, "direction": direction,
                                  "scene_sha256": env.scene.sha256}
            return self.start(case)
        except BaseException:
            self.close()
            raise

    def score(self):
        success = self.env.task_succeeded(self.task)
        return self._score_outcome(success)

    def oracle_act(self, observation, tools, history):
        physical = [turn for turn in history if (turn.get("call") or {}).get("tool") in self.capabilities]
        call = RelayTeacher(self).act(observation, tools, physical)
        if call and (target := call["args"].get("target")):
            target["pixel"] = [int(value) for value in target["pixel"]]
        return teacher_intent(call, tools, history, physical)
