"""Execute a frozen AlphaGym program with a task-specific skill strategy."""

import math

import numpy as np

from .common import COMPOSITION_TASK, ToolFailure
from .runtime import FrankaRuntime
from .skills import FrankaSkills
from .teachers import CompositionTeacher


class CompositionSkills(FrankaSkills):
    """Adapt the shared Franka skills for multi-object placements."""

    def grasp(self, arm, args):
        if self.runtime._donor is None:
            self.runtime._donor = arm
        return super().grasp(arm, args)

    def carry(self, arm, position, orientation, *, rate=0.30):
        try:
            super().carry(arm, position, orientation, rate=rate)
        except ToolFailure as error:
            if str(error) != "tracking_timeout":
                raise
            # A different wrist yaw is admissible for tabletop transport if
            # the waypoint, approach direction, and physical grasp still hold.
            pose = self.runtime.pose(arm)
            if np.linalg.norm(pose[:3] - position) > 0.012 or arm not in self.runtime._held:
                raise
            rotations = [
                self.env.world.p.getMatrixFromQuaternion(np.roll(quaternion, -1))
                for quaternion in (pose[3:], orientation)
            ]
            approach = [np.asarray(matrix).reshape(3, 3)[:, 2] for matrix in rotations]
            if approach[0] @ approach[1] < math.cos(0.25) or not self.bilateral_contact(
                arm, self.runtime._held[arm]["contact"]
            ):
                raise

    def clear_after_place(self, arm, position, orientation):
        # The gripper is open and clear above the object. The supervisor still
        # checks the complete path, while only lateral displacement is required.
        self.move(arm, position, orientation, 0.08, fixed=True, angle=math.pi)


class CompositionBackend(FrankaRuntime):
    """Bind a program reset, native score, and privileged teacher."""

    control_horizon = 20_000

    def __init__(self, identity, *, make_episode, low_level_contact, relay_guidance):
        super().__init__(identity, low_level_contact=low_level_contact, relay_guidance=False, skills=CompositionSkills)
        self._make_episode = make_episode

    def reset(self, case):
        self.close()
        if case.get("protocol_id") or case.get("partition", case.get("split")) in {"final", "eval"}:
            raise ValueError("The privileged composition teacher cannot run the independent evaluation")
        episode = self._make_episode(case["task_id"], replica_index=case.get("replica_index", 0))
        self._episode = episode
        self.env = episode.env
        try:
            if case.get("partition", case.get("split")) == "train" and episode.plan.split != "train":
                raise ValueError("Training requires a native training program")
            self.task = episode.targets[0]
            self._donor = None
            self._teacher = CompositionTeacher(self, episode.targets)
            self.case_identity = {
                "task": COMPOSITION_TASK,
                **episode.plan.identity_dict(),
                "scene_sha256": self.env.scene.sha256,
            }
            return self.start(case)
        except BaseException:
            self.close()
            raise

    def observe(self):
        return {**super().observe(), "instruction": self._episode.plan.task_name_en}

    def score(self):
        return self._score_outcome(self._episode.score().success)

    def evaluator_truth(self):
        score = self._episode.score()
        return {
            "program": self._episode.plan.identity_dict(),
            "program_plan": self._episode.plan.program.to_dict(),
            "objectives": [
                {"object": task.object_name, "region": task.target_id, "position_m": task.target_position.tolist()}
                for task in self._episode.targets
            ],
            "placements_met": score.target_results,
            "max_unrequested_displacement_m": score.max_unrequested_displacement_m,
        }

    def oracle_act(self, observation, tools, history):
        return self._teacher.act(observation, tools, history)
