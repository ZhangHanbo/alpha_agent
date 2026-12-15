"""Run the dual-Franka scene with a user instruction and no native goal."""

from ...contracts.open_task import OPEN_TABLETOP_TASK, parse_open_case
from .composition import CompositionSkills
from .runtime import FrankaRuntime


class OpenTabletopBackend(FrankaRuntime):
    control_horizon = 7_500
    native_oracle = None
    inject_grasp_miss = None

    def __init__(self, identity):
        super().__init__(identity, skills=CompositionSkills)

    def reset(self, case):
        from alpha_gym.benchmarks.causal_dual_franka import CausalDualFrankaEnv
        from alpha_gym.benchmarks.causal_dual_franka_composition.rollout import composition_sim_config
        from alpha_gym.benchmarks.causal_dual_franka_composition.scene import make_composition_scene

        case = parse_open_case(case)
        self.close()
        scene = make_composition_scene(case["seed"], domain="id")
        self.env = CausalDualFrankaEnv(scene=scene.runtime_scene, config=composition_sim_config())
        try:
            self.env.reset()
            if self.env.supervisor.collision_findings():
                raise RuntimeError("Open tabletop reset reported a native collision")
            self._open_instruction = case["instruction"]
            self._donor = None
            self.case_identity = {
                "task": OPEN_TABLETOP_TASK,
                "scene_id": case["scene_id"],
                "scene_sha256": self.env.scene.sha256,
                "instruction_sha256": case["instruction_sha256"],
            }
            return self.start(case)
        except BaseException:
            self.close()
            raise

    def instruction(self):
        return self._open_instruction

    def score(self):
        return {**self._score_outcome(False), "scored": False}
