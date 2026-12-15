"""Use evaluator scene data to choose ordinary, verified tool calls."""

import numpy as np

from .common import OVERHEAD, SAFE_POSITION, project_pixel, unproject_pixels, region


class RelayTeacher:
    """Choose commands with oracle state. Every call uses the public tool schema."""

    def __init__(self, adapter):
        self.adapter = adapter

    def act(self, observation, tools, history):
        required = {"ee_move", "grasp", "place"}
        if not required <= {tool["name"] for tool in tools}:
            raise ValueError("The relay teacher requires ee_move, grasp, and place")
        donor = self.adapter._donor
        receiver = "right" if donor == "left" else "left"
        stages = (
            ("ee_move", receiver),
            ("grasp", donor),
            ("place", donor),
            ("ee_move", donor),
            ("grasp", receiver),
            ("place", receiver),
        )
        stage = sum(row["receipt"]["status"] == "ok" for row in history)
        if stage >= len(stages):
            return None
        attempts = 0
        for row in reversed(history):
            if row["receipt"]["status"] == "ok":
                break
            attempts += 1
        if attempts >= 3:
            return None
        tool, arm = stages[stage]
        args = {"arm": arm}
        if tool == "ee_move":
            args["position"] = [-0.46 if arm == "left" else 0.46, -0.04, 0.39]
        else:
            if tool == "grasp":
                point = self.adapter.env.entity_state(self.adapter.task.object_name).pose_wxyz[:3].copy()
                point[2] += self.adapter.env.scene.half_extents_m[self.adapter.task.physical_object_id]
            elif stage == 2:
                point = [0.0, -0.08, 0.0]
            else:
                point = [*self.adapter.task.target_position[:2], 0.0]
            camera = observation["cameras"][OVERHEAD]
            pixel = np.rint(project_pixel(camera, point)).astype(int).tolist()
            pixel = visible_target_pixel(self.adapter, camera, point, pixel, grasp=tool == "grasp")
            args["target"] = {"camera": OVERHEAD, "pixel": pixel}
        return {"id": f"turn-{len(history)}", "tool": tool, "args": args}


def visible_target_pixel(runtime, camera, point, pixel, *, grasp):
    u, v = pixel
    height, width = camera["depth"].shape
    rows, cols = region(camera, pixel, radius=7)
    if not len(rows):
        return pixel
    positions = unproject_pixels(camera, rows, cols)
    distance = np.linalg.norm(positions - point, axis=1)
    if grasp:
        color = runtime.env.scene.colors[runtime.task.physical_object_id]
        samples = camera["rgb"][rows, cols].astype(np.int16)
        contrast = samples[:, color] - np.max(np.delete(samples, color, axis=1), axis=1)
        distance[contrast < 25] = np.inf
    else:
        distance[np.abs(positions[:, 2] - point[2]) > 0.020] = np.inf
        if 0 <= v < height and 0 <= u < width:
            current = (cols == u) & (rows == v)
            if distance[current][0] < 0.013:
                return pixel
    index = np.argmin(distance)
    return [int(cols[index]), int(rows[index])] if distance[index] < 0.035 else pixel


def teacher_intent(call, tools, history, physical):
    if call is None:
        return None
    last = physical[-1]["receipt"] if physical else {}
    if last.get("status") in {"failed", "rejected", "aborted"}:
        reason = last.get("reason", last.get("stop"))
        causes = {"grasp_not_verified": "physics grounding", "target_disagrees_with_depth": "perception grounding"}
        hypothesis = f"hypothesis: {causes.get(reason, 'execution')}"
        if history[-1] is physical[-1] and any(tool["name"] == "focus_view" for tool in tools):
            return {
                "id": f"turn-{len(history)}",
                "tool": "focus_view",
                "args": {"camera": OVERHEAD},
                "intent": {"decision": "gather", "note": hypothesis},
            }
        intent = {"decision": "recover", "note": hypothesis}
    else:
        intent = {"decision": "execute"}
    arm = call["args"]["arm"]
    if call["tool"] == "ee_move":
        predicate = {"predicate": "ee_at", "args": {"arm": arm, "pose": call["args"]["position"], "tol": 0.02}}
    else:
        predicate = {"predicate": "in_contact" if call["tool"] == "grasp" else "released", "args": {"arm": arm}}
    return {**call, "id": f"turn-{len(history)}", "intent": {**intent, "expectation": [predicate]}}


class CompositionTeacher:
    """Follow the frozen program using direct placements and tabletop relays."""

    def __init__(self, runtime, targets):
        self.runtime = runtime
        self.steps = self._steps(targets)

    def _steps(self, targets):
        steps = []
        for task in targets:
            x = self.runtime.env.entity_state(task.object_name).pose_wxyz[0]
            donor = "left" if x <= 0.0 else "right"
            receiver = "right" if donor == "left" else "left"
            placement = [*task.target_position[:2], 0.0]
            steps.extend(((task, "ee_move", receiver, SAFE_POSITION[receiver]), (task, "grasp", donor, None)))
            if (donor == "left" and task.target_id == 2) or (donor == "right" and task.target_id == 0):
                steps.extend(
                    (
                        (task, "place", donor, [0.0, -0.08, 0.0]),
                        (task, "ee_move", donor, SAFE_POSITION[donor]),
                        (task, "grasp", receiver, None),
                    )
                )
                donor = receiver
            steps.append((task, "place", donor, placement))
        return steps

    def act(self, observation, tools, history):
        physical = [turn for turn in history if (turn.get("call") or {}).get("tool") in self.runtime.capabilities]
        completed = sum(turn["receipt"]["status"] == "ok" for turn in physical)
        if completed >= len(self.steps) or (
            len(physical) >= 3 and all(turn["receipt"]["status"] != "ok" for turn in physical[-3:])
        ):
            return None
        task, tool, arm, point = self.steps[completed]
        if self.runtime.task is not task:
            self.runtime.task = task
            self.runtime.env.begin_segment(task)
        args = {"arm": arm}
        if tool == "ee_move":
            args["position"] = point
        else:
            if tool == "grasp":
                point = self.runtime.env.entity_state(task.object_name).pose_wxyz[:3].copy()
                point[2] += self.runtime.env.scene.half_extents_m[task.physical_object_id]
            camera = observation["cameras"][OVERHEAD]
            pixel = np.rint(project_pixel(camera, point)).astype(int)
            pixel = visible_target_pixel(self.runtime, camera, point, pixel, grasp=tool == "grasp")
            args["target"] = {"camera": OVERHEAD, "pixel": [int(value) for value in pixel]}
        return teacher_intent({"tool": tool, "args": args}, tools, history, physical)
