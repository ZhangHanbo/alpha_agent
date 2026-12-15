"""Evidence contract for the mobile household tool profile."""

from ..contracts import Predicate
from ..core.validate import finite_real, mapping, real_coordinates


_FIXTURE_STATES = {"open", "closed", "pressed"}
_RELATIONS = {"on", "in", "next_to"}
_OPERATION_STATE = {"open": "open", "close": "closed", "press": "pressed"}


def mobile_expectation(name, native, observation):
    target = native["target"]
    if name == "navigate":
        pose = {"position": target["position"], "frame": target["frame"]}
        return (Predicate("base_near", {"pose": pose, "standoff_m": native["standoff_m"]}),)
    if name == "place_at":
        arm = native["arm"]
        held = mapping(mapping(observation.get("robot")).get(arm)).get("held_ref")
        placement = {"ref": held, "destination_ref": target["ref"], "relation": native["relation"]}
        return Predicate("released", {"arm": arm}), Predicate("placement", placement)
    return (Predicate("fixture_at", {"fixture_ref": target["ref"], "state": _OPERATION_STATE[native["operation"]]}),)


def placement_precondition(arm, observation):
    robot = mapping(mapping(observation.get("robot")).get(arm))
    return Predicate("held", {"arm": arm, "ref": robot.get("held_ref")})


def public_mobile_evidence(raw):
    """Copy only declared measured facts, without internal IDs or evaluator labels."""
    evidence = {}
    base = mapping(raw.get("base_pose"))
    position = real_coordinates(base.get("position"), 3)
    frame = base.get("frame")
    if position is not None and isinstance(frame, str) and frame in ("world", "base"):
        evidence["base_pose"] = {"position": list(position), "frame": frame}
        if finite_real(yaw := base.get("yaw_rad")):
            evidence["base_pose"]["yaw_rad"] = float(yaw)
    fixtures = {}
    for reference, value in mapping(raw.get("fixtures")).items():
        state = mapping(value).get("state")
        if isinstance(reference, str) and isinstance(state, str) and state in _FIXTURE_STATES:
            fixtures[reference] = {"state": state}
    if fixtures:
        evidence["fixtures"] = fixtures
    objects = {}
    for reference, value in mapping(raw.get("objects")).items():
        relations = {
            relation: {
                target: result
                for target, result in mapping(destinations).items()
                if isinstance(target, str) and type(result) is bool
            }
            for relation, destinations in mapping(mapping(value).get("relations")).items()
            if relation in _RELATIONS
        }
        if isinstance(reference, str) and any(relations.values()):
            objects[reference] = {"relations": relations}
    if objects:
        evidence["objects"] = objects
    return evidence
