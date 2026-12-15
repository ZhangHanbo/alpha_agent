"""Check outcome predicates against public sensor evidence."""

from collections.abc import Mapping
from math import acos, dist, hypot, isfinite

from ...core.validate import finite_real, mapping
from ...contracts import ExecutionReport, Predicate, PredicateCheck, PredicateResult, Verification


def _xyz(value):
    if value is None or isinstance(value, str | Mapping):
        return None
    try:
        position = tuple(value)[:3]
    except TypeError:
        return None
    return position if len(position) == 3 and all(finite_real(item) for item in position) else None


def _position(value):
    if isinstance(value, Mapping):
        return value.get("frame", "world"), _xyz(value.get("position", value.get("pose_wxyz")))
    return "world", _xyz(value)


def _orientation(value):
    if isinstance(value, Mapping):
        if "quaternion_wxyz" in value:
            value = value["quaternion_wxyz"]
            offset = 0
        else:
            value = value.get("pose_wxyz")
            offset = 3
    else:
        offset = 3
    try:
        quaternion = tuple(value)[offset:]
    except TypeError:
        return None
    if len(quaternion) != 4 or not all(finite_real(item) for item in quaternion):
        return None
    magnitude = hypot(*quaternion)
    return tuple(item / magnitude for item in quaternion) if isfinite(magnitude) and magnitude > 0 else None


def _matches_position(actual, expected, tolerance):
    frame, observed = _position(actual)
    target_frame, target = _position(expected)
    if observed is None or target is None or frame != target_frame or not finite_real(tolerance) or tolerance <= 0:
        return None, "pose_unavailable_or_frame_mismatch"
    return dist(observed, target) <= tolerance, "measured_position_tolerance"


def _matches_pose(actual, expected, tolerance):
    position_tol = tolerance.get("position_m") if isinstance(tolerance, Mapping) else tolerance
    position, evidence = _matches_position(actual, expected, position_tol)
    if position is not True:
        return position, evidence
    if isinstance(expected, Mapping):
        wants_orientation = "quaternion_wxyz" in expected or "pose_wxyz" in expected
    else:
        wants_orientation = isinstance(expected, list | tuple) and len(expected) != 3
    if not wants_orientation:
        return True, evidence
    observed, goal = _orientation(actual), _orientation(expected)
    angular_tol = tolerance.get("rotation_rad") if isinstance(tolerance, Mapping) else None
    if observed is None or goal is None or not finite_real(angular_tol) or angular_tol <= 0:
        return None, "orientation_unavailable"
    alignment = abs(sum(a * b for a, b in zip(observed, goal, strict=True)))
    return 2 * acos(min(1.0, alignment)) <= angular_tol, "measured_pose_tolerances"


def _check(predicate, result, evidence):
    if result is None:
        return PredicateCheck(predicate, PredicateResult.INCONCLUSIVE, evidence=(evidence,))
    verdict = PredicateResult.MET if result else PredicateResult.VIOLATED
    return PredicateCheck(predicate, verdict, 0.9, (evidence,))


def _boolean(value):
    return value if type(value) is bool else None


def _contact(robot):
    return _boolean(robot.get("bilateral_contact", robot.get("in_contact")))


def _gripper_open(robot):
    value = _boolean(robot.get("gripper_open"))
    if value is not None:
        return value
    width, minimum = robot.get("gripper_width_m"), robot.get("open_width_m")
    if finite_real(width) and finite_real(minimum) and minimum > 0:
        return width >= minimum
    return None


def _gripper_width(robot, args):
    observed = robot.get("gripper_width_m")
    target, tolerance = args["width_m"], args["tol_m"]
    if not all(finite_real(value) for value in (observed, target, tolerance)) or tolerance <= 0:
        return None, "gripper_width_unavailable"
    return abs(observed - target) <= tolerance, "measured_gripper_width"


def _held(robot, ref):
    if not isinstance(ref, str):
        return None, "object_reference_unavailable"
    contact = _contact(robot)
    held = robot.get("held_ref")
    tracked_lift = robot.get("observed_lift_ref")
    if held == ref and _gripper_open(robot) is True:
        return None, "conflicting_grasp_evidence"
    if held == ref and (contact is True or tracked_lift == ref):
        return True, "held_reference_corroborated"
    if held == ref and contact is False:
        return None, "conflicting_grasp_evidence"
    if isinstance(held, str) and held != ref and (contact is True or tracked_lift == held):
        return False, "different_object_held"
    if contact is False and (_gripper_open(robot) is True or ("held_ref" in robot and held is None)):
        return False, "empty_gripper_corroborated"
    return None, "grasp_evidence_incomplete"


def _released(robot):
    contact = _contact(robot)
    held = robot.get("held_ref")
    if isinstance(held, str) and (contact is True or robot.get("observed_lift_ref") == held):
        return False, "payload_still_held"
    if held is None and contact is False and ("held_ref" in robot or _gripper_open(robot) is True):
        return True, "empty_gripper_corroborated"
    return None, "release_evidence_incomplete"


def _base_near(observation, args):
    frame, actual = _position(observation.get("base_pose"))
    goal_frame, target = _position(args["pose"])
    standoff = args["standoff_m"]
    if actual is None or target is None or frame != goal_frame or not finite_real(standoff) or standoff <= 0:
        return None, "base_pose_unavailable_or_frame_mismatch"
    return abs(dist(actual[:2], target[:2]) - standoff) <= 0.07, "measured_base_standoff"


def _placement(obj, args):
    relations = mapping(obj.get("relations"))
    result = _boolean(mapping(relations.get(args["relation"])).get(args["destination_ref"]))
    return result, "observed_placement_relation" if result is not None else "placement_relation_unavailable"


def _mobile_predicate(name, args, observation, obj):
    if name == "base_near":
        return _check(name, *_base_near(observation, args))
    if name == "placement":
        return _check(name, *_placement(obj, args))
    state = mapping(mapping(observation.get("fixtures")).get(args["fixture_ref"])).get("state")
    return _check(name, state == args["state"] if isinstance(state, str) else None, "observed_fixture_state")


def evaluate_predicate(predicate, observation):
    """Evaluate one grounded predicate. Omitted or contradictory evidence stays unknown."""
    if not isinstance(predicate, Predicate):
        predicate = Predicate.from_dict(predicate)
    name, args = predicate.predicate, predicate.args
    observation = mapping(observation)
    if observation.get("stale") or observation.get("settled") is False:
        return _check(name, None, "observation_stale_or_unsettled")
    arm, ref = args.get("arm"), args.get("ref")
    robot = mapping(mapping(observation.get("robot")).get(arm)) if isinstance(arm, str) else {}
    obj = mapping(mapping(observation.get("objects")).get(ref)) if isinstance(ref, str) else {}
    if name == "held":
        return _check(name, *_held(robot, ref))
    if name == "released":
        return _check(name, *_released(robot))
    if name == "ee_at":
        actual = {"frame": robot.get("frame", "world"), "pose_wxyz": robot.get("ee_pose_wxyz")}
        return _check(name, *_matches_pose(actual, args["pose"], args["tol"]))
    if name == "at":
        region = args["region"]
        if isinstance(region, str):
            region = mapping(observation.get("regions")).get(region)
        return _check(name, *_matches_position(obj, region, args["tol_m"]))
    if name == "visible":
        camera = args["camera"]
        visibility = mapping(obj.get("visibility"))
        value = visibility.get(camera) if isinstance(camera, str) else None
        return _check(name, _boolean(value), "public_visibility" if type(value) is bool else "visibility_unavailable")
    if name == "in_contact":
        contact = _contact(robot)
        return _check(name, contact, "measured_contact" if contact is not None else "contact_unavailable")
    if name == "gripper_open":
        opened = _gripper_open(robot)
        return _check(name, opened, "measured_opening" if opened is not None else "opening_unavailable")
    if name == "gripper_at":
        return _check(name, *_gripper_width(robot, args))
    if name == "drawer_at":
        state = mapping(mapping(observation.get("fixtures")).get(args["target"])).get("state")
        return _check(name, state == args["state"] if isinstance(state, str) else None, "drawer_state")
    if name in {"base_near", "placement", "fixture_at"}:
        return _mobile_predicate(name, args, observation, obj)
    if name == "supported":
        supported = _boolean(obj.get("supported"))
        return _check(name, supported, "public_support" if supported is not None else "support_unavailable")
    return _check(name, None, "execution_evidence_required")


def _hypotheses(checks, execution):
    causes = []
    if execution.get("interventions") or execution.get("stop", "completed") not in {"completed", "not_executed"}:
        causes.append("execution")
    for check in checks:
        if check.result == PredicateResult.MET:
            continue
        if check.result == PredicateResult.INCONCLUSIVE:
            causes.append("perception")
        elif check.predicate in {"held", "released", "supported"}:
            causes.extend(("physics", "grounding"))
        elif check.predicate in {"at", "ee_at"}:
            causes.extend(("grounding", "execution"))
        elif check.predicate == "visible":
            causes.extend(("perception", "grounding"))
        else:
            causes.extend(("execution", "precondition"))
    return tuple(dict.fromkeys([*causes, "unknown"]))


def _prefix_check(args, before, after, execution):
    evidence = mapping(execution.get("evidence"))
    after_arm = mapping(mapping(after.get("robot")).get("arm"))
    controls = execution.get("controls")
    if (
        after.get("stale")
        or after.get("settled") is False
        or before.get("id") != args["observation_id"]
        or evidence.get("observation_id") != before.get("id")
        or evidence.get("request_id") != args["request_id"]
        or not evidence.get("episode_id")
        or not evidence.get("skill_call_id")
        or _xyz(after_arm.get("ee_pose_wxyz")) is None
        or not finite_real(after_arm.get("gripper_width_m"))
    ):
        return _check("policy_prefix", None, "unconfirmed_observation_or_request")
    confirmed = (
        type(controls) is int
        and type(args["max_controls"]) is int
        and 0 < controls <= min(5, args["max_controls"])
        and execution.get("stop") == "completed"
        and evidence.get("prediction_controls") == 10
        and evidence.get("executed_controls") == controls
        and type(evidence.get("control_step")) is int
        and evidence.get("control_step_after") == evidence["control_step"] + controls
    )
    return _check("policy_prefix", confirmed, "native_control_count_and_fresh_measurements")


def post_verify(expectation, before, after, execution=None):
    """Classify the claimed outcome without consulting scoring or simulator truth."""
    if not expectation:
        return Verification()
    execution = execution.to_dict() if isinstance(execution, ExecutionReport) else mapping(execution)
    before, after = mapping(before), mapping(after)
    same_revision = before.get("id") is not None and before.get("id") == after.get("id")
    if same_revision or not after.get("id"):
        after = {**after, "stale": True}
    checks = []
    for predicate in expectation:
        try:
            if isinstance(predicate, Mapping):
                predicate = Predicate.from_dict(predicate)
            if isinstance(predicate, Predicate) and predicate.predicate == "policy_prefix":
                checks.append(_prefix_check(predicate.args, before, after, execution))
            else:
                checks.append(evaluate_predicate(predicate, after))
        except Exception:
            name = predicate.predicate if isinstance(predicate, Predicate) else "unknown"
            checks.append(_check(name, None, "predicate_check_unavailable"))
    if any(check.result == PredicateResult.VIOLATED for check in checks):
        verdict = PredicateResult.VIOLATED
    elif all(check.result == PredicateResult.MET for check in checks):
        verdict = PredicateResult.MET
    else:
        verdict = PredicateResult.INCONCLUSIVE
    return Verification(
        verdict, tuple(checks), () if verdict == PredicateResult.MET else _hypotheses(checks, execution)
    )
