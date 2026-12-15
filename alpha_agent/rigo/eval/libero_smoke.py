"""A fixed public-pixel policy for the LIBERO-Object smoke case."""

OBJECT_SMOKE_CASE = {
    "id": "object-0-init-0", "split": "development", "suite": "libero_object",
    "task_id": 0, "initial_state_index": 0, "seed": 0,
}
OBJECT_SMOKE_IMAGE_SIZE = 256


def _position(receipt):
    assert receipt["status"] == "ok", receipt
    return receipt["execution"]["evidence"]["position"]


def _move(xy, height):
    return {"tool": "ee_move", "args": {"arm": "arm", "frame": "world", "position": [*xy, height]}}


def _grip(width, predicate):
    return {
        "tool": "gripper_set", "args": {"arm": "arm", "width_m": width},
        "intent": {"decision": "execute", "expectation": [{"predicate": predicate, "args": {"arm": "arm"}}]},
    }


def object_smoke_actions():
    """Yield public calls and consume the corresponding versioned receipts."""
    anchors = []
    # Lid of the instructed can and two opposite rims of the basket in the
    # fixed 256-by-256 reset image. All coordinates are projected from RGB-D.
    for pixel in ([63, 115], [204, 108], [208, 130]):
        result = yield {"tool": "project_target", "args": {"camera": "agentview", "pixel": pixel}}
        anchors.append(_position(result))
    can, far_rim, near_rim = anchors
    basket_xy = [(far + near) / 2 for far, near in zip(far_rim[:2], near_rim[:2], strict=True)]

    for offset in (0.10, -0.025):
        receipt = yield _move(can[:2], can[2] + offset)
        assert receipt["status"] == "ok", receipt
    closed = yield _grip(0.0, "in_contact")
    assert closed["status"] == "ok" and closed["verification"]["verdict"] == "met", closed
    lifted = yield _move(can[:2], can[2] + 0.15)
    assert lifted["status"] == "ok", lifted
    assert 0.04 < lifted["execution"]["evidence"]["gripper_width_m"] < 0.07, lifted

    for offset in (0.17, 0.10):
        receipt = yield _move(basket_xy, can[2] + offset)
        assert receipt["status"] == "ok", receipt
    opened = yield _grip(0.08, "gripper_open")
    assert opened["status"] == "ok" and opened["verification"]["verdict"] == "met", opened
    retreat = yield _move(basket_xy, can[2] + 0.22)
    assert retreat["status"] == "ok", retreat
