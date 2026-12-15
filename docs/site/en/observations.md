# Observations and actions

Decide from the same observation you submit. A tool call binds `observation_id` to the selected camera frame, robot state and remaining work. After a call, use `turn.view` or read the latest view.

## Check units before projection

| Quantity | Verify |
| --- | --- |
| Pixel | Camera key, original image dimensions and integer `[x, y]`. Undo any thumbnail scaling. |
| Position | Frame ID, transform timestamp and metres. Optical, base and world frames can differ. |
| Orientation | Rotation vector in radians, quaternion order or rotation columns, as declared by the adapter |
| Gripper | Width in metres versus unitless normalized closure. Verify polarity and limits. |
| Native action | Shape, absolute versus delta, normalization and control frequency |

## Ground one target

Use `project_target` with a camera and a pixel in that image. Inspect the returned position, frame and claim observation ID before a later decision. If the camera moved, obtain new depth and calibration evidence. Never convert a normalized OSC delta to a metric displacement by renaming its fields.

[Inspect the tool catalog](tools.md) · [Study a policy prefix](policy.md)

## Arrays in Franka replay

These values come from the default Cartesian case and its `base_0_rgb` camera. Use the actual frame and ActionSpec for other configurations.

| Field | Type and shape | Interpretation |
| --- | --- | --- |
| `rgb` | uint8 [288, 384, 3] | Row, column, RGB channels in 0–255 |
| `depth` | float32 [288, 384] | Metres. Skip NaN and invalid points |
| `intrinsics` | float64 [3, 3] | Focal lengths and principal point in pixels |
| `camera_to_world` | float64 [4, 4] | Homogeneous transform from camera to world with translation in metres |

SDK snapshots retain NumPy arrays. The recorder writes references such as `{"ndarray":"a0"}` in `trace.json.gz` and array contents in `arrays.npz`. Use `numpy.load(path, allow_pickle=False)`. The classic LIBERO policy returns float32 [10, 7] normalized deltas under a different action contract from Franka metric moves. Reobserve after executing at most five steps.
