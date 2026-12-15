"""Build bilingual tool pages directly from Rigo's versioned registry."""

from dataclasses import dataclass
import json
from pathlib import Path

from jsonschema import Draft202012Validator

from alpha_agent.rigo.interfaces.sdk.registry import catalog


@dataclass(frozen=True)
class Guide:
    zh: str
    example: dict
    geometry: tuple[str, str]
    needs: tuple[str, str]
    check: tuple[str, str]


_REF = ("A target reference or aligned camera pixel", "目标引用或对齐图像中的像素")
_PUSH = ("Unit direction and travel in m", "单位方向向量和以米为单位的行程")
_HOLD = [0.0] * 6 + [0.08]


def _handle(operation):
    opened = operation == "open"
    return Guide(
        ("拉开" if opened else "关闭") + "已定位的把手。方向与距离由任务指定。",
        dict(arm="right", target="handle-1", direction=[-1 if opened else 1, 0, 0], distance_m=0.04),
        _PUSH,
        (
            "A fresh handle reference and the direction frame documented by the backend",
            "当前把手引用和后端指定的方向坐标系",
        ),
        (
            "Measure the new joint position or opening against the goal. Refresh the reference if visibility changed.",
            "按目标检查关节位置或开合程度。若视野发生变化，重新获取把手引用。",
        ),
    )


_GUIDES = {
    "hive_pi05_libero": Guide(
        "调用 HIVE 的 LIBERO 策略，执行受限动作前缀。",
        dict(subgoal="Reach the bowl", max_controls=5),
        ("Normalized 7D world action", "世界坐标系归一化七维动作"),
        ("Pinned HIVE service for Classic LIBERO", "已固定身份的 Classic LIBERO 推理服务"),
        ("Check executed prefix and refresh the observation.", "核对实际执行长度并刷新观测。"),
    ),
    "hive_franka": Guide(
        "在原生 Franka 评测中按步返回策略动作。",
        {},
        ("Joint space, radians and metres", "关节空间，弧度及米"),
        ("Pinned HIVE step service", "已固定身份的 HIVE 单步服务"),
        ("Check the evaluator journal.", "核对原生评测记录。"),
    ),
    "focus_view": Guide(
        "优先展示指定相机的画面。",
        dict(camera="base_0_rgb"),
        ("Camera name only", "相机名称，无物理单位"),
        ("A camera in the current observation", "当前观测中的可用相机"),
        ("Confirm the selected camera is visible in the returned view.", "核对返回视图中的首选相机。"),
    ),
    "project_target": Guide(
        "用对齐的深度图将像素或分割掩码投影为三维目标。",
        dict(camera="base_0_rgb", pixel=[144, 100]),
        ("Image [x, y] in pixels. Read the output frame from the claim.", "图像像素 [x, y]，输出坐标系见声明。"),
        ("Aligned metric depth and calibration for the same frame", "同一帧的米制深度图与相机标定"),
        (
            "Check the grounded_target claim, observation ID, position and frame before using its target.",
            "使用目标前核对 grounded_target 声明、观测 ID、位置与坐标系。",
        ),
    ),
    "segment": Guide(
        "通过文本或归一化边界框分割当前图像中的物体。",
        dict(camera="base_0_rgb", prompt="green block"),
        ("Normalized [center x, center y, width, height] in the image", "图像内归一化的 [中心 x, 中心 y, 宽, 高]"),
        ("An active camera and the configured segmentation provider", "当前相机图像和已配置的分割服务"),
        (
            "Inspect the mask claim and box in the same observation before projection.",
            "投影前检查同一观测中的 mask 声明及其边界框。",
        ),
    ),
    "ee_move": Guide(
        "将一个末端执行器移动到给定位置，可选旋转向量。",
        dict(arm="left", position=[0, 0, 0.01], mode="delta", frame="world"),
        (
            "Position in m and rotation vector in rad. world or base.",
            "位置以米计，旋转向量以弧度计。支持世界或基座坐标系。",
        ),
        ("A supported arm and a reachable target inside the current workspace", "受支持的机械臂及工作空间内可达的目标"),
        ("Compare measured pose and target in the same frame.", "在同一坐标系内比较实测位姿与目标。"),
    ),
    "gripper_set": Guide(
        "设置夹爪开口宽度。",
        dict(arm="right", width_m=0.04),
        ("Jaw opening in m", "夹爪开口宽度，以米计"),
        ("A gripper whose calibrated range includes the requested width", "夹爪标定范围必须覆盖指定宽度"),
        (
            "Compare measured width with the request. Check a separate held predicate for grasp success.",
            "检查实测开口宽度。抓取成功还需验证 held 条件。",
        ),
    ),
    "base_move": Guide(
        "以当前底盘朝向为基准平移和转向。",
        dict(forward_m=0.05, lateral_m=0, yaw_rad=0),
        ("Base-relative translation in m and yaw in rad", "基座相对位移以米计，偏航角以弧度计"),
        ("A mobile base with a permitted route", "支持移动的底盘和可通行路径"),
        ("Check displacement and heading against the prior base pose.", "对照初始底盘位姿检查位移和朝向。"),
    ),
    "torso_move": Guide(
        "沿躯干升降轴移动给定距离。",
        dict(delta_m=0.01),
        ("Torso-axis displacement in m", "躯干轴相对位移，以米计"),
        ("An enabled torso joint with remaining travel", "允许升降且剩余行程充足的躯干关节"),
        ("Check the measured change in torso height.", "检查躯干高度的实测变化。"),
    ),
    "turn_head": Guide(
        "相对当前头部朝向调节偏航和俯仰角。",
        dict(yaw_rad=0.1, pitch_rad=-0.05),
        ("Relative head angles in rad", "头部相对角度，以弧度计"),
        ("A movable head with yaw and pitch controls", "支持偏航和俯仰控制的头部"),
        ("Compare head joint readings and inspect the new camera view.", "检查头部关节读数和新视角。"),
    ),
    "grasp": Guide(
        "接近、抓取并抬起已观测的目标。",
        dict(arm="left", target="block-1"),
        _REF,
        ("A free gripper and a grounded, reachable object", "空闲夹爪和已定位且可达的物体"),
        ("Verify that the intended object moves with the gripper after lifting.", "抬起后验证目标物体是否随夹爪移动。"),
    ),
    "place": Guide(
        "将手中的物体放在已观测的表面上。",
        dict(arm="left", target="surface-1"),
        _REF,
        ("A held object and a suitable destination surface", "已夹持的物体与可放置的目标表面"),
        (
            "Check release and independently verify support at the requested surface.",
            "检查是否松开物体，再独立核实目标表面是否支撑该物体。",
        ),
    ),
    "push": Guide(
        "沿指定的世界坐标方向推动目标物体。",
        dict(arm="left", target="block-1", direction=[1, 0, 0], distance_m=0.03),
        ("World direction and distance in m", "世界坐标系方向向量和以米为单位的距离"),
        ("A reachable contact point and a clear path", "可达的接触点和无阻挡的路径"),
        ("Measure object displacement along the requested direction.", "检查物体沿指定方向的实测位移。"),
    ),
    "open": _handle("open"),
    "close": _handle("close"),
    "navigate": Guide(
        "移动到地标附近的工作位置。",
        dict(landmark_ref="landmark-1", standoff_m=0.5),
        ("Stand-off in m from the referenced landmark", "相对地标的停靠距离，以米计"),
        ("A fresh landmark from project_target and navigation capability", "project_target 返回的新地标和导航能力"),
        ("Check final distance to the landmark and the working view.", "检查到达位置与地标的间距及操作视角。"),
    ),
    "place_at": Guide(
        "按指定空间关系，将携带的物体放在目标上、内或旁边。",
        dict(arm="right", destination_ref="tray-1", relation="on"),
        ("Destination reference with relation on, in or next_to", "目标引用及 on、in 或 next_to 空间关系"),
        ("A carried object and fresh destination from project_target", "携带中的物体和 project_target 返回的新目标"),
        ("Verify both release and the requested spatial relationship.", "分别验证松开物体和指定的空间关系。"),
    ),
    "actuate": Guide(
        "沿目标坐标系的方向开合滑轨、铰链或按下按钮。",
        dict(
            arm="right",
            fixture_ref="button-1",
            operation="press",
            mechanism="button",
            direction=[0, 0, -1],
            distance_m=0.01,
        ),
        ("Direction in the target frame and travel in m", "目标坐标系方向和以米为单位的行程"),
        ("A fresh fixture reference and compatible mechanism", "当前装置引用和匹配的机构类型"),
        ("Check the measured fixture state after contact.", "检查接触后装置的实测状态。"),
    ),
    "native_step": Guide(
        "按环境的原生动作规范执行一个受限控制步。",
        dict(action=_HOLD * 2),
        ("ActionSpec defines component units and frame.", "各分量的单位和坐标系由 ActionSpec 定义。"),
        (
            "Match the environment ActionSpec. This example uses dual-Franka Cartesian hold.",
            "必须匹配环境 ActionSpec。本例使用双 Franka 的笛卡尔保持动作。",
        ),
        (
            "Check the native tick counter and terminal flags before another step.",
            "下一步前检查原生控制计数和终止标记。",
        ),
    ),
    "plan_task": Guide(
        "返回候选符号规划，不执行计划。",
        {},
        ("Symbolic plan, no units or frame", "符号计划，无物理单位和坐标系"),
        ("A task planner and a supported symbolic problem", "任务规划器及受支持的符号问题"),
        (
            "Inspect candidate predicates and recheck preconditions before execution.",
            "审阅候选计划中的谓词，并在执行前重新检查前置条件。",
        ),
    ),
    "plan_motion": Guide(
        "生成经碰撞检查的接近路径，不执行动作。",
        dict(arm="left", position=[0.35, 0, 0.9]),
        (
            "Confirm the planner's position and rotation units and frame.",
            "核对规划器所要求的位置与旋转单位及参考坐标系。",
        ),
        ("A configured motion planner and current geometry", "已配置的运动规划器及当前场景几何"),
        (
            "Check path feasibility against the current scene before requesting motion.",
            "请求运动前，结合当前场景核对路径可行性。",
        ),
    ),
    "vla_act": Guide(
        "使用冻结的学习策略处理一个局部子目标，并限制执行步数。",
        dict(subgoal="Move toward the block", max_controls=5),
        (
            "Policy-specific. Classic LIBERO uses normalized world OSC delta-7 at 20 Hz.",
            "由策略约定。Classic LIBERO 使用世界坐标系下 20 Hz 的归一化 OSC 七维增量。",
        ),
        (
            "A pinned policy, compatible camera and state inputs, and an active execution lease",
            "固定身份的策略、兼容的相机与状态输入，以及有效的执行租约",
        ),
        (
            "Compare predicted and executed controls. Reobserve after the prefix and check the object relation.",
            "比较预测与执行步数。执行前缀后重新观测，并验证物体关系。",
        ),
    ),
}


def _json(value):
    return json.dumps(value, ensure_ascii=False, indent=2)


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def _index(entries, language):
    zh = language == "zh"
    title = "工具规范" if zh else "Tool schemas"
    intro = (
        "以下是注册的标准工具。当前会话公开的工具和参数由具体环境、能力配置和绑定决定。"
        if zh
        else "These are canonical tools. The environment, profile and bindings determine which calls each episode exposes."
    )
    headings = "名称 | 分组 | 影响 | 用途" if zh else "Name | Group | Effect | Purpose"
    rows = [f"# {title}", "", intro, "", f"| {headings} |", "| --- | --- | --- | --- |"]
    for item in entries:
        name = item["name"]
        detail = item["description_zh" if zh else "description"]
        rows.append(f"| [`{name}`](tools/{name}.md) | `{item['group']}` | `{item['effect']}` | {detail} |")
    return "\n".join(rows)


def _page(item, language):
    zh = language == "zh"

    def tr(en, cn):
        return cn if zh else en

    name = item["name"]
    guide = _GUIDES[name]
    parameters = item["parameters"]
    required = parameters["required"]
    yes, no = tr("Yes", "是"), tr("No", "否")
    provider = item["provider"] or tr("Session binding", "会话绑定")
    predicates = ", ".join(item["postconditions"]) or tr("Backend-dependent", "取决于后端")
    if name == "vla_act":
        budget = tr(
            "max_controls and host limits. Classic LIBERO executes at most five controls per request.",
            "受 max_controls 和主机预算限制。Classic LIBERO 单次最多执行五个控制步。",
        )
    elif item["effect"] == "none":
        budget = tr("One call and elapsed time, no native motion.", "消耗一次调用及实际用时，不请求原生运动。")
    else:
        budget = tr(
            "One call. Respect remaining controls, per-call limits, wall time and risk bounds.",
            "消耗一次调用。须遵守剩余步数、单次步数、时长及风险上限。",
        )
    rows = [
        f"# `{name}`",
        "",
        item["description_zh" if zh else "description"],
        "",
        f"[{tr('Tool schemas', '工具规范')}](../tools.md) · Integration · v{item['version']} · `{item['group']}`",
        "",
        f"## {tr('Parameters', '参数')}",
        "",
        tr("| Field | Required | JSON constraint |", "| 字段 | 必填 | JSON 约束 |"),
        "| --- | --- | --- |",
    ]
    for key, schema in parameters["properties"].items():
        constraint = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
        rows.append(f"| `{key}` | {yes if key in required else no} | `{constraint}` |")
    if not parameters["properties"]:
        rows.append(tr("| None | No | Empty object |", "| 无 | 否 | 空对象 |"))
    if "oneOf" in parameters:
        rows.extend(
            ["", tr("Specify exactly one of `pixel` or `mask_id`.", "`pixel` 和 `mask_id` 必须且只能提供一项。")]
        )
    if "anyOf" in parameters:
        rows.extend(["", tr("Provide `prompt` or `box`, or both.", "`prompt` 和 `box` 至少提供一项。")])
    rows.extend(
        [
            "",
            f"## {tr('Units and coordinate frame', '单位与坐标系')}",
            "",
            guide.geometry[zh],
            "",
            f"## {tr('Dependencies, permissions and budget', '依赖、权限与预算')}",
            "",
            f"- {tr('Provider', '提供方')} · `{provider}`",
            f"- {tr('Requires', '依赖')} · {guide.needs[zh]}",
            f"- {tr('Permissions', '权限')} · `{item['effect']}`. "
            + tr(
                "Use a tool exposed in the active view. The host checks the mode and any required approval.",
                "只可调用当前视图提供的工具。主机检查运行模式和必要的授权。",
            ),
            f"- {tr('Budget', '预算')} · {budget}",
            "",
            f"## {tr('Example arguments', '参数示例')}",
            "",
            tr(
                "These arguments pass the static schema. Use live camera names and references from your episode.",
                "以下参数通过静态规范校验。实际调用时，请使用当前回合提供的相机名与目标引用。",
            ),
            "",
            "```json",
            _json(item["example"]),
            "```",
            "",
            f"## {tr('Returns and verification', '返回与验证')}",
            "",
            tr(
                "Read `status` and `observation_id`, then `execution.controls`, `verification.verdict` and `claims`.",
                "先检查 `status` 和 `observation_id`，再读取 `execution.controls`、`verification.verdict` 和 `claims`。",
            ),
            "",
            f"{tr('Postconditions', '后置条件')} · `{predicates}`",
            "",
            guide.check[zh],
            "",
            f"## {tr('Failure handling', '失败处理')}",
            "",
            tr(
                "On rejection, read `reason` and refresh stale inputs. After an abort or an unknown outcome, inspect the executed controls and latest observation before deciding whether any work remains.",
                "请求被拒绝时检查 `reason` 并刷新过期输入。若调用中止或结果未知，先核对实际执行步数和最新观测，再判断剩余工作。",
            ),
            "",
            f"## {tr('Argument schema', '参数规范')}",
            "",
            "```json",
            _json(parameters),
            "```",
            "",
            f"## {tr('Receipt schema', '回执规范')}",
            "",
            "```json",
            _json(item["returns"]),
            "```",
        ]
    )
    return "\n".join(rows)


def generate_tools(output: Path) -> None:
    """An unknown or removed tool fails the build until its guidance is reviewed."""
    entries = catalog()
    if set(_GUIDES) != {item["name"] for item in entries} or len(_GUIDES) != len(entries):
        raise ValueError("The Rigo tool catalog changed. Review examples and bilingual guidance.")
    for item in entries:
        name = item["name"]
        guide = _GUIDES[name]
        item.update(description_zh=guide.zh, example=guide.example, stability="Integration")
        Draft202012Validator.check_schema(item["parameters"])
        Draft202012Validator.check_schema(item["returns"])
        Draft202012Validator(item["parameters"]).validate(guide.example)
        _write(output / "data" / "schemas" / f"tool-{name}.json", _json(item["parameters"]))
        for language in ("en", "zh"):
            _write(output / language / "reference" / "tools" / f"{name}.md", _page(item, language))
    _write(output / "data" / "tools.json", _json(entries))
    for language in ("en", "zh"):
        _write(output / language / "reference" / "tools.md", _index(entries, language))
