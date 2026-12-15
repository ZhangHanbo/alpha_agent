"""Generate both SDK references from one public surface without constructing any runtime client."""

import argparse
import ast
from collections.abc import Mapping
from contextlib import redirect_stdout
import dataclasses
from html import escape
import inspect
import io
import json
import re
from pathlib import Path
import sys
from types import UnionType
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints, is_typeddict

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "sdk")]
import alpha_agent_sdk as sdk
from alpha_agent_sdk import environments, policies, recordings
from alpha_agent.rigo.contracts.config import RigoConfig
from alpha_agent.rigo.contracts.plugins import PluginManifest
from alpha_agent.rigo.contracts.types import INTENT_SCHEMA, PREDICATE_SCHEMA, TOOL_CALL_SCHEMA
from alpha_agent.rigo.interfaces.cli import main as cli
from alpha_agent.rigo.runtime.tools.bindings import _RECEIPT


def write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.write_text(value, encoding="utf-8")


def exports():
    for name in sorted(sdk.__all__):
        yield name, getattr(sdk, name)
    for module in (environments, policies, recordings):
        for name in module.__all__:
            yield f"{module.__name__.split('.')[-1]}.{name}", getattr(module, name)


def _short(text):
    return (
        re.sub(r"alpha_agent_sdk(?:\.\w+)*\.([A-Z]\w+)", r"\1", text)
        .replace("typing.", "")
        .replace("pathlib.Path", "Path")
    )


def typename(hint):
    if hint is inspect.Parameter.empty:
        return "Any"
    return _short(inspect.formatannotation(hint))


def shape(hint):
    kind = get_origin(hint) or hint
    args = get_args(hint)
    if kind is Literal:
        return {"enum": list(args)}
    if kind in (Union, UnionType):
        return {"anyOf": [shape(a) for a in args]}
    if kind in (list, tuple):
        return {"type": "array", "items": shape(args[0]) if args else {}}
    if kind in (dict, Mapping):
        return {"type": "object", "additionalProperties": shape(args[1]) if args else True}
    if hint is not Any and inspect.isclass(hint) and (issubclass(hint, sdk.Record) or dataclasses.is_dataclass(hint)):
        return {"type": "object", "properties": {k: shape(v) for k, v in get_type_hints(hint).items()}}
    types = {str: "string", int: "integer", bool: "boolean", float: "number", type(None): "null"}
    return {"type": types[kind]} if kind in types else {}


def schema_for(name, obj):
    if name == "ExperimentConfigV3":
        return obj.schema()
    if name == "ExperimentConfig":
        schema = shape(obj)
        schema.update(required=["harness"], additionalProperties=False)
        schema["properties"].update(
            contract={"const": sdk.HARNESS_V2},
            harness={"type": "string", "minLength": 1},
            environment={"type": "string", "not": {"pattern": r"^real\."}},
            revision_limits={
                "type": "array",
                "uniqueItems": True,
                "minItems": 1,
                "maxItems": 2,
                "items": {"type": "integer", "minimum": 0},
            },
        )
        return schema
    if name == "RunConfig":
        return RigoConfig.model_json_schema()
    if name == "PolicyPrediction":
        return shape(obj)
    if name == "ToolCall":
        return TOOL_CALL_SCHEMA
    if name == "ToolReceipt":
        return _RECEIPT
    if is_typeddict(obj):
        return {
            "type": "object",
            "properties": {key: shape(v) for key, v in get_type_hints(obj).items()},
            "required": sorted(obj.__required_keys__),
        }
    if inspect.isclass(obj) and (issubclass(obj, sdk.Record) or dataclasses.is_dataclass(obj)):
        return shape(obj)
    return None


def signature(obj):
    try:
        value = inspect.signature(obj)
    except (TypeError, ValueError):
        return "", []
    args = [a for a in value.parameters.values() if a.name not in ("self", "cls")]
    params = []
    for item in args:
        required = item.default is item.empty and item.kind not in (item.VAR_KEYWORD, item.VAR_POSITIONAL)
        default = None if item.default is item.empty else repr(item.default)
        params.append({"name": item.name, "type": typename(item.annotation), "required": required, "default": default})
    return _short(str(value.replace(parameters=args))), params


def methods(obj):
    if not inspect.isclass(obj) or is_typeddict(obj):
        return []
    entries = {}
    for base in reversed(inspect.getmro(obj)):
        if not base.__module__.startswith("alpha_agent_sdk"):
            continue
        for name, value in vars(base).items():
            if name.startswith("_"):
                continue
            prop = isinstance(value, property)
            fn = value.fget if prop else getattr(obj, name)
            if not callable(fn):
                continue
            sig, params = signature(fn)
            entries[name] = dict(
                name=name, signature=sig, parameters=params, property=prop, doc=inspect.getdoc(fn) or ""
            )
    return list(entries.values())


V2_SYMBOLS = {
    "HarnessRegistry",
    "ExperimentConfig",
    "ExperimentReport",
    "PreparationResult",
    "ScoredEpisode",
    "RevisionRecord",
    "RecoveryRecord",
    "TrialResult",
    "EvaluationClient",
    "StudioClient",
    "HARNESS_V2",
    "Artifact",
    "ExperienceSnapshot",
    "HarnessResult",
    "HarnessSpec",
}


def stability(name):
    if name.endswith(("V2", "V3")) or name in V2_SYMBOLS or name in {"Revision", "TrialPort", "TaskPort"}:
        return "Experimental"
    if name.startswith(("policies.", "environments.")) or name in {
        "StationManager",
        "PreparingHarness",
        "LearnedPolicyPort",
        "HostedHarness",
    }:
        return "Integration"
    return "Stable"


def source_file(name, obj):
    if inspect.isfunction(obj) or inspect.isclass(obj):
        return Path(inspect.getfile(inspect.unwrap(obj)))
    for path in sorted((ROOT / "sdk/alpha_agent_sdk").rglob("*.py")):
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.Assign | ast.AnnAssign):
                target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0]
                if isinstance(target, ast.Name) and target.id == name:
                    return path
    return ROOT / "sdk/alpha_agent_sdk/__init__.py"


def entry(name, obj, data):
    source = source_file(name, obj)
    rel = source.relative_to(ROOT).as_posix()
    write(data / "source" / (rel + ".txt"), source.read_text())
    sig, params = signature(obj)
    if get_origin(obj):
        sig = " = " + typename(obj)
    if isinstance(obj, str):
        sig = " = " + repr(obj)
    fields = {}
    if inspect.isclass(obj) and getattr(obj, "__annotations__", {}):
        fields = {k: typename(v) for k, v in get_type_hints(obj).items()}
    schema = schema_for(name, obj)
    if schema is not None:
        write(data / "schemas" / f"{name}.json", {"title": name, **schema})
    return dict(
        name=name,
        stability=stability(name),
        signature=sig,
        parameters=params,
        source=rel,
        fields=fields,
        methods=methods(obj),
        page=f"reference/api/{name}.md",
        schema=f"{name}.json" if schema is not None else None,
    )


def table(params, zh):
    if not params:
        return []
    rows = [
        "| 参数 | 类型 | 必填 | 默认值 |" if zh else "| Parameter | Type | Required | Default |",
        "|---|---|---|---|",
    ]
    for p in params:
        required = (("否", "是") if zh else ("No", "Yes"))[p["required"]]
        hint = escape(p["type"]).replace("|", "&#124;")
        rows.append(f"| `{p['name']}` | <code>{hint}</code> | {required} | `{p['default'] or '—'}` |")
    return rows + [""]


# Handwritten semantics supplement signatures. Keep language-neutral fields in api.json.
NOTES = {
    "Rigo.preview": (
        "Resolves declared tools statically. The worker checks its actual capabilities again on startup. A missing credential is reported in blockers.",
        "按声明解析工具。启动时 Worker 会复核实际能力。缺少凭证时查看 blockers。",
    ),
    "Rigo.doctor": (
        "Offline by default. Explicit probes can incur model fees. SIMULATION_READY only covers the listed checks.",
        "默认离线。启用探测可能产生模型费用。SIMULATION_READY 仅覆盖报告中列出的检查。",
    ),
    "Rigo.run": (
        "Requires a fresh output directory. Select case_ids explicitly for a short run. A completed episode can have task_success=False.",
        "输出目录必须是新目录。短试验请指定 case_ids。运行完整时，任务仍可能失败。",
    ),
    "Rigo.episode": (
        "Open with a context manager. Only development simulation cases are eligible. No model inference is needed for manual calls.",
        "使用 with 管理开发分区的仿真案例。逐步控制无需基模推理。",
    ),
    "Rigo.collect": (
        "Use an explicit teacher or supported scripted/oracle policy. Only training cases can enter the demonstration dataset.",
        "显式配置教师或受支持的脚本、专家策略。仅训练案例能进入示范数据集。",
    ),
    "Rigo.matrix": (
        "Map labels to complete replacements, e.g. `{'local': {'model': ModelConfig('qwen3.5-4b')}}`. A baseline is included automatically.",
        "按标签提供完整替换项，例如 `{'local': {'model': ModelConfig('qwen3.5-4b')}}`。自动包含基线。",
    ),
    "Rigo.replay": (
        "Write one offline HTML file outside the source bundle. No simulator is started.",
        "把离线 HTML 写到原归档以外的文件。无需启动仿真器。",
    ),
    "Rigo.inspect": (
        "Read surviving evidence even if the run was interrupted.",
        "即使运行中断也可读取保留下来的证据。",
    ),
    "Rigo.validate": (
        "Check file hashes and event consistency. Inspect valid and complete separately.",
        "校验文件摘要与事件一致性。分别检查 valid 和 complete。",
    ),
    "Rigo.resimulate": (
        "Execute a trusted bundle again. Requires its original worker, simulator and assets. Compare deterministic and first_different_turn.",
        "使用原始 Worker、仿真器与资产重新执行可信归档，核对 deterministic 和 first_different_turn。",
    ),
    "Rigo.evaluation": (
        "Use the [simulation evaluation client](EvaluationClient.md) for preparation and scoring.",
        "通过[仿真评测客户端](EvaluationClient.md)分别完成任务准备和计分。",
    ),
    "EvaluationClient.prepare": (
        "Reserve all assigned seeds. The default role is task_debugging. Use development only on disjoint tasks.",
        "保留全部准备 seed。默认归为目标任务调试。只有任务互斥时可选离线开发。",
    ),
    "EvaluationClient.evaluate": (
        "Score disjoint cases using the complete preparation result. See [evaluation](../../experiments.md).",
        "传入完整准备记录，在互斥案例上计分。参阅[评测指南](../../experiments.md)。",
    ),
    "Rigo.stations": (
        "Read-only CAP operations require a pre-existing session.",
        "真机只读操作依赖已存在的 CAP 会话。",
    ),
    "Rigo.plugins": (
        "Manage isolated extension wheels by their reviewed digest.",
        "按已审核的摘要管理隔离插件 wheel。",
    ),
    "Rigo.registry": (
        "Discover installed tools and register trusted Python objects for this instance.",
        "发现已安装工具，为当前实例注册受信的 Python 实现。",
    ),
    "Episode.observe": (
        "Read a snapshot without spending a tool call. Retain observation.id for the next decision.",
        "读取快照，不消耗工具调用次数。下一次决策需保留 observation.id。",
    ),
    "Episode.call": (
        "Check [ToolCall](ToolCall.md) against the bound schema. A stale observation or denied commit can yield a rejected [ToolReceipt](ToolReceipt.md). Use the new [TurnResult](TurnResult.md) view before retrying. Invalid names or arguments raise ValueError before dispatch.",
        "按绑定的契约检查 [ToolCall](ToolCall.md)。观测过期或未获授权的提交会产生拒绝[回执](ToolReceipt.md)。重试前重新读取 [TurnResult](TurnResult.md) 的视图。工具名或参数错误会在调度前抛出 ValueError。",
    ),
    "Episode.finish": (
        "Seal the native [EpisodeResult](EpisodeResult.md). The first reason is retained unless a terminal condition was already observed.",
        "封存原生 [EpisodeResult](EpisodeResult.md)。已触发终局条件时沿用原始原因，重复调用返回同一结果。",
    ),
    "Episode.close": (
        "Releases resources once. Exiting without finish marks the recording incomplete. Caller exceptions propagate.",
        "释放资源。未调用 finish 即退出会封存为不完整，调用者异常继续向外传播。",
    ),
    "Episode.budgets": (
        "Remaining calls, controls, risk and wall time in seconds.",
        "剩余调用次数、控制步、风险额度和墙钟秒数。",
    ),
    "Episode.finished": (
        "True after terminal state or close. New calls raise ContractError.",
        "达到终局或关闭后为真。继续调用会抛出 ContractError。",
    ),
    "Episode.id": ("Archive identifier for this attempt.", "本次尝试的归档标识。"),
    "ComponentRegistry.register_harness": (
        "Run trusted code inside this Rigo instance. The version participates in the component digest.",
        "仅注册经过审核的进程内代码。版本参与组件摘要计算。",
    ),
    "ComponentRegistry.register_model": (
        "Inject a ModelPort under a new name. Existing profiles cannot be shadowed.",
        "用新名称注册 ModelPort，禁止覆盖已有配置。",
    ),
    "ComponentRegistry.tools": (
        "All tool definitions. Check the episode view for availability.",
        "返回全部工具定义，当前可用性以 Episode 视图为准。",
    ),
    "ComponentRegistry.model": (
        "Bind a named transport without sending a request.",
        "按名称绑定传输客户端，此时无需发送请求。",
    ),
    "StationManager.doctor": (
        "Inspect one observation and verify the command counter.",
        "检查一次只读观测并核对命令计数。",
    ),
    "StationManager.observe": (
        "Record one or two observations in the same borrowed session.",
        "在同一借用会话中封存一或两次只读 Episode。",
    ),
    "ModelClient.preflight": ("Send a minimal capability probe to the chosen model.", "向所选模型发送最小能力探测。"),
    "ModelClient.complete": (
        "Send a request and validate the reply. Missing support or invalid responses fail without switching models.",
        "发送请求并校验响应。能力不足或响应无效时报错，保持所选模型不变。",
    ),
    "PluginManager.validate": (
        "Validate metadata without importing extension code. A digest pins the reviewed wheel.",
        "读取元数据进行验证，不导入扩展代码。用摘要固定审核过的 wheel。",
    ),
    "PluginManager.install": (
        "Install the wheel. Enabling the reviewed digest is a separate operation.",
        "保存 wheel 后仍需单独启用审核过的摘要。",
    ),
}


def _method_lines(name, method, zh):
    key = f"{name}.{method['name']}"
    sig = method["signature"]
    if method["property"]:
        sig = sig.replace("() -> ", " · ")
    lines = [f"## {key}", "", "```text", method["name"] + sig, "```", ""]
    if key in NOTES:
        lines.extend([NOTES[key][zh], ""])
    elif method["name"] == "to_dict":
        lines.extend(
            ["导出独立字典，保留扩展字段。" if zh else "Export a detached mapping with extension fields preserved.", ""]
        )
    elif method["name"] == "from_dict":
        lines.extend(
            [
                "按字段注解包装嵌套快照。外部数据须另行验证。"
                if zh
                else "Wrap nested fields as typed snapshots. Validate external data separately.",
                "",
            ]
        )
    elif method["doc"] and not zh:
        lines.extend([method["doc"], ""])
    lines.extend(table(method["parameters"], zh))
    return lines


def guide(name):
    if name.endswith("V2") or name in V2_SYMBOLS:
        return (
            "See [Harness v2 evaluation](../../experiments.md) for task scope, shared budgets, recovery evidence and pairing.",
            "参阅 [Harness v2 评测](../../experiments.md)，核对任务范围、共享预算、恢复证据和配对规则。",
            "evaluation/studio.py" if name == "StudioClient" else "evaluation/paired.py",
        )
    if name in {"HostedHarness", "PreparingHarness", "ComponentRegistry", "DevelopmentPort"}:
        return (
            "Use register_harness for a trusted implementation on one Rigo instance. Call only bound tools and finish without assigning a score. Preparation trials must be separate from evaluated cases.",
            "通过 register_harness 把可信实现绑定到一个 Rigo 实例。仅调用已绑定的工具，结束时由宿主评分。准备阶段的试验与评测案例应分离。",
            "harnesses/hosted.py",
        )
    if name in {"ModelPort", "ModelCompletion", "ModelClient", "ModelIdentity", "ModelReadiness", "ModelConfig"}:
        return (
            "The named profile selects one transport. Keep credentials in environment variables. A probe or completion may incur fees. Check model identity and capture usage before retrying.",
            "命名配置对应唯一传输方式。凭证来自环境变量。探测和推理可能产生费用。重试前检查模型身份并保留用量。",
            "models/describe.py",
        )
    if name.endswith("Error"):
        return (
            "Handle this exception at the boundary of a run. Retain the original exception and inspect the named dependency, profile or request. Never retry an unknown command automatically.",
            "在一次运行的入口处理此异常。保留原始异常，检查报错中的依赖、配置名或请求。禁止自动重发状态未知的命令。",
            "quickstart/preview.py",
        )
    if name.startswith(("policies.", "Learned", "TargetPose", "ActionChunk", "GraspCandidates")):
        return (
            "Bind episode, trial and skill before inference. Reuse the control step on retry. Reject mismatched action contracts before execution.",
            "先绑定 Episode、Trial 和技能，重试时复用控制步编号。动作契约不匹配时停止执行。",
            "policies/diagnostic.py",
        )
    if name.startswith(("Environment", "environments.")):
        return (
            "Standalone simulation owns its own reset and close. Check the native action shape, units and frame before step. Use a separate worker for optional benchmarks.",
            "独立仿真负责复位和关闭。执行前核对原生动作的维度、单位及坐标系。其他 Benchmark 使用独立的 Worker。",
            "environments/franka.py",
        )
    if name.startswith(("recordings.", "EpisodeBundle", "ValidationReport", "ReplayResult")):
        return (
            "Inspect the episode directory, check both valid and complete, then export offline HTML. Only resimulate starts a new simulator. Review the provenance before doing so.",
            "打开单次 Episode 目录，检查 valid 和 complete 后导出离线 HTML。resimulate 会重新启动仿真，执行前需审阅来源。",
            "evaluation/replay.py",
        )
    if name == "StationManager":
        return (
            "Only an existing observation-only CAP session can be borrowed. A missing check, stale frame or changed command count blocks readiness. Keep the evidence directory.",
            "只能借用现有只读 CAP 会话。检查缺失、图像过期、命令计数变化都会阻止就绪。保留原始证据目录。",
            "deployment/observe.py",
        )
    if name in {
        "Harness",
        "Adapter",
        "Proposal",
        "propose",
        "DecisionPlugin",
        "ModelAdapter",
        "PluginManager",
        "CONTRACT",
    }:
        return (
            "Plugin code proposes an action. The isolated worker receives a filtered view. Only the host assigns request IDs and checks permissions. A new wheel requires a fresh digest review.",
            "插件从隔离 Worker 的受限视图提出动作，宿主分配请求 ID 并检查权限。替换 wheel 需要重新审核摘要。",
            "harnesses/camera.py",
        )
    if name.startswith(
        (
            "Tool",
            "Turn",
            "Episode",
            "Observation",
            "Verification",
            "Camera",
            "Remaining",
            "Hosted",
            "Preparing",
            "Development",
        )
    ):
        return (
            "Use the latest public observation ID. A commit consumes the host budget. Read receipt.status and verification.verdict separately. Reobserve stale inputs and preserve rejected calls in the trace. Time is in seconds, positions in metres, rotations in radians and pixels in [x, y] order.",
            "使用最新公开观测 ID。提交按宿主预算计费，分别检查 receipt.status 和 verification.verdict。观测过期后重新读取，保留拒绝证据。时间用秒，位置用米，旋转用弧度，像素按 [x, y] 排列。",
            "episodes/manual.py",
        )
    return (
        "The host resolves local profiles, capabilities and budgets. Preview is offline. Run writes a new directory. Check blockers before retrying a configuration and distinguish completion from native success.",
        "宿主解析本地配置、能力和预算。预览可离线使用，运行输出到新目录。配置失败时先排查 blockers，完成运行与任务得分分开判断。",
        "quickstart/preview.py",
    )


def snippet(name):
    if "." in name:
        mod, key = name.split(".")
        return f"from alpha_agent_sdk.{mod} import {key}"
    return f"from alpha_agent_sdk import {name}"


def page(item, zh, data):
    name = item["name"]
    en, cn, example = guide(name)
    test = "tests/sdk/test_host.py" if "/host/" in item["source"] else "tests/contracts/test_sdk_contracts.py"
    if name in V2_SYMBOLS or name.endswith("V2"):
        test = (
            "tests/sdk/test_v2_studio_client.py"
            if name == "StudioClient"
            else "tests/integration/test_evaluation_accounting.py"
        )
    source = item["source"]
    lines = [
        f"# {name}",
        "",
        f"{item['stability']} · alpha-agent-sdk {sdk.__version__}",
        "",
        cn if zh else en,
        "",
        "```python",
        snippet(name),
        "```",
        "",
        "```text",
        name + item["signature"],
        "```",
        "",
        *table(item["parameters"], zh),
    ]
    if fields := item["fields"]:
        lines += ["## 字段" if zh else "## Fields", "", "| 字段 | 类型 |" if zh else "| Field | Type |", "|---|---|"]
        for key, value in fields.items():
            value = escape(value).replace("|", "&#124;")
            lines.append(f"| `{key}` | <code>{value}</code> |")
        lines.append("")
    for method in item["methods"]:
        lines.extend(_method_lines(name, method, zh))
    lines += [
        "## 示例" if zh else "## Example",
        "",
        "```python",
        (ROOT / "examples" / example).read_text().strip(),
        "```",
        "",
        "## 定义与测试" if zh else "## Source and tests",
        "",
    ]
    for rel in (source, test):
        write(data / "source" / (rel + ".txt"), (ROOT / rel).read_text())
        lines += [f'- <a href="../../../data/source/{rel}.txt">{rel}</a>']
    if item["schema"]:
        lines.append(f'- <a href="../../../data/schemas/{item["schema"]}">JSON Schema</a>')
    lines.append("- [SDK](../index.md)")
    return "\n".join(lines) + "\n"


def cli_reference(zh):
    lines = [
        "# Rigo CLI",
        "",
        "Stable · rigo",
        "",
        "先指定 --local，再选择子命令。eval --dry-run 可离线解析案例和预算。"
        if zh
        else "Pass --local before the subcommand. Use eval --dry-run to resolve cases and budgets offline.",
        "",
    ]
    commands = "eval collect serve-mcp provision qualify train prepare-data training-report live matrix matrix-report external console inspect validate-bundle resimulate export play model-serve household doctor plugins plugin-worker"
    for cmd in ["", *commands.split()]:
        capture = io.StringIO()
        with redirect_stdout(capture):
            try:
                cli([*cmd.split(), "--help"], prog="rigo")
            except SystemExit as error:
                if error.code:
                    raise
        lines += [f"## rigo {cmd}".rstrip(), "", "```text", capture.getvalue().strip(), "```", ""]
    return "\n".join(lines)


def generate(output):
    data = output / "data"
    api = [entry(name, obj, data) for name, obj in exports()]
    write(data / "api.json", api)
    for name, schema in {
        "RigoConfig": RigoConfig.model_json_schema(),
        "PluginManifest": PluginManifest.model_json_schema(),
        "ToolIntent": INTENT_SCHEMA,
        "Predicate": PREDICATE_SCHEMA,
    }.items():
        write(data / "schemas" / f"{name}.json", schema)
    for lang in ("en", "zh"):
        zh = lang == "zh"
        rows = [
            "# Python SDK",
            "",
            "Stable · alpha_agent_sdk",
            "",
            "点击符号查看签名、类型和示例。可选字段缺失时保留未知状态。"
            if zh
            else "Open a symbol for signatures, fields and examples. Missing optional evidence remains unknown.",
            "",
            '<a href="../../data/api.json">API JSON</a> · <a href="../../data/schemas/RigoConfig.json">RigoConfig JSON Schema</a> · <a href="../../data/schemas/PluginManifest.json">PluginManifest JSON Schema</a>',
            "",
            "| 符号 | 稳定性 |" if zh else "| Symbol | Stability |",
            "|---|---|",
        ]
        for item in api:
            rows.append(f"| [{item['name']}](api/{item['name']}.md) | {item['stability']} |")
            write(output / lang / item["page"], page(item, zh, data))
        write(output / lang / "reference/index.md", "\n".join(rows) + "\n")
        write(output / lang / "reference/cli.md", cli_reference(zh))
    from scripts.tool_reference import generate_tools

    generate_tools(output)
    print(f"{len(api)} SDK exports × 2 languages")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build/docs-reference")
    generate(parser.parse_args().output)
