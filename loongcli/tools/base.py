from __future__ import annotations
import inspect
import json
import math
import re
from abc import ABC, abstractmethod

from loongcli.tools.routing import AgentRole, filter_tools

_INT_STR_RE = re.compile(r"^[+-]?\d+$")


class Tool(ABC):
    name: str
    description: str
    parameters: dict
    supports_progress: bool = False
    # 外部 MCP 工具置 True，权限层据此对其强制确认（内置工具默认 False）。
    is_mcp: bool = False

    @abstractmethod
    async def execute(self, **kwargs) -> str:
        ...


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool):
        self._tools[tool.name] = tool

    def get_tool_schemas(self, role: AgentRole = AgentRole.MAIN) -> list[dict]:
        visible = filter_tools(self._tools, role)
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in visible.values()
        ]

    async def execute(self, tool_call) -> str:
        tool = self._tools[tool_call.function.name]
        args = json.loads(tool_call.function.arguments)
        return await self._call(tool, args)

    async def execute_by_name(self, name: str, args: dict) -> str:
        if name not in self._tools:
            return f"错误：未知工具 '{name}'"
        return await self._call(self._tools[name], args)

    @staticmethod
    async def _call(tool: Tool, args: dict) -> str:
        cleaned, err = validate_tool_args(tool, args)
        if err is not None:
            return err
        return await tool.execute(**cleaned)


def validate_tool_args(tool: Tool, args: object) -> tuple[dict | None, str | None]:
    """按工具 parameters schema 做最小校验与类型归一化。

    成功返回 (归一化后的新 dict, None)，不原地修改调用方传入的 args；
    失败返回 (None, 以「错误：」开头的提示串)，对齐 core/agent.py 的 _is_tool_error_result。
    不做 minimum/maximum/minItems/maxItems 钳制（各工具语义不同，交由工具内部处理）。
    """
    if not isinstance(args, dict):
        return None, f"错误：工具 {tool.name} 的参数必须是 JSON 对象（object），实际为 {_type_label(args)}。"
    params_schema = tool.parameters if isinstance(getattr(tool, "parameters", None), dict) else {}
    unknown = _unknown_args(tool, args)
    if unknown:
        # 模型多传了参数：给出哪个参数不认识、能用哪些，而不是 Python 的 TypeError 原文（14e 真机）
        allowed = ", ".join(params_schema.get("properties", {}))
        return None, f"错误：工具 {tool.name} 不认识参数 {', '.join(unknown)}（未知参数）。可用参数：{allowed}"
    return _validate_object(tool.name, params_schema, args)


def _validate_object(
    tool_name: str, schema: dict, obj: dict, prefix: str = "",
) -> tuple[dict | None, str | None]:
    """校验并归一化单个 JSON object（顶层 args 与嵌套 array.items 对象共用）。"""
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    required_list = schema.get("required") if isinstance(schema.get("required"), list) else []
    required_set = set(required_list)
    cleaned = dict(obj)

    # 显式 null：必填字段（除非 schema 显式允许 null）报错；可选字段删掉键让 Python 默认值生效
    null_required: list[str] = []
    for k in required_list:
        if k in cleaned and cleaned[k] is None:
            prop_schema = props.get(k) if isinstance(props.get(k), dict) else {}
            _, allows_null = _unwrap_schema(prop_schema)
            if not allows_null:
                null_required.append(_param_hint(f"{prefix}{k}", prop_schema))
    if null_required:
        return None, f"错误：工具 {tool_name} 的必填参数 {', '.join(null_required)} 不能为 null。"

    for k in [k for k, v in cleaned.items() if v is None and k not in required_set]:
        del cleaned[k]

    missing = [k for k in required_list if k not in cleaned]
    if missing:
        # 漏传必填参数：给可读提示（带可选值），而不是「execute() missing 1 required positional argument」
        # 原文——ds dogfood 里 plan 提交证据时漏 operation 6 次，每次多花一轮（2026-12-02）
        hints = [_param_hint(f"{prefix}{k}", props.get(k)) for k in missing]
        return None, f"错误：工具 {tool_name} 缺少必填参数 {', '.join(hints)}。请带上后重新调用。"

    for k, val in list(cleaned.items()):
        if val is None:
            # 仅当 required 且 schema 显式允许 null 时保留
            continue
        prop_schema = props.get(k)
        if not isinstance(prop_schema, dict):
            continue
        coerced, err = _validate_value(tool_name, prop_schema, val, f"{prefix}{k}")
        if err is not None:
            return None, err
        cleaned[k] = coerced

    return cleaned, None


def _validate_anyof(
    tool_name: str, branches: list[dict], val: object, path: str,
) -> tuple[object, str | None]:
    """多分支 anyOf 按实参运行时类型派发到对应分支 schema 校验。"""
    actual = _type_label(val)
    unwrapped = [(_unwrap_schema(b)[0], b) for b in branches if isinstance(b, dict)]
    branch_types = {ub.get("type") for ub, _ in unwrapped if isinstance(ub.get("type"), str)}

    matched: list[dict] = []
    for ub, raw_b in unwrapped:
        bt = ub.get("type")
        if bt == actual:
            matched.append(raw_b)
        elif bt == "number" and actual == "integer" and "integer" not in branch_types:
            matched.append(raw_b)

    if len(matched) == 1:
        return _validate_value(tool_name, matched[0], val, path)
    if len(matched) > 1:
        last_err: str | None = None
        for b in matched:
            coerced, err = _validate_value(tool_name, b, val, path)
            if err is None:
                return coerced, None
            last_err = err
        return None, last_err

    # 无精确运行时类型匹配时（如字符串数字传入 anyOf[integer, array]），尝试各分支最小归一化
    for _, raw_b in unwrapped:
        coerced, err = _validate_value(tool_name, raw_b, val, path)
        if err is None:
            return coerced, None

    expected_labels = list(dict.fromkeys(
        str(ub.get("type")) for ub, _ in unwrapped if ub.get("type")
    ))
    expected_str = " / ".join(expected_labels) if expected_labels else "合法联合类型"
    return None, f"错误：工具 {tool_name} 的参数 {path} 期望 {expected_str}，实际为 {actual}。"


def _validate_value(
    tool_name: str, raw_schema: dict, val: object, path: str,
) -> tuple[object, str | None]:
    """按字段 schema 校验单值并做最小归一化。"""
    schema, allows_null = _unwrap_schema(raw_schema)
    if val is None:
        if allows_null:
            return None, None
        return None, f"错误：工具 {tool_name} 的参数 {path} 不能为 null。"

    if isinstance(schema.get("anyOf"), list):
        val, err = _validate_anyof(tool_name, schema["anyOf"], val, path)
        if err is not None:
            return None, err
    else:
        expected = schema.get("type")

        if expected == "null":
            return None, f"错误：工具 {tool_name} 的参数 {path} 期望 null，实际为 {_type_label(val)}。"

        elif expected == "integer":
            # Python 中 isinstance(True, int) 为 True，必须先拒 bool
            if isinstance(val, bool):
                return None, f"错误：工具 {tool_name} 的参数 {path} 期望整数（integer），实际为 boolean（{val!r}）。"
            if isinstance(val, int):
                val = val
            elif isinstance(val, float):
                if math.isfinite(val) and val.is_integer():
                    val = int(val)
                else:
                    return None, f"错误：工具 {tool_name} 的参数 {path} 期望整数（integer），实际为 {val!r}。"
            elif isinstance(val, str):
                s = val.strip()
                if _INT_STR_RE.match(s):
                    val = int(s)
                else:
                    return None, f"错误：工具 {tool_name} 的参数 {path} 期望整数（integer），无法从字符串 {val!r} 转换。"
            else:
                return None, f"错误：工具 {tool_name} 的参数 {path} 期望整数（integer），实际为 {_type_label(val)}。"

        elif expected == "number":
            if isinstance(val, bool):
                return None, f"错误：工具 {tool_name} 的参数 {path} 期望数字（number），实际为 boolean（{val!r}）。"
            if isinstance(val, (int, float)):
                if not math.isfinite(val):
                    return None, f"错误：工具 {tool_name} 的参数 {path} 期望有限数字（number），实际为 {val!r}。"
            elif isinstance(val, str):
                s = val.strip()
                if not s or "_" in s:
                    return None, f"错误：工具 {tool_name} 的参数 {path} 期望数字（number），无法从字符串 {val!r} 转换。"
                try:
                    num = float(s)
                except ValueError:
                    return None, f"错误：工具 {tool_name} 的参数 {path} 期望数字（number），无法从字符串 {val!r} 转换。"
                if not math.isfinite(num):
                    return None, f"错误：工具 {tool_name} 的参数 {path} 期望有限数字（number），无法从字符串 {val!r} 转换。"
                val = int(s) if _INT_STR_RE.match(s) else num
            else:
                return None, f"错误：工具 {tool_name} 的参数 {path} 期望数字（number），实际为 {_type_label(val)}。"

        elif expected == "boolean":
            if isinstance(val, bool):
                pass
            elif isinstance(val, str):
                low = val.strip().lower()
                if low == "true":
                    val = True
                elif low == "false":
                    val = False
                else:
                    return None, f"错误：工具 {tool_name} 的参数 {path} 期望布尔值（boolean），无法从字符串 {val!r} 转换。"
            else:
                return None, f"错误：工具 {tool_name} 的参数 {path} 期望布尔值（boolean），实际为 {_type_label(val)}（{val!r}）。"

        elif expected == "string":
            if not isinstance(val, str):
                return None, f"错误：工具 {tool_name} 的参数 {path} 期望字符串（string），实际为 {_type_label(val)}。"

        elif expected == "array":
            if not isinstance(val, list):
                return None, f"错误：工具 {tool_name} 的参数 {path} 期望数组（array），实际为 {_type_label(val)}。"
            items_schema = schema.get("items")
            if isinstance(items_schema, dict):
                new_list = []
                for idx, item in enumerate(val):
                    coerced_item, err = _validate_value(tool_name, items_schema, item, f"{path}[{idx}]")
                    if err is not None:
                        return None, err
                    new_list.append(coerced_item)
                val = new_list

        elif expected == "object":
            if not isinstance(val, dict):
                return None, f"错误：工具 {tool_name} 的参数 {path} 期望对象（object），实际为 {_type_label(val)}。"
            coerced_obj, err = _validate_object(tool_name, schema, val, prefix=f"{path}.")
            if err is not None:
                return None, err
            val = coerced_obj

    enum_vals = schema.get("enum")
    if isinstance(enum_vals, list) and enum_vals:
        if not _in_enum(val, enum_vals):
            options = " / ".join(map(str, enum_vals))
            return None, f"错误：工具 {tool_name} 的参数 {path} 值 {val!r} 无效。可选值：{options}"

    return val, None


def _unwrap_schema(schema: dict) -> tuple[dict, bool]:
    """解包 MCP/JSON Schema 常见的 nullable 与联合类型（type: [T, ...] 或 anyOf: [...]）。

    单非空分支直接解包为该分支 schema；多非空分支保留为 {"anyOf": non_null, ...}，
    由 _validate_anyof 按实参运行时类型派发到对应分支 schema 校验。
    """
    t = schema.get("type")
    if t == "null":
        return schema, True
    if isinstance(t, list):
        allows_null = "null" in t
        non_null = [x for x in t if x != "null"]
        rest = {k: v for k, v in schema.items() if k != "type"}
        if len(non_null) == 1:
            return {**rest, "type": non_null[0]}, allows_null
        if len(non_null) > 1:
            return {**rest, "anyOf": [{"type": x} for x in non_null]}, allows_null
        return ({"type": "null", **rest} if allows_null else rest), allows_null
    if isinstance(schema.get("anyOf"), list):
        branches = [b for b in schema["anyOf"] if isinstance(b, dict)]
        allows_null = any(b.get("type") == "null" for b in branches)
        non_null = [b for b in branches if b.get("type") != "null"]
        rest = {k: v for k, v in schema.items() if k != "anyOf"}
        if len(non_null) == 1:
            return {**rest, **non_null[0]}, allows_null
        if len(non_null) > 1:
            return {**rest, "anyOf": non_null}, allows_null
        return ({"type": "null", **rest} if allows_null else rest), allows_null
    return schema, False


def _param_hint(label: str, prop_schema: object) -> str:
    if isinstance(prop_schema, dict):
        eff, _ = _unwrap_schema(prop_schema)
        if eff.get("enum"):
            return f"{label}（可选值：{' / '.join(map(str, eff['enum']))}）"
    return label


def _in_enum(val: object, enum_vals: list) -> bool:
    """类型安全的枚举匹配：避免 Python 中 True == 1 / False == 0 互相混过。"""
    if isinstance(val, bool):
        return any(isinstance(opt, bool) and val is opt for opt in enum_vals)
    return any(not isinstance(opt, bool) and val == opt for opt in enum_vals)


def _type_label(val: object) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "boolean"
    if isinstance(val, int):
        return "integer"
    if isinstance(val, float):
        return "number"
    if isinstance(val, str):
        return "string"
    if isinstance(val, list):
        return "array"
    if isinstance(val, dict):
        return "object"
    return type(val).__name__


def _unknown_args(tool: Tool, args: dict) -> list[str]:
    """execute 签名接不住的参数名。签名带 **kwargs 的工具（如 MCP 透传）不校验。"""
    params = inspect.signature(tool.execute).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return []
    return [k for k in args if k not in params]
