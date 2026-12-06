"""模型的思考档位能力表（todo 37，2026-12-06）：纯数据 + 解析，不依赖 TUI。

解析顺序（三层）：
1. config 覆盖：config.json 里某个 profile 的 `thinking_levels`（按模型 id 找到对应 profile）——新模型不用等改代码；
2. 内置表：先精确匹配模型 id，再前缀匹配，**最长前缀胜出**（`gemini-4-neon` 自然优先于 `gemini-4`，和书写顺序无关）；
3. 供应商默认：认不出的模型给一组安全的默认档，source="default"，界面标「未核实」，但不拦选择。

档位直接用各家自己的名字（DeepSeek 的 max、Gemini 的 xhigh），`"off"` 也是列表里的一项（表示能关思考）。
跨模型切换时按档位高低就近吸附（`snap`），xhigh 和 max 视为同一最高档。

内置表只收核实过官方文档的条目：
- DeepSeek（2026-12-06 api-docs「思考模式」）：可关思考；生效的强度只有 low / high / max，默认 high。
- Gemini 4（2026-12-04 OpenAI 兼容页）：low / medium / high；xhigh 只有 gemini-4-neon、gemini-4-hydrogen；Gemini 3、4 不能关思考。
"""
from __future__ import annotations

from dataclasses import dataclass

OFF = "off"

# 档位高低，用于跨模型就近吸附。xhigh / max / ultra 同属最高档；不认识的名字按中间档处理
_RANK = {"off": 0, "none": 0, "minimal": 1, "low": 1, "medium": 2, "high": 3, "xhigh": 4, "max": 4, "ultra": 4}
_UNKNOWN_RANK = 2

# 界面上每档的一句说明
LEVEL_NOTES = {
    "off": "不思考：最快、最省",
    "none": "不思考：最快、最省",
    "minimal": "极轻的思考：简单问题",
    "low": "轻度思考：简单问题，响应快",
    "medium": "中等思考：日常任务",
    "high": "深度思考：复杂任务的常用档",
    "xhigh": "最深的推理：最慢最贵，适合疑难问题",
    "max": "最深的推理：最慢最贵，适合疑难问题",
    "ultra": "最深的推理：最慢最贵，适合疑难问题",
}


@dataclass(frozen=True)
class ThinkingCaps:
    levels: tuple[str, ...]          # 可选档位，从低到高；含 "off" 表示能关思考
    default: str                     # 不知道选什么时用的档
    source: str                      # "config" / "builtin" / "default"

    @property
    def can_disable(self) -> bool:
        return OFF in self.levels

    @property
    def verified(self) -> bool:
        return self.source != "default"

    def snap(self, level: str) -> str:
        """把一个档位吸附到本模型支持的最近一档。本来就支持就原样返回；
        距离相同时取高的一档（和 DeepSeek 服务端把 medium 映射成 high 一致）。"""
        if level in self.levels:
            return level
        target = _RANK.get(level, _UNKNOWN_RANK)
        return min(self.levels, key=lambda lv: (abs(_RANK.get(lv, _UNKNOWN_RANK) - target),
                                                -_RANK.get(lv, _UNKNOWN_RANK)))


# 内置表：模型 id（或前缀，以 * 结尾）→ (档位, 默认档)
_BUILTIN: dict[str, tuple[tuple[str, ...], str]] = {
    "deepseek*": ((OFF, "low", "high", "max"), "high"),
    "gemini-4-neon*": (("low", "medium", "high", "xhigh"), "high"),
    "gemini-4-hydrogen*": (("low", "medium", "high", "xhigh"), "high"),
    "gemini-4*": (("low", "medium", "high"), "high"),
}

# 供应商默认（未核实）：认不出模型时用。provider 类型同 LLMClient._provider_type
_PROVIDER_DEFAULT: dict[str, tuple[tuple[str, ...], str]] = {
    "deepseek": ((OFF, "low", "high", "max"), "high"),
    "gemini": (("low", "medium", "high"), "high"),
    "openai": (("low", "medium", "high"), "medium"),
    "anthropic": ((OFF, "low", "medium", "high", "max"), "high"),
    "qwen": ((OFF, "high"), "high"),
}
_GENERIC_DEFAULT: tuple[tuple[str, ...], str] = ((OFF, "low", "medium", "high"), "high")


def _bare_model_id(model: str) -> str:
    """OpenRouter 之类的 `vendor/model` 形式取最后一段再匹配。"""
    return str(model or "").rsplit("/", 1)[-1].lower()


def _from_builtin(model: str) -> tuple[tuple[str, ...], str] | None:
    mid = _bare_model_id(model)
    if mid in _BUILTIN:
        return _BUILTIN[mid]
    best = None
    for pattern, caps in _BUILTIN.items():
        if pattern.endswith("*") and mid.startswith(pattern[:-1]):
            if best is None or len(pattern) > len(best[0]):
                best = (pattern, caps)
    return best[1] if best else None


def resolve_caps(model: str, provider_type: str = "", override: tuple[str, ...] | list[str] | None = None) -> ThinkingCaps:
    """按「config 覆盖 → 内置表（精确、最长前缀）→ 供应商默认」解析一个模型的思考档位。"""
    if override:
        levels = tuple(override)
        effort = [lv for lv in levels if lv != OFF]
        default = "high" if "high" in levels else (effort[-1] if effort else OFF)
        return ThinkingCaps(levels, default, "config")
    found = _from_builtin(model)
    if found:
        return ThinkingCaps(found[0], found[1], "builtin")
    levels, default = _PROVIDER_DEFAULT.get(provider_type, _GENERIC_DEFAULT)
    return ThinkingCaps(levels, default, "default")


def override_for(config, model: str) -> tuple[str, ...] | None:
    """config 里给这个模型 id 配了 thinking_levels 的 profile → 它的档位；没有返回 None。

    按模型 id 找而不是按「通过哪个 profile 切过来」：启动时主模型来自 roles.main（不是 profile），
    按 id 找才能让覆盖在任何切换路径下都生效，也不用额外记状态。"""
    for profile in (getattr(config, "model_profiles", None) or {}).values():
        if profile.model == model and profile.thinking_levels:
            return profile.thinking_levels
    return None


def caps_for(config, llm) -> ThinkingCaps:
    """当前 LLMClient 所用模型的能力。"""
    return resolve_caps(llm.model, getattr(llm, "_provider_type", ""), override_for(config, llm.model))


def current_level(llm) -> str:
    return llm.reasoning_effort if llm.thinking else OFF


def apply_level(llm, level: str) -> None:
    if level == OFF:
        llm.thinking = False
    else:
        llm.thinking = True
        llm.reasoning_effort = level


def snap_llm(config, llm) -> str:
    """切换模型之后把思考档位吸附到新模型支持的档；有改动返回一句提示，否则返回空串。"""
    caps = caps_for(config, llm)
    before = current_level(llm)
    after = caps.snap(before)
    if after == before:
        return ""
    apply_level(llm, after)
    return f"思考档位 {before} 在 {llm.model} 上不可用，已调到 {after}"


def unsupported_message(caps: ThinkingCaps, model: str, level: str) -> str:
    """/think 选了本模型没有的档时的提示：列出可选档；未核实的模型提示可以在 config 里覆盖。"""
    msg = f"{model} 不支持思考档位「{level}」，可选：{' / '.join(caps.levels)}"
    if not caps.verified:
        msg += "（此模型的档位是供应商默认值、未核实；可在 config.json 对应 profile 里用 thinking_levels 覆盖）"
    return msg
