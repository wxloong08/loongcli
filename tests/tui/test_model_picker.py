"""/model 选择器与 /model <词> 匹配（todo 37，2026-12-06）。"""
from io import StringIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from rich.console import Console

from loongcli.core.config import ModelProfile
from loongcli.core.model_caps import resolve_caps
from loongcli.tui.commands import CommandContext, ModelCommand, ThinkCommand
from loongcli.tui.model_picker import (
    MAIN_KEY, ModelPicker, PickerEntry, build_entries, match_entries,
)

DS = "https://api.deepseek.com"
GM = "https://generativelanguage.googleapis.com/v1beta/openai/"


def _entry(key, model, provider, base, ptype):
    return PickerEntry(key, key, model, provider, base, resolve_caps(model, ptype))


ENTRIES = [
    _entry(MAIN_KEY, "deepseek-flash", "deepseek", DS, "deepseek"),
    _entry("neon", "gemini-4-neon", "gemini", GM, "gemini"),
    _entry("carbon", "gemini-4-carbon", "gemini", GM, "gemini"),
]


def _cfg():
    from loongcli.core.config import Config
    from loongcli.core.provider import ProviderConfig, RoleBinding
    return Config(
        providers={"deepseek": ProviderConfig(name="deepseek", api_key="k1", base_url=DS),
                   "gemini": ProviderConfig(name="gemini", api_key="k2", base_url=GM)},
        role_bindings={"main": RoleBinding(provider="deepseek", model="deepseek-flash")},
        model_profiles={"neon": ModelProfile(model="gemini-4-neon", provider="gemini"),
                        "carbon": ModelProfile(model="gemini-4-carbon", provider="gemini"),
                        "ds-dup": ModelProfile(model="deepseek-flash", provider="deepseek")},
    )


def test_build_entries_main_first_and_dedup():
    keys = [e.key for e in build_entries(_cfg())]
    assert keys == [MAIN_KEY, "neon", "carbon"]          # 和主模型重复的 profile 去掉


def test_filter_navigate_and_level_clamped():
    p = ModelPicker(ENTRIES, current=0, level="max")
    assert p.entry().key == MAIN_KEY and p.level == "max"
    p.move(1)                                            # → neon：max 就近到 xhigh
    assert p.entry().key == "neon" and p.level == "xhigh"
    p.shift_level(1)                                     # 已在最高档，夹住不越界
    assert p.level == "xhigh"
    p.move(1)                                            # → carbon：没有 xhigh，就近 high
    assert p.level == "high"
    p.move(-2)                                           # 回到 deepseek：用户想要的仍是 max，不会越吸越低
    assert p.level == "max"
    p.shift_level(-3)
    assert p.level == "off"
    p.move(1)                                            # Gemini 4 关不了思考 → low
    assert p.level == "low"


def test_search_by_model_and_provider():
    p = ModelPicker(ENTRIES, current=0, level="high")
    for ch in "carb":
        p.type(ch)
    assert [e.key for e in p.filtered()] == ["carbon"]
    p.backspace(); p.backspace(); p.backspace(); p.backspace()
    for ch in "gemini":
        p.type(ch)
    assert [e.key for e in p.filtered()] == ["neon", "carbon"]
    for ch in "zzz":
        p.type(ch)
    assert p.result() is None and "没有匹配的模型" in "\n".join(p.render())


def test_render_marks_current_and_unverified():
    unknown = _entry("x", "some-new-model", "other", "https://x", "openai")
    p = ModelPicker([ENTRIES[0], unknown], current=0, level="high")
    text = "\n".join(p.render())
    assert "(current)" in text and "[high]" in text and "config.json 的 models" in text
    p.move(1)
    assert "未核实" in "\n".join(p.render())


def test_match_entries():
    assert [e.key for e in match_entries(ENTRIES, "gemini-4-neon")] == ["neon"]
    assert [e.key for e in match_entries(ENTRIES, "gemini")] == ["neon", "carbon"]   # 供应商名：两个
    assert [e.key for e in match_entries(ENTRIES, "deepseek")] == [MAIN_KEY]
    assert match_entries(ENTRIES, "nothing-like-this") == []


def _ctx(llm):
    agent = MagicMock()
    agent.llm = llm
    return CommandContext(console=Console(file=StringIO(), width=200), agent=agent, config=_cfg())


def _llm(model="deepseek-flash", base=DS, thinking=False, effort="high"):
    from loongcli.core.llm import LLMClient
    llm = LLMClient(api_key="k1", model=model, base_url=base)
    llm.thinking, llm.reasoning_effort = thinking, effort
    return llm


@pytest.mark.asyncio
async def test_model_word_unique_match_switches_and_snaps():
    """DeepSeek 关思考 → /model gemini-4-neon：直接切，并把 off 吸附到 low、提示一句（用户要求直接切换也要吸附）。"""
    llm = _llm(thinking=False)
    ctx = _ctx(llm)
    await ModelCommand().run(["gemini-4-neon"], ctx)
    assert llm.model == "gemini-4-neon" and llm.base_url == GM
    assert llm.thinking is True and llm.reasoning_effort == "low"
    assert "已调到 low" in ctx.console.file.getvalue()


@pytest.mark.asyncio
async def test_model_word_multiple_matches_lists_without_picker():
    llm = _llm()
    ctx = _ctx(llm)
    await ModelCommand().run(["gemini"], ctx)               # 没有常驻输入框：列出候选、不切换
    assert llm.model == "deepseek-flash"
    assert "匹配到多个模型" in ctx.console.file.getvalue()


@pytest.mark.asyncio
async def test_model_word_multiple_matches_opens_picker_prefilled():
    llm = _llm(thinking=True, effort="max")
    ctx = _ctx(llm)
    seen = {}

    async def pick(picker):
        seen["query"] = picker.query
        picker.move(1)                                       # neon → carbon
        return picker.result()
    ctx.tui = SimpleNamespace(_bar_active=True, _bar=SimpleNamespace(pick_model=AsyncMock(side_effect=pick)))
    await ModelCommand().run(["gemini"], ctx)
    assert seen["query"] == "gemini"
    assert llm.model == "gemini-4-carbon" and llm.reasoning_effort == "high"


@pytest.mark.asyncio
async def test_picker_esc_changes_nothing():
    llm = _llm(thinking=True, effort="max")
    ctx = _ctx(llm)
    ctx.tui = SimpleNamespace(_bar_active=True, _bar=SimpleNamespace(pick_model=AsyncMock(return_value=None)))
    await ModelCommand().run([], ctx)
    assert llm.model == "deepseek-flash" and llm.reasoning_effort == "max" and llm.thinking is True


@pytest.mark.asyncio
async def test_no_match_keeps_bare_model_behavior():
    llm = _llm()
    ctx = _ctx(llm)
    await ModelCommand().run(["deepseek-v4-pro"], ctx)
    assert llm.model == "deepseek-v4-pro" and llm.base_url == DS


@pytest.mark.asyncio
async def test_think_levels_follow_model():
    llm = _llm(model="gemini-4-neon", base=GM, thinking=True, effort="high")
    ctx = _ctx(llm)
    await ThinkCommand().run(["xhigh"], ctx)
    assert llm.reasoning_effort == "xhigh"
    await ThinkCommand().run(["off"], ctx)                    # Gemini 4 关不了
    assert llm.thinking is True
    assert "low / medium / high / xhigh" in ctx.console.file.getvalue()
