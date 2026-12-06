"""模型思考档位能力表（todo 37，2026-12-06）。"""
from types import SimpleNamespace

import pytest

from loongcli.core.config import ConfigError, _parse_thinking_levels
from loongcli.core.model_caps import resolve_caps, snap_llm, unsupported_message


def test_deepseek_builtin_levels():
    c = resolve_caps("deepseek-flash", "deepseek")
    assert c.levels == ("off", "low", "high", "max") and c.default == "high"
    assert c.can_disable and c.source == "builtin"


def test_longest_prefix_wins_regardless_of_order():
    assert "xhigh" in resolve_caps("gemini-4-neon", "gemini").levels
    assert "xhigh" in resolve_caps("gemini-4-hydrogen-0901", "gemini").levels
    carbon = resolve_caps("gemini-4-carbon", "gemini")
    assert carbon.levels == ("low", "medium", "high") and not carbon.can_disable
    assert resolve_caps("google/gemini-4-neon", "openai").source == "builtin"     # OpenRouter 式前缀


def test_config_override_first():
    c = resolve_caps("gemini-4-neon", "gemini", override=["low", "high"])
    assert c.levels == ("low", "high") and c.source == "config" and c.default == "high"
    off_only = resolve_caps("x", "", override=["off"])
    assert off_only.default == "off"


def test_unknown_model_falls_back_unverified():
    c = resolve_caps("some-new-model", "openai")
    assert c.source == "default" and not c.verified
    assert "thinking_levels" in unsupported_message(c, "some-new-model", "ultra")
    assert "thinking_levels" not in unsupported_message(resolve_caps("deepseek-flash", "deepseek"), "deepseek-flash", "x")


@pytest.mark.parametrize("model,ptype,level,expected", [
    ("gemini-4-neon", "gemini", "off", "low"),       # DeepSeek 关思考 → Gemini 4 关不了，就近到 low
    ("gemini-4-neon", "gemini", "max", "xhigh"),     # max ↔ xhigh 同属最高档
    ("deepseek-flash", "deepseek", "xhigh", "max"),
    ("deepseek-flash", "deepseek", "medium", "high"),  # 等距取高（和 DeepSeek 服务端映射一致）
    ("gemini-4-carbon", "gemini", "xhigh", "high"),
    ("deepseek-flash", "deepseek", "high", "high"),
])
def test_snap(model, ptype, level, expected):
    assert resolve_caps(model, ptype).snap(level) == expected


def test_snap_llm_notice_and_override_by_model_id():
    llm = SimpleNamespace(model="gemini-4-neon", _provider_type="gemini", thinking=False, reasoning_effort="max")
    cfg = SimpleNamespace(model_profiles={})
    note = snap_llm(cfg, llm)
    assert llm.thinking is True and llm.reasoning_effort == "low" and "已调到 low" in note
    assert snap_llm(cfg, llm) == ""                                     # 已合法：不再提示
    # 覆盖按模型 id 找到 profile 生效（主模型来自 roles.main 时也生效）
    cfg2 = SimpleNamespace(model_profiles={"g": SimpleNamespace(model="gemini-4-neon", thinking_levels=("off", "high"))})
    llm2 = SimpleNamespace(model="gemini-4-neon", _provider_type="gemini", thinking=False, reasoning_effort="high")
    assert snap_llm(cfg2, llm2) == ""                                   # 覆盖里有 off，关思考合法


@pytest.mark.parametrize("raw", [[], "high", [""], ["low", 3], ["high", "high"]])
def test_bad_override_rejected_at_load(raw):
    with pytest.raises(ConfigError):
        _parse_thinking_levels("g", raw)


def test_good_override_parsed():
    assert _parse_thinking_levels("g", [" off", "low "]) == ("off", "low")
    assert _parse_thinking_levels("g", None) is None
