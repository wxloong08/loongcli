"""models 段（命名 profile）：只引用 providers 里的 provider，key/base_url 只写一处（todo 29.1，2026-12-03）。

不兼容旧写法：profile 里直接写 api_key/base_url、缺 provider、引用不存在的 provider，一律明确报错，
绝不回退到默认 provider 或当前 key。
"""
import json

import pytest

from loongcli.core.config import Config, ProfileError, resolve_profile
from loongcli.core.llm import LLMClient
from loongcli.main import _apply_profile

_GEMINI = "https://generativelanguage.googleapis.com/v1beta/openai/"


def _cfg(tmp_path, data: dict) -> Config:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return Config.load(path)


def _base(models: dict) -> dict:
    return {
        "providers": {
            "deepseek": {"api_key": "dk", "base_url": "https://api.deepseek.com"},
            "gemini": {"api_key": "gk", "base_url": _GEMINI},
            "nokey": {"base_url": "https://example.invalid/v1"},
        },
        "roles": {"main": {"provider": "deepseek", "model": "deepseek-flash"}},
        "models": models,
    }


def test_load_no_profiles(tmp_path):
    cfg = _cfg(tmp_path, {})
    assert cfg.model_profiles == {} and cfg.list_profiles() == []


def test_resolve_takes_key_and_base_url_from_provider(tmp_path):
    cfg = _cfg(tmp_path, _base({"g": {"provider": "gemini", "model": "gemini-4-neon", "vision": True}}))
    p = resolve_profile(cfg, "g")
    assert (p.model, p.api_key, p.base_url, p.vision) == ("gemini-4-neon", "gk", _GEMINI, True)


def test_profile_model_defaults_to_name_and_vision_off(tmp_path):
    cfg = _cfg(tmp_path, _base({"deepseek-v4-pro": {"provider": "deepseek"}}))
    p = resolve_profile(cfg, "deepseek-v4-pro")
    assert p.model == "deepseek-v4-pro" and p.vision is False


@pytest.mark.parametrize("models,name,needle", [
    ({}, "missing", "未找到 profile"),
    ({"g": {"model": "gemini-4-neon"}}, "g", "缺少 provider"),
    ({"g": {"provider": "gogle", "model": "gemini-4-neon"}}, "g", "provider「gogle」不存在"),
    ({"g": {"provider": "nokey", "model": "m"}}, "g", "没有配置 api_key"),
    # 旧写法：profile 自带 key/base_url，即使也写了 provider 也拒绝，免得同一个 key 存两份
    ({"g": {"provider": "gemini", "model": "m", "api_key": "x", "base_url": _GEMINI}}, "g", "不能写 api_key/base_url"),
])
def test_resolve_fails_fast_with_explicit_error(tmp_path, models, name, needle):
    cfg = _cfg(tmp_path, _base(models))
    with pytest.raises(ProfileError, match=needle):
        resolve_profile(cfg, name)


def test_apply_profile_switches_provider_type(tmp_path):
    cfg = _cfg(tmp_path, _base({"g": {"provider": "gemini", "model": "gemini-4-neon"}}))
    llm = LLMClient(api_key="dk", base_url="https://api.deepseek.com", reasoning_effort="max", vision=True)
    assert _apply_profile(llm, cfg, "g") == ""
    assert (llm.model, llm._provider_type, llm.base_url, llm._api_key) == ("gemini-4-neon", "gemini", _GEMINI, "gk")
    assert llm.vision is False  # profile 没声明 vision → 不沿用主角色的 True
    kwargs = {}
    llm._build_thinking_params(kwargs, stream=True)
    # 不带 DeepSeek 专有的 thinking.type，也不发 reasoning_effort（Gemini 走 thinking_config，max 映射成 xhigh）
    assert "reasoning_effort" not in kwargs
    assert kwargs["extra_body"] == {"extra_body": {"google": {"thinking_config": {
        "thinking_level": "xhigh", "include_thoughts": True}}}}


@pytest.mark.parametrize("profile", [
    {"provider": "gogle", "model": "gemini-4-neon"},   # 引用不存在的 provider
    {"model": "gemini-4-neon"},                        # 没写 provider
    {"provider": "nokey", "model": "gemini-4-neon"},   # provider 没 key
])
def test_apply_profile_error_leaves_llm_untouched(tmp_path, profile):
    """解析失败时一个字段都不改：不会带着主供应商的 key 去别家端点。"""
    cfg = _cfg(tmp_path, _base({"g": profile}))
    llm = LLMClient(api_key="dk", base_url="https://api.deepseek.com", model="deepseek-flash")
    assert _apply_profile(llm, cfg, "g")
    assert (llm.model, llm._api_key, llm.base_url) == ("deepseek-flash", "dk", "https://api.deepseek.com")


@pytest.mark.asyncio
async def test_model_command_profile_uses_same_resolution(tmp_path):
    """TUI 的 /model <profile> 与 --profile 同一个解析口：成功时 key 来自 provider，失败时报错且不切换。"""
    from unittest.mock import MagicMock
    from rich.console import Console
    from loongcli.tui.commands import CommandContext, ModelCommand

    cfg = _cfg(tmp_path, _base({"g": {"provider": "gemini", "model": "gemini-4-neon", "vision": True},
                                "bad": {"provider": "gogle", "model": "x"}}))
    agent = MagicMock()
    agent.llm = LLMClient(api_key="dk", base_url="https://api.deepseek.com", model="deepseek-flash")
    console = Console(record=True, width=200)
    ctx = CommandContext(console=console, agent=agent, config=cfg)

    await ModelCommand().run(["bad"], ctx)
    assert agent.llm.model == "deepseek-flash" and agent.llm._api_key == "dk"
    assert "不存在" in console.export_text()

    await ModelCommand().run(["g"], ctx)
    assert (agent.llm.model, agent.llm._api_key, agent.llm.vision) == ("gemini-4-neon", "gk", True)


def test_auto_recall_defaults_off(tmp_path):
    """每轮自动召回默认关（todo 27.3b）；配置里写 true 可恢复。"""
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({}), encoding="utf-8")
    assert Config.load(cfg_path).auto_recall is False
    cfg_path.write_text(json.dumps({"auto_recall": True}), encoding="utf-8")
    assert Config.load(cfg_path).auto_recall is True
