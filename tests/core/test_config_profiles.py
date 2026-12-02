import json
import pytest
from pathlib import Path
from loongcli.core.config import Config, ModelProfile


def test_load_no_profiles(tmp_path):
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({"api_key": "test"}), encoding="utf-8")
    cfg = Config.load(cfg_path)
    assert cfg.model_profiles == {}
    assert cfg.list_profiles() == []


def test_load_with_profiles(tmp_path):
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({
        "api_key": "default-key",
        "models": {
            "gpt4o": {
                "model": "gpt-4o",
                "api_key": "openai-key",
                "base_url": "https://api.openai.com/v1",
            },
            "claude": {
                "model": "claude-sonnet-4-20250514",
                "api_key": "anthropic-key",
                "base_url": "https://api.anthropic.com/v1",
            },
        },
    }), encoding="utf-8")
    cfg = Config.load(cfg_path)
    assert len(cfg.model_profiles) == 2
    assert "gpt4o" in cfg.list_profiles()
    assert "claude" in cfg.list_profiles()

    gpt = cfg.get_profile("gpt4o")
    assert gpt.model == "gpt-4o"
    assert gpt.api_key == "openai-key"
    assert gpt.base_url == "https://api.openai.com/v1"


def test_profile_effective_api_key():
    p = ModelProfile(model="test", api_key="own-key")
    assert p.effective_api_key("fallback") == "own-key"

    p2 = ModelProfile(model="test", api_key="")
    assert p2.effective_api_key("fallback") == "fallback"


def test_get_nonexistent_profile(tmp_path):
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({"api_key": "test"}), encoding="utf-8")
    cfg = Config.load(cfg_path)
    assert cfg.get_profile("nonexistent") is None


def test_profile_model_defaults_to_name(tmp_path):
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({
        "api_key": "test",
        "models": {
            "deepseek-v4-pro": {
                "base_url": "https://api.deepseek.com",
            },
        },
    }), encoding="utf-8")
    cfg = Config.load(cfg_path)
    p = cfg.get_profile("deepseek-v4-pro")
    assert p.model == "deepseek-v4-pro"


# ── --profile 必须整体切换（2026-12-01：只换 model/client 时请求带着 DeepSeek 专有参数发给 Gemini）──

from loongcli.core.llm import LLMClient
from loongcli.main import _apply_profile

_GEMINI = "https://generativelanguage.googleapis.com/v1beta/openai/"


def test_profile_vision_parsed(tmp_path):
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({"models": {
        "g": {"model": "gemini-4-neon", "base_url": _GEMINI, "api_key": "gk", "vision": True},
        "plain": {"model": "x"},
    }}), encoding="utf-8")
    cfg = Config.load(cfg_path)
    assert cfg.get_profile("g").vision is True
    assert cfg.get_profile("plain").vision is False


def test_apply_profile_switches_provider_type():
    llm = LLMClient(api_key="ds-key", base_url="https://api.deepseek.com", reasoning_effort="max", vision=True)
    err = _apply_profile(llm, ModelProfile(model="gemini-4-neon", api_key="gk", base_url=_GEMINI), "ds-key")
    assert err == ""
    assert llm.model == "gemini-4-neon"
    assert llm._provider_type == "gemini"
    assert llm.base_url == _GEMINI
    assert llm._api_key == "gk"
    assert llm.vision is False  # profile 没声明 vision → 不沿用主角色的 True
    kwargs = {}
    llm._build_thinking_params(kwargs, stream=True)
    # 不带 DeepSeek 专有的 thinking.type，也不发 reasoning_effort（Gemini 走 thinking_config，max 映射成 xhigh）
    assert "reasoning_effort" not in kwargs
    assert kwargs["extra_body"] == {"extra_body": {"google": {"thinking_config": {
        "thinking_level": "xhigh", "include_thoughts": True}}}}


def test_apply_profile_refuses_to_leak_main_key_cross_endpoint():
    llm = LLMClient(api_key="ds-key", base_url="https://api.deepseek.com")
    err = _apply_profile(llm, ModelProfile(model="gemini-4-neon", api_key="", base_url=_GEMINI), "")
    assert err
    assert llm.model != "gemini-4-neon" and llm._api_key == "ds-key"


def test_apply_profile_same_endpoint_falls_back_to_main_key():
    llm = LLMClient(api_key="ds-key", base_url="https://api.deepseek.com")
    err = _apply_profile(llm, ModelProfile(model="deepseek-v4-pro"), "")
    assert err == ""
    assert llm.model == "deepseek-v4-pro" and llm._api_key == "ds-key" and llm._provider_type == "deepseek"


def test_auto_recall_defaults_off(tmp_path):
    """每轮自动召回默认关（todo 27.3b）；配置里写 true 可恢复。"""
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({"api_key": "k"}), encoding="utf-8")
    assert Config.load(cfg_path).auto_recall is False
    cfg_path.write_text(json.dumps({"api_key": "k", "auto_recall": True}), encoding="utf-8")
    assert Config.load(cfg_path).auto_recall is True
