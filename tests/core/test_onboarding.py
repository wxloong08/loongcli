"""配置向导测试：providers+roles 规范结构、DS-first 回车路径、双供应商视觉支线。"""
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from rich.console import Console

from loongcli.core.config import Config
from loongcli.main import _onboarding, _parse_args


@pytest.fixture
def fake_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", lambda: home)
    config_dir = home / ".loongcli"
    config_dir.mkdir(parents=True)
    (config_dir / "config.json").write_text(json.dumps({"providers": {}, "roles": {}}), encoding="utf-8")
    return home


def _config_data(home) -> dict:
    return json.loads((home / ".loongcli" / "config.json").read_text(encoding="utf-8"))


class TestOnboarding:
    def test_enter_all_the_way_gives_deepseek(self, fake_home):
        """DS-first：回车到底（选默认、默认模型、不配第二供应商）即可用。"""
        console = Console(quiet=True)
        # 顺序：供应商选择、API Key、模型、第二供应商
        with patch("builtins.input", side_effect=["", "sk-test123", "", ""]):
            result = _onboarding(console, Config.load())

        data = _config_data(fake_home)
        assert data["providers"]["deepseek"]["api_key"] == "sk-test123"
        # 默认主力 deepseek-flash（用户 11-23：比 v4-pro 好），原生支持看图 → 向导写上 vision
        assert data["roles"]["main"] == {
            "provider": "deepseek", "model": "deepseek-flash",
            "thinking": True, "reasoning_effort": "max", "vision": True,
        }
        assert data["roles"]["sub"]["vision"] is True
        assert data["roles"]["utility"]["model"] == "deepseek-flash"
        # 不再写顶层旧字段：key 只在 providers 里出现一次（todo 29.2）
        assert not any(k in data for k in ("api_key", "model", "base_url"))
        # 返回的 Config 已加载新结构
        assert "deepseek" in result.providers
        assert result.role_bindings["main"].model == "deepseek-flash"
        assert result.role_bindings["main"].vision is True

    def test_deepseek_v4_pro_has_no_vision(self, fake_home):
        """官方：deepseek-v4-pro 不支持 Vision，不能写 vision=true（否则发图会被拒）。"""
        console = Console(quiet=True)
        with patch("builtins.input", side_effect=["", "sk-p", "deepseek-v4-pro", ""]):
            _onboarding(console, Config.load())
        data = _config_data(fake_home)
        assert data["roles"]["main"]["model"] == "deepseek-v4-pro"
        assert "vision" not in data["roles"]["main"]

    def test_qwen_provider(self, fake_home):
        console = Console(quiet=True)
        # 顺序：供应商、key、模型、主力看图（y）、第二供应商
        with patch("builtins.input", side_effect=["2", "sk-q", "", "y", ""]):
            _onboarding(console, Config.load())
        data = _config_data(fake_home)
        assert "dashscope" in data["providers"]["qwen"]["base_url"]
        assert data["roles"]["main"]["model"] == "qwen3.7-plus"
        assert data["roles"]["main"]["vision"] is True

    def test_custom_provider_asks_name_url_model(self, fake_home):
        console = Console(quiet=True)
        with patch("builtins.input", side_effect=[
            "3", "glm", "https://open.bigmodel.cn/api/paas/v4", "sk-glm", "glm-5", "", "",  # 看图默认 N
        ]):
            _onboarding(console, Config.load())
        data = _config_data(fake_home)
        assert data["providers"]["glm"]["base_url"] == "https://open.bigmodel.cn/api/paas/v4"
        assert data["roles"]["main"] == {
            "provider": "glm", "model": "glm-5", "thinking": True, "reasoning_effort": "max",
        }
        # 非 deepseek 供应商：utility 与主力同模型
        assert data["roles"]["utility"]["model"] == "glm-5"

    def test_second_provider_vision_role(self, fake_home):
        """双供应商支线：第二供应商记成独立 vision 角色，不动主力。"""
        console = Console(quiet=True)
        with patch("builtins.input", side_effect=[
            "", "sk-d", "", "y",      # deepseek 主力
            "", "sk-q", "", "",       # 第二供应商：qwen 默认、key、默认模型、vision 默认 Y
        ]):
            _onboarding(console, Config.load())
        data = _config_data(fake_home)
        assert set(data["providers"]) == {"deepseek", "qwen"}
        assert data["roles"]["main"]["provider"] == "deepseek"
        assert data["roles"]["vision"] == {
            "provider": "qwen", "model": "qwen3.7-plus", "vision": True,
        }

    def test_empty_key_returns_original(self, fake_home):
        console = Console(quiet=True)
        with patch("builtins.input", side_effect=["", ""]):
            result = _onboarding(console, Config.load())
        # 没输 key：原样返回、配置文件不动（仍是空 providers）
        assert result.providers == {}
        assert _config_data(fake_home) == {"providers": {}, "roles": {}}

    def test_keyboard_interrupt_returns_original(self, fake_home):
        console = Console(quiet=True)
        with patch("builtins.input", side_effect=KeyboardInterrupt):
            result = _onboarding(console, Config.load())
        assert result.providers == {}

    def test_eof_returns_original(self, fake_home):
        console = Console(quiet=True)
        with patch("builtins.input", side_effect=EOFError):
            result = _onboarding(console, Config.load())
        assert result.providers == {}

    def test_invalid_choice_defaults_to_deepseek(self, fake_home):
        console = Console(quiet=True)
        with patch("builtins.input", side_effect=["9", "sk-x", "", ""]):
            _onboarding(console, Config.load())
        data = _config_data(fake_home)
        assert "deepseek" in data["providers"]


def test_auto_permissions_flag_parsed(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["loongcli", "--auto-permissions"])
    args = _parse_args()
    assert args.auto_permissions is True
    assert args.dangerously_skip_permissions is False


def test_auto_and_skip_permissions_mutually_exclusive(monkeypatch):
    # 两档语义相反（审核 vs 全放行），同时给是用户误操作，直接报错退出而不是悄悄选一个
    monkeypatch.setattr(sys, "argv", ["loongcli", "--auto-permissions", "--dangerously-skip-permissions"])
    with pytest.raises(SystemExit):
        _parse_args()


def test_setup_flag_parsed(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["loongcli", "--setup"])
    args = _parse_args()
    assert args.setup is True


def test_setup_strips_legacy_top_level_fields(fake_home):
    """--setup 也是旧配置的迁移入口：旧配置读不通（Config.load 报错），向导照样能跑，写完旧字段消失、能正常加载。"""
    from loongcli.core.config import ConfigError
    path = fake_home / ".loongcli" / "config.json"
    path.write_text(json.dumps({"api_key": "sk-old", "model": "deepseek-v4-flash", "base_url": "https://api.deepseek.com",
                                "skill_dirs": ["D:/skills"]}), encoding="utf-8")
    with pytest.raises(ConfigError):
        Config.load()
    with patch("builtins.input", side_effect=["", "sk-new", "", ""]):
        result = _onboarding(Console(quiet=True), Config())
    data = _config_data(fake_home)
    assert not any(k in data for k in ("api_key", "model", "base_url"))
    assert data["skill_dirs"] == ["D:/skills"]  # 无关字段原样保留
    assert result.providers["deepseek"].api_key == "sk-new"
