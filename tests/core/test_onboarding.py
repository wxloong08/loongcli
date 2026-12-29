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
    def test_enter_all_the_way_gives_deepseek_in_three_steps(self, fake_home):
        """DS-first：主力自带看图时 3 步直达（选默认供应商、粘贴 Key、确认默认模型），不再追问第二供应商。"""
        console = Console(quiet=True)
        with patch("builtins.input", side_effect=["", "sk-test123", ""]) as mock_in:
            result = _onboarding(console, Config.load())
        assert mock_in.call_count == 3

        data = _config_data(fake_home)
        assert data["providers"]["deepseek"]["api_key"] == "sk-test123"
        assert data["roles"]["main"] == {
            "provider": "deepseek", "model": "deepseek-flash",
            "thinking": True, "reasoning_effort": "max", "vision": True,
        }
        assert data["roles"]["sub"]["vision"] is True
        assert data["roles"]["sub"]["thinking"] is False
        assert data["roles"]["utility"]["model"] == "deepseek-flash"
        assert not any(k in data for k in ("api_key", "model", "base_url"))
        assert "deepseek" in result.providers
        assert result.role_bindings["main"].model == "deepseek-flash"
        assert result.role_bindings["main"].vision is True

    def test_gemini_preset_aligns_xhigh_and_low_sub_without_snap_warning(self, fake_home):
        """Gemini 预设（选项 2）：自动写 xhigh 思考档与 vision=True；sub/utility 因不可关思考显式写 low，启动零 snap 告警。"""
        from loongcli.core.model_caps import snap_llm
        from loongcli.core.provider import ModelRouter

        console = Console(quiet=True)
        with patch("builtins.input", side_effect=["2", "AIza-test", ""]) as mock_in:
            cfg = _onboarding(console, Config.load())
        assert mock_in.call_count == 3

        data = _config_data(fake_home)
        assert "generativelanguage.googleapis.com" in data["providers"]["gemini"]["base_url"]
        assert data["roles"]["main"] == {
            "provider": "gemini", "model": "gemini-4-neon",
            "thinking": True, "reasoning_effort": "xhigh", "vision": True,
        }
        assert data["roles"]["sub"] == {
            "provider": "gemini", "model": "gemini-4-neon",
            "thinking": True, "reasoning_effort": "low", "vision": True,
        }
        assert data["roles"]["utility"] == {
            "provider": "gemini", "model": "gemini-4-neon",
            "thinking": True, "reasoning_effort": "low",
        }
        # 启动时 snap_llm 不应产生任何档位不兼容告警
        llm = ModelRouter.from_config(cfg).client("main")
        assert snap_llm(cfg, llm) == ""

    def test_deepseek_v4_pro_has_no_vision(self, fake_home):
        """官方：deepseek-v4-pro 不支持 Vision，不写 vision=true，并询问是否补视觉供应商（回车跳过）。"""
        console = Console(quiet=True)
        with patch("builtins.input", side_effect=["", "sk-p", "deepseek-v4-pro", ""]):
            _onboarding(console, Config.load())
        data = _config_data(fake_home)
        assert data["roles"]["main"]["model"] == "deepseek-v4-pro"
        assert "vision" not in data["roles"]["main"]

    def test_qwen_provider_three_steps(self, fake_home):
        console = Console(quiet=True)
        # 选项 3 = Qwen（qwen3.7-plus 已知支持看图，3 步直达）
        with patch("builtins.input", side_effect=["3", "sk-q", ""]) as mock_in:
            _onboarding(console, Config.load())
        assert mock_in.call_count == 3
        data = _config_data(fake_home)
        assert "dashscope" in data["providers"]["qwen"]["base_url"]
        assert data["roles"]["main"]["model"] == "qwen3.7-plus"
        assert data["roles"]["main"]["reasoning_effort"] == "high"
        assert data["roles"]["main"]["vision"] is True

    def test_custom_provider_asks_name_url_model(self, fake_home):
        console = Console(quiet=True)
        with patch("builtins.input", side_effect=[
            "4", "glm", "https://open.bigmodel.cn/api/paas/v4", "sk-glm", "glm-5", "", "",  # 看图默认 N、不补第二供应商
        ]):
            _onboarding(console, Config.load())
        data = _config_data(fake_home)
        assert data["providers"]["glm"]["base_url"] == "https://open.bigmodel.cn/api/paas/v4"
        assert data["roles"]["main"] == {
            "provider": "glm", "model": "glm-5", "thinking": True, "reasoning_effort": "high",
        }
        # 非 deepseek 供应商：utility 与主力同模型
        assert data["roles"]["utility"]["model"] == "glm-5"

    def test_second_provider_vision_role_when_main_lacks_vision(self, fake_home):
        """主力无视觉（如 deepseek-v4-pro）时可选补充独立 vision 角色，不动主力。"""
        console = Console(quiet=True)
        with patch("builtins.input", side_effect=[
            "", "sk-d", "deepseek-v4-pro", "y",   # deepseek-v4-pro 无视觉 → 选 y 补视觉供应商
            "3", "sk-q", "",                      # 选 3 = Qwen（qwen3.7-plus 自动识别 vision=True）
        ]):
            _onboarding(console, Config.load())
        data = _config_data(fake_home)
        assert set(data["providers"]) == {"deepseek", "qwen"}
        assert data["roles"]["main"]["provider"] == "deepseek"
        assert data["roles"]["vision"] == {
            "provider": "qwen", "model": "qwen3.7-plus", "vision": True,
        }

    def test_prompt_secret_uses_password_mask_in_real_tty(self, monkeypatch):
        """真实交互终端（未 patch builtins.input 且 stdin/stdout 均为 tty）下走 prompt_toolkit 星号掩码。"""
        from loongcli.main import _prompt_secret

        monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
        monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
        captured: dict = {}

        def fake_pt_prompt(label, **kwargs):
            captured["label"] = label
            captured["kwargs"] = kwargs
            return "  sk-masked-999  "

        with patch("prompt_toolkit.prompt", side_effect=fake_pt_prompt):
            got = _prompt_secret("  2. 粘贴 API Key: ")
        assert got == "sk-masked-999"
        assert captured["kwargs"].get("is_password") is True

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
        with patch("builtins.input", side_effect=["9", "sk-x", ""]):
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


def test_sanitize_windows_vt_term_clears_inherited_dumb_only_when_vt100(monkeypatch):
    """Windows 真实 VT100 控制台继承了父进程 TERM=dumb 时自动剥除防模态框死锁；非 VT100 或正常 TERM 不动。"""
    from loongcli import main as main_mod

    monkeypatch.setattr(main_mod.sys, "platform", "win32")
    monkeypatch.setenv("TERM", "dumb")
    with patch("prompt_toolkit.output.windows10.is_win_vt100_enabled", return_value=False):
        assert main_mod._sanitize_windows_vt_term() is False
        assert main_mod.os.environ.get("TERM") == "dumb"

    with patch("prompt_toolkit.output.windows10.is_win_vt100_enabled", return_value=True):
        assert main_mod._sanitize_windows_vt_term() is True
        assert "TERM" not in main_mod.os.environ

    monkeypatch.setenv("TERM", "xterm-256color")
    with patch("prompt_toolkit.output.windows10.is_win_vt100_enabled", return_value=True):
        assert main_mod._sanitize_windows_vt_term() is False
        assert main_mod.os.environ.get("TERM") == "xterm-256color"


@pytest.mark.asyncio
async def test_prompt_secret_inside_running_event_loop_emits_zero_runtime_warning():
    """复现 VPS 实测 bug：_async_main() 已启动事件循环时调用真实 PromptSession(is_password=True)，
    必须走 in_thread=True，零 RuntimeWarning 且自动剥除外层引号与 Bearer 前缀。"""
    import gc
    import warnings
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from loongcli.main import _prompt_secret

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with create_pipe_input() as inp:
            inp.send_text("  'Bearer sk-real-tty-98765'  \n")
            got = _prompt_secret("  2. 粘贴 API Key: ", _input=inp, _output=DummyOutput())
            gc.collect()
    assert got == "sk-real-tty-98765"


@pytest.mark.asyncio
async def test_select_option_tty_arrow_keys_digits_and_cancel_inside_running_loop():
    """运行中事件循环内，方向键菜单支持 ↓+Enter、数字键定位+Enter（不漏多余换行）与 Esc 取消，且零 RuntimeWarning。"""
    import gc
    import warnings
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from loongcli.main import _select_option_tty

    items = [("DeepSeek", "推荐"), ("Gemini", "Google"), ("Qwen / 百炼", "阿里云"), ("自定义端点", "OpenAI 兼容")]
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with create_pipe_input() as inp:
            inp.send_text("\x1b[B\r")  # ↓ + Enter → Gemini (index 1)
            assert _select_option_tty("选供应商", items, _input=inp, _output=DummyOutput()) == 1

            inp.send_text("3\r")       # 数字 3 定位 + Enter → Qwen (index 2)
            assert _select_option_tty("选供应商", items, _input=inp, _output=DummyOutput()) == 2

            inp.send_text("\x1b")      # Esc → KeyboardInterrupt
            with pytest.raises(KeyboardInterrupt):
                _select_option_tty("选供应商", items, _input=inp, _output=DummyOutput())
            gc.collect()


def test_onboarding_probe_catches_truncated_key_and_allows_repaste(fake_home):
    """少粘几位错 Key 触发 401 时当场提示并允许立即重粘正确 Key，最终落盘正确 Key。"""
    probed: list[tuple[str, str]] = []

    def fake_probe(base_url: str, key: str) -> tuple[str, str]:
        probed.append((base_url, key))
        if key == "sk-short-bad":
            return "auth_error", "HTTP 401"
        return "ok", ""

    console = Console(quiet=True)
    with patch("builtins.input", side_effect=["1", "sk-short-bad", "sk-valid-full-key", ""]):
        cfg = _onboarding(console, Config.load(), probe_fn=fake_probe)

    assert [k for _, k in probed] == ["sk-short-bad", "sk-valid-full-key"]
    assert cfg.providers["deepseek"].api_key == "sk-valid-full-key"
    assert _config_data(fake_home)["providers"]["deepseek"]["api_key"] == "sk-valid-full-key"


def test_onboarding_probe_failure_allows_enter_to_skip_and_keep_key(fake_home):
    """401 提示后直接回车可跳过在线校验并保留刚才输入的 Key，不锁死离线/特殊中转网关用户。"""
    console = Console(quiet=True)
    with patch("builtins.input", side_effect=["1", "sk-keep-me", "", ""]):
        cfg = _onboarding(console, Config.load(), probe_fn=lambda _u, _k: ("auth_error", "HTTP 401"))
    assert cfg.providers["deepseek"].api_key == "sk-keep-me"


def test_probe_provider_key_classifies_auth_vs_skipped(monkeypatch):
    """_probe_provider_key：401/403 与 Gemini 400 API key not valid 归为 auth_error；404/网络异常归为 skipped。"""
    from loongcli.main import _probe_provider_key

    class FakeErr(Exception):
        def __init__(self, code: int | None, msg: str):
            super().__init__(msg)
            self.status_code = code
            self.body = {"error": {"message": msg}}

    state = {"err": None}

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        @property
        def models(self):
            return self

        def list(self):
            if state["err"] is not None:
                raise state["err"]
            return []

    monkeypatch.setattr("openai.OpenAI", FakeClient)

    assert _probe_provider_key("https://api.deepseek.com", "sk-ok") == ("ok", "")
    state["err"] = FakeErr(401, "Authentication Fails")
    assert _probe_provider_key("https://api.deepseek.com", "sk-bad")[0] == "auth_error"
    state["err"] = FakeErr(400, "API key not valid. Please pass a valid API key.")
    assert _probe_provider_key("https://generativelanguage.googleapis.com/v1beta/openai/", "AIza-bad")[0] == "auth_error"
    state["err"] = FakeErr(404, "Not Found")
    assert _probe_provider_key("https://proxy.example.com/v1", "sk-x")[0] == "skipped"
    state["err"] = RuntimeError("ConnectTimeout")
    assert _probe_provider_key("https://proxy.example.com/v1", "sk-x")[0] == "skipped"
