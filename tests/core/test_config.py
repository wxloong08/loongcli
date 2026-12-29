"""config.json 结构（todo 29.2，2026-12-03）：只认 providers + roles（+ 引用 provider 的 models）。

不做向后兼容：顶层 api_key/model/base_url 等旧字段、DEEPSEEK_API_KEY 等隐式环境变量一律不再生效，
读到旧字段明确报错；provider 的 key 二选一——api_key 或 api_key_env（同时写、或环境变量缺失/为空都报错）。
"""
import json
from pathlib import Path

import pytest

from loongcli.core.config import LEGACY_TOP_LEVEL_KEYS, Config, ConfigError, parse_token_size

DS = {"base_url": "https://api.deepseek.com", "api_key": "sk-ds"}
MAIN = {"provider": "ds", "model": "deepseek-flash"}


def _load(tmp_path, data) -> Config:
    p = tmp_path / "config.json"
    p.write_text(json.dumps(data) if not isinstance(data, str) else data, encoding="utf-8")
    return Config.load(path=p)


def test_defaults_when_file_missing():
    cfg = Config.load(path=Path("/nonexistent/config.json"))
    assert cfg.providers == {} and cfg.role_bindings == {} and cfg.mcp_servers == {}


def test_load_providers_roles_and_mcp(tmp_path):
    cfg = _load(tmp_path, {
        "providers": {"ds": DS},
        "roles": {"main": {**MAIN, "thinking": True, "reasoning_effort": "high", "context_window": "1M", "vision": True}},
        "mcpServers": {"demo": {"command": "python", "args": ["s.py"]}},
    })
    assert cfg.providers["ds"].api_key == "sk-ds"
    m = cfg.role_bindings["main"]
    assert (m.provider, m.model, m.thinking, m.reasoning_effort, m.context_window, m.vision) == (
        "ds", "deepseek-flash", True, "high", 1_000_000, True)
    assert "demo" in cfg.mcp_servers


def test_role_vision_defaults_false(tmp_path):
    cfg = _load(tmp_path, {"providers": {"ds": DS}, "roles": {"main": MAIN, "utility": MAIN}})
    assert cfg.role_bindings["utility"].vision is False


def test_invalid_json_fails_fast(tmp_path):
    """坏 JSON 不再静默当成空配置（否则会被当成首次运行、向导整份覆盖）。"""
    with pytest.raises(ConfigError, match="不是合法 JSON"):
        _load(tmp_path, "{broken")


def test_malformed_token_size_does_not_crash(tmp_path):
    cfg = _load(tmp_path, {"providers": {"ds": DS}, "roles": {"main": {**MAIN, "context_window": "abc"}}})
    assert cfg.role_bindings["main"].context_window == 0


@pytest.mark.parametrize("key", LEGACY_TOP_LEVEL_KEYS)
def test_legacy_top_level_keys_rejected(tmp_path, key):
    with pytest.raises(ConfigError, match=key):
        _load(tmp_path, {key: "x", "providers": {"ds": DS}, "roles": {"main": MAIN}})


def test_implicit_env_vars_no_longer_read(tmp_path, monkeypatch):
    """DEEPSEEK_API_KEY / DSCLI_MODEL 不再隐式生效：要从环境变量读 key 就显式写 api_key_env。"""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-env")
    monkeypatch.setenv("DSCLI_MODEL", "env-model")
    cfg = _load(tmp_path, {"providers": {"ds": DS}, "roles": {"main": MAIN}})
    assert cfg.providers["ds"].api_key == "sk-ds"
    assert cfg.role_bindings["main"].model == "deepseek-flash"


# ── providers：base_url 必填；key 二选一 ──

def test_api_key_env_reads_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_DS_KEY", "sk-from-env")
    cfg = _load(tmp_path, {"providers": {"ds": {"base_url": "https://api.deepseek.com", "api_key_env": "MY_DS_KEY"}},
                           "roles": {"main": MAIN}})
    assert cfg.providers["ds"].api_key == "sk-from-env"


@pytest.mark.parametrize("env_value", [None, "", "   "])
def test_api_key_env_missing_or_empty_fails(tmp_path, monkeypatch, env_value):
    if env_value is None:
        monkeypatch.delenv("MY_DS_KEY", raising=False)
    else:
        monkeypatch.setenv("MY_DS_KEY", env_value)
    with pytest.raises(ConfigError, match="MY_DS_KEY.*不存在或为空"):
        _load(tmp_path, {"providers": {"ds": {"base_url": "https://x", "api_key_env": "MY_DS_KEY"}},
                         "roles": {"main": MAIN}})


def test_api_key_and_api_key_env_mutually_exclusive(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_DS_KEY", "sk-env")
    with pytest.raises(ConfigError, match="不能同时写 api_key 和 api_key_env"):
        _load(tmp_path, {"providers": {"ds": {"base_url": "https://x", "api_key": "sk", "api_key_env": "MY_DS_KEY"}},
                         "roles": {"main": MAIN}})


def test_api_key_env_blank_name_fails(tmp_path):
    with pytest.raises(ConfigError, match="非空的环境变量名"):
        _load(tmp_path, {"providers": {"ds": {"base_url": "https://x", "api_key_env": ""}}, "roles": {"main": MAIN}})


def test_provider_without_key_allowed_for_local_endpoints(tmp_path):
    cfg = _load(tmp_path, {"providers": {"ds": {"base_url": "http://localhost:11434/v1"}}, "roles": {"main": MAIN}})
    assert cfg.providers["ds"].api_key == ""


def test_provider_missing_base_url_fails(tmp_path):
    with pytest.raises(ConfigError, match="providers.ds 缺少 base_url"):
        _load(tmp_path, {"providers": {"ds": {"api_key": "sk"}}, "roles": {"main": MAIN}})


# ── roles：main 必填；每个角色必须引用存在的 provider ──

@pytest.mark.parametrize("role,needle", [
    ({"model": "m"}, "缺少 provider"),
    ({"provider": "nope", "model": "m"}, "provider「nope」不存在"),
    ({"provider": "ds"}, "缺少 model"),
])
def test_role_errors(tmp_path, role, needle):
    with pytest.raises(ConfigError, match=needle):
        _load(tmp_path, {"providers": {"ds": DS}, "roles": {"main": role}})


def test_providers_without_main_role_fails(tmp_path):
    with pytest.raises(ConfigError, match="缺少 roles.main"):
        _load(tmp_path, {"providers": {"ds": DS}, "roles": {"utility": MAIN}})


def test_compact_threshold_from_string(tmp_path):
    cfg = _load(tmp_path, {"providers": {"ds": DS}, "roles": {"main": MAIN}, "compact_threshold": "128k"})
    assert cfg.compact_threshold == 128000


class TestAutoCreateConfig:
    def test_creates_template_without_legacy_fields(self, tmp_path, monkeypatch):
        fake_home = tmp_path / "home"
        monkeypatch.setattr(Path, "home", lambda: fake_home)
        Config.load()
        data = json.loads((fake_home / ".loongcli" / "config.json").read_text(encoding="utf-8"))
        assert data["providers"] == {} and data["roles"] == {}
        assert not any(k in data for k in LEGACY_TOP_LEVEL_KEYS)

    def test_does_not_overwrite_existing(self, tmp_path, monkeypatch):
        fake_home = tmp_path / "home"
        monkeypatch.setattr(Path, "home", lambda: fake_home)
        path = fake_home / ".loongcli" / "config.json"
        path.parent.mkdir(parents=True)
        original = {"providers": {"ds": DS}, "roles": {"main": MAIN}}
        path.write_text(json.dumps(original), encoding="utf-8")
        cfg = Config.load()
        assert cfg.providers["ds"].api_key == "sk-ds"
        assert json.loads(path.read_text(encoding="utf-8")) == original

    def test_custom_path_skips_creation(self):
        assert Config.load(path=Path("/nonexistent/config.json")).providers == {}


class TestParseTokenSize:
    def test_plain_int(self):
        assert parse_token_size(131072) == 131072
        assert parse_token_size(0) == 0

    def test_k_suffix_lower(self):
        assert parse_token_size("128k") == 128000
        assert parse_token_size("1k") == 1000

    def test_k_suffix_upper(self):
        assert parse_token_size("128K") == 128000

    def test_m_suffix(self):
        assert parse_token_size("1M") == 1_000_000
        assert parse_token_size("1m") == 1_000_000
        assert parse_token_size("1.5M") == 1_500_000

    def test_b_suffix(self):
        assert parse_token_size("2B") == 2_000_000_000
        assert parse_token_size("0.5B") == 500_000_000

    def test_no_suffix(self):
        assert parse_token_size("65536") == 65536

    def test_whitespace(self):
        assert parse_token_size(" 1M ") == 1_000_000

    def test_empty(self):
        assert parse_token_size("") == 0
        assert parse_token_size(0) == 0

    def test_zero_value(self):
        assert parse_token_size("0") == 0
        assert parse_token_size("0k") == 0

    def test_invalid_raises(self):
        with pytest.raises(ValueError, match="无法解析"):
            parse_token_size("abc")
        with pytest.raises(ValueError, match="无法解析"):
            parse_token_size("1X")


def test_verify_loop_defaults_false_and_can_opt_in(tmp_path):
    """verify_loop 参照 auto_recall 默认关闭，可在 config.json 显式设为 true 开启。"""
    assert Config().verify_loop is False
    cfg_default = _load(tmp_path, {"providers": {"ds": DS}, "roles": {"main": MAIN}})
    assert cfg_default.verify_loop is False

    cfg_on = _load(tmp_path, {"providers": {"ds": DS}, "roles": {"main": MAIN}, "verify_loop": True})
    assert cfg_on.verify_loop is True


def test_auto_extract_defaults_false_and_can_opt_in(tmp_path):
    """auto_extract 参照 auto_recall 默认关闭，可在 config.json 显式设为 true 开启。"""
    assert Config().auto_extract is False
    cfg_default = _load(tmp_path, {"providers": {"ds": DS}, "roles": {"main": MAIN}})
    assert cfg_default.auto_extract is False

    cfg_on = _load(tmp_path, {"providers": {"ds": DS}, "roles": {"main": MAIN}, "auto_extract": True})
    assert cfg_on.auto_extract is True


def test_atomic_write_config_leaves_no_tmp(tmp_path):
    """config.json 采用同目录临时文件 + os.replace 原子替换，不留 .tmp 且可正常加载。"""
    from loongcli.core.config import atomic_write_config
    import json

    cfg_path = tmp_path / "config.json"
    payload = json.dumps({"providers": {"ds": DS}, "roles": {"main": MAIN}}, ensure_ascii=False)
    atomic_write_config(cfg_path, payload)
    assert cfg_path.exists()
    assert [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []
    assert Config.load(cfg_path).providers["ds"].base_url == DS["base_url"]


