from __future__ import annotations
import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _safe_token_size(value: Any, field_name: str = "") -> int:
    """load 里用的容错版 parse_token_size：畸形值（如 context_window: "abc"）记一条
    警告并按 0（自动）处理，而不是让一个配置打字击穿整个启动。"""
    try:
        return parse_token_size(value)
    except ValueError as e:
        logger.warning("config %s 解析失败，按自动处理：%s", field_name or "token 字段", e)
        return 0


def parse_token_size(value: Any) -> int:
    """Parse human-readable token sizes like '128k', '1M', '1.5M', or plain ints."""
    if isinstance(value, (int, float)):
        return int(value)
    if not isinstance(value, str):
        return 0
    value = value.strip().upper()
    if not value:
        return 0
    match = re.match(r'^([\d.]+)\s*(K|M|B)?$', value)
    if not match:
        raise ValueError(f"无法解析 token 大小: {value!r}，支持格式如 128k, 1M, 2B")
    num = float(match.group(1))
    unit = match.group(2)
    multiplier = {"K": 1000, "M": 1_000_000, "B": 1_000_000_000}.get(unit, 1)
    return int(num * multiplier)


@dataclass
class ModelProfile:
    """命名快捷方式（config.json 的 models 段）：引用 providers 里的一个 provider + 模型名 + vision。

    key 和 base_url 只写在 providers 里一次，profile 不再自带（2026-12-03 todo 29：同一个 key 曾在
    providers、顶层、profile 里各写一份；profile 缺 key 时还会沿用当前 key 发给别家端点）。
    """
    model: str
    provider: str = ""
    # 与 role 的 vision 同义：显式声明才放图片进来（默认 False，同 role）
    vision: bool = False
    # 读配置时发现的问题（如 profile 里直接写了 api_key/base_url），用到这个 profile 时明确报错
    error: str = ""
    # 可选：这个模型的思考档位（如 ["off", "low", "high", "max"]，"off" 表示能关思考），覆盖内置能力表（todo 37）
    thinking_levels: tuple[str, ...] | None = None


class ProfileError(ValueError):
    """profile 无法解析：不存在、没写 provider、引用的 provider 不存在或没有 key。"""


@dataclass(frozen=True)
class ResolvedProfile:
    model: str
    api_key: str
    base_url: str
    vision: bool


def resolve_profile(cfg: "Config", name: str) -> ResolvedProfile:
    """把 profile 名解析成可直接用于 LLMClient.switch 的参数。

    --profile 和 TUI 的 /model <profile> 都走这里。任何一处对不上都抛 ProfileError，
    绝不回退到默认 provider 或当前 key——回退正是此前把 DeepSeek 的 key 发给别家端点的根源。
    """
    profile = cfg.get_profile(name)
    if profile is None:
        raise ProfileError(f"未找到 profile「{name}」（已配置：{', '.join(cfg.list_profiles()) or '无'}）")
    if profile.error:
        raise ProfileError(f"profile「{name}」配置有误：{profile.error}")
    if not profile.provider:
        raise ProfileError(f"profile「{name}」缺少 provider 字段：profile 必须引用 providers 段里的一个 provider")
    prov = cfg.providers.get(profile.provider)
    if prov is None:
        raise ProfileError(f"profile「{name}」引用的 provider「{profile.provider}」不存在"
                           f"（已配置的 provider：{', '.join(cfg.providers) or '无'}）")
    if not prov.api_key:
        raise ProfileError(f"provider「{profile.provider}」没有配置 api_key")
    return ResolvedProfile(model=profile.model, api_key=prov.api_key, base_url=prov.base_url, vision=profile.vision)


class ConfigError(ValueError):
    """config.json 结构不合法：旧字段、provider/role 引用对不上、key 的写法冲突等。启动时直接报错退出。"""


# 2026-12-03 起不再支持的顶层字段（todo 29.2，用户决定不做向后兼容）：模型与 key 一律写在 providers + roles 里。
# 读到就明确报错，不静默忽略——「看着像生效、其实不生效」正是要消灭的混乱
LEGACY_TOP_LEVEL_KEYS = ("api_key", "model", "base_url", "sub_model", "model_max_tokens", "thinking", "reasoning_effort")



def _parse_thinking_levels(profile: str, raw) -> tuple[str, ...] | None:
    """models.<profile>.thinking_levels：非空、元素是非空字符串、不重复。写错启动就报错（和其他字段同一规矩）。"""
    if raw is None:
        return None
    if not isinstance(raw, list) or not raw or not all(isinstance(x, str) and x.strip() for x in raw):
        raise ConfigError(f"models.{profile}.thinking_levels 必须是非空的字符串列表，如 [\"off\", \"low\", \"high\", \"max\"]")
    levels = tuple(x.strip() for x in raw)
    if len(set(levels)) != len(levels):
        raise ConfigError(f"models.{profile}.thinking_levels 里有重复的档位：{list(levels)}")
    return levels

@dataclass
class Config:
    compact_threshold: int = 0  # 0 = auto (model context - 13K summary reserve)
    mcp_servers: dict[str, dict[str, Any]] = field(default_factory=dict)
    hooks: dict[str, Any] = field(default_factory=dict)
    skill_dirs: list[str] = field(default_factory=list)
    # 每轮自动召回（小模型按描述挑记忆注入）。默认关：实测精度 39%，改为索引全量常驻、主模型按需 recall
    # （2026-12-02 todo 27.3，bench/recall_c_eval.py）。设 true 可恢复旧行为
    auto_recall: bool = False
    # 会话退出时自动抽取记忆。默认关：与主对话 memorize 重叠，实跑中易产出一次性个案/过程噪音，
    # 改为只靠主模型克制调用 memorize；设 true 可按需开启
    auto_extract: bool = False
    # 每条用户消息末尾附一行「对照记忆」提醒（todo 30 方案 D）。默认开；记忆库为空时不附
    memory_reminder: bool = True
    # 改代码收尾前未跑测试时的单次验证提醒。默认关：278 会话实证复盘显示强模型自测基率 >98%，
    # 砍 3 轮重试改单次提醒后的近一月 150+ 会话共触发 6 次、6/6 全为误报（贝叶斯基率倒挂，
    # 每次误报多耗一轮完整上下文并打断回合节奏）。设 true 可在无人值守跑分等场景按需启用
    verify_loop: bool = False
    model_profiles: dict[str, ModelProfile] = field(default_factory=dict)
    providers: dict[str, Any] = field(default_factory=dict)
    role_bindings: dict[str, Any] = field(default_factory=dict)

    def get_profile(self, name: str) -> ModelProfile | None:
        return self.model_profiles.get(name)

    def list_profiles(self) -> list[str]:
        return list(self.model_profiles.keys())

    @classmethod
    def load(cls, path: Path | None = None) -> Config:
        """读取并校验 config.json。结构不合法时抛 ConfigError（消息写明哪个字段、怎么改），不静默兜底。

        结构（todo 29，2026-12-03）：
          providers.<名字> = {base_url, api_key 或 api_key_env 二选一}
          roles.<main|sub|utility|…> = {provider, model, thinking, reasoning_effort, context_window, vision}
          models.<profile 名> = {provider, model, vision}   # 命名快捷方式，--profile / /model 用
        roles.main 必填；sub、utility 缺省时沿用 main 的 provider 和模型、关思考。
        """
        default = path is None
        path = path or Path.home() / ".loongcli" / "config.json"
        if default:
            cls._ensure_config_dir(path)
        file_data: dict[str, Any] = {}
        if path.exists():
            try:
                file_data = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as e:
                # 此前静默当成空配置——坏掉的配置会被当成「首次运行」，向导再整份覆盖掉
                raise ConfigError(f"{path} 读取失败或不是合法 JSON：{e}") from e

        legacy = [k for k in LEGACY_TOP_LEVEL_KEYS if k in file_data]
        if legacy:
            raise ConfigError(
                f"{path} 顶层的 {', '.join(legacy)} 已不再支持：模型和 key 一律写在 providers + roles 里。"
                "运行 loongcli --setup 可重新生成，或按 README「配置」一节手改")

        from loongcli.core.provider import ProviderConfig, RoleBinding
        providers: dict[str, ProviderConfig] = {}
        for name, pdata in (file_data.get("providers") or {}).items():
            providers[name] = _parse_provider(name, pdata)

        role_bindings: dict[str, RoleBinding] = {}
        for name, rdata in (file_data.get("roles") or {}).items():
            if not isinstance(rdata, dict):
                raise ConfigError(f"roles.{name} 必须是对象")
            prov, model = rdata.get("provider"), rdata.get("model")
            if not prov:
                raise ConfigError(f"roles.{name} 缺少 provider 字段")
            if prov not in providers:
                raise ConfigError(f"roles.{name} 引用的 provider「{prov}」不存在"
                                  f"（已配置的 provider：{', '.join(providers) or '无'}）")
            if not model:
                raise ConfigError(f"roles.{name} 缺少 model 字段")
            role_bindings[name] = RoleBinding(
                provider=prov,
                model=model,
                thinking=rdata.get("thinking", False),
                reasoning_effort=rdata.get("reasoning_effort", "max"),
                context_window=_safe_token_size(rdata.get("context_window", 0), f"roles.{name}.context_window"),
                vision=rdata.get("vision", False),
            )
        if providers and "main" not in role_bindings:
            raise ConfigError("已配置 providers，但缺少 roles.main：主模型必须指定 provider 和 model")

        profiles: dict[str, ModelProfile] = {}
        for name, pdata in (file_data.get("models") or {}).items():
            stray = [k for k in ("api_key", "base_url") if k in pdata]
            profiles[name] = ModelProfile(
                model=pdata.get("model", name),
                provider=pdata.get("provider", ""),
                vision=bool(pdata.get("vision", False)),
                thinking_levels=_parse_thinking_levels(name, pdata.get("thinking_levels")),
                error=(f"profile 里不能写 {'/'.join(stray)}，请写到 providers 段，profile 用 provider 字段引用"
                       if stray else ""),
            )

        return cls(
            compact_threshold=_safe_token_size(file_data.get("compact_threshold", 0), "compact_threshold"),
            skill_dirs=file_data.get("skill_dirs", []),
            auto_recall=bool(file_data.get("auto_recall", False)),
            auto_extract=bool(file_data.get("auto_extract", False)),
            memory_reminder=bool(file_data.get("memory_reminder", True)),
            verify_loop=bool(file_data.get("verify_loop", False)),
            mcp_servers=file_data.get("mcpServers", {}),
            hooks=file_data.get("hooks", {}),
            model_profiles=profiles,
            providers=providers,
            role_bindings=role_bindings,
        )

    @staticmethod
    def _ensure_config_dir(config_path: Path) -> None:
        config_dir = config_path.parent
        config_dir.mkdir(parents=True, exist_ok=True)
        if not config_path.exists():
            atomic_write_config(config_path, _DEFAULT_CONFIG)


def atomic_write_config(config_path: Path, content: str) -> None:
    """同目录临时文件 + os.replace 原子落盘（含 Windows 瞬时读锁短退避重试），防强关窗口写半截导致下次启动 ConfigError 拒绝运行。"""
    from loongcli.core.fs import atomic_write_text
    atomic_write_text(config_path, content, ensure_parent=True)


def _parse_provider(name: str, pdata: Any):
    """providers.<name>：base_url 必填；key 二选一——api_key（明文写在配置里）或 api_key_env（从环境变量读）。

    api_key_env 给容器、跑分这类场合用：key 只经环境变量传入，不落进配置文件（Harbor 适配器就是这样跑的）。
    两者同时写、或 api_key_env 指向的环境变量不存在 / 为空，都明确报错。两者都不写也允许（本地模型等不需要 key 的端点）。
    """
    from loongcli.core.provider import ProviderConfig
    if not isinstance(pdata, dict):
        raise ConfigError(f"providers.{name} 必须是对象")
    base_url = pdata.get("base_url")
    if not base_url:
        raise ConfigError(f"providers.{name} 缺少 base_url")
    has_key = bool(pdata.get("api_key"))
    env_var = pdata.get("api_key_env")
    if has_key and env_var:
        raise ConfigError(f"providers.{name} 不能同时写 api_key 和 api_key_env，二选一")
    if env_var is not None:
        if not isinstance(env_var, str) or not env_var.strip():
            raise ConfigError(f"providers.{name}.api_key_env 必须是非空的环境变量名")
        key = os.environ.get(env_var, "").strip()
        if not key:
            raise ConfigError(f"providers.{name} 指定从环境变量 {env_var} 读取 key，但该环境变量不存在或为空")
    else:
        key = pdata.get("api_key", "")
    return ProviderConfig(name=name, api_key=key, base_url=base_url)


_DEFAULT_CONFIG = json.dumps({
    "providers": {},
    "roles": {},
    "mcpServers": {},
    "hooks": {},
}, indent=2, ensure_ascii=False) + "\n"
