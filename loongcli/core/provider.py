from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from loongcli.core.llm import LLMClient

logger = logging.getLogger(__name__)

MODEL_CONTEXT_WINDOWS: dict[str, int] = {
    # deepseek-flash 是 2026-09 起的正式名（由 V4.1-Flash 承接）；旧名 deepseek-v4-flash 仍可用、同一模型。
    # 曾只登记旧名：配置写正式名时查不到、落到默认 128K，压缩提前约 8 倍触发
    "deepseek-flash": 1_048_576,
    "deepseek-v4-flash": 1_048_576,
    "deepseek-v4-pro": 1_048_576,
    # Gemini 4 全系（argon/carbon/hydrogen/neon）统一 1M 上下文，前缀匹配
    "gemini-4": 1_048_576,
    "gpt-4o": 128_000,
    "gpt-4o-mini": 128_000,
    "gpt-4.1": 1_048_576,
    "gpt-4.1-mini": 1_048_576,
    "gpt-4.1-nano": 1_048_576,
    "o3": 200_000,
    "o3-mini": 200_000,
    "o4-mini": 200_000,
    "claude-sonnet-4-6": 200_000,
    "claude-opus-4-6": 200_000,
    "claude-haiku-4-5": 200_000,
    # qwen 旗舰系（3.7/3.8/4 plus/max 均原生 1M，百炼官方；前缀匹配覆盖 -latest 等变体）
    "qwen3.7-plus": 1_048_576,
    "qwen3.7-max": 1_048_576,
    "qwen3.8-max": 1_048_576,
    "qwen4-max": 1_048_576,
}

DEFAULT_CONTEXT_WINDOW = 131_072


@dataclass
class ProviderConfig:
    """Authentication and endpoint for one API provider."""
    name: str
    api_key: str
    base_url: str

    @property
    def provider_type(self) -> str:
        """按 base_url 推断供应商类型，和 LLMClient 用同一个判断。
        这里原先另写了一份且没有 Gemini 分支：Gemini 兼容端点路径含 /openai/，被判成 openai。
        经 roles 建出来的 Gemini 客户端因此走了 openai 分支：思考参数发 reasoning_effort 而不是 thinking_config，
        include_thoughts 没开，思考期间流里没有内容、<thought> 也不拆（12-02「像卡死」同一症状）。
        thought_signature 回传不受影响（stream_collector 不看供应商类型），max→xhigh 也不受影响（openai 分支同样映射）。"""
        from loongcli.core.llm import _infer_provider
        return _infer_provider(self.base_url)


@dataclass
class RoleBinding:
    """Binds a role to a provider + model + parameters."""
    provider: str
    model: str
    thinking: bool = False
    reasoning_effort: str = "max"
    context_window: int = 0
    # 该 role 的模型是否具备视觉能力（能吃图片）。只认显式配置，不按模型名猜——
    # 原生多模态旗舰（如 qwen3.7-plus）名字里没 -vl-，名字表必然误判。
    vision: bool = False


def context_window(model: str, override: int = 0) -> int:
    """Return context window for a model. Override > 0 takes precedence."""
    if override > 0:
        return override
    for prefix, size in MODEL_CONTEXT_WINDOWS.items():
        if model.startswith(prefix):
            return size
    return DEFAULT_CONTEXT_WINDOW


class ModelRouter:
    """Route LLMClient instances by role (main / sub / utility).

    Lazily creates clients on first access and caches them.
    """

    def __init__(
        self,
        providers: dict[str, ProviderConfig],
        roles: dict[str, RoleBinding],
        cost_tracker=None,
    ):
        self._providers = providers
        self._roles = roles
        self._clients: dict[str, LLMClient] = {}
        self._cost_tracker = cost_tracker

    def bind_cost_tracker(self, cost_tracker) -> None:
        """绑定全会话共享 CostTracker，使各角色非流式 chat()（如 utility 审核/提取）自动按角色记账。"""
        self._cost_tracker = cost_tracker
        for role, client in self._clients.items():
            client.bind_cost_tracker(cost_tracker, role)

    def client(self, role: str = "main") -> "LLMClient":
        """Get or create an LLMClient for the given role."""
        if role in self._clients:
            return self._clients[role]

        # 没单独配置的角色（如 vision）沿用 main；不再有 _default 兜底 provider（todo 29.2）
        binding = self._roles.get(role) or self._roles.get("main")
        if not binding:
            raise ValueError("未配置 roles.main")
        provider = self._providers.get(binding.provider)
        if not provider:  # Config.load 已校验过引用，走到这里说明是直接构造的 router 配错了
            raise ValueError(f"角色「{role}」引用的 provider「{binding.provider}」不存在")

        from loongcli.core.llm import LLMClient
        client = LLMClient(
            api_key=provider.api_key,
            model=binding.model,
            base_url=provider.base_url,
            thinking=binding.thinking,
            reasoning_effort=binding.reasoning_effort,
            provider_type=provider.provider_type,
            vision=binding.vision,
            cost_tracker=self._cost_tracker,
            cost_role=role,
        )
        self._clients[role] = client
        return client

    def context_window_for_model(self, model: str, role: str = "main") -> int:
        """某个模型的上下文窗口。角色配置里的 context_window 只对该角色绑定的那个模型生效——
        会话中换成别的模型，就按别的模型算（否则压缩线还停在原模型的窗口上）。"""
        binding = self._roles.get(role) or self._roles.get("main")
        override = binding.context_window if binding and binding.model == model else 0
        return context_window(model, override)

    def context_window_for(self, role: str = "main") -> int:
        binding = self._roles.get(role) or self._roles.get("main")
        if not binding:
            return DEFAULT_CONTEXT_WINDOW
        return context_window(binding.model, binding.context_window)

    @classmethod
    def from_config(cls, cfg) -> ModelRouter:
        """由 Config 构建。providers / roles 已在 Config.load 校验过；sub、utility 缺省时复制 main、关思考
        （子代理和小模型调用默认不深度推理，与此前的默认值一致）。"""
        import dataclasses
        from loongcli.core.config import Config
        assert isinstance(cfg, Config)

        providers = dict(cfg.providers)
        roles = dict(cfg.role_bindings)
        main = roles.get("main")
        if main:
            for name in ("sub", "utility"):
                roles.setdefault(name, dataclasses.replace(main, thinking=False))
        return cls(providers=providers, roles=roles)
