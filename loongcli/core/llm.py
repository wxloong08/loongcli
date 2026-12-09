from __future__ import annotations
import asyncio
import logging
import random
from typing import AsyncIterator

import httpx
from openai import AsyncOpenAI

from loongcli.core.messages import inline_image_refs, strip_internal_keys

logger = logging.getLogger(__name__)

# 单次请求的图片配额。图片 token 成本高且不可部分截断，设上限防失控累积/巨图。
MAX_IMAGES_PER_REQUEST = 20
MAX_IMAGE_DATA_URL_CHARS = 15 * 1024 * 1024  # ~15MB base64 data URL（约 11MB 原图）

# openai SDK 默认 timeout 600s：流挂死（服务端停发但 TCP 未断）要等 10 分钟
# 才报错，TUI 体感就是"卡住"。read 超时是相邻 chunk 的间隔上限——thinking
# 阶段 reasoning delta 也在持续流动，180s 收不到任何字节必属挂死；connect
# 收紧到 10s 早失败早重试。
_TIMEOUT = httpx.Timeout(180.0, connect=10.0)


def count_and_validate_images(messages: list[dict]) -> int:
    """扫描 messages 里的 image_url 块，校验单图体积与总数量。返回图片总数。

    纯文本消息（content 非 list）直接跳过，开销可忽略。超限抛 ValueError，
    由调用方转成明确错误——图片是原子的，宁可提前拒绝也别让 API 端糊涂报错。
    """
    n = 0
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "image_url":
                continue
            n += 1
            url = (block.get("image_url") or {}).get("url", "")
            if isinstance(url, str) and len(url) > MAX_IMAGE_DATA_URL_CHARS:
                raise ValueError(
                    f"单张图片过大（{len(url) // 1024 // 1024}MB base64，"
                    f"上限 {MAX_IMAGE_DATA_URL_CHARS // 1024 // 1024}MB）"
                )
    if n > MAX_IMAGES_PER_REQUEST:
        raise ValueError(f"单次请求图片过多（{n} 张，上限 {MAX_IMAGES_PER_REQUEST}）")
    return n


def _rejects_temperature(e: Exception) -> bool:
    """请求是不是因为 temperature 参数被拒（400 且报错文字提到 temperature）。"""
    status = getattr(e, "status_code", None)
    return status == 400 and "temperature" in str(e).lower()


class LLMClient:
    def __init__(
        self,
        api_key: str,
        model: str = "deepseek-v4-flash",
        base_url: str = "https://api.deepseek.com",
        max_retries: int = 3,
        retry_delay: float = 1.0,
        thinking: bool = True,
        reasoning_effort: str = "max",
        provider_type: str = "",
        vision: bool = False,
    ):
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=_TIMEOUT)
        self.model = model
        self.base_url = base_url
        self._api_key = api_key
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.thinking = thinking
        self.reasoning_effort = reasoning_effort
        self._provider_type = provider_type or _infer_provider(base_url)
        # 该模型是否具备视觉能力（能吃图片）。由 role 配置显式传入，门控图片输入。
        self.vision = vision
        # 这个模型拒收过 temperature 参数（如部分推理模型）：之后的 chat 不再带，免得每次先吃一个 400
        self._temperature_unsupported = False

    def switch(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        vision: bool | None = None,
    ) -> None:
        """一致性切换模型/供应商：模型名、端点、密钥、provider_type、vision 一起更新。

        防两类半切换事故：换模型名不换 base_url（跨供应商 400）；vision 残留
        （把图喂给纯文本模型，或反向误拒）。base_url/api_key 未变时复用现有连接。
        vision 传 None 表示调用方明确"保持不变"（仅限同模型场景，谨慎使用）。
        """
        new_key = api_key or self._api_key
        new_url = base_url or self.base_url
        if new_url != self.base_url or new_key != self._api_key:
            self.client = AsyncOpenAI(api_key=new_key, base_url=new_url, timeout=_TIMEOUT)
            self.base_url = new_url
            self._api_key = new_key
        self.model = model
        self._provider_type = _infer_provider(self.base_url)
        self._temperature_unsupported = False     # 换了模型，重新试
        if vision is not None:
            self.vision = vision

    # cache_aware 属性已删（2026-07-19）：曾用于「压缩金字塔 vs 保前缀」的 provider 分流，
    # 金字塔删除后请求路径统一为保前缀发完整历史，分流失去消费者。provider 缓存实测
    # 结论（DS 1:120、qwen 稳态命中 72%）存档于 tests/e2e_cache.py。

    def _build_thinking_params(self, kwargs: dict, stream: bool = False) -> None:
        """Inject provider-specific thinking/reasoning parameters."""
        pt = self._provider_type
        # Qwen(dashscope 兼容)：思考模式用 extra_body.enable_thinking 控制，不认
        # reasoning_effort（它只接受 none/minimal/.../xhigh，发 max 会 400）。且思考
        # 模式要求流式，非流式一律关，避免"thinking mode requires stream"报错。
        if pt == "qwen":
            kwargs.setdefault("extra_body", {})["enable_thinking"] = bool(self.thinking and stream)
            return

        if not self.thinking:
            if pt == "deepseek":
                kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
            return

        if pt == "gemini":
            # Gemini 兼容端点：思考档走 thinking_config，不发 reasoning_effort（官方：两者同发会冲突）。
            # 流式时打开 include_thoughts：思考摘要以 <thought>…</thought> 包在 content 里流出，
            # 由 chat_stream 拆进 reasoning_content——否则思考期间整条流静默，TUI 看着像卡死（2026-12-02 dogfood）。
            # Gemini 3/4 的思考关不掉，thinking=False 时（上面已 return）沿用模型默认档
            level = {"max": "xhigh", "minimal": "low"}.get(self.reasoning_effort, self.reasoning_effort)
            kwargs["extra_body"] = {"extra_body": {"google": {"thinking_config": {
                "thinking_level": level, "include_thoughts": bool(stream)}}}}
        elif pt == "deepseek":
            kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
            kwargs["reasoning_effort"] = self.reasoning_effort
        elif pt == "openai":
            # max 是 DeepSeek 专有档位；OpenAI 与 Gemini（OpenAI 兼容端点）最高只到 xhigh，发 max 会 400
            effort = self.reasoning_effort
            kwargs["reasoning_effort"] = "xhigh" if effort == "max" else effort
        elif pt == "anthropic":
            budget = {"low": 2048, "medium": 8192, "high": 16384, "max": 32768}
            tokens = budget.get(self.reasoning_effort, 16384)
            kwargs["extra_body"] = {"thinking": {"type": "enabled", "budget_tokens": tokens}}

    async def chat(self, prompt: str, temperature: float | None = None) -> str:
        """单轮问答（审核、意图判断、摘要等侧路调用）。

        temperature：分类类调用（如自动审核）传 0 求确定性——2026-12-04 重放实验：审核带步骤原文时
        默认温度下 43 条里 9 条判定会翻转，temperature=0 只剩 1 条。注意 DeepSeek 思考模式下 temperature 不报错也不生效
        （官方文档），所以只对不开思考的角色有用——审核用的 utility 角色默认不开思考。模型拒收这个参数时（400 且报错提到
        temperature）去掉它立即重试、不占退避重试次数，并记住，之后的调用不再带。"""
        kwargs: dict = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        }
        if temperature is not None and not self._temperature_unsupported:
            kwargs["temperature"] = temperature
        self._build_thinking_params(kwargs)
        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = await self.client.chat.completions.create(**kwargs)
                return response.choices[0].message.content or ""
            except Exception as e:
                if "temperature" in kwargs and _rejects_temperature(e):
                    logger.warning("模型 %s 不接受 temperature 参数，去掉后重试（之后的调用不再带）", self.model)
                    self._temperature_unsupported = True
                    kwargs.pop("temperature")
                    try:
                        response = await self.client.chat.completions.create(**kwargs)
                        return response.choices[0].message.content or ""
                    except Exception as e2:  # noqa: BLE001 —— 去掉参数后仍失败：按普通失败走退避重试
                        e = e2
                last_error = e
                logger.warning("LLM chat failed (attempt %d/%d): %s", attempt, self.max_retries, e)
                if attempt < self.max_retries:
                    delay = self.retry_delay * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
                    await asyncio.sleep(delay)
        raise last_error

    async def chat_stream(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
    ) -> AsyncIterator:
        # 图片引用（loongimg://）在此单点内联成 base64 data URL——所有调用方
        # （agent 主循环、compactor 摘要、子代理）都经这里，消息历史里只留引用。
        # 随后校验图片配额，放在重试循环外——参数错误重试无意义。
        messages = inline_image_refs(messages)
        # 内部键（_origin 等，todo 46）只给本地用：在副本上去掉再发，会话里存的那份不动
        messages = strip_internal_keys(messages)
        count_and_validate_images(messages)
        kwargs: dict = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            kwargs["tools"] = tools
        self._build_thinking_params(kwargs, stream=True)

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            committed = False
            try:
                stream = await self.client.chat.completions.create(**kwargs)
                if self._provider_type == "gemini":
                    stream = _split_gemini_thoughts(stream)
                async for chunk in stream:
                    if not committed and _chunk_commits_output(chunk):
                        committed = True
                    yield chunk
                return
            except Exception as e:
                if committed:
                    # 流已开始产出正文或工具参数：部分内容已被消费方渲染/收集，从头重试会造成正文重复或参数拼接损坏。
                    # 仅收到空 role 头或思考摘要（TUI 只转圈计时、不落历史）时未 committed，仍允许走下面的退避重试（todo 47.6）。
                    logger.warning("LLM 流中断（已产出部分正文/工具调用，不可重试）: %s", e)
                    raise
                last_error = e
                logger.warning("LLM request failed (attempt %d/%d): %s", attempt, self.max_retries, e)
                if attempt < self.max_retries:
                    delay = self.retry_delay * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
                    await asyncio.sleep(delay)

        raise last_error


def _chunk_commits_output(chunk) -> bool:
    """该 chunk 是否已携带不可逆输出（非空正文 content 或 tool_calls）。"""
    choices = getattr(chunk, "choices", None)
    if not choices:
        return False
    delta = getattr(choices[0], "delta", None)
    if delta is None:
        return False
    content = getattr(delta, "content", None)
    if isinstance(content, str) and content:
        return True
    tool_calls = getattr(delta, "tool_calls", None)
    return isinstance(tool_calls, (list, tuple)) and bool(tool_calls)


_THOUGHT_OPEN, _THOUGHT_CLOSE = "<thought>", "</thought>"


def _partial_tag_len(text: str, tag: str) -> int:
    """text 末尾有多少字符可能是 tag 的开头（标签被切在两个分片之间时要先扣住）。"""
    for n in range(min(len(tag) - 1, len(text)), 0, -1):
        if text.endswith(tag[:n]):
            return n
    return 0


async def _split_gemini_thoughts(stream):
    """把 Gemini 兼容端点 content 里 <thought>…</thought> 的思考摘要挪进 delta.reasoning_content。

    下游（StreamCollector）照 DeepSeek 的 reasoning_content 处理：发 ThinkingDelta 让 TUI 转圈计时，
    不进正文、不进历史。标签可能被切在两个分片之间，末尾疑似半个标签的字符先扣住、拼到下一片再判。
    """
    in_thought = False
    held = ""
    async for chunk in stream:
        delta = chunk.choices[0].delta if chunk.choices else None
        text = getattr(delta, "content", None) if delta is not None else None
        if not isinstance(text, str) or not text:
            yield chunk
            continue
        buf, held = held + text, ""
        content, thought = [], []
        while buf:
            tag = _THOUGHT_CLOSE if in_thought else _THOUGHT_OPEN
            i = buf.find(tag)
            if i >= 0:
                (thought if in_thought else content).append(buf[:i])
                buf, in_thought = buf[i + len(tag):], not in_thought
                continue
            keep = _partial_tag_len(buf, tag)
            (thought if in_thought else content).append(buf[:len(buf) - keep])
            held, buf = buf[len(buf) - keep:], ""
        delta.content = "".join(content) or None
        if thought and "".join(thought):
            delta.reasoning_content = "".join(thought)
        yield chunk
    # 流结束时扣着的半截不是标签，按当前所处区段原样补发（极少见，补在最后一片后面）
    if held:
        from types import SimpleNamespace
        field = "reasoning_content" if in_thought else "content"
        yield SimpleNamespace(usage=None, choices=[SimpleNamespace(
            finish_reason=None, delta=SimpleNamespace(**{"content": None, "reasoning_content": None,
                                                         "tool_calls": None, field: held}))])


def describe_error(e: Exception) -> str:
    """LLM 调用异常的可读描述：str(e) 缺服务端原因时补上 body 里的 message。

    openai SDK 只在 body 是 dict 时把原因拼进异常文本；Gemini 的错误 body 是列表
    [{"error": {...}}]，str(e) 只剩「Error code: 400」，排障看不出是缺 thought_signature（2026-12-01）。
    """
    text = str(e)
    body = getattr(e, "body", None)
    if isinstance(body, list) and body and isinstance(body[0], dict):
        body = body[0]
    if isinstance(body, dict):
        err = body.get("error", body)
        msg = err.get("message") if isinstance(err, dict) else None
        if isinstance(msg, str) and msg and msg not in text:
            text = f"{text} - {msg}"
    return text


# 只提供自家模型的官方端点。在这些端点上换成别家的模型，下一次请求必然失败——/model 据此改道或拦截（todo 41）。
# 只认这两个：DashScope 也托管 DeepSeek 等模型，OpenRouter / 代理 / 本地服务什么都可能有，一律不判。
_SINGLE_VENDOR_HOSTS = {"api.deepseek.com": "deepseek", "generativelanguage.googleapis.com": "gemini"}
_MODEL_FAMILIES = (("deepseek", "deepseek"), ("gemini", "gemini"), ("gemma", "gemini"), ("qwen", "qwen"), ("qwq", "qwen"))


def endpoint_vendor(base_url: str) -> str:
    """端点只服务哪家的模型；不是上面这种单一厂商官方端点就返回空串（= 不知道，不做判断）。"""
    from urllib.parse import urlparse
    host = (urlparse(base_url or "").hostname or "").lower()
    return _SINGLE_VENDOR_HOSTS.get(host, "")


def model_vendor(model: str) -> str:
    """按模型名前缀认厂商；`vendor/model`（聚合商写法）和认不出的返回空串。"""
    m = (model or "").lower()
    if "/" in m:
        return ""
    return next((v for prefix, v in _MODEL_FAMILIES if m.startswith(prefix)), "")


def _infer_provider(base_url: str) -> str:
    url = base_url.lower()
    if "deepseek" in url:
        return "deepseek"
    # 必须在 "openai" 之前判：Gemini 兼容端点的路径里含 /openai/
    if "generativelanguage.googleapis.com" in url:
        return "gemini"
    if "dashscope" in url or "aliyuncs" in url:
        return "qwen"
    if "openai" in url:
        return "openai"
    if "anthropic" in url:
        return "anthropic"
    if "localhost" in url or "127.0.0.1" in url:
        return "local"
    return "openai"
