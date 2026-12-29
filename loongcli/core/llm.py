from __future__ import annotations
import asyncio
import logging
import random
from typing import AsyncIterator

import openai
from openai import AsyncOpenAI

from loongcli.core.messages import (
    NO_VISION_HISTORY_IMAGE_PLACEHOLDER,
    inline_image_refs,
    merge_consecutive_user_messages,
    message_text,
    strip_internal_keys,
    to_content_parts,
)

logger = logging.getLogger(__name__)

# 单次请求的图片配额。图片 token 成本高且不可部分截断，设上限防失控累积/巨图。
MAX_IMAGES_PER_REQUEST = 20
MAX_IMAGE_DATA_URL_CHARS = 15 * 1024 * 1024  # ~15MB base64 data URL（约 11MB 原图）

# openai SDK 默认 timeout 600s：流挂死（服务端停发但 TCP 未断）要等 10 分钟
# 才报错，TUI 体感就是"卡住"。read 超时是相邻 chunk 的间隔上限——thinking
# 阶段 reasoning delta 也在持续流动，180s 收不到任何字节必属挂死；connect
# 收紧到 10s 早失败早重试。
# 必须用 openai.Timeout 而非 httpx.Timeout：openai>=3.76 已切 httpx2，直接传 httpx.Timeout 会在初始化时抛 TypeError。
_TIMEOUT = openai.Timeout(180.0, connect=10.0)
_NON_RETRYABLE_STATUS_CODES = frozenset({401, 402, 403})


def _is_non_retryable_error(e: Exception) -> bool:
    """认证失败（401/403）与余额不足（402）属确定性错误，不走退避重试以免白卡数秒。"""
    return getattr(e, "status_code", None) in _NON_RETRYABLE_STATUS_CODES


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


from types import SimpleNamespace

_EMPTY_RETRY_CHOICE = SimpleNamespace(
    finish_reason=None,
    delta=SimpleNamespace(content=None, reasoning_content=None, tool_calls=None),
)


class StreamRetryReset:
    """未产出不可逆正文/tool_calls 前流断连重试的重置信号，通知 StreamCollector 清空上一次半截思考与 usage。
    同时提供空 choices[0].delta 以兼容直接遍历 chat_stream() 读取 chunk.choices[0].delta.content 的调用方。"""
    choices = (_EMPTY_RETRY_CHOICE,)
    usage = None


def _degrade_images_for_non_vision(messages: list[dict]) -> list[dict]:
    """当当前模型 vision=False 时，在出站副本将历史旧消息中的 image_url 块降级为占位文本块（原会话不动）。"""
    out: list[dict] = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list) or not any(
            isinstance(b, dict) and b.get("type") == "image_url" for b in content
        ):
            out.append(msg)
            continue
        new_content = [
            {"type": "text", "text": NO_VISION_HISTORY_IMAGE_PLACEHOLDER}
            if isinstance(b, dict) and b.get("type") == "image_url"
            else b
            for b in content
        ]
        out.append({**msg, "content": new_content})
    return out


def _strip_tool_call_extra_content(messages: list[dict]) -> list[dict]:
    """非 Gemini 端点出站副本剥离 tool_calls[*].extra_content（thought_signature），防止严格 schema 端点报 400。"""
    out: list[dict] = []
    for msg in messages:
        tcs = msg.get("tool_calls")
        if not isinstance(tcs, list) or not any(isinstance(tc, dict) and "extra_content" in tc for tc in tcs):
            out.append(msg)
            continue
        cleaned_tcs = [
            {k: v for k, v in tc.items() if k != "extra_content"} if isinstance(tc, dict) and "extra_content" in tc else tc
            for tc in tcs
        ]
        out.append({**msg, "tool_calls": cleaned_tcs})
    return out


def _has_gemini_thought_signature(tc: object) -> bool:
    if not isinstance(tc, dict):
        return False
    extra = tc.get("extra_content")
    if not isinstance(extra, dict):
        return False
    google = extra.get("google")
    return isinstance(google, dict) and bool(google.get("thought_signature"))


def _fold_unsigned_tool_calls_for_gemini(messages: list[dict]) -> list[dict]:
    """Gemini 端点出站副本：将历史中缺少 thought_signature 的旧 assistant(tool_calls) + 对应 tool 结果段
    安全折叠为纯文本调用摘要与结果消息（保留原会话 self.messages 不动），避免跨厂商 /model 切换后永久 400。"""
    out: list[dict] = []
    i, n = 0, len(messages)
    while i < n:
        msg = messages[i]
        tcs = msg.get("tool_calls") if isinstance(msg, dict) else None
        if isinstance(msg, dict) and msg.get("role") == "assistant" and isinstance(tcs, list) and tcs:
            if all(_has_gemini_thought_signature(tc) for tc in tcs):
                out.append(msg)
                i += 1
                continue

            call_lines: list[str] = []
            name_by_id: dict[str, str] = {}
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                fn_name = fn.get("name") or "?"
                fn_args = fn.get("arguments") or "{}"
                if isinstance(tc.get("id"), str) and tc["id"]:
                    name_by_id[tc["id"]] = fn_name
                call_lines.append(f"- {fn_name}({fn_args})")

            base_text = message_text(msg).strip()
            summary_block = "[历史工具调用]\n" + "\n".join(call_lines) if call_lines else "[历史工具调用]"
            folded_asst_text = f"{base_text}\n\n{summary_block}" if base_text else summary_block
            folded_asst = {k: v for k, v in msg.items() if k != "tool_calls"}
            folded_asst["content"] = folded_asst_text
            out.append(folded_asst)

            j = i + 1
            tool_text_parts: list[str] = []
            tool_multimodal_parts: list[dict] = []
            has_multimodal = False
            while j < n and isinstance(messages[j], dict) and messages[j].get("role") == "tool":
                tmsg = messages[j]
                tid = tmsg.get("tool_call_id") or ""
                tname = name_by_id.get(tid, "tool")
                tcontent = tmsg.get("content")
                header = f"[历史工具结果 {tname}]"
                if isinstance(tcontent, list):
                    has_multimodal = True
                    if tool_text_parts:
                        tool_multimodal_parts.extend(to_content_parts("\n\n".join(tool_text_parts)))
                        tool_text_parts.clear()
                    tool_multimodal_parts.append({"type": "text", "text": header})
                    tool_multimodal_parts.extend(to_content_parts(tcontent))
                else:
                    body = str(tcontent or "")
                    if has_multimodal:
                        tool_multimodal_parts.append({"type": "text", "text": f"{header}\n{body}"})
                    else:
                        tool_text_parts.append(f"{header}\n{body}")
                j += 1

            if has_multimodal:
                out.append({"role": "user", "content": tool_multimodal_parts})
            elif tool_text_parts:
                out.append({"role": "user", "content": "\n\n".join(tool_text_parts)})
            i = j
            continue

        out.append(msg)
        i += 1

    # 若无 tool 结果的无签名 assistant 紧邻下一条纯文本无 tool_calls 的 assistant，顺手合并防连续 model turn
    merged_out: list[dict] = []
    for m in out:
        if (
            merged_out
            and isinstance(m, dict)
            and isinstance(merged_out[-1], dict)
            and m.get("role") == "assistant"
            and merged_out[-1].get("role") == "assistant"
            and not m.get("tool_calls")
            and not merged_out[-1].get("tool_calls")
        ):
            prev = merged_out[-1]
            combined = "\n\n".join(t for t in (message_text(prev).strip(), message_text(m).strip()) if t)
            merged_out[-1] = {**prev, "content": combined or None}
        else:
            merged_out.append(m)
    return merged_out


def _extract_completion_usage(usage) -> dict | None:
    """从非流式 ChatCompletion.usage 提取标准用量字典（含 Gemini 隐藏思考 token 折算）。"""
    if usage is None:
        return None
    prompt_tokens = getattr(usage, "prompt_tokens", 0) or 0
    completion_tokens = getattr(usage, "completion_tokens", 0) or 0
    total_tokens = getattr(usage, "total_tokens", 0) or 0
    if not isinstance(prompt_tokens, int) or not isinstance(completion_tokens, int):
        return None
    cache_hit = getattr(usage, "prompt_cache_hit_tokens", 0) or 0
    cache_miss = getattr(usage, "prompt_cache_miss_tokens", 0) or 0
    reasoning = 0
    details = getattr(usage, "completion_tokens_details", None)
    if details is not None:
        r_val = getattr(details, "reasoning_tokens", 0) or 0
        if isinstance(r_val, int):
            reasoning = r_val
    if isinstance(total_tokens, int):
        hidden = total_tokens - prompt_tokens - completion_tokens
        if hidden > 0 and not reasoning:
            completion_tokens += hidden
            reasoning = hidden
    if prompt_tokens <= 0 and completion_tokens <= 0:
        return None
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "prompt_cache_hit_tokens": cache_hit if isinstance(cache_hit, int) else 0,
        "prompt_cache_miss_tokens": cache_miss if isinstance(cache_miss, int) else 0,
        "reasoning_tokens": reasoning,
    }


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
        cost_tracker=None,
        cost_role: str = "",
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
        # 非流式 chat()（AutoReviewer / AutoExtractor 等侧路调用）自动记账钩子；流式 chat_stream 由 AgentLoop/Compactor 记账防重复
        self._cost_tracker = cost_tracker
        self._cost_role = cost_role

    def bind_cost_tracker(self, cost_tracker, role: str) -> None:
        self._cost_tracker = cost_tracker
        self._cost_role = role

    def _record_nonstream_usage(self, response) -> None:
        if self._cost_tracker is None:
            return
        snap = _extract_completion_usage(getattr(response, "usage", None))
        if snap is not None:
            self._cost_tracker.record(self._cost_role or "utility", self.model, snap)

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
                self._record_nonstream_usage(response)
                return response.choices[0].message.content or ""
            except Exception as e:
                if "temperature" in kwargs and _rejects_temperature(e):
                    logger.warning("模型 %s 不接受 temperature 参数，去掉后重试（之后的调用不再带）", self.model)
                    self._temperature_unsupported = True
                    kwargs.pop("temperature")
                    try:
                        response = await self.client.chat.completions.create(**kwargs)
                        self._record_nonstream_usage(response)
                        return response.choices[0].message.content or ""
                    except Exception as e2:  # noqa: BLE001 —— 去掉参数后仍失败：按普通失败走退避重试
                        e = e2
                last_error = e
                logger.warning("LLM chat failed (attempt %d/%d): %s", attempt, self.max_retries, e)
                if _is_non_retryable_error(e):
                    raise e
                if attempt < self.max_retries:
                    delay = self.retry_delay * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
                    await asyncio.sleep(delay)
        raise last_error

    async def chat_stream(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
    ) -> AsyncIterator:
        # 视觉降级与图片引用内联均在出站副本执行，原 self.messages 保持不动：
        # 当前模型未开 vision 时将历史旧图降级为文本占位，避免 /model 切纯文本模型后锁死会话；
        # 开启 vision 时将 loongimg:// 引用单点内联成 base64 data URL。
        if not self.vision:
            messages = _degrade_images_for_non_vision(messages)
        else:
            messages = inline_image_refs(messages)
        if self._provider_type == "gemini":
            messages = _fold_unsigned_tool_calls_for_gemini(messages)
        else:
            messages = _strip_tool_call_extra_content(messages)
        # 统一合并相邻 user 消息（排队插话、通知相邻、折叠后相邻等），防止严格端点因连续 user 报 400
        messages = merge_consecutive_user_messages(messages)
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
            yielded_uncommitted = False
            try:
                stream = await self.client.chat.completions.create(**kwargs)
                if self._provider_type == "gemini":
                    stream = _split_gemini_thoughts(stream)
                async for chunk in stream:
                    if not committed and _chunk_commits_output(chunk):
                        committed = True
                    elif not committed:
                        yielded_uncommitted = True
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
                if _is_non_retryable_error(e):
                    raise
                if attempt < self.max_retries:
                    if yielded_uncommitted:
                        yield StreamRetryReset()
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
    if getattr(e, "status_code", None) in (401, 403) and "loongcli --setup" not in text:
        text = f"{text}（API Key 无效或无权限，可运行 loongcli --setup 或 /config open 重新配置）"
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
