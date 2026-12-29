from __future__ import annotations
import json
import logging
import re
from dataclasses import dataclass, field
from typing import AsyncIterator

from loongcli.core.events import TextDelta, ThinkingDelta, ToolCallProgress
from loongcli.core.llm import StreamRetryReset
from loongcli.core.messages import REASONING_KEY

logger = logging.getLogger(__name__)

_BARE_DSML_RE = re.compile(r"<(?:｜+|\|+)DSML(?:｜+|\|+)")


@dataclass
class CollectedResponse:
    content: str = ""
    reasoning_content: str = ""
    # API 报告的结束原因（stop/length/tool_calls/content_filter…）。
    # 截断与正常结束的唯一判别依据，空响应排障必需。
    finish_reason: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    prompt_cache_hit_tokens: int = 0
    prompt_cache_miss_tokens: int = 0
    reasoning_tokens: int = 0

    def to_message(self) -> dict:
        msg: dict = {"role": "assistant", "content": self.content or None}
        if self.reasoning_content:
            msg[REASONING_KEY] = self.reasoning_content
        if self.tool_calls:
            msg["tool_calls"] = [_history_safe(tc) for tc in self.tool_calls]
        return msg


def _is_complete_json(args: str) -> bool:
    """参数是否已是完整 JSON。只在以 } 结尾时才真去解析——DeepSeek 逐片流参数，每片都整串解析是平方级开销。"""
    if not args.rstrip().endswith("}"):
        return False
    try:
        json.loads(args)
        return True
    except json.JSONDecodeError:
        return False


def _history_safe(tc: dict) -> dict:
    """进历史的 tool_call：参数不是合法 JSON 时包成 {"_invalid_arguments": 原文}。

    Gemini 会把历史里的参数解析成对象，遇到非法 JSON 一律 400，之后每次请求都带着它、会话就此卡死
    （2026-12-01 实测；DeepSeek 不校验，所以一直没暴露）。只改进历史的副本：执行仍用原始参数，
    照常报「参数不是合法 JSON」让模型重试；包装后模型在历史里仍能看到自己发出的原文。
    """
    args = tc.get("function", {}).get("arguments", "")
    try:
        json.loads(args or "{}")
        return tc
    except (json.JSONDecodeError, TypeError):
        safe = dict(tc)
        safe["function"] = {**tc["function"], "arguments": json.dumps({"_invalid_arguments": args}, ensure_ascii=False)}
        return safe


class StreamCollector:
    def __init__(self):
        self.response: CollectedResponse | None = None

    async def collect(self, stream: AsyncIterator) -> AsyncIterator:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls_by_index: dict[int, dict] = {}
        usage = None
        finish_reason = ""

        async for chunk in stream:
            if isinstance(chunk, StreamRetryReset):
                content_parts.clear()
                reasoning_parts.clear()
                tool_calls_by_index.clear()
                usage = None
                finish_reason = ""
                continue

            if hasattr(chunk, "usage") and chunk.usage:
                usage = chunk.usage

            choice = chunk.choices[0] if chunk.choices else None
            if not choice:
                continue

            # isinstance 守卫与 reasoning_content 同理：测试的 MagicMock chunk
            # 未显式设置该属性时会返回 truthy 的 Mock，不能直接当字符串收
            if isinstance(choice.finish_reason, str) and choice.finish_reason:
                finish_reason = choice.finish_reason

            delta = choice.delta

            reasoning = getattr(delta, "reasoning_content", None)
            if reasoning and isinstance(reasoning, str):
                reasoning_parts.append(reasoning)
                yield ThinkingDelta(text=reasoning)

            if delta.content:
                content_parts.append(delta.content)
                yield TextDelta(text=delta.content)

            if delta.tool_calls:
                for tc_delta in delta.tool_calls:
                    idx = tc_delta.index
                    # Gemini 的并行调用每个 delta 的 index 都是 None（各自带完整 id/name/参数）。
                    # 按 index 归槽会把几个调用拼成一个（参数变成 {..}{..}，2026-12-01 dogfood 实际发生）：
                    # 无 index 时按 id 分——新 id 开新槽，不带 id 的分片接续上一个
                    if idx is None:
                        last = max(tool_calls_by_index, default=None)
                        if last is None or (tc_delta.id and tc_delta.id != tool_calls_by_index[last]["id"]):
                            idx = -1 if last is None else last + 1
                        else:
                            idx = last

                    if idx not in tool_calls_by_index:
                        tool_calls_by_index[idx] = {
                            "id": "",
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        }

                    tc = tool_calls_by_index[idx]

                    if tc_delta.id:
                        tc["id"] = tc_delta.id
                    # Gemini 的 thought_signature 挂在 extra_content 上，下一轮必须原样传回，否则 400。
                    # 只在供应商给了才收（dict 守卫同时挡掉测试 MagicMock 的假值），DeepSeek 等结构不变
                    extra = getattr(tc_delta, "extra_content", None)
                    if isinstance(extra, dict):
                        tc["extra_content"] = extra
                    if tc_delta.function:
                        if tc_delta.function.name:
                            tc["function"]["name"] = tc_delta.function.name
                        if tc_delta.function.arguments:
                            tc["function"]["arguments"] += tc_delta.function.arguments
                    # 参数还在流：报个进度，界面据此显示「正在生成 X 调用… N 字」（否则写大文件时几十秒一片静止）
                    if tc["function"]["name"]:
                        args = tc["function"]["arguments"]
                        yield ToolCallProgress(tool_name=tc["function"]["name"], chars=len(args),
                                               calls=len(tool_calls_by_index), complete=_is_complete_json(args))

        sorted_tool_calls = [
            tool_calls_by_index[i]
            for i in sorted(tool_calls_by_index.keys())
        ]

        raw_content = "".join(content_parts)
        if not sorted_tool_calls:
            dsml_match = _BARE_DSML_RE.search(raw_content)
            if dsml_match:
                logger.warning(
                    "检测到未解析的 DeepSeek 裸 DSML 协议块（位置 %d），已从起始处安全剥离",
                    dsml_match.start(),
                )
                raw_content = raw_content[:dsml_match.start()].rstrip()

        self.response = CollectedResponse(
            content=raw_content,
            reasoning_content="".join(reasoning_parts),
            finish_reason=finish_reason,
            tool_calls=sorted_tool_calls,
        )
        if usage:
            def _uint(obj, attr: str) -> int:
                val = getattr(obj, attr, 0)
                return val if isinstance(val, int) and not isinstance(val, bool) else 0

            self.response.prompt_tokens = _uint(usage, "prompt_tokens")
            self.response.completion_tokens = _uint(usage, "completion_tokens")
            self.response.total_tokens = _uint(usage, "total_tokens")
            self.response.prompt_cache_hit_tokens = _uint(usage, "prompt_cache_hit_tokens")
            self.response.prompt_cache_miss_tokens = _uint(usage, "prompt_cache_miss_tokens")
            details = getattr(usage, "completion_tokens_details", None)
            if details:
                self.response.reasoning_tokens = _uint(details, "reasoning_tokens")
            # Gemini 兼容端点的思考 token 不计入 completion_tokens、也没有 details，只体现在 total 里
            # （实测 prompt 10481 + completion 4，total 26716）。按 OpenAI/DeepSeek 口径并进 completion：
            # 思考按输出价计费，不并进去费用会严重低估（2026-12-01）。total == prompt + completion 的供应商不受影响
            r = self.response
            nums = (r.total_tokens, r.prompt_tokens, r.completion_tokens)
            hidden = nums[0] - nums[1] - nums[2] if all(isinstance(n, int) for n in nums) else 0
            if hidden > 0 and not r.reasoning_tokens:
                r.completion_tokens += hidden
                r.reasoning_tokens = hidden
