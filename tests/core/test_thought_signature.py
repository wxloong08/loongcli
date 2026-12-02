"""Gemini thought_signature 透传（todo 26.2b，2026-12-01）。

Gemini 的 OpenAI 兼容端点在 tool_call 上附 extra_content.google.thought_signature，
下一轮必须原样传回，否则 400「Function call is missing a thought_signature」（真机探针已证实，Gemini 4 Neon 同样要求）。
用 openai SDK 真实的 ChatCompletionChunk 解析，确认字段从 SDK 对象一路走到会话存盘再发回。
"""
import json

import pytest
from openai.types.chat import ChatCompletionChunk

from loongcli.core.stream_collector import StreamCollector

_SIG = {"google": {"thought_signature": "Ev0CCvoCAVjV-test"}}


def _chunk(delta: dict, finish: str | None = None) -> ChatCompletionChunk:
    # 用 construct 而非 model_validate：SDK 解析响应时同样不做严格校验，
    # 所以 Gemini 的 index=None 才能原样到达收集器（严格校验会因 index 必须是 int 而报错）
    return ChatCompletionChunk.construct(**{
        "id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "gemini-4-neon",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    })


async def _stream(chunks):
    for c in chunks:
        yield c


async def _collect(chunks):
    sc = StreamCollector()
    async for _ in sc.collect(_stream(chunks)):
        pass
    return sc.response


@pytest.mark.asyncio
async def test_extra_content_survives_collect_persist_and_resend():
    resp = await _collect([
        _chunk({"role": "assistant", "content": "先读文件。"}),
        _chunk({"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "extra_content": _SIG,
                                "function": {"name": "read_file", "arguments": "{\"path\""}}]}),
        _chunk({"tool_calls": [{"index": 0, "function": {"arguments": ": \"a.txt\"}"}}]}, finish="tool_calls"),
    ])
    msg = resp.to_message()
    tc = msg["tool_calls"][0]
    assert tc["extra_content"] == _SIG
    assert tc["function"] == {"name": "read_file", "arguments": "{\"path\": \"a.txt\"}"}
    # 会话存盘是 JSON；读回后原样就是下一轮请求里的 assistant 消息
    assert json.loads(json.dumps(msg))["tool_calls"][0]["extra_content"] == _SIG


@pytest.mark.asyncio
async def test_no_extra_content_key_for_providers_without_it():
    """DeepSeek 等不返回该字段：tool_call 结构与改前完全一致（不多出 extra_content 键）。"""
    resp = await _collect([
        _chunk({"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                "function": {"name": "list_dir", "arguments": "{}"}}]}, finish="tool_calls"),
    ])
    assert resp.tool_calls == [{"id": "call_1", "type": "function", "function": {"name": "list_dir", "arguments": "{}"}}]


# ── 错误描述：Gemini 的错误 body 是列表，SDK 的 str(e) 只剩「Error code: 400」──

import httpx
import openai

from loongcli.core.llm import describe_error


def _bad_request(body):
    resp = httpx.Response(400, request=httpx.Request("POST", "https://example.invalid/v1/chat/completions"))
    return openai.BadRequestError("Error code: 400", response=resp, body=body)


def test_describe_error_appends_message_from_list_body():
    e = _bad_request([{"error": {"code": 400, "message": "Function call is missing a thought_signature",
                                 "status": "INVALID_ARGUMENT"}}])
    assert describe_error(e) == "Error code: 400 - Function call is missing a thought_signature"


def test_describe_error_no_duplicate_when_already_in_text():
    e = _bad_request({"error": {"message": "Insufficient Balance"}})
    e2 = openai.BadRequestError("Error code: 402 - Insufficient Balance", response=e.response, body=e.body)
    assert describe_error(e2) == "Error code: 402 - Insufficient Balance"
    assert describe_error(RuntimeError("Connection error.")) == "Connection error."


# ── Gemini 隐藏的思考 token：只体现在 total_tokens 里，要并进 completion（按输出价计费）──

def _usage_chunk(prompt, completion, total):
    return ChatCompletionChunk.model_validate({
        "id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m", "choices": [],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": total},
    })


@pytest.mark.asyncio
async def test_hidden_thinking_tokens_folded_into_completion():
    # 真机数值（gemini-4-neon，xhigh）
    resp = await _collect([_chunk({"content": "39"}, finish="stop"), _usage_chunk(10481, 4, 26716)])
    assert resp.reasoning_tokens == 26716 - 10481 - 4
    assert resp.completion_tokens == 26716 - 10481
    assert resp.prompt_tokens == 10481


@pytest.mark.asyncio
async def test_usage_unchanged_when_total_matches():
    resp = await _collect([_chunk({"content": "ok"}, finish="stop"), _usage_chunk(100, 20, 120)])
    assert (resp.completion_tokens, resp.reasoning_tokens) == (20, 0)


# ── Gemini 并行工具调用：每个 delta 的 index 都是 None、各带完整 id/name/参数（2026-12-01 真机探针）──

@pytest.mark.asyncio
async def test_parallel_calls_with_null_index_are_split_by_id():
    resp = await _collect([
        _chunk({"tool_calls": [{"index": None, "id": "call_a", "type": "function", "extra_content": _SIG,
                                "function": {"name": "read_file", "arguments": "{\"path\":\"a.txt\"}"}}]}),
        _chunk({"tool_calls": [{"index": None, "id": "call_b", "type": "function",
                                "function": {"name": "shell", "arguments": "{\"command\":\"git status\"}"}}]}),
        _chunk({"tool_calls": [{"index": None, "id": "call_c", "type": "function",
                                "function": {"name": "shell", "arguments": "{\"command\":\"python -V\"}"}}]},
               finish="stop"),
    ])
    assert [(t["id"], t["function"]["name"], t["function"]["arguments"]) for t in resp.tool_calls] == [
        ("call_a", "read_file", "{\"path\":\"a.txt\"}"),
        ("call_b", "shell", "{\"command\":\"git status\"}"),
        ("call_c", "shell", "{\"command\":\"python -V\"}"),
    ]
    assert resp.tool_calls[0]["extra_content"] == _SIG and "extra_content" not in resp.tool_calls[1]


@pytest.mark.asyncio
async def test_null_index_fragment_without_id_continues_previous_call():
    resp = await _collect([
        _chunk({"tool_calls": [{"index": None, "id": "call_a", "type": "function",
                                "function": {"name": "shell", "arguments": "{\"command\":"}}]}),
        _chunk({"tool_calls": [{"index": None, "function": {"arguments": "\"ls\"}"}}]}, finish="tool_calls"),
    ])
    assert len(resp.tool_calls) == 1 and resp.tool_calls[0]["function"]["arguments"] == "{\"command\":\"ls\"}"


# ── 非法 JSON 参数进历史前要包成合法 JSON：Gemini 见到非法参数的历史一律 400，会话从此卡死 ──

def test_to_message_wraps_invalid_arguments_but_keeps_raw_for_dispatch():
    from loongcli.core.stream_collector import CollectedResponse
    raw = "{\"command\":\"a\"}{\"command\":\"b\"}"
    resp = CollectedResponse(tool_calls=[
        {"id": "x", "type": "function", "function": {"name": "shell", "arguments": raw}},
        {"id": "y", "type": "function", "function": {"name": "shell", "arguments": "{\"command\":\"ok\"}"}},
    ])
    msg = resp.to_message()
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"_invalid_arguments": raw}
    assert msg["tool_calls"][1]["function"]["arguments"] == "{\"command\":\"ok\"}"
    # 执行仍拿原始参数，照常报「不是合法 JSON」，模型能看到错误并重试
    assert resp.tool_calls[0]["function"]["arguments"] == raw
