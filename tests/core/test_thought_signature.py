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


# ── 2026-12-28 跨层审计批次 2：未 committed 思考流断连重试重置 & 跨厂商 tool_calls 双向清洗/折叠 ──


@pytest.mark.asyncio
async def test_uncommitted_thinking_stream_retry_resets_partial_reasoning_and_usage():
    """仅吐了半截思考摘要便断流（committed=False）触发重试时，StreamCollector 必须清空第 1 次残留的 _reasoning 与 usage。"""
    from unittest.mock import AsyncMock
    from loongcli.core.llm import LLMClient

    client = LLMClient(api_key="k", max_retries=2, retry_delay=0.001)
    attempt = 0

    async def flaky_create(**kwargs):
        nonlocal attempt
        attempt += 1
        if attempt == 1:
            async def _first():
                yield _chunk({"reasoning_content": "半截废弃思考"})
                yield _usage_chunk(999, 888, 1887)
                raise ConnectionError("reset during thinking")
            return _first()

        async def _second():
            yield _chunk({"reasoning_content": "完整有效思考"})
            yield _chunk({"content": "最终答案"}, finish="stop")
            yield _usage_chunk(100, 25, 125)
        return _second()

    client.client = AsyncMock()
    client.client.chat.completions.create = AsyncMock(side_effect=flaky_create)

    sc = StreamCollector()
    async for _ in sc.collect(client.chat_stream(messages=[{"role": "user", "content": "hi"}])):
        pass

    assert attempt == 2
    assert sc.response.reasoning_content == "完整有效思考"
    assert "半截废弃思考" not in sc.response.reasoning_content
    assert sc.response.content == "最终答案"
    assert (sc.response.prompt_tokens, sc.response.completion_tokens, sc.response.total_tokens) == (100, 25, 125)


@pytest.mark.asyncio
async def test_cross_vendor_switch_strips_extra_content_and_folds_unsigned_tool_calls_for_gemini():
    """Gemini -> DeepSeek 剥离 extra_content；DeepSeek -> Gemini 折叠无签名历史 tool_calls，且原 messages 列表不被篡改。"""
    import copy
    from unittest.mock import AsyncMock
    from loongcli.core.llm import LLMClient

    history = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "先用 DeepSeek 查再用 Gemini 查"},
        {
            "role": "assistant",
            "content": "我先读文件",
            "tool_calls": [
                {"id": "ds_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}},
            ],
        },
        {"role": "tool", "tool_call_id": "ds_1", "content": "print(1)"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "gem_1",
                    "type": "function",
                    "extra_content": _SIG,
                    "function": {"name": "read_file", "arguments": '{"path":"b.py"}'},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "gem_1", "content": "print(2)"},
        {"role": "assistant", "content": "两份文件已读完"},
        {"role": "user", "content": "继续总结"},
    ]
    snapshot = copy.deepcopy(history)

    async def _empty_stream():
        return
        yield

    # 1. 发往非 Gemini（DeepSeek）：必须剥掉 gem_1 上的 extra_content
    ds_client = LLMClient(api_key="k", base_url="https://api.deepseek.com", model="deepseek-flash")
    ds_client.client = AsyncMock()
    ds_client.client.chat.completions.create = AsyncMock(return_value=_empty_stream())
    _ = [c async for c in ds_client.chat_stream(messages=history)]
    ds_sent = ds_client.client.chat.completions.create.call_args[1]["messages"]
    ds_tcs = [tc for m in ds_sent for tc in (m.get("tool_calls") or [])]
    assert len(ds_tcs) == 2
    assert all("extra_content" not in tc for tc in ds_tcs)

    # 2. 发往 Gemini：无签名的 ds_1 + tool 结果必须折叠为纯文本，有签名的 gem_1 + tool 原样保留，且无连续 user/assistant
    gem_client = LLMClient(
        api_key="k",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        model="gemini-4-neon",
    )
    gem_client.client = AsyncMock()
    gem_client.client.chat.completions.create = AsyncMock(return_value=_empty_stream())
    _ = [c async for c in gem_client.chat_stream(messages=history)]
    gem_sent = gem_client.client.chat.completions.create.call_args[1]["messages"]
    gem_tcs = [tc for m in gem_sent for tc in (m.get("tool_calls") or [])]
    assert len(gem_tcs) == 1 and gem_tcs[0]["id"] == "gem_1" and gem_tcs[0]["extra_content"] == _SIG
    assert not any(m.get("role") == "tool" and m.get("tool_call_id") == "ds_1" for m in gem_sent)
    assert any("read_file" in str(m.get("content", "")) and "a.py" in str(m.get("content", "")) for m in gem_sent)
    assert any("print(1)" in str(m.get("content", "")) for m in gem_sent)
    for prev, cur in zip(gem_sent, gem_sent[1:]):
        if prev.get("role") != "tool" and cur.get("role") != "tool":
            assert prev.get("role") != cur.get("role"), gem_sent

    # 3. 原始会话消息未被任何出站清洗篡改
    assert history == snapshot
