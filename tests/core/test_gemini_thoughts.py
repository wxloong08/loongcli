"""Gemini 思考摘要流式（todo 26.4 候选 3，2026-12-02）。

兼容端点开 include_thoughts 后，思考摘要以 <thought>…</thought> 包在 content 里流出（真机探针证实）。
llm.chat_stream 把它挪进 reasoning_content：StreamCollector 照 DeepSeek 处理成 ThinkingDelta，不进正文、不进历史。
"""
import pytest
from openai.types.chat import ChatCompletionChunk

from loongcli.core.events import TextDelta, ThinkingDelta
from loongcli.core.llm import LLMClient, _split_gemini_thoughts
from loongcli.core.stream_collector import StreamCollector

_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def _chunk(delta: dict) -> ChatCompletionChunk:
    return ChatCompletionChunk.construct(**{
        "id": "c", "object": "chat.completion.chunk", "created": 0, "model": "gemini-4-neon",
        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
    })


async def _aiter(items):
    for x in items:
        yield x


async def _collect(parts):
    chunks = [_chunk(d if isinstance(d, dict) else {"content": d}) for d in parts]
    sc = StreamCollector()
    events = [e async for e in sc.collect(_split_gemini_thoughts(_aiter(chunks)))]
    return sc.response, events


def test_gemini_endpoint_detected_and_params():
    llm = LLMClient(api_key="k", base_url=_URL, reasoning_effort="high")
    assert llm._provider_type == "gemini"
    kw = {}
    llm._build_thinking_params(kw, stream=True)
    assert kw == {"extra_body": {"extra_body": {"google": {"thinking_config": {
        "thinking_level": "high", "include_thoughts": True}}}}}
    kw = {}
    llm._build_thinking_params(kw, stream=False)  # 非流式（压缩摘要等）不要思考摘要，免得混进 content
    assert kw["extra_body"]["extra_body"]["google"]["thinking_config"]["include_thoughts"] is False


@pytest.mark.asyncio
async def test_thought_moved_to_reasoning_and_kept_out_of_content():
    resp, events = await _collect(["<thought>**想想**\n先列目录", "，再读文件</thought>", "好的，我先列目录。"])
    assert resp.reasoning_content == "**想想**\n先列目录，再读文件"
    assert resp.content == "好的，我先列目录。"
    assert any(isinstance(e, ThinkingDelta) for e in events)
    assert "".join(e.text for e in events if isinstance(e, TextDelta)) == "好的，我先列目录。"


@pytest.mark.asyncio
async def test_tags_split_across_chunks():
    resp, _ = await _collect(["<tho", "ught>甲", "乙</th", "ought>丙"])
    assert (resp.reasoning_content, resp.content) == ("甲乙", "丙")


@pytest.mark.asyncio
async def test_close_tag_chunk_carrying_tool_call():
    resp, _ = await _collect([
        "<thought>要跑命令",
        {"content": "</thought>", "tool_calls": [{"index": None, "id": "call_1", "type": "function",
                                                   "function": {"name": "shell", "arguments": '{"command":"ls"}'}}]},
    ])
    assert resp.content == "" and resp.reasoning_content == "要跑命令"
    assert resp.tool_calls[0]["function"]["name"] == "shell"
    assert "<thought>" not in (resp.to_message()["content"] or "")


@pytest.mark.asyncio
async def test_plain_text_and_lone_angle_bracket_untouched():
    resp, _ = await _collect(["a < b 成立", "，结尾是 <"])
    assert resp.content == "a < b 成立，结尾是 <" and resp.reasoning_content == ""


# ── 候选 4：调用整个一次性到达时，进度事件带上「第几个调用、是否已完整」，状态行不再停在上一个调用的字数上 ──

@pytest.mark.asyncio
async def test_progress_reports_call_count_and_completeness():
    from loongcli.core.events import ToolCallProgress
    a = {"index": None, "id": "c1", "type": "function", "function": {"name": "edit_file", "arguments": '{"path":"a.py"}'}}
    b = {"index": None, "id": "c2", "type": "function", "function": {"name": "edit_file", "arguments": '{"path":"b.py"}'}}
    _, events = await _collect([{"tool_calls": [a]}, {"tool_calls": [b]}])
    prog = [e for e in events if isinstance(e, ToolCallProgress)]
    assert [(e.calls, e.complete) for e in prog] == [(1, True), (2, True)]


def test_tool_args_status_labels():
    from loongcli.tui.app import _ToolArgsStatus
    st = _ToolArgsStatus("edit_file", (0, 0))
    st.chars = 9700
    assert st._label() == "正在生成 edit_file 调用… 9.7K 字"
    st.complete = True
    assert st._label() == "已生成 1 个调用（最近一个 edit_file 9.7K 字），继续生成中…"
    st.calls, st.complete, st.chars = 2, False, 300
    assert st._label() == "正在生成 第 2 个 edit_file 调用… 300 字"
