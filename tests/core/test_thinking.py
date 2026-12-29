import pytest
import json
from unittest.mock import MagicMock
from loongcli.core.stream_collector import StreamCollector, CollectedResponse
from loongcli.core.events import TextDelta, ThinkingDelta
from loongcli.core.agent import AgentLoop
from loongcli.core.llm import LLMClient
from loongcli.core.events import AgentDone
from loongcli.tools.base import ToolRegistry
from loongcli.security.permissions import PermissionChecker


def _make_chunk(content=None, reasoning_content=None, tool_calls=None, finish_reason=None, usage=None):
    chunk = MagicMock()
    chunk.choices = [MagicMock()]
    delta = MagicMock(spec=[])
    delta.content = content
    delta.reasoning_content = reasoning_content
    delta.tool_calls = tool_calls
    chunk.choices[0].delta = delta
    chunk.choices[0].finish_reason = finish_reason
    chunk.usage = usage
    return chunk


@pytest.mark.asyncio
async def test_stream_collector_captures_thinking():
    chunks = [
        _make_chunk(reasoning_content="Let me think..."),
        _make_chunk(reasoning_content=" step by step."),
        _make_chunk(content="The answer is 42."),
        _make_chunk(finish_reason="stop"),
    ]

    async def mock_stream():
        for c in chunks:
            yield c

    collector = StreamCollector()
    events = []
    async for event in collector.collect(mock_stream()):
        events.append(event)

    thinking_events = [e for e in events if isinstance(e, ThinkingDelta)]
    text_events = [e for e in events if isinstance(e, TextDelta)]
    assert len(thinking_events) == 2
    assert thinking_events[0].text == "Let me think..."
    assert thinking_events[1].text == " step by step."
    assert len(text_events) == 1
    assert text_events[0].text == "The answer is 42."
    assert collector.response.reasoning_content == "Let me think... step by step."
    assert collector.response.content == "The answer is 42."


@pytest.mark.asyncio
async def test_to_message_excludes_reasoning_from_context():
    from loongcli.core.messages import strip_internal_keys

    resp = CollectedResponse(
        content="",
        reasoning_content="thinking here",
        tool_calls=[{"id": "c1", "type": "function", "function": {"name": "test", "arguments": "{}"}}],
    )
    msg = resp.to_message()
    assert "reasoning_content" not in msg
    assert msg["_reasoning"] == "thinking here"
    assert "tool_calls" in msg
    wired = strip_internal_keys([msg])[0]
    assert "_reasoning" not in wired and "reasoning_content" not in wired


@pytest.mark.asyncio
async def test_to_message_omits_reasoning_without_tool_calls():
    from loongcli.core.messages import strip_internal_keys

    resp = CollectedResponse(
        content="answer",
        reasoning_content="thinking here",
        tool_calls=[],
    )
    msg = resp.to_message()
    assert "reasoning_content" not in msg
    assert msg["_reasoning"] == "thinking here"
    assert "_reasoning" not in strip_internal_keys([msg])[0]

    empty_resp = CollectedResponse(content="plain", reasoning_content="", tool_calls=[])
    assert "_reasoning" not in empty_resp.to_message()


@pytest.mark.asyncio
async def test_agent_thinking_events():
    llm = LLMClient(api_key="test", thinking=True)

    chunks = [
        _make_chunk(reasoning_content="Hmm..."),
        _make_chunk(content="Hello!"),
        _make_chunk(finish_reason="stop"),
    ]

    async def mock_stream(**kwargs):
        for c in chunks:
            yield c

    llm.chat_stream = mock_stream

    registry = ToolRegistry()
    checker = PermissionChecker()
    agent = AgentLoop(llm=llm, tool_registry=registry, permission_checker=checker)

    events = []
    async for event in agent.run_stream("hi"):
        events.append(event)

    thinking_events = [e for e in events if isinstance(e, ThinkingDelta)]
    text_events = [e for e in events if isinstance(e, TextDelta)]
    done_events = [e for e in events if isinstance(e, AgentDone)]
    assert len(thinking_events) == 1
    assert thinking_events[0].text == "Hmm..."
    assert len(text_events) == 1
    assert len(done_events) == 1
    # 最终纯文本回复也持久化 _reasoning 供本地/Web UI 审计
    asst_msgs = [m for m in agent.messages if m.get("role") == "assistant"]
    assert asst_msgs[-1]["_reasoning"] == "Hmm..."


@pytest.mark.asyncio
async def test_agent_persists_reasoning_to_session_and_strips_on_wire(tmp_path):
    """工具调用轮与纯文本轮的思考内容均以 _reasoning 落盘，且发往 LLM API 前自动剥离。"""
    from unittest.mock import AsyncMock
    from loongcli.core.agent import AgentServices
    from loongcli.memory.conversation import ConversationStore
    from loongcli.tools.base import Tool

    class _PingTool(Tool):
        name = "ping"
        description = "ping"
        parameters = {"type": "object", "properties": {}}

        async def execute(self) -> str:
            return "pong"

    llm = LLMClient(api_key="test", thinking=True)
    sent_payloads: list[list[dict]] = []

    tc_delta = MagicMock()
    tc_delta.index = 0
    tc_delta.id = "c1"
    tc_delta.extra_content = None
    tc_delta.function = MagicMock()
    tc_delta.function.name = "ping"
    tc_delta.function.arguments = "{}"

    call_no = 0

    async def fake_create(**kwargs):
        nonlocal call_no
        call_no += 1
        sent_payloads.append(kwargs["messages"])

        async def _gen():
            if call_no == 1:
                yield _make_chunk(reasoning_content="先 ping 确认连通性", tool_calls=[tc_delta])
                yield _make_chunk(finish_reason="tool_calls")
            else:
                yield _make_chunk(reasoning_content="收到 pong，可以回复用户", content="连通正常")
                yield _make_chunk(finish_reason="stop")

        return _gen()

    llm.client = AsyncMock()
    llm.client.chat.completions.create = AsyncMock(side_effect=fake_create)

    store = ConversationStore(base_dir=tmp_path / "sessions")
    reg = ToolRegistry()
    reg.register(_PingTool())
    agent = AgentLoop(
        llm=llm,
        tool_registry=reg,
        permission_checker=PermissionChecker(),
        system_prompt="sys",
        services=AgentServices(conversation_store=store),
    )

    _ = [e async for e in agent.run_stream("测连通")]

    # 第 2 跳发给 API 的历史消息不得带 _reasoning 或 reasoning_content
    assert len(sent_payloads) == 2
    for m in sent_payloads[1]:
        assert "_reasoning" not in m and "reasoning_content" not in m

    # 磁盘会话 .json 完整保留工具调用轮与纯文本轮的 _reasoning
    saved = store.load(store.session_id)
    assts = [m for m in saved["messages"] if m.get("role") == "assistant"]
    assert [m.get("_reasoning") for m in assts] == ["先 ping 确认连通性", "收到 pong，可以回复用户"]


def test_llm_thinking_params():
    llm = LLMClient(api_key="test", thinking=True, reasoning_effort="max")
    assert llm.thinking is True
    assert llm.reasoning_effort == "max"

    llm2 = LLMClient(api_key="test")
    assert llm2.thinking is True
    assert llm2.reasoning_effort == "max"


def test_config_thinking():
    import json as j
    from pathlib import Path
    import tempfile
    from loongcli.core.config import Config

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
        # 思考开关和档位只在 roles 里配置（顶层 thinking/reasoning_effort 已于 2026-12-03 删除）
        j.dump({"providers": {"ds": {"base_url": "https://api.deepseek.com", "api_key": "test"}},
                "roles": {"main": {"provider": "ds", "model": "deepseek-flash", "thinking": True, "reasoning_effort": "max"}}}, f)
        f.flush()
        cfg = Config.load(Path(f.name))
    assert cfg.role_bindings["main"].thinking is True
    assert cfg.role_bindings["main"].reasoning_effort == "max"
