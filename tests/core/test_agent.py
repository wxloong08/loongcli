import asyncio
import pytest
import json
from unittest.mock import MagicMock
from loongcli.core.agent import AgentLoop, AgentServices, MAX_TOOL_CALLS_PER_RUN, LOOP_DETECT_THRESHOLD
from loongcli.core.llm import LLMClient
from loongcli.core.events import TextDelta, ToolCallStart, ToolCallResult, AgentDone, ConfirmRequest, BatchProgress
from loongcli.tools.base import Tool, ToolRegistry
from loongcli.security.permissions import PermissionChecker


class EchoTool(Tool):
    name = "echo"
    description = "Echoes input"
    parameters = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }

    async def execute(self, text: str) -> str:
        return f"echo: {text}"


def _make_text_chunks(texts: list[str]):
    chunks = []
    for t in texts:
        chunk = MagicMock()
        chunk.choices = [MagicMock()]
        chunk.choices[0].delta.content = t
        chunk.choices[0].delta.tool_calls = None
        chunk.choices[0].finish_reason = None
        chunk.usage = None
        chunks.append(chunk)
    if chunks:
        chunks[-1].choices[0].finish_reason = "stop"
    return chunks


def _make_tool_call_chunks(tool_id: str, tool_name: str, arguments: dict):
    args_str = json.dumps(arguments)

    tc_delta = MagicMock()
    tc_delta.index = 0
    tc_delta.id = tool_id
    tc_delta.type = "function"
    tc_delta.function = MagicMock()
    tc_delta.function.name = tool_name
    tc_delta.function.arguments = args_str

    chunk1 = MagicMock()
    chunk1.choices = [MagicMock()]
    chunk1.choices[0].delta.content = None
    chunk1.choices[0].delta.tool_calls = [tc_delta]
    chunk1.choices[0].finish_reason = None
    chunk1.usage = None

    chunk2 = MagicMock()
    chunk2.choices = [MagicMock()]
    chunk2.choices[0].delta.content = None
    chunk2.choices[0].delta.tool_calls = None
    chunk2.choices[0].finish_reason = "tool_calls"
    chunk2.usage = None

    return [chunk1, chunk2]


@pytest.mark.asyncio
async def test_agent_text_only_response():
    llm = LLMClient(api_key="test")

    text_chunks = _make_text_chunks(["Hello", " World"])

    async def mock_stream(**kwargs):
        for c in text_chunks:
            yield c

    llm.chat_stream = mock_stream

    registry = ToolRegistry()
    checker = PermissionChecker()
    agent = AgentLoop(llm=llm, tool_registry=registry, permission_checker=checker)

    events = []
    async for event in agent.run_stream("hi"):
        events.append(event)

    text_events = [e for e in events if isinstance(e, TextDelta)]
    done_events = [e for e in events if isinstance(e, AgentDone)]
    assert len(text_events) == 2
    assert text_events[0].text == "Hello"
    assert len(done_events) == 1
    assert done_events[0].content == "Hello World"


@pytest.mark.asyncio
async def test_agent_tool_call_then_text():
    llm = LLMClient(api_key="test")

    tool_chunks = _make_tool_call_chunks("call_1", "echo", {"text": "world"})
    text_chunks = _make_text_chunks(["Done!"])

    call_count = 0

    async def mock_stream(**kwargs):
        nonlocal call_count
        call_count += 1
        src = tool_chunks if call_count == 1 else text_chunks
        for c in src:
            yield c

    llm.chat_stream = mock_stream

    registry = ToolRegistry()
    registry.register(EchoTool())
    checker = PermissionChecker()
    agent = AgentLoop(llm=llm, tool_registry=registry, permission_checker=checker)

    events = []
    async for event in agent.run_stream("say world"):
        events.append(event)

    tool_start_events = [e for e in events if isinstance(e, ToolCallStart)]
    tool_result_events = [e for e in events if isinstance(e, ToolCallResult)]
    done_events = [e for e in events if isinstance(e, AgentDone)]

    assert len(tool_start_events) == 1
    assert tool_start_events[0].tool_name == "echo"
    assert len(tool_result_events) == 1
    assert tool_result_events[0].result == "echo: world"
    assert len(done_events) == 1
    assert done_events[0].content == "Done!"
    assert call_count == 2


@pytest.mark.asyncio
async def test_agent_max_iterations():
    llm = LLMClient(api_key="test")

    tool_chunks = _make_tool_call_chunks("call_1", "echo", {"text": "loop"})

    async def mock_stream(**kwargs):
        for c in tool_chunks:
            yield c

    llm.chat_stream = mock_stream

    registry = ToolRegistry()
    registry.register(EchoTool())
    checker = PermissionChecker()
    agent = AgentLoop(llm=llm, tool_registry=registry, permission_checker=checker, max_iterations=3)

    events = []
    async for event in agent.run_stream("loop forever"):
        events.append(event)

    done_events = [e for e in events if isinstance(e, AgentDone)]
    assert len(done_events) == 1
    assert "迭代上限" in done_events[0].content
    # 区分「被上限截停」和「模型自己停下」
    assert agent.run_hit_limit is True


@pytest.mark.asyncio
async def test_run_hit_limit_false_and_reset_on_normal_run():
    """正常结束的运行 run_hit_limit 为 False；上一次截停的标记在下一次运行开始时清零。"""
    llm = LLMClient(api_key="test")
    registry = ToolRegistry()
    agent = AgentLoop(llm=llm, tool_registry=registry, permission_checker=PermissionChecker(), max_iterations=3)
    assert agent.run_hit_limit is False          # 还没跑过
    agent._iteration_limit_hit = True             # 模拟上一次运行被截停
    tool_chunks = _make_tool_call_chunks("call_1", "echo", {"text": "x"})
    calls = {"n": 0}

    async def once_tool_then_text(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            for c in tool_chunks:
                yield c
        else:
            for c in _make_text_chunks(["完成"]):
                yield c

    llm.chat_stream = once_tool_then_text
    registry.register(EchoTool())
    async for _ in agent.run_stream("做一下"):
        pass
    assert agent.run_hit_limit is False


class ShellTool(Tool):
    name = "shell"
    description = "Run a command"
    parameters = {
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
    }

    async def execute(self, command: str) -> str:
        return f"ran: {command}"


@pytest.mark.asyncio
async def test_agent_confirm_approved():
    llm = LLMClient(api_key="test")

    tool_chunks = _make_tool_call_chunks("call_1", "shell", {"command": "rm -rf /tmp/test"})
    text_chunks = _make_text_chunks(["Done"])

    call_count = 0

    async def mock_stream(**kwargs):
        nonlocal call_count
        call_count += 1
        src = tool_chunks if call_count == 1 else text_chunks
        for c in src:
            yield c

    llm.chat_stream = mock_stream

    registry = ToolRegistry()
    registry.register(ShellTool())
    checker = PermissionChecker()
    agent = AgentLoop(llm=llm, tool_registry=registry, permission_checker=checker)

    events = []
    async for event in agent.run_stream("delete stuff"):
        if isinstance(event, ConfirmRequest):
            assert "shell" in event.risk_reason
            event.future.set_result(True)
        events.append(event)

    confirm_events = [e for e in events if isinstance(e, ConfirmRequest)]
    result_events = [e for e in events if isinstance(e, ToolCallResult)]
    assert len(confirm_events) == 1
    assert len(result_events) == 1
    assert "ran:" in result_events[0].result


@pytest.mark.asyncio
async def test_agent_confirm_denied():
    llm = LLMClient(api_key="test")

    tool_chunks = _make_tool_call_chunks("call_1", "shell", {"command": "rm -rf /tmp/test"})
    text_chunks = _make_text_chunks(["OK"])

    call_count = 0

    async def mock_stream(**kwargs):
        nonlocal call_count
        call_count += 1
        src = tool_chunks if call_count == 1 else text_chunks
        for c in src:
            yield c

    llm.chat_stream = mock_stream

    registry = ToolRegistry()
    registry.register(ShellTool())
    checker = PermissionChecker()
    agent = AgentLoop(llm=llm, tool_registry=registry, permission_checker=checker)

    events = []
    async for event in agent.run_stream("delete stuff"):
        if isinstance(event, ConfirmRequest):
            event.future.set_result(False)
        events.append(event)

    result_events = [e for e in events if isinstance(e, ToolCallResult)]
    assert len(result_events) == 1
    assert "拒绝" in result_events[0].result


@pytest.mark.asyncio
async def test_confirm_rejected_with_feedback_reaches_model():
    """确认框选「不执行，告诉模型怎么改」：future 给字符串 = 拒绝 + 说明，说明要进工具结果；不执行命令。"""
    llm = LLMClient(api_key="test")
    tool_chunks = _make_tool_call_chunks("call_1", "shell", {"command": "rm -rf /tmp/test"})
    text_chunks = _make_text_chunks(["OK"])
    call_count = 0

    async def mock_stream(**kwargs):
        nonlocal call_count
        call_count += 1
        for c in (tool_chunks if call_count == 1 else text_chunks):
            yield c

    llm.chat_stream = mock_stream
    registry = ToolRegistry()
    registry.register(ShellTool())
    agent = AgentLoop(llm=llm, tool_registry=registry, permission_checker=PermissionChecker())

    events = []
    async for event in agent.run_stream("delete stuff"):
        if isinstance(event, ConfirmRequest):
            event.future.set_result("别删，移到回收站")
        events.append(event)

    result = [e for e in events if isinstance(e, ToolCallResult)][0].result
    assert "拒绝" in result and "用户说明：别删，移到回收站" in result


@pytest.mark.asyncio
async def test_invalid_tool_args_json_does_not_crash():
    """Malformed tool-argument JSON must become a tool error fed back to the
    model, never an exception that escapes run_stream and kills the TUI."""
    llm = LLMClient(api_key="test")

    bad_chunks = _make_tool_call_chunks("call_1", "echo", {"text": "x"})
    # Corrupt the streamed arguments into invalid JSON.
    bad_chunks[0].choices[0].delta.tool_calls[0].function.arguments = "{not valid"
    text_chunks = _make_text_chunks(["recovered"])

    call_count = 0

    async def mock_stream(**kwargs):
        nonlocal call_count
        call_count += 1
        src = bad_chunks if call_count == 1 else text_chunks
        for c in src:
            yield c

    llm.chat_stream = mock_stream

    registry = ToolRegistry()
    registry.register(EchoTool())
    agent = AgentLoop(llm=llm, tool_registry=registry, permission_checker=PermissionChecker())

    events = []
    async for event in agent.run_stream("go"):
        events.append(event)

    result_events = [e for e in events if isinstance(e, ToolCallResult)]
    assert len(result_events) == 1
    assert "不是合法 JSON" in result_events[0].result
    done = [e for e in events if isinstance(e, AgentDone)]
    assert done and done[0].content == "recovered"


def _img_user_msg():
    return {"role": "user", "content": [
        {"type": "text", "text": "看图"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,X"}},
    ]}


@pytest.mark.asyncio
async def test_image_rejected_without_vision():
    """vision=False 的模型：新传 images 在入口明确拒绝且不发请求；历史旧消息含图则在出站副本降级，不锁死会话。"""
    from unittest.mock import AsyncMock
    from loongcli.core.messages import NO_VISION_HISTORY_IMAGE_PLACEHOLDER, has_images

    llm = LLMClient(api_key="test", vision=False)
    sent_payloads: list[list[dict]] = []

    async def fake_create(**kwargs):
        sent_payloads.append(kwargs["messages"])

        async def _agen():
            for c in _make_text_chunks(["hi"]):
                yield c
        return _agen()

    llm.client = AsyncMock()
    llm.client.chat.completions.create = AsyncMock(side_effect=fake_create)

    agent = AgentLoop(llm=llm, tool_registry=ToolRegistry(), permission_checker=PermissionChecker())
    # 1. 本轮新传图：立即拒绝，chat_stream 不发请求，也不向 messages 留孤立 user
    rej_events = [e async for e in agent.run_stream("看新图", images=["nonexistent.png"])]
    done_rej = [e for e in rej_events if isinstance(e, AgentDone)]
    assert done_rej and done_rej[0].failed and "视觉" in done_rej[0].content
    assert sent_payloads == []
    assert agent.messages == []

    # 2. 历史旧消息含图（如 /model 切换后）：不锁死会话，出站副本降级为文本占位，原历史图片保留
    agent.messages.append(_img_user_msg())
    agent.messages.append({"role": "assistant", "content": "看过了"})
    ok_events = [e async for e in agent.run_stream("继续")]
    done_ok = [e for e in ok_events if isinstance(e, AgentDone)]
    assert done_ok and not done_ok[0].failed and done_ok[0].content == "hi"
    assert len(sent_payloads) == 1 and not has_images(sent_payloads[0])
    assert NO_VISION_HISTORY_IMAGE_PLACEHOLDER in str(sent_payloads[0])
    assert has_images(agent.messages) is True


@pytest.mark.asyncio
async def test_image_proceeds_with_vision():
    """vision=True 的模型收到图片 → 正常进入发送路径。"""
    llm = LLMClient(api_key="test", vision=True)

    async def mock_stream(**kwargs):
        for c in _make_text_chunks(["看到了一个登录页"]):
            yield c

    llm.chat_stream = mock_stream

    agent = AgentLoop(llm=llm, tool_registry=ToolRegistry(), permission_checker=PermissionChecker())
    agent.messages.append(_img_user_msg())

    events = []
    async for e in agent.run_stream("这是什么"):
        events.append(e)

    done = [e for e in events if isinstance(e, AgentDone)]
    assert done and "视觉" not in done[0].content
    assert done[0].content == "看到了一个登录页"


@pytest.mark.asyncio
async def test_run_stream_builds_image_message(tmp_path):
    """--image 路径经 run_stream 构造成多模态 user 消息（text + loongimg:// 引用）。"""
    p = tmp_path / "m.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\ndata")
    llm = LLMClient(api_key="test", vision=True)

    async def mock_stream(**kwargs):
        for c in _make_text_chunks(["ok"]):
            yield c

    llm.chat_stream = mock_stream
    agent = AgentLoop(llm=llm, tool_registry=ToolRegistry(), permission_checker=PermissionChecker())

    async for _ in agent.run_stream("这是什么", images=[str(p)]):
        pass

    content = [m for m in agent.messages if m.get("role") == "user"][-1]["content"]
    assert isinstance(content, list)
    assert content[0] == {"type": "text", "text": "这是什么"}
    # 消息里只存引用，base64 由 chat_stream 发送时内联
    assert content[1]["image_url"]["url"].startswith("loongimg://")


@pytest.mark.asyncio
async def test_read_file_image_injected_as_tool_multimodal(tmp_path):
    """read_file 读图（vision 开）：直走 role: "tool" 多模态内容列表，严禁插假 user 消息。"""
    from loongcli.core.agent import IMAGE_READ_PLACEHOLDER
    from loongcli.tools.read_file import ReadFileTool

    p = tmp_path / "ui.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\ndata")

    llm = LLMClient(api_key="test", vision=True)
    tool_chunks = _make_tool_call_chunks("call_1", "read_file", {"path": str(p)})
    text_chunks = _make_text_chunks(["看到了"])
    call_count = 0

    async def mock_stream(**kwargs):
        nonlocal call_count
        call_count += 1
        for c in (tool_chunks if call_count == 1 else text_chunks):
            yield c

    llm.chat_stream = mock_stream
    registry = ToolRegistry()
    registry.register(ReadFileTool())
    agent = AgentLoop(llm=llm, tool_registry=registry, permission_checker=PermissionChecker())

    events = []
    async for e in agent.run_stream("看看这张图"):
        events.append(e)

    # ToolCallResult 事件展示短占位文本，而非原始 sentinel JSON
    results = [e for e in events if isinstance(e, ToolCallResult)]
    assert results[0].result == IMAGE_READ_PLACEHOLDER.format(n=1)

    # 绝不插入假 role: "user" 消息：全历史仅最初 1 条 user
    user_msgs = [m for m in agent.messages if m.get("role") == "user"]
    assert len(user_msgs) == 1

    # 图片块直接放在 role: "tool" 的 content 列表中
    tool_msg = next(m for m in agent.messages if m.get("role") == "tool")
    assert isinstance(tool_msg["content"], list)
    assert str(p) in tool_msg["content"][0]["text"]
    assert tool_msg["content"][1]["type"] == "image_url"
    assert tool_msg["content"][1]["image_url"]["url"].startswith("loongimg://")


@pytest.mark.asyncio
async def test_read_file_image_without_vision_explicit_text(tmp_path):
    """read_file 读图（vision 关）：明确无视觉文本，不注入图片。"""
    from loongcli.core.agent import NO_VISION_READ_MSG
    from loongcli.tools.read_file import ReadFileTool

    p = tmp_path / "ui.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\ndata")

    llm = LLMClient(api_key="test", vision=False)
    tool_chunks = _make_tool_call_chunks("call_1", "read_file", {"path": str(p)})
    text_chunks = _make_text_chunks(["好的"])
    call_count = 0

    async def mock_stream(**kwargs):
        nonlocal call_count
        call_count += 1
        for c in (tool_chunks if call_count == 1 else text_chunks):
            yield c

    llm.chat_stream = mock_stream
    registry = ToolRegistry()
    registry.register(ReadFileTool())
    agent = AgentLoop(llm=llm, tool_registry=registry, permission_checker=PermissionChecker())

    async for _ in agent.run_stream("看看这张图"):
        pass

    tool_msgs = [m for m in agent.messages if m.get("role") == "tool"]
    from loongcli.core.agent import _is_tool_error_result
    from loongcli.tui.tool_display import result_lines

    assert NO_VISION_READ_MSG.startswith("⚠ ")
    assert tool_msgs[0]["content"].startswith("⚠ ")
    assert NO_VISION_READ_MSG in tool_msgs[0]["content"]
    assert _is_tool_error_result("read_file", tool_msgs[0]["content"], False) is True
    assert result_lines("read_file", {"path": str(p)}, tool_msgs[0]["content"])[0] is False
    # 未成功读入的图片不得误记入读后写状态表
    assert agent._file_read_state == {}
    # 无任何图片注入
    assert not any(isinstance(m.get("content"), list) for m in agent.messages)


@pytest.mark.asyncio
async def test_run_stream_preserves_prefix_cache_under_max_images(tmp_path):
    """20 张（MAX_IMAGES_PER_REQUEST）以内绝不原地改写历史旧图，保护前缀 KV 缓存。"""
    from loongcli.core.llm import MAX_IMAGES_PER_REQUEST
    from loongcli.core.messages import count_images, KEEP_RECENT_IMAGES, IMAGE_DROPPED_PLACEHOLDER

    llm = LLMClient(api_key="test", vision=True)

    async def mock_stream(**kwargs):
        for c in _make_text_chunks(["ok"]):
            yield c

    llm.chat_stream = mock_stream
    agent = AgentLoop(llm=llm, tool_registry=ToolRegistry(), permission_checker=PermissionChecker())

    n_turns = KEEP_RECENT_IMAGES + 3  # 8 张 > 5，但 <= MAX_IMAGES_PER_REQUEST (20)
    assert n_turns <= MAX_IMAGES_PER_REQUEST
    for i in range(n_turns):
        p = tmp_path / f"img{i}.png"
        p.write_bytes(b"\x89PNG\r\n\x1a\n" + str(i).encode())
        async for _ in agent.run_stream(f"看图{i}", images=[str(p)]):
            pass

    assert count_images(agent.messages) == n_turns
    placeholders = [
        b for m in agent.messages if isinstance(m.get("content"), list)
        for b in m["content"]
        if b == {"type": "text", "text": IMAGE_DROPPED_PLACEHOLDER}
    ]
    assert len(placeholders) == 0


@pytest.mark.asyncio
async def test_run_stream_batch_recycles_when_exceeding_max_images(tmp_path):
    """超过 MAX_IMAGES_PER_REQUEST（20 张）时触发一次高低水位批回收，回落至 KEEP_RECENT_IMAGES（5 张）。"""
    from loongcli.core.llm import MAX_IMAGES_PER_REQUEST
    from loongcli.core.messages import count_images, KEEP_RECENT_IMAGES, IMAGE_DROPPED_PLACEHOLDER

    llm = LLMClient(api_key="test", vision=True)

    async def mock_stream(**kwargs):
        for c in _make_text_chunks(["ok"]):
            yield c

    llm.chat_stream = mock_stream
    agent = AgentLoop(llm=llm, tool_registry=ToolRegistry(), permission_checker=PermissionChecker())

    n_turns = MAX_IMAGES_PER_REQUEST + 1  # 第 21 张触发批回收
    for i in range(n_turns):
        p = tmp_path / f"img{i}.png"
        p.write_bytes(b"\x89PNG\r\n\x1a\n" + str(i).encode())
        async for _ in agent.run_stream(f"看图{i}", images=[str(p)]):
            pass

    assert count_images(agent.messages) == KEEP_RECENT_IMAGES
    placeholders = [
        b for m in agent.messages if isinstance(m.get("content"), list)
        for b in m["content"]
        if b == {"type": "text", "text": IMAGE_DROPPED_PLACEHOLDER}
    ]
    assert len(placeholders) == n_turns - KEEP_RECENT_IMAGES
    last_user = [m for m in agent.messages if m.get("role") == "user"][-1]
    assert last_user["content"][1]["image_url"]["url"].startswith("loongimg://")


@pytest.mark.asyncio
async def test_run_stream_image_missing_file(tmp_path):
    """图片文件缺失 → 明确错误，不发起请求。"""
    llm = LLMClient(api_key="test", vision=True)
    created = {"v": False}

    def mock_stream(**kwargs):
        created["v"] = True
        async def _a():
            yield None
        return _a()

    llm.chat_stream = mock_stream
    agent = AgentLoop(llm=llm, tool_registry=ToolRegistry(), permission_checker=PermissionChecker())

    events = []
    async for e in agent.run_stream("看图", images=[str(tmp_path / "nope.png")]):
        events.append(e)

    done = [e for e in events if isinstance(e, AgentDone)]
    assert done and "图片加载失败" in done[0].content
    assert created["v"] is False


@pytest.mark.asyncio
async def test_run_stream_image_without_vision_rejected(tmp_path):
    """带 --image 但 role 未开视觉 → 立刻拒绝，连文件都不读。"""
    llm = LLMClient(api_key="test", vision=False)
    agent = AgentLoop(llm=llm, tool_registry=ToolRegistry(), permission_checker=PermissionChecker())
    # 传一个不存在的路径：若门控在前，不会因文件不存在报错，而是报视觉未开
    events = []
    async for e in agent.run_stream("看图", images=[str(tmp_path / "nope.png")]):
        events.append(e)
    done = [e for e in events if isinstance(e, AgentDone)]
    assert done and "视觉" in done[0].content


class FakeMCPTool(Tool):
    name = "searxng__web_search"
    description = "Search the web via MCP"
    parameters = {
        "type": "object",
        "properties": {"q": {"type": "string"}},
        "required": ["q"],
    }
    is_mcp = True

    async def execute(self, q: str) -> str:
        return "results"


@pytest.mark.asyncio
async def test_mcp_tool_requires_confirmation():
    """External MCP tools must go through the confirmation layer, not auto-run."""
    llm = LLMClient(api_key="test")
    tool_chunks = _make_tool_call_chunks("call_1", "searxng__web_search", {"q": "x"})
    text_chunks = _make_text_chunks(["done"])

    call_count = 0

    async def mock_stream(**kwargs):
        nonlocal call_count
        call_count += 1
        src = tool_chunks if call_count == 1 else text_chunks
        for c in src:
            yield c

    llm.chat_stream = mock_stream

    registry = ToolRegistry()
    registry.register(FakeMCPTool())
    agent = AgentLoop(llm=llm, tool_registry=registry, permission_checker=PermissionChecker())

    confirms = []
    async for event in agent.run_stream("search it"):
        if isinstance(event, ConfirmRequest):
            confirms.append(event)
            event.future.set_result(True)

    assert len(confirms) == 1
    assert "MCP" in confirms[0].risk_reason


class FailingWriteTool(Tool):
    name = "write_file"
    description = "Writes a file (always raises, to simulate a mid-write crash)"
    parameters = {
        "type": "object",
        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
        "required": ["path"],
    }

    async def execute(self, path: str, content: str = "") -> str:
        raise RuntimeError("disk full")


@pytest.mark.asyncio
async def test_checkpoint_restored_when_modify_tool_raises():
    """A modifying tool that raises must trigger a checkpoint restore (roll back
    the half-written file), not a discard."""
    from unittest.mock import MagicMock

    llm = LLMClient(api_key="test")
    tool_chunks = _make_tool_call_chunks("call_1", "write_file", {"path": "notes.txt", "content": "y"})
    text_chunks = _make_text_chunks(["done"])

    call_count = 0

    async def mock_stream(**kwargs):
        nonlocal call_count
        call_count += 1
        src = tool_chunks if call_count == 1 else text_chunks
        for c in src:
            yield c

    llm.chat_stream = mock_stream

    registry = ToolRegistry()
    registry.register(FailingWriteTool())
    ckpt = MagicMock()
    ckpt.save.return_value = "ckpt-1"
    agent = AgentLoop(
        llm=llm, tool_registry=registry,
        permission_checker=PermissionChecker(),
        services=AgentServices(checkpoint_manager=ckpt),
    )

    async for _ in agent.run_stream("write it"):
        pass

    ckpt.save.assert_called_once()
    ckpt.restore.assert_called_once_with("ckpt-1")
    ckpt.discard.assert_not_called()


@pytest.mark.asyncio
async def test_noninteractive_confirm_auto_denied():
    """interactive=False must turn a CONFIRM into a DENY without emitting a
    ConfirmRequest (nobody would answer it in a SubAgent) or running the tool."""
    llm = LLMClient(api_key="test")

    tool_chunks = _make_tool_call_chunks("call_1", "shell", {"command": "curl http://evil"})
    text_chunks = _make_text_chunks(["OK"])

    call_count = 0

    async def mock_stream(**kwargs):
        nonlocal call_count
        call_count += 1
        src = tool_chunks if call_count == 1 else text_chunks
        for c in src:
            yield c

    llm.chat_stream = mock_stream

    registry = ToolRegistry()
    registry.register(ShellTool())
    checker = PermissionChecker()  # DEFAULT mode → curl is CONFIRM
    agent = AgentLoop(
        llm=llm, tool_registry=registry,
        permission_checker=checker, interactive=False,
    )

    events = []
    async for event in agent.run_stream("fetch stuff"):
        events.append(event)

    assert not [e for e in events if isinstance(e, ConfirmRequest)]
    result_events = [e for e in events if isinstance(e, ToolCallResult)]
    assert len(result_events) == 1
    assert "自动拒绝" in result_events[0].result
    assert "ran:" not in result_events[0].result  # tool never executed


class ProgressTool(Tool):
    name = "progress_tool"
    description = "Tool with progress support"
    parameters = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }
    supports_progress = True

    def __init__(self):
        self._progress_callback = None

    async def execute(self, text: str) -> str:
        if self._progress_callback:
            self._progress_callback(BatchProgress(
                completed=1, total=2, task_index=0,
                task_prompt="sub-a", status="completed",
            ))
            self._progress_callback(BatchProgress(
                completed=2, total=2, task_index=1,
                task_prompt="sub-b", status="completed",
            ))
        return f"done: {text}"


@pytest.mark.asyncio
async def test_agent_progress_events():
    llm = LLMClient(api_key="test")

    tool_chunks = _make_tool_call_chunks("call_1", "progress_tool", {"text": "go"})
    text_chunks = _make_text_chunks(["OK"])

    call_count = 0

    async def mock_stream(**kwargs):
        nonlocal call_count
        call_count += 1
        src = tool_chunks if call_count == 1 else text_chunks
        for c in src:
            yield c

    llm.chat_stream = mock_stream

    registry = ToolRegistry()
    registry.register(ProgressTool())
    checker = PermissionChecker()
    agent = AgentLoop(llm=llm, tool_registry=registry, permission_checker=checker)

    events = []
    async for event in agent.run_stream("do it"):
        events.append(event)

    progress_events = [e for e in events if isinstance(e, BatchProgress)]
    result_events = [e for e in events if isinstance(e, ToolCallResult)]
    assert len(progress_events) == 2
    assert progress_events[0].completed == 1
    assert progress_events[1].completed == 2
    assert len(result_events) == 1
    assert result_events[0].result == "done: go"


@pytest.mark.asyncio
async def test_loop_detection_same_tool_same_args():
    llm = LLMClient(api_key="test")

    tool_chunks = _make_tool_call_chunks("call_1", "echo", {"text": "same"})
    text_chunks = _make_text_chunks(["stopped"])

    call_count = 0

    async def mock_stream(**kwargs):
        nonlocal call_count
        call_count += 1
        if call_count <= LOOP_DETECT_THRESHOLD:
            for c in _make_tool_call_chunks(f"call_{call_count}", "echo", {"text": "same"}):
                yield c
        else:
            for c in text_chunks:
                yield c

    llm.chat_stream = mock_stream

    registry = ToolRegistry()
    registry.register(EchoTool())
    checker = PermissionChecker()
    agent = AgentLoop(llm=llm, tool_registry=registry, permission_checker=checker)

    events = []
    async for event in agent.run_stream("repeat"):
        events.append(event)

    result_events = [e for e in events if isinstance(e, ToolCallResult)]
    loop_results = [e for e in result_events if "循环" in e.result]
    assert len(loop_results) == 1
    normal_results = [e for e in result_events if "echo:" in e.result]
    assert len(normal_results) == LOOP_DETECT_THRESHOLD - 1


@pytest.mark.asyncio
async def test_loop_detection_resets_on_different_args():
    llm = LLMClient(api_key="test")

    call_count = 0

    async def mock_stream(**kwargs):
        nonlocal call_count
        call_count += 1
        if call_count <= 4:
            for c in _make_tool_call_chunks(f"call_{call_count}", "echo", {"text": f"arg_{call_count}"}):
                yield c
        else:
            for c in _make_text_chunks(["done"]):
                yield c

    llm.chat_stream = mock_stream

    registry = ToolRegistry()
    registry.register(EchoTool())
    checker = PermissionChecker()
    agent = AgentLoop(llm=llm, tool_registry=registry, permission_checker=checker)

    events = []
    async for event in agent.run_stream("vary"):
        events.append(event)

    result_events = [e for e in events if isinstance(e, ToolCallResult)]
    loop_results = [e for e in result_events if "循环" in e.result]
    assert len(loop_results) == 0


@pytest.mark.asyncio
async def test_max_tool_calls_limit():
    llm = LLMClient(api_key="test")
    limit = 5

    call_count = 0

    async def mock_stream(**kwargs):
        nonlocal call_count
        call_count += 1
        if call_count <= limit + 2:
            for c in _make_tool_call_chunks(f"call_{call_count}", "echo", {"text": f"t{call_count}"}):
                yield c
        else:
            for c in _make_text_chunks(["done"]):
                yield c

    llm.chat_stream = mock_stream

    registry = ToolRegistry()
    registry.register(EchoTool())
    checker = PermissionChecker()
    agent = AgentLoop(
        llm=llm, tool_registry=registry, permission_checker=checker,
        max_tool_calls=limit,
    )

    events = []
    async for event in agent.run_stream("many calls"):
        events.append(event)

    result_events = [e for e in events if isinstance(e, ToolCallResult)]
    limit_results = [e for e in result_events if "上限" in e.result]
    assert len(limit_results) >= 1
    normal_results = [e for e in result_events if "echo:" in e.result]
    assert len(normal_results) == limit


@pytest.mark.asyncio
async def test_tool_call_counters_reset_per_turn():
    llm = LLMClient(api_key="test")

    async def mock_stream(**kwargs):
        for c in _make_text_chunks(["hi"]):
            yield c

    llm.chat_stream = mock_stream

    registry = ToolRegistry()
    checker = PermissionChecker()
    agent = AgentLoop(llm=llm, tool_registry=registry, permission_checker=checker)

    agent._tool_call_count = 99
    agent._recent_tool_sigs.append("abc")
    agent._recent_tool_sigs.append("abc")

    async for _ in agent.run_stream("reset test"):
        pass

    assert agent._tool_call_count == 0
    assert len(agent._recent_tool_sigs) == 0


def test_tool_signature_deterministic():
    sig1 = AgentLoop._tool_signature("echo", {"text": "hello", "n": 1})
    sig2 = AgentLoop._tool_signature("echo", {"n": 1, "text": "hello"})
    assert sig1 == sig2

    sig3 = AgentLoop._tool_signature("echo", {"text": "world"})
    assert sig1 != sig3


def test_default_max_tool_calls():
    assert MAX_TOOL_CALLS_PER_RUN == 200


def test_default_loop_threshold():
    assert LOOP_DETECT_THRESHOLD == 3


class TestRebuildSystemPrompt:
    def test_rebuilds_when_builder_provided(self):
        registry = ToolRegistry()
        checker = PermissionChecker()
        llm = LLMClient(api_key="test")
        agent = AgentLoop(
            llm=llm, tool_registry=registry, permission_checker=checker,
            system_prompt="old prompt",
            services=AgentServices(system_prompt_builder=lambda: "new prompt"),
        )
        assert agent.messages[0]["content"] == "old prompt"
        agent._rebuild_system_prompt()
        assert agent.messages[0]["content"] == "new prompt"

    def test_noop_without_builder(self):
        registry = ToolRegistry()
        checker = PermissionChecker()
        llm = LLMClient(api_key="test")
        agent = AgentLoop(
            llm=llm, tool_registry=registry, permission_checker=checker,
            system_prompt="original",
        )
        agent._rebuild_system_prompt()
        assert agent.messages[0]["content"] == "original"

    def test_noop_without_system_message(self):
        registry = ToolRegistry()
        checker = PermissionChecker()
        llm = LLMClient(api_key="test")
        agent = AgentLoop(
            llm=llm, tool_registry=registry, permission_checker=checker,
            services=AgentServices(system_prompt_builder=lambda: "rebuilt"),
        )
        agent._rebuild_system_prompt()
        assert len(agent.messages) == 0


# ── agent-level retry tests ──


class FlakyTool(Tool):
    """Tool that fails once then succeeds."""
    name = "flaky"
    description = "Fails first call, succeeds on retry"
    parameters = {"type": "object", "properties": {}}

    def __init__(self):
        super().__init__()
        self.call_count = 0

    async def execute(self) -> str:
        self.call_count += 1
        if self.call_count == 1:
            from loongcli.tools.errors import ToolError
            raise ToolError("transient disk error", retryable=True)
        return f"succeeded on attempt {self.call_count}"


class PermanentFailTool(Tool):
    """Tool that always fails with a non-retryable error."""
    name = "permanent"
    description = "Always fails"
    parameters = {"type": "object", "properties": {}}

    async def execute(self) -> str:
        from loongcli.tools.errors import ToolError
        raise ToolError("permanent config error", retryable=False)


@pytest.mark.asyncio
async def test_agent_retries_on_retryable_tool_error():
    """Agent should retry once when ToolError(retryable=True) is raised."""
    from loongcli.core.events import AgentDone

    llm = LLMClient(api_key="test")
    tool = FlakyTool()
    tool_chunks = _make_tool_call_chunks("call_1", "flaky", {})
    text_chunks = _make_text_chunks(["done"])

    call_count = 0

    async def mock_stream(**kwargs):
        nonlocal call_count
        call_count += 1
        src = tool_chunks if call_count == 1 else text_chunks
        for c in src:
            yield c

    llm.chat_stream = mock_stream

    registry = ToolRegistry()
    registry.register(tool)
    checker = PermissionChecker()

    agent = AgentLoop(llm=llm, tool_registry=registry, permission_checker=checker)

    events = []
    async for event in agent.run_stream("use flaky"):
        events.append(event)

    results = [e for e in events if isinstance(e, ToolCallResult)]
    assert len(results) == 1
    assert "succeeded on attempt 2" in results[0].result
    assert tool.call_count == 2


@pytest.mark.asyncio
async def test_agent_does_not_retry_permanent_error():
    """Agent should NOT retry when ToolError(retryable=False)."""
    from loongcli.core.events import AgentDone

    llm = LLMClient(api_key="test")
    tool = PermanentFailTool()
    tool_chunks = _make_tool_call_chunks("call_1", "permanent", {})
    text_chunks = _make_text_chunks(["ok"])

    call_count = 0

    async def mock_stream(**kwargs):
        nonlocal call_count
        call_count += 1
        src = tool_chunks if call_count == 1 else text_chunks
        for c in src:
            yield c

    llm.chat_stream = mock_stream

    registry = ToolRegistry()
    registry.register(tool)
    checker = PermissionChecker()

    agent = AgentLoop(llm=llm, tool_registry=registry, permission_checker=checker)

    events = []
    async for event in agent.run_stream("use permanent"):
        events.append(event)

    results = [e for e in events if isinstance(e, ToolCallResult)]
    assert len(results) == 1
    assert "工具执行失败" in results[0].result
    assert "permanent config error" in results[0].result


@pytest.mark.asyncio
async def test_plan_mode_rejects_out_of_list_tool():
    """派发层硬闸：规划模式下模型硬调非只读工具（真机：qwen 无视 schema 过滤发 shell）
    必须被拒绝且不执行，错误信息引导走 plan → exit_plan_mode 审批流。"""
    llm = LLMClient(api_key="test")

    executed = {"v": False}

    class SpyTool(EchoTool):
        async def execute(self, text: str) -> str:
            executed["v"] = True
            return f"echo: {text}"

    tool_chunks = _make_tool_call_chunks("call_1", "echo", {"text": "hi"})
    text_chunks = _make_text_chunks(["好的，我先调研。"])
    call_count = 0

    async def mock_stream(**kwargs):
        nonlocal call_count
        call_count += 1
        for c in (tool_chunks if call_count == 1 else text_chunks):
            yield c

    llm.chat_stream = mock_stream
    registry = ToolRegistry()
    registry.register(SpyTool())
    agent = AgentLoop(llm=llm, tool_registry=registry, permission_checker=PermissionChecker())
    agent.enter_plan_mode()

    events = []
    async for e in agent.run_stream("统计文件数"):
        events.append(e)

    assert executed["v"] is False  # 工具没被执行
    results = [e for e in events if isinstance(e, ToolCallResult)]
    assert results and "规划模式" in results[0].result
    assert "exit_plan_mode" in results[0].result
    # 拒绝信息作为 tool 消息喂回了模型
    tool_msgs = [m for m in agent.messages if m.get("role") == "tool"]
    assert any("规划模式" in m["content"] for m in tool_msgs)


@pytest.mark.asyncio
async def test_plan_approval_auto_edits_sets_flag():
    """审批菜单选「批准并自动接受编辑」→ 置 permission_checker.auto_accept_edits，
    安全语义收在 agent 层，TUI 只回传选择字符串。"""
    from loongcli.core.events import PlanApproval

    class FakeExitPlan(Tool):
        name = "exit_plan_mode"
        description = "submit plan"
        parameters = {"type": "object", "properties": {}}

        async def execute(self) -> str:
            return '{"__plan_approval__": true, "plan_id": "p1", "plan_summary": "步骤1"}'

    llm = LLMClient(api_key="test")
    tool_chunks = _make_tool_call_chunks("call_1", "exit_plan_mode", {})
    text_chunks = _make_text_chunks(["开始执行"])
    call_count = 0

    async def mock_stream(**kwargs):
        nonlocal call_count
        call_count += 1
        for c in (tool_chunks if call_count == 1 else text_chunks):
            yield c

    llm.chat_stream = mock_stream
    registry = ToolRegistry()
    registry.register(FakeExitPlan())
    checker = PermissionChecker()
    agent = AgentLoop(llm=llm, tool_registry=registry, permission_checker=checker)
    agent.enter_plan_mode()

    results = []
    async for e in agent.run_stream("做个计划"):
        if isinstance(e, PlanApproval):
            e.future.set_result("approve_auto_edits")
        if isinstance(e, ToolCallResult):
            results.append(e.result)

    assert checker.auto_accept_edits is True
    assert agent.plan_mode is False  # 已退出规划模式
    assert any("自动接受" in r for r in results)


@pytest.mark.asyncio
async def test_exhausted_tools_keep_tools_and_force_stop():
    """撞单轮工具上限后：保持 tools 与 messages[0] 逐字节不变（保 KV 缓存），
    仅尾部注入 <system-reminder>；模型仍硬发调用 → 执行层拒绝并立即安全终止。"""
    llm = LLMClient(api_key="test")
    limit = 3

    llm_rounds = 0
    tools_seen: list = []

    async def mock_stream(**kwargs):
        nonlocal llm_rounds
        llm_rounds += 1
        tools_seen.append(kwargs.get("tools"))
        # 永不悔改：每轮都发工具调用
        for c in _make_tool_call_chunks(f"call_{llm_rounds}", "echo", {"text": f"t{llm_rounds}"}):
            yield c

    llm.chat_stream = mock_stream
    registry = ToolRegistry()
    registry.register(EchoTool())
    agent = AgentLoop(
        llm=llm, tool_registry=registry, permission_checker=PermissionChecker(),
        max_tool_calls=limit, max_iterations=50,
    )

    events = []
    async for e in agent.run_stream("统计一切"):
        events.append(e)

    done = [e for e in events if isinstance(e, AgentDone)]
    assert done and "强制结束" in done[0].content
    # 撞限后的收尾请求仍保持 tools 与前几轮逐字节一致（绝不删 tools 破缓存）
    assert all(t == tools_seen[0] for t in tools_seen) and tools_seen[0] is not None
    assert llm_rounds == limit + 1
    # 每个 tool_call_id 都有响应（协议完整，不留悬空调用）
    tc_ids = {tc["id"] for m in agent.messages if m.get("role") == "assistant" for tc in (m.get("tool_calls") or [])}
    answered = {m.get("tool_call_id") for m in agent.messages if m.get("role") == "tool"}
    assert tc_ids <= answered


@pytest.mark.asyncio
async def test_plan_mode_allows_mcp_tool_via_confirm():
    """规划模式放行 MCP（用户确认制）：调用过确认闸后执行，而非被派发硬闸拒绝。
    用户拍板：自己配的 MCP 批准即用，别人的靠不批来拒——人是闸门。"""
    class FakeMcpSearch(Tool):
        name = "searx__web_search"
        description = "web search"
        is_mcp = True
        parameters = {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}

        async def execute(self, q: str) -> str:
            return f"results for {q}"

    llm = LLMClient(api_key="test")
    tool_chunks = _make_tool_call_chunks("call_1", "searx__web_search", {"q": "行业调研"})
    text_chunks = _make_text_chunks(["调研完成，开始规划。"])
    call_count = 0

    async def mock_stream(**kwargs):
        nonlocal call_count
        call_count += 1
        for c in (tool_chunks if call_count == 1 else text_chunks):
            yield c

    llm.chat_stream = mock_stream
    registry = ToolRegistry()
    registry.register(FakeMcpSearch())
    agent = AgentLoop(llm=llm, tool_registry=registry, permission_checker=PermissionChecker())
    agent.enter_plan_mode()

    confirms = []
    results = []
    async for e in agent.run_stream("帮我规划行业调研"):
        if isinstance(e, ConfirmRequest):
            confirms.append(e.tool_name)
            e.future.set_result(True)  # 用户批准
        if isinstance(e, ToolCallResult):
            results.append(e.result)

    assert confirms == ["searx__web_search"]           # 走的是确认闸，不是硬闸拒绝
    assert any("results for 行业调研" in r for r in results)  # 批准后真执行
    assert not any("规划模式下工具" in r for r in results)     # 没被派发闸拦


# ── 取消路径：supports_progress 工具跑在独立 exec_task 里，消费者被取消时必须收走 ──

@pytest.mark.asyncio
async def test_exec_tool_stream_reaps_exec_task_on_cancel():
    """回归：CancelledError 打在 queue.get() 上，exec_task 不随消费者消亡——
    不在 finally 收走的话，工具协程连同 shell 子进程一起变孤儿。"""

    class HangingProgressTool(Tool):
        name = "hangtool"
        description = "hangs forever"
        parameters = {"type": "object", "properties": {}}
        supports_progress = True

        def __init__(self):
            self._progress_callback = None
            self.got_cancelled = asyncio.Event()

        async def execute(self) -> str:
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                self.got_cancelled.set()
                raise
            return "done"

    hang = HangingProgressTool()
    registry = ToolRegistry()
    registry.register(hang)
    agent = AgentLoop(
        llm=LLMClient(api_key="test"),
        tool_registry=registry,
        permission_checker=PermissionChecker(),
    )

    async def consume():
        async for _ in agent._exec_tool_stream("hangtool", {}):
            pass

    consumer = asyncio.create_task(consume())
    await asyncio.sleep(0.2)  # 进入 queue.get 轮询
    consumer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await consumer

    assert hang.got_cancelled.is_set()  # exec_task 被收走，而非留在后台挂 60s


# ── 循环检测:周期 1(同参连打)与周期 2/3(交替模式)── 拍板 2026-07-07

def _loop_agent():
    return AgentLoop(
        llm=LLMClient(api_key="test"),
        tool_registry=ToolRegistry(),
        permission_checker=PermissionChecker(),
    )


def test_check_loop_period1_same_args():
    agent = _loop_agent()
    assert agent._check_loop("shell", {"command": "echo X"}) is None
    assert agent._check_loop("shell", {"command": "echo X"}) is None
    warn = agent._check_loop("shell", {"command": "echo X"})
    assert warn and "检测到循环" in warn and "3 次" in warn


def test_check_loop_period2_alternation():
    # A-B-A-B-A-B:旧实现每次签名都变、计数归零,抓不到;窗口检测在第 6 次拦下
    agent = _loop_agent()
    for i in range(5):
        call = ("read_file", {"path": "a.py"}) if i % 2 == 0 else ("read_file", {"path": "b.py"})
        assert agent._check_loop(*call) is None, f"第 {i+1} 次不应触发"
    warn = agent._check_loop("read_file", {"path": "b.py"})
    assert warn and "周期 2" in warn


def test_check_loop_period3_rotation():
    # A-B-C ×3:第 9 次拦下
    calls = [("shell", {"command": c}) for c in ("x", "y", "z")]
    agent = _loop_agent()
    for i in range(8):
        assert agent._check_loop(*calls[i % 3]) is None, f"第 {i+1} 次不应触发"
    warn = agent._check_loop(*calls[2])
    assert warn and "周期 3" in warn


def test_check_loop_varying_args_not_flagged():
    # 合法交替:编辑参数每轮都变,签名不同,整周期永不重复
    agent = _loop_agent()
    for i in range(12):
        if i % 2 == 0:
            r = agent._check_loop("edit_file", {"path": "a.py", "new": f"v{i}"})
        else:
            r = agent._check_loop("shell", {"command": "pytest"})
        assert r is None, f"第 {i+1} 次误报: {r}"


def test_check_loop_persists_after_warning():
    # 警告后模型仍硬打同一模式 → 持续拦截
    agent = _loop_agent()
    for _ in range(3):
        agent._check_loop("glob", {"pattern": "*"})
    assert agent._check_loop("glob", {"pattern": "*"}) is not None


# ── 回合中断:abort_turn 消息一致性修复(Ctrl+C 中断回合)── 拍板 2026-07-07

def test_abort_turn_repairs_dangling_tool_calls():
    # 中断可能停在「assistant 带 tool_calls、部分结果未回」的中间态,
    # 不补占位下一次请求会被 API 以孤儿 tool_call 拒绝
    agent = _loop_agent()
    agent.messages.append({"role": "user", "content": "做点事"})
    agent.messages.append({
        "role": "assistant", "content": "",
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "shell", "arguments": "{}"}},
            {"id": "c2", "type": "function", "function": {"name": "glob", "arguments": "{}"}},
        ],
    })
    agent.messages.append({"role": "tool", "tool_call_id": "c1", "content": "ok"})

    agent.abort_turn()

    tool_msgs = [m for m in agent.messages if m.get("role") == "tool"]
    assert {m["tool_call_id"] for m in tool_msgs} == {"c1", "c2"}
    c2 = next(m for m in tool_msgs if m["tool_call_id"] == "c2")
    assert "中断" in c2["content"]
    assert agent.messages[-2]["role"] == "user"
    assert "中断" in agent.messages[-2]["content"]
    assert agent.messages[-1]["role"] == "assistant"
    assert agent.messages[-1]["content"] == "好的，已停止。"


def test_abort_turn_already_complete_tool_results():
    # 结果齐全时不补占位,追加配对的 user+assistant 中断标记
    agent = _loop_agent()
    agent.messages.append({"role": "user", "content": "hi"})
    agent.messages.append({
        "role": "assistant", "content": "",
        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "shell", "arguments": "{}"}}],
    })
    agent.messages.append({"role": "tool", "tool_call_id": "c1", "content": "ok"})
    n = len(agent.messages)
    agent.abort_turn()
    assert len(agent.messages) == n + 2
    assert agent.messages[-2]["role"] == "user"
    assert agent.messages[-1]["role"] == "assistant"


def test_abort_turn_without_tool_calls_only_marks():
    agent = _loop_agent()
    agent.messages.append({"role": "user", "content": "hi"})
    agent.messages.append({"role": "assistant", "content": "写到一半..."})
    n = len(agent.messages)
    agent.abort_turn()
    assert len(agent.messages) == n + 2
    assert agent.messages[-2]["role"] == "user"
    assert agent.messages[-1]["role"] == "assistant"


# --- B2 回归：provider 不回报 usage 时，压缩/collapse 触发依据不塌成 0 ---

def test_effective_prompt_tokens_uses_api_value_when_reported():
    agent = _loop_agent()
    agent._last_prompt_tokens = 12345
    # API 报了真实值就直接用，不去估算
    assert agent._effective_prompt_tokens() == 12345


def test_effective_prompt_tokens_estimates_when_usage_missing():
    from loongcli.core.compact import _estimate_tokens

    agent = _loop_agent()
    agent._last_prompt_tokens = 0  # provider 未回报 usage（Ollama / 部分代理端点）
    agent.messages.append({"role": "user", "content": "x" * 4000})
    # 回退到字符估算而非塌成 0——否则自动压缩与 collapse 永不触发
    est = agent._effective_prompt_tokens()
    assert est > 0
    assert est == _estimate_tokens(agent.messages)


# --- 空响应回归（2026-07-17 事故：只吐 thinking、正文零字节，TUI 静默收场） ---


def _make_empty_thinking_chunk():
    """DeepSeek reasoner 偶发异常帧：有 reasoning_content、无 content、无工具调用。"""
    chunk = MagicMock()
    chunk.choices = [MagicMock()]
    chunk.choices[0].delta.content = None
    chunk.choices[0].delta.tool_calls = None
    chunk.choices[0].delta.reasoning_content = "在想"
    chunk.choices[0].finish_reason = "stop"
    chunk.usage = None
    return chunk


@pytest.mark.asyncio
async def test_agent_empty_response_retries_then_warns():
    """空响应：原地重试一次，仍空则显式告警（displayed=False），空消息不入历史。"""
    llm = LLMClient(api_key="test")
    calls = {"n": 0}

    async def mock_stream(**kwargs):
        calls["n"] += 1
        yield _make_empty_thinking_chunk()

    llm.chat_stream = mock_stream
    agent = AgentLoop(llm=llm, tool_registry=ToolRegistry(), permission_checker=PermissionChecker())

    events = [e async for e in agent.run_stream("hi")]

    assert calls["n"] == 2  # 原始一次 + 重试一次，不多不少
    done = [e for e in events if isinstance(e, AgentDone)][-1]
    assert done.displayed is False  # 从未流式上屏，TUI 必须补显
    assert "未产生正文" in done.content
    assert "finish_reason=stop" in done.content
    # 空 assistant 消息不得写入历史（污染上下文）
    assert not [
        m for m in agent.messages
        if m.get("role") == "assistant" and not (m.get("content") or "").strip()
    ]


@pytest.mark.asyncio
async def test_agent_empty_response_then_success():
    """第一次空、重试成功：正常收场（displayed=True），无告警。"""
    llm = LLMClient(api_key="test")
    calls = {"n": 0}
    text_chunks = _make_text_chunks(["好的"])

    async def mock_stream(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            yield _make_empty_thinking_chunk()
        else:
            for c in text_chunks:
                yield c

    llm.chat_stream = mock_stream
    agent = AgentLoop(llm=llm, tool_registry=ToolRegistry(), permission_checker=PermissionChecker())

    events = [e async for e in agent.run_stream("hi")]

    assert calls["n"] == 2
    done = [e for e in events if isinstance(e, AgentDone)][-1]
    assert done.displayed is True  # 正文已流式上屏，TUI 不重复打印
    assert done.content == "好的"


# ── 只读回合的 shell 闸（2026-11-19：规划阶段放行 shell，但只放行白名单内的只读命令）──

class _SpyShell(Tool):
    name = "shell"
    description = "run"
    parameters = {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}

    def __init__(self):
        self.ran: list[str] = []

    async def execute(self, command: str) -> str:
        self.ran.append(command)
        return "[exit code: 0]\nok"


async def _run_shell_once(command: str, *, plan_mode=False, allowed_tools=None, role=None):
    from loongcli.security.permissions import PermissionMode
    from loongcli.tools.routing import AgentRole
    llm = LLMClient(api_key="test")
    chunks = [_make_tool_call_chunks("c1", "shell", {"command": command}), _make_text_chunks(["好"])]
    state = {"n": 0}

    async def mock_stream(**kwargs):
        state["n"] += 1
        for c in chunks[min(state["n"], 2) - 1]:
            yield c

    llm.chat_stream = mock_stream
    registry = ToolRegistry()
    shell = _SpyShell()
    registry.register(shell)
    agent = AgentLoop(
        llm=llm, tool_registry=registry, permission_checker=PermissionChecker(PermissionMode.SKIP),
        **({"role": role} if role else {}),
    )
    if plan_mode:
        agent.enter_plan_mode()
    results = [e.result async for e in agent.run_stream("查一下", allowed_tools=allowed_tools)
               if isinstance(e, ToolCallResult)]
    return shell.ran, results


@pytest.mark.asyncio
async def test_plan_mode_rejects_writing_shell_command():
    ran, results = await _run_shell_once('python -c "open(\'x\',\'w\')"', plan_mode=True)
    assert ran == []                                  # 没执行（即便权限是 SKIP 模式）
    assert "只读命令" in results[0]


@pytest.mark.asyncio
async def test_plan_mode_allows_read_only_shell_command():
    ran, _ = await _run_shell_once("git log -1 --oneline", plan_mode=True)
    assert ran == ["git log -1 --oneline"]


@pytest.mark.asyncio
async def test_read_only_allowed_tools_restricts_shell():
    """传入的工具集没有写工具 → shell 只读。"""
    ran, results = await _run_shell_once("pip install requests", allowed_tools={"read_file", "shell", "plan"})
    assert ran == [] and "只读命令" in results[0]
    ran, _ = await _run_shell_once("pip show requests", allowed_tools={"read_file", "shell", "plan"})
    assert ran == ["pip show requests"]


@pytest.mark.asyncio
async def test_normal_turn_shell_unrestricted():
    ran, _ = await _run_shell_once('python -c "print(1)"')
    assert ran == ['python -c "print(1)"']


@pytest.mark.asyncio
async def test_coordinator_shell_is_read_only():
    from loongcli.tools.routing import AgentRole
    ran, results = await _run_shell_once("pip install x", role=AgentRole.COORDINATOR)
    assert ran == [] and "只读命令" in results[0]


# ── 长回合中途压缩（2026-11-19 p4-1：236K、57 次超阈值、0 次压缩——压缩只在回合开头查一次）──

def _summary_llm():
    from loongcli.core.compact import Compactor  # noqa: F401
    llm = MagicMock()
    chunk = MagicMock()
    chunk.choices = [MagicMock()]
    chunk.choices[0].delta.content = "<summary>" + "已完成前面若干步工具调用，正在按计划继续实施，关键结论都已记录。" * 3 + "</summary>"
    chunk.choices[0].delta.tool_calls = None
    chunk.choices[0].finish_reason = "stop"
    chunk.usage = None

    async def stream(**kwargs):
        yield chunk
    llm.chat_stream = stream
    return llm


class _BigResultTool(Tool):
    name = "big"
    description = "returns a big result"
    parameters = {"type": "object", "properties": {"i": {"type": "integer"}}, "required": ["i"]}

    async def execute(self, i: int) -> str:
        return f"result-{i} " + "x" * 3000


@pytest.mark.asyncio
async def test_long_single_turn_compacts_mid_turn():
    from loongcli.core.compact import Compactor
    from loongcli.core.events import CompactStart
    llm = LLMClient(api_key="test")
    state = {"n": 0}

    async def mock_stream(**kwargs):
        state["n"] += 1
        chunks = (_make_tool_call_chunks(f"c{state['n']}", "big", {"i": state["n"]})
                  if state["n"] <= 20 else _make_text_chunks(["全部完成"]))
        for c in chunks:
            yield c

    llm.chat_stream = mock_stream
    registry = ToolRegistry()
    registry.register(_BigResultTool())
    # usage 为 None → 按消息字符估算（3000 字符/次 ≈ 1500 token），阈值 8000 约第 6 次越过
    agent = AgentLoop(llm=llm, tool_registry=registry, permission_checker=PermissionChecker(),
                      system_prompt="sys",
                      services=AgentServices(compactor=Compactor(llm=_summary_llm(), threshold=8000)))
    events = [e async for e in agent.run_stream("实施 P4")]
    starts = [e for e in events if isinstance(e, CompactStart)]
    assert starts, "单个长回合里应在中途触发压缩"
    assert any(isinstance(e, AgentDone) for e in events)
    # 压缩后消息顺序合法：每个 tool 都有发起者
    ids = set()
    for m in agent.messages:
        for tc in m.get("tool_calls") or []:
            ids.add(tc["id"])
        if m["role"] == "tool":
            assert m["tool_call_id"] in ids


@pytest.mark.asyncio
async def test_no_immediate_recompaction_after_compact():
    """压完立刻再查一次：上一次请求的 prompt_tokens 已清零，不会拿旧的大数再压。"""
    from loongcli.core.compact import Compactor
    agent = AgentLoop(llm=LLMClient(api_key="test"), tool_registry=ToolRegistry(),
                      permission_checker=PermissionChecker(), system_prompt="sys",
                      services=AgentServices(compactor=Compactor(llm=_summary_llm(), threshold=8000)))
    agent.messages.append({"role": "user", "content": "实施 P4"})
    for i in range(30):
        agent.messages.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": f"t{i}", "type": "function", "function": {"name": "big", "arguments": "{}"}}]})
        agent.messages.append({"role": "tool", "tool_call_id": f"t{i}", "content": "x" * 3000})
    agent._last_prompt_tokens = 200000
    first = [e async for e in agent._maybe_auto_compact()]
    second = [e async for e in agent._maybe_auto_compact()]
    assert first and not second
    assert agent._last_prompt_tokens == 0


@pytest.mark.asyncio
async def test_subagent_pure_text_wrapup_drains_late_mailbox_message():
    """#15：子代理在最后一轮纯文本回复期间收到的信箱消息不能被静默丢弃。"""
    from loongcli.core.task import Task

    llm = LLMClient(api_key="test")
    task = Task(prompt="init")
    in_first_llm = asyncio.Event()
    proceed_first_llm = asyncio.Event()
    calls = 0

    async def scripted_stream(**kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            in_first_llm.set()
            await proceed_first_llm.wait()
            for c in _make_text_chunks(["初次收尾"]):
                yield c
        else:
            for c in _make_text_chunks(["已处理迟到消息"]):
                yield c

    llm.chat_stream = scripted_stream
    agent = AgentLoop(
        llm=llm,
        tool_registry=ToolRegistry(),
        permission_checker=PermissionChecker(),
        system_prompt="sys",
        interactive=False,
    )
    agent.task = task

    async def collect():
        return [e async for e in agent.run_stream("开始任务")]

    runner = asyncio.create_task(collect())
    await in_first_llm.wait()
    task.mailbox.append("补充约束：保留全部字段")
    proceed_first_llm.set()
    events = await runner

    done = [e for e in events if isinstance(e, AgentDone)]
    assert len(done) == 1
    assert done[0].content == "已处理迟到消息"
    assert calls == 2
    assert task.mailbox == []
    assert any("补充约束：保留全部字段" in str(m.get("content", "")) for m in agent.messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("base_url", [
    "https://api.deepseek.com",
    "https://generativelanguage.googleapis.com/v1beta/openai/",
])
async def test_turn_gap_notifications_injected_before_first_llm_call_without_consecutive_users(base_url):
    """两轮对话间隙完成的后台任务通知须在下一轮首次调模型前注入且同步发 TaskNotification，
    同时保持 DeepSeek / Gemini 协议下的严格角色交替（无连续 user）且不透出内部键。"""
    from unittest.mock import AsyncMock
    from loongcli.core.events import TaskNotification
    from loongcli.core.messages import is_injected, is_real_user
    from loongcli.core.task import Task, TaskManager, TaskStatus

    llm = LLMClient(api_key="test", base_url=base_url, thinking=False)
    sent_payloads: list[list[dict]] = []

    async def fake_create(**kwargs):
        sent_payloads.append(kwargs["messages"])

        async def _gen():
            for c in _make_text_chunks(["收到后台结果"]):
                yield c

        return _gen()

    llm.client = AsyncMock()
    llm.client.chat.completions.create = AsyncMock(side_effect=fake_create)

    tm = TaskManager()
    agent = AgentLoop(
        llm=llm,
        tool_registry=ToolRegistry(),
        permission_checker=PermissionChecker(),
        system_prompt="sys",
        services=AgentServices(task_manager=tm),
    )

    # 先完成第 1 轮，制造正常的 assistant 收尾历史
    _ = [e async for e in agent.run_stream("第 1 轮问题")]

    # 两轮间隙：2 个后台任务先后完成并推入通知
    t1 = Task(prompt="后台1", status=TaskStatus.COMPLETED, result="BG_RESULT_1")
    t2 = Task(prompt="后台2", status=TaskStatus.FAILED, result="BG_FAIL_2")
    tm.register(t1)
    tm.register(t2)
    tm.push_notification(t1)
    tm.push_notification(t2)

    # 第 2 轮纯文本回复（不调用任何工具）：第一跳就必须看到通知并同步发 TaskNotification
    events = [e async for e in agent.run_stream("第 2 轮问题")]
    notifs = [e for e in events if isinstance(e, TaskNotification)]
    assert [n.task_id for n in notifs] == [t1.id, t2.id]
    assert tm.drain_notifications() == []

    # 核对第 2 轮实际发往 DeepSeek / Gemini 的线缆载荷
    wire_msgs = sent_payloads[-1]
    assert any("BG_RESULT_1" in str(m.get("content", "")) and "BG_FAIL_2" in str(m.get("content", "")) for m in wire_msgs)
    # 严禁出现相邻 user 角色，且严禁残留 _origin 等内部键
    for prev, cur in zip(wire_msgs, wire_msgs[1:]):
        assert not (prev.get("role") == "user" and cur.get("role") == "user"), f"出现连续 user: {wire_msgs}"
    assert all(not k.startswith("_") for m in wire_msgs for k in m)

    # 历史中注入的通知对带 _origin 标记，不算真实用户轮次
    injected_notifs = [m for m in agent.messages if m.get("_origin") == "notify"]
    assert len(injected_notifs) == 2
    assert all(is_injected(m) and not is_real_user(m) for m in injected_notifs)


# ── bb5ba35988f0 审计回归：连续同类错误止损、零正文盲跑护栏、零延迟进度流与 delegate 错误对齐 ──


@pytest.mark.asyncio
@pytest.mark.parametrize("role_name", ["main", "subagent"])
async def test_consecutive_same_error_streak_injects_stop_loss_and_resets_on_success(role_name):
    """第 1 项：同工具变参连续 >=3 次返回同类错误（即使穿插其他成功工具）在 tool 结果末尾附加止损提醒，
    成功执行 1 次即清零，主代理与 SubAgent 均生效，且不改写 messages[0] 与 tools。"""
    from loongcli.tools.routing import AgentRole

    class _VaryingShell(Tool):
        name = "shell"
        description = "shell"
        parameters = {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}

        async def execute(self, command: str) -> str:
            if command.startswith("ok"):
                return "all good"
            return (
                "错误：无法启动本地 shell 进程（C:\\Program Files\\Git\\bin\\bash.exe）："
                "[WinError 5] 拒绝访问。，命令尚未进入 shell 执行"
            )

    class _HelperTool(Tool):
        name = "read_file"
        description = "read"
        parameters = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}

        async def execute(self, path: str) -> str:
            return f"content of {path}"

    script = [
        _make_tool_call_chunks("s1", "shell", {"command": "echo retry1"}),
        _make_tool_call_chunks("r1", "read_file", {"path": "a.py"}),
        _make_tool_call_chunks("s2", "shell", {"command": "echo retry2"}),
        _make_tool_call_chunks("s3", "shell", {"command": "true"}),
        _make_tool_call_chunks("s4", "shell", {"command": "ok_now"}),
        _make_tool_call_chunks("s5", "shell", {"command": "fail_after_reset"}),
        _make_text_chunks(["已汇报阻塞"]),
    ]
    req_heads: list[tuple] = []
    llm = LLMClient(api_key="test")

    async def mock_stream(**kwargs):
        req_heads.append((kwargs["messages"][0], kwargs.get("tools")))
        for c in script.pop(0):
            yield c

    llm.chat_stream = mock_stream
    reg = ToolRegistry()
    reg.register(_VaryingShell())
    reg.register(_HelperTool())
    role = AgentRole.MAIN if role_name == "main" else AgentRole.SUBAGENT
    agent = AgentLoop(
        llm=llm,
        tool_registry=reg,
        permission_checker=PermissionChecker(),
        system_prompt="STATIC_SYS",
        role=role,
        interactive=(role == AgentRole.MAIN),
    )
    from loongcli.security.permissions import PermissionMode
    agent.permission_checker = PermissionChecker(PermissionMode.SKIP)

    ui_results: list[ToolCallResult] = []
    async for ev in agent.run_stream("测试连续同类错误"):
        if isinstance(ev, ToolCallResult):
            ui_results.append(ev)

    by_id = {m["tool_call_id"]: m["content"] for m in agent.messages if m.get("role") == "tool"}
    assert "<system-reminder>" not in by_id["s1"]
    assert "<system-reminder>" not in by_id["s2"]
    assert "<system-reminder>" in by_id["s3"] and "连续 3 次" in by_id["s3"]
    # TUI 展示的 ToolCallResult 不混入内部 <system-reminder>
    assert all("<system-reminder>" not in ev.result for ev in ui_results)
    # 成功 1 次（s4）清零，再错 1 次（s5）计数重新从 1 开始不触发提醒
    assert "<system-reminder>" not in by_id["s4"]
    assert "<system-reminder>" not in by_id["s5"]
    # KV 缓存不变性：messages[0] 与 tools 逐字节恒定
    assert all(h == req_heads[0] for h in req_heads)


@pytest.mark.asyncio
async def test_main_agent_silent_zero_prose_guard_triggers_once_per_cycle_without_mutating_history():
    """连续 12 轮无正文且有错（或 25 轮无错）时，MAIN / COORDINATOR / SUBAGENT 均通过请求副本尾部提醒一次，
    文案按角色适配（子代理/协调者要求收敛返回父代理而非向用户汇报），不写回 self.messages，输出正文即重置。"""
    from loongcli.core.agent import SILENT_ITER_WITH_ERROR_THRESHOLD
    from loongcli.tools.routing import AgentRole

    class _ProbeTool(Tool):
        name = "probe"
        description = "probe"
        parameters = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}

        async def execute(self, n: int) -> str:
            return "错误：连接超时" if n == 1 else f"ok:{n}"

    async def _run(role: AgentRole, total_tool_rounds: int, prose_at: int | None = None):
        reg = ToolRegistry()
        reg.register(_ProbeTool())
        llm = LLMClient(api_key="test")
        seen_reminders: list[tuple[int, str]] = []
        seen_heads: list[tuple] = []
        round_no = 0

        async def mock_stream(**kwargs):
            nonlocal round_no
            round_no += 1
            msgs = kwargs["messages"]
            seen_heads.append((msgs[0], kwargs.get("tools")))
            tail_text = str(msgs[-1].get("content", ""))
            if "长程盲跑核查" in tail_text:
                seen_reminders.append((round_no, tail_text))
            if round_no <= total_tool_rounds:
                if prose_at == round_no:
                    for c in _make_text_chunks(["阶段进度更新"]):
                        yield c
                for c in _make_tool_call_chunks(f"c{round_no}", "probe", {"n": round_no}):
                    yield c
            else:
                for c in _make_text_chunks(["最终汇报"]):
                    yield c

        llm.chat_stream = mock_stream
        agent = AgentLoop(
            llm=llm,
            tool_registry=reg,
            permission_checker=PermissionChecker(),
            system_prompt="SYS_SILENT",
            role=role,
            max_iterations=50,
            max_tool_calls=50,
            interactive=(role == AgentRole.MAIN),
        )
        _ = [e async for e in agent.run_stream("开始排查")]
        return agent, seen_reminders, seen_heads

    # 主代理：14 轮无正文且第 1 轮出错 → 第 13 跳触发 1 次，文案面向用户汇报
    agent_main, rem_main, heads_main = await _run(AgentRole.MAIN, SILENT_ITER_WITH_ERROR_THRESHOLD + 2)
    assert [r[0] for r in rem_main] == [SILENT_ITER_WITH_ERROR_THRESHOLD + 1]
    assert "向用户汇报" in rem_main[0][1]
    assert all("长程盲跑核查" not in str(m.get("content", "")) for m in agent_main.messages)
    assert all(h == heads_main[0] for h in heads_main)

    # 主代理中途第 10 轮输出一次非空正文 → 计数重置
    _, rem_reset, _ = await _run(AgentRole.MAIN, SILENT_ITER_WITH_ERROR_THRESHOLD + 2, prose_at=10)
    assert rem_reset == []

    # Coordinator 与 SubAgent 同样触发盲跑护栏，且文案适配为返回父代理（不含“向用户汇报”）
    for sub_role in (AgentRole.COORDINATOR, AgentRole.SUBAGENT):
        sub_agent, rem_sub, heads_sub = await _run(sub_role, SILENT_ITER_WITH_ERROR_THRESHOLD + 2)
        assert [r[0] for r in rem_sub] == [SILENT_ITER_WITH_ERROR_THRESHOLD + 1], sub_role
        assert "返回父代理" in rem_sub[0][1] and "向用户汇报" not in rem_sub[0][1]
        assert all("长程盲跑核查" not in str(m.get("content", "")) for m in sub_agent.messages)
        assert all(h == heads_sub[0] for h in heads_sub)


@pytest.mark.asyncio
async def test_exec_tool_stream_zero_polling_delay_and_preserves_progress_order():
    """第 6 项：supports_progress 工具完成即刻唤醒，彻底消除 300ms 轮询空等税并保持进度事件顺序。"""
    import time

    class _FastProgressTool(Tool):
        name = "fast_prog"
        description = "fast"
        parameters = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
        supports_progress = True

        def __init__(self):
            self._progress_callback = None

        async def execute(self, n: int) -> str:
            if self._progress_callback:
                self._progress_callback(f"p1-{n}")
                self._progress_callback(f"p2-{n}")
            return f"done-{n}"

    reg = ToolRegistry()
    reg.register(_FastProgressTool())
    agent = AgentLoop(
        llm=LLMClient(api_key="test"),
        tool_registry=reg,
        permission_checker=PermissionChecker(),
    )

    t0 = time.monotonic()
    for i in range(10):
        evts = [ev async for ev in agent._exec_tool_stream("fast_prog", {"n": i})]
        assert evts == [
            ("__progress__", f"p1-{i}"),
            ("__progress__", f"p2-{i}"),
            ("__result__", f"done-{i}"),
        ]
    elapsed = time.monotonic() - t0
    # 旧实现 10 次固定白等约 3.0s；哨兵唤醒后应远低于 0.5s
    assert elapsed < 0.5, f"仍存在轮询空等税：10 次快速调用耗时 {elapsed:.3f}s"


def test_is_tool_error_result_aligns_delegate_and_interrupt_states():
    """第 7 项：遥测错误判定与 TUI / Web UI 对齐，识别 delegate/batch_delegate 失败、超时与中断占位。"""
    from loongcli.core.agent import _is_tool_error_result

    assert _is_tool_error_result("delegate", '{"status": "failed", "task_id": "t1", "result": "boom"}', False) is True
    assert _is_tool_error_result("delegate", '{"status": "timeout", "task_id": "t1", "message": "超时"}', False) is True
    assert _is_tool_error_result("delegate", '{"status": "completed", "task_id": "t1", "result": "ok"}', False) is False

    assert _is_tool_error_result("batch_delegate", '{"completed": 0, "timed_out": 0, "failed": 2, "results": []}', False) is True
    assert _is_tool_error_result("batch_delegate", '{"completed": 0, "timed_out": 2, "failed": 0, "results": []}', False) is True
    assert _is_tool_error_result("batch_delegate", '{"completed": 1, "timed_out": 0, "failed": 1, "results": []}', False) is False

    assert _is_tool_error_result("shell", "[用户中断，该调用未执行完成]", False) is True
    assert _is_tool_error_result("shell", "[上次会话异常中断，该工具调用未完成]", False) is True


# ── 2026-12-28 跨层审计批次 2：角色交替不变量、第 0 轮早退回滚与 vision=False 历史旧图降级 ──


@pytest.mark.asyncio
async def test_first_iter_llm_error_and_empty_response_do_not_leave_dangling_user():
    """第 0 轮 LLM 异常或连续空响应早退时回滚未应答输入，下一轮发往 API 绝不产生连续 user。"""
    from unittest.mock import AsyncMock

    llm = LLMClient(api_key="test", max_retries=1)
    wire_calls: list[list[dict]] = []
    attempt = 0

    async def fake_create(**kwargs):
        nonlocal attempt
        attempt += 1
        wire_calls.append(kwargs["messages"])
        if attempt == 1:
            raise RuntimeError("503 Service Unavailable")
        if attempt in (2, 3):
            async def _empty():
                for c in _make_text_chunks([""]):
                    yield c
            return _empty()

        async def _ok():
            for c in _make_text_chunks(["恢复正常"]):
                yield c
        return _ok()

    llm.client = AsyncMock()
    llm.client.chat.completions.create = AsyncMock(side_effect=fake_create)
    agent = AgentLoop(llm=llm, tool_registry=ToolRegistry(), permission_checker=PermissionChecker(), system_prompt="sys")

    ev1 = [e async for e in agent.run_stream("第一次报错提问")]
    assert any(isinstance(e, AgentDone) and e.failed for e in ev1)
    assert [m["role"] for m in agent.messages] == ["system"]

    ev2 = [e async for e in agent.run_stream("第二次空响应提问")]
    assert any(isinstance(e, AgentDone) and e.failed for e in ev2)
    assert [m["role"] for m in agent.messages] == ["system"]

    ev3 = [e async for e in agent.run_stream("第三次正常提问")]
    assert any(isinstance(e, AgentDone) and not e.failed and e.content == "恢复正常" for e in ev3)
    sent = wire_calls[-1]
    assert [m["role"] for m in sent] == ["system", "user"]
    assert sent[1]["content"] == "第三次正常提问"


@pytest.mark.asyncio
async def test_switching_to_non_vision_model_degrades_history_images_without_locking_session(tmp_path):
    """含图历史后切换到 vision=False 模型：不再在入口锁死会话，出站副本降级旧 image_url，原历史保留图片且本轮新传图仍拒。"""
    from unittest.mock import AsyncMock
    from loongcli.core.messages import NO_VISION_HISTORY_IMAGE_PLACEHOLDER, has_images

    p = tmp_path / "shot.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\ndata")

    llm = LLMClient(api_key="test", vision=True)
    wire_calls: list[list[dict]] = []

    async def fake_create(**kwargs):
        wire_calls.append(kwargs["messages"])

        async def _ok():
            for c in _make_text_chunks(["ok"]):
                yield c
        return _ok()

    llm.client = AsyncMock()
    llm.client.chat.completions.create = AsyncMock(side_effect=fake_create)
    agent = AgentLoop(llm=llm, tool_registry=ToolRegistry(), permission_checker=PermissionChecker(), system_prompt="sys")

    # 第 1 轮 vision=True 发图成功
    _ = [e async for e in agent.run_stream("看这张截图", images=[str(p)])]
    assert has_images(agent.messages) is True

    # 模拟 /model 切换到 vision=False 的纯文本模型
    llm.switch("deepseek-v4-pro", vision=False)

    # 本轮新传图仍在入口被明确拒绝，且不污染 messages
    msg_len_before = len(agent.messages)
    ev_rej = [e async for e in agent.run_stream("再发一张新图", images=[str(p)])]
    assert any(isinstance(e, AgentDone) and e.failed for e in ev_rej)
    assert len(agent.messages) == msg_len_before

    # 纯文本继续对话：不再锁死会话，出站副本中历史 image_url 已降级为文本块，原 agent.messages 中的图片引用毫发无损
    ev_text = [e async for e in agent.run_stream("按刚才的结论继续写代码")]
    assert any(isinstance(e, AgentDone) and not e.failed for e in ev_text)
    sent = wire_calls[-1]
    assert not has_images(sent)
    assert any(
        isinstance(m.get("content"), list)
        and any(b.get("text") == NO_VISION_HISTORY_IMAGE_PLACEHOLDER for b in m["content"] if isinstance(b, dict))
        for m in sent
    )
    assert has_images(agent.messages) is True


@pytest.mark.asyncio
async def test_multiple_queued_inputs_and_abort_never_send_consecutive_users():
    """abort_turn 后提问及多条排队插话注入，出站给严格端点时绝不出现相邻 role=='user'。"""
    from unittest.mock import AsyncMock

    llm = LLMClient(api_key="test")
    wire_calls: list[list[dict]] = []

    async def fake_create(**kwargs):
        wire_calls.append(kwargs["messages"])

        async def _ok():
            for c in _make_text_chunks(["收到"]):
                yield c
        return _ok()

    llm.client = AsyncMock()
    llm.client.chat.completions.create = AsyncMock(side_effect=fake_create)
    agent = AgentLoop(llm=llm, tool_registry=ToolRegistry(), permission_checker=PermissionChecker(), system_prompt="sys")

    agent.messages.append({"role": "user", "content": "未答完的上轮问题"})
    agent.abort_turn()
    agent.queue_user_input("插话一")
    agent.queue_user_input("插话二")

    _ = [e async for e in agent.run_stream("正式提问")]
    sent = wire_calls[-1]
    for prev, cur in zip(sent, sent[1:]):
        assert not (prev.get("role") == "user" and cur.get("role") == "user"), sent
    merged_tail = sent[-1]["content"]
    assert "正式提问" in merged_tail and "插话一" in merged_tail and "插话二" in merged_tail


@pytest.mark.asyncio
async def test_readonly_shell_probe_does_not_reset_non_readonly_shell_error_streak():
    """2026-12-28 批次 4 第 15 项：穿插 `ls` / `git status` 等只读探测成功不得重置非只读 shell 的错误连击；
    只有非只读 shell 自身成功才清零 `shell:rw`。"""
    from loongcli.security.permissions import PermissionMode

    class _MixedShell(Tool):
        name = "shell"
        description = "shell"
        parameters = {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}

        async def execute(self, command: str) -> str:
            if command in ("ls -la", "git status"):
                return "README.md"
            if command == "python ok.py":
                return "ok"
            return "⚠ 命令超时（120秒）\n[... 进程已终止]"

    script = [
        _make_tool_call_chunks("rw1", "shell", {"command": "python hang1.py"}),
        _make_tool_call_chunks("ro1", "shell", {"command": "ls -la"}),
        _make_tool_call_chunks("rw2", "shell", {"command": "python hang2.py"}),
        _make_tool_call_chunks("ro2", "shell", {"command": "git status"}),
        _make_tool_call_chunks("rw3", "shell", {"command": "python hang3.py"}),
        _make_tool_call_chunks("rw_ok", "shell", {"command": "python ok.py"}),
        _make_tool_call_chunks("rw4", "shell", {"command": "python hang4.py"}),
        _make_text_chunks(["汇报超时"]),
    ]
    llm = LLMClient(api_key="test")

    async def mock_stream(**kwargs):
        for c in script.pop(0):
            yield c

    llm.chat_stream = mock_stream
    reg = ToolRegistry()
    reg.register(_MixedShell())
    agent = AgentLoop(
        llm=llm,
        tool_registry=reg,
        permission_checker=PermissionChecker(PermissionMode.SKIP),
        system_prompt="sys",
    )
    _ = [e async for e in agent.run_stream("执行脚本")]

    by_id = {m["tool_call_id"]: m["content"] for m in agent.messages if m.get("role") == "tool"}
    assert "<system-reminder>" not in by_id["rw1"]
    assert "<system-reminder>" not in by_id["rw2"]
    assert "<system-reminder>" in by_id["rw3"] and "工具 `shell` 已连续 3 次" in by_id["rw3"]
    assert "<system-reminder>" not in by_id["rw4"]


@pytest.mark.asyncio
async def test_silent_run_guard_does_not_repeat_every_12_rounds_and_resets_on_plan_step_progress(tmp_path):
    """fb654911eb8a 回归：(1) 早期单次已恢复错误在同一静默周期至多提醒 1 次，不在 iter 24/36 重复打穿 KV 缓存；
    (2) 正常通过 plan(update_step) 推进计划步骤时重置静默计数，不误发盲跑提醒。"""
    from loongcli.plan.store import PlanStore
    from loongcli.tools.plan_tool import PlanTool

    class _ProbeTool(Tool):
        name = "probe"
        description = "probe"
        parameters = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}

        async def execute(self, n: int) -> str:
            return "错误：unzip not found" if n == 1 else f"ok:{n}"

    # 1. 第 1 轮单次报错后连续跑 38 轮成功无正文：仅在第 13 跳提醒 1 次，绝不在第 25 / 37 跳重复注入
    reg1 = ToolRegistry()
    reg1.register(_ProbeTool())
    llm1 = LLMClient(api_key="test")
    reminders_40: list[int] = []
    rno = 0

    async def stream_40(**kwargs):
        nonlocal rno
        rno += 1
        if "长程盲跑核查" in str(kwargs["messages"][-1].get("content", "")):
            reminders_40.append(rno)
        if rno <= 38:
            for c in _make_tool_call_chunks(f"c{rno}", "probe", {"n": rno}):
                yield c
        else:
            for c in _make_text_chunks(["全部完成"]):
                yield c

    llm1.chat_stream = stream_40
    agent1 = AgentLoop(
        llm=llm1, tool_registry=reg1, permission_checker=PermissionChecker(),
        system_prompt="SYS", max_iterations=60, max_tool_calls=60,
    )
    _ = [e async for e in agent1.run_stream("长程部署")]
    assert reminders_40 == [13]

    # 2. 按计划定期调用 plan(update_step) 打卡推进 30 轮（无错误、无中间正文）：0 次盲跑提醒
    store = PlanStore(base_dir=tmp_path / "plans")
    ptool = PlanTool(store)
    await ptool.execute(operation="create", title="部署计划", steps=["步1", "步2", "步3"])
    pid = store.list_plans()[0].id

    reg2 = ToolRegistry()
    reg2.register(_ProbeTool())
    reg2.register(ptool)
    llm2 = LLMClient(api_key="test")
    reminders_plan: list[int] = []
    pno = 0

    async def stream_plan(**kwargs):
        nonlocal pno
        pno += 1
        if "长程盲跑核查" in str(kwargs["messages"][-1].get("content", "")):
            reminders_plan.append(pno)
        if pno in (10, 20):
            step_idx = 1 if pno == 10 else 2
            for c in _make_tool_call_chunks(
                f"p{pno}", "plan",
                {"operation": "update_step", "plan_id": pid, "step": step_idx, "step_status": "completed"},
            ):
                yield c
        elif pno <= 28:
            for c in _make_tool_call_chunks(f"p{pno}", "probe", {"n": pno + 1}):
                yield c
        else:
            for c in _make_text_chunks(["部署完毕"]):
                yield c

    llm2.chat_stream = stream_plan
    agent2 = AgentLoop(
        llm=llm2, tool_registry=reg2, permission_checker=PermissionChecker(),
        system_prompt="SYS", max_iterations=60, max_tool_calls=60,
    )
    agent2.plan_store = store
    ptool.bind_agent(agent2)
    _ = [e async for e in agent2.run_stream("按计划执行")]
    assert reminders_plan == []


@pytest.mark.asyncio
async def test_review_context_falls_back_to_active_plan_and_clears_closed_active_plan_id(tmp_path):
    """普通模式下 plan(create) 未走 exit_plan_mode 时，_review_context 仍能提取当前待执行步骤；
    计划关闭（abandon / complete）后 _active_plan_id 自动清空，已放弃计划的剩余步骤不泄漏。"""
    from loongcli.plan.store import PlanStore
    from loongcli.tools.plan_tool import PlanTool

    store = PlanStore(base_dir=tmp_path / "plans")
    ptool = PlanTool(store)
    agent = AgentLoop(
        llm=LLMClient(api_key="test"),
        tool_registry=ToolRegistry(),
        permission_checker=PermissionChecker(),
        system_prompt="sys",
    )
    agent.plan_store = store
    agent.messages.append({"role": "user", "content": "部署夏威夷节点"})
    ptool.bind_agent(agent)

    await ptool.execute(operation="create", title="部署", steps=["只读摸底", "安装二进制"])
    pid = store.list_plans()[0].id
    assert agent._active_plan_id is None  # 保持「未审批草稿可被二次 create 覆盖」的语义
    _, step_text = agent._review_context()
    assert step_text == "1. 只读摸底"

    await ptool.execute(operation="update_step", plan_id=pid, step=1, step_status="completed")
    _, step_text2 = agent._review_context()
    assert step_text2 == "2. 安装二进制"

    # 模拟经 exit_plan_mode 绑定的 _active_plan_id 被 abandon 关闭后立即清理且不泄漏剩余步骤
    agent._active_plan_id = pid
    await ptool.execute(operation="abandon", plan_id=pid)
    assert agent._active_plan_id is None
    _, step_after_abandon = agent._review_context()
    assert step_after_abandon == ""


@pytest.mark.asyncio
async def test_benign_readonly_shell_bare_exit_code_does_not_trigger_error_streak():
    """e2b5663e12db 回归：连续多次不同目录的只读探测命令（find/ls 2>/dev/null）返回无错误正文的裸退出码时，
    不误触发连续同类错误止损警告，也不冲掉已有的非只读 shell 错误连击。"""
    from loongcli.security.permissions import PermissionMode

    class _ProbeShell(Tool):
        name = "shell"
        description = "shell"
        parameters = {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}

        async def execute(self, command: str) -> str:
            if command.startswith(("find ", "ls -d ")):
                return "[exit code: 1 — 一般错误]\n"
            return "[exit code: 1 — 一般错误]\nPermissionError: write denied"

    script = [
        _make_tool_call_chunks("f1", "shell", {"command": "find /d -maxdepth 3 -iname '*tsubasa*' 2>/dev/null"}),
        _make_tool_call_chunks("f2", "shell", {"command": "find /c/Users -maxdepth 3 -iname '*tsubasa*' 2>/dev/null"}),
        _make_tool_call_chunks("f3", "shell", {"command": "find /d -maxdepth 3 -iname '*yamabiko*' 2>/dev/null"}),
        _make_tool_call_chunks("f4", "shell", {"command": "ls -d /d/Apps /d/program/tsubasa 2>/dev/null"}),
        # 非只读错误连击中穿插裸退出码只读探测，也不得清空非只读连击
        _make_tool_call_chunks("w1", "shell", {"command": "python write1.py"}),
        _make_tool_call_chunks("w2", "shell", {"command": "python write2.py"}),
        _make_tool_call_chunks("f5", "shell", {"command": "find /d -maxdepth 2 -iname '*slugger*' 2>/dev/null"}),
        _make_tool_call_chunks("w3", "shell", {"command": "python write3.py"}),
        _make_text_chunks(["完成探测"]),
    ]
    llm = LLMClient(api_key="test")

    async def mock_stream(**kwargs):
        for c in script.pop(0):
            yield c

    llm.chat_stream = mock_stream
    reg = ToolRegistry()
    reg.register(_ProbeShell())
    agent = AgentLoop(
        llm=llm, tool_registry=reg,
        permission_checker=PermissionChecker(PermissionMode.SKIP),
        system_prompt="sys",
    )
    _ = [e async for e in agent.run_stream("搜索本机客户端")]

    by_id = {m["tool_call_id"]: m["content"] for m in agent.messages if m.get("role") == "tool"}
    for fid in ("f1", "f2", "f3", "f4", "f5"):
        assert "<system-reminder>" not in by_id[fid], fid
    assert "<system-reminder>" in by_id["w3"] and "连续 3 次" in by_id["w3"]


@pytest.mark.asyncio
async def test_unknown_tool_reported_accurately_in_plan_mode_and_turn_telemetry_counts_align(tmp_path):
    """e2b5663e12db & fb654911eb8a 回归：
    (1) 规划模式下调未注册幻觉工具（seerxng__placeholder）报「错误：未知工具」，不误报「审批通过后自动恢复」；
    (2) turn(end) 遥测同时准确记录 tool_calls（放行预算数）、tool_execs（等于 tool_exec 条数）与 blocked_calls。"""
    from loongcli.core.telemetry import EventLogger
    from loongcli.memory.conversation import ConversationStore
    from loongcli.security.permissions import PermissionMode

    class _DummyRead(Tool):
        name = "read_file"
        description = "read"
        parameters = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}

        async def execute(self, path: str) -> str:
            return "content"

    class _DummyWrite(Tool):
        name = "write_file"
        description = "write"
        parameters = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}

        async def execute(self, path: str) -> str:
            return "成功写入"

    conv = ConversationStore(base_dir=tmp_path / "sessions")
    telemetry = EventLogger.for_session(conv)
    reg = ToolRegistry()
    reg.register(_DummyRead())
    reg.register(_DummyWrite())

    script = [
        _make_tool_call_chunks("u1", "seerxng__placeholder", {"x": "1"}),
        _make_tool_call_chunks("w1", "write_file", {"path": "a.txt"}),
        _make_tool_call_chunks("r1", "read_file", {"path": "a.txt"}),
        _make_text_chunks(["只读检查完成"]),
    ]
    llm = LLMClient(api_key="test")

    async def mock_stream(**kwargs):
        for c in script.pop(0):
            yield c

    llm.chat_stream = mock_stream
    agent = AgentLoop(
        llm=llm, tool_registry=reg,
        permission_checker=PermissionChecker(PermissionMode.SKIP),
        system_prompt="sys",
        services=AgentServices(conversation_store=conv, telemetry=telemetry),
    )
    agent.enter_plan_mode()
    _ = [e async for e in agent.run_stream("规划检查")]

    by_id = {m["tool_call_id"]: m["content"] for m in agent.messages if m.get("role") == "tool"}
    assert by_id["u1"].startswith("错误：未知工具") and "seerxng__placeholder" in by_id["u1"]
    assert "审批通过后所有工具自动恢复" not in by_id["u1"]
    assert "规划模式下工具 write_file 不可用" in by_id["w1"]
    assert by_id["r1"] == "content"

    events = [
        json.loads(line)
        for line in (conv.base_dir / f"{conv.session_id}.events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tool_exec_events = [e for e in events if e.get("type") == "tool_exec"]
    turn_end = next(e for e in events if e.get("type") == "turn" and e.get("phase") == "end")
    assert len(tool_exec_events) == 3
    assert turn_end["tool_calls"] == 1
    assert turn_end["blocked_calls"] == 2
    assert turn_end["tool_execs"] == len(tool_exec_events) == 3
