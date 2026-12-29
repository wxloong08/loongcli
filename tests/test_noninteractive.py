import pytest
import json
import sys
from io import StringIO
from types import SimpleNamespace
from unittest.mock import MagicMock, patch, AsyncMock
from argparse import Namespace

from loongcli.main import _build_prompt, _run_noninteractive, _brief, _async_main
from loongcli.core.agent import AgentLoop
from loongcli.core.llm import LLMClient
from loongcli.core.events import TextDelta, ToolCallStart, ToolCallResult, AgentDone, ConfirmRequest
from loongcli.tools.base import ToolRegistry
from loongcli.security.permissions import PermissionChecker


def _make_args(output_format="text", no_stream=False, verbose=False, prompt=None):
    return Namespace(
        prompt=prompt,
        output_format=output_format,
        no_stream=no_stream,
        verbose=verbose,
        image=None,
    )


def test_build_prompt_with_arg():
    args = Namespace(prompt="hello world")
    with patch("loongcli.main.sys") as mock_sys:
        mock_sys.stdin.isatty.return_value = True
        from loongcli.main import _build_prompt
        result = _build_prompt(args)
    assert result == "hello world"


def test_build_prompt_no_arg_tty():
    args = Namespace(prompt=None)
    with patch("loongcli.main.sys") as mock_sys:
        mock_sys.stdin.isatty.return_value = True
        result = _build_prompt(args)
    assert result is None


def test_build_prompt_piped_stdin():
    args = Namespace(prompt=None)
    with patch("loongcli.main.sys") as mock_sys:
        mock_sys.stdin.isatty.return_value = False
        mock_sys.stdin.read.return_value = "piped content\n"
        result = _build_prompt(args)
    assert result == "piped content"


def test_build_prompt_piped_stdin_with_arg():
    args = Namespace(prompt="analyze this")
    with patch("loongcli.main.sys") as mock_sys:
        mock_sys.stdin.isatty.return_value = False
        mock_sys.stdin.read.return_value = "file content here\n"
        result = _build_prompt(args)
    assert result == "file content here\n\nanalyze this"


def test_brief_args():
    assert _brief({"a": "short"}) == "a=short"
    assert "..." in _brief({"a": "x" * 50})


@pytest.mark.asyncio
async def test_async_main_uses_module_path_import_before_memory_migration():
    args = Namespace(
        prompt=None,
        continue_session=False,
        resume=False,
        dangerously_skip_permissions=False,
        output_format="text",
        no_stream=False,
        verbose=False,
        profile=None,
        image=None,
    )
    cfg = SimpleNamespace(
        providers={"ds": SimpleNamespace(api_key="test-key", base_url="https://api.deepseek.com")},
        skill_dirs=[],
        mcp_servers={},
        hooks={},
        compact_threshold=None,
    )
    router = MagicMock()
    # thinking / reasoning_effort：启动时按模型能力吸附思考档位要读它们（todo 37），真 LLMClient 总有这两个字段
    router.client.side_effect = [
        SimpleNamespace(model="test-model", thinking=False, reasoning_effort="high"),
        SimpleNamespace(model="test-model", thinking=False, reasoning_effort="high"),
    ]

    with (
        patch("loongcli.main._parse_args", return_value=args),
        patch("loongcli.main._build_prompt", return_value=None),
        patch("loongcli.main.Config.load", return_value=cfg),
        patch("loongcli.main.ModelRouter.from_config", return_value=router),
        patch("loongcli.main.migrate_kv_to_markdown", side_effect=RuntimeError("migration reached")),
    ):
        with pytest.raises(RuntimeError, match="migration reached"):
            await _async_main()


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


@pytest.mark.asyncio
async def test_noninteractive_text_stream():
    llm = LLMClient(api_key="test")
    text_chunks = _make_text_chunks(["Hello", " World"])

    async def mock_stream(**kwargs):
        for c in text_chunks:
            yield c

    llm.chat_stream = mock_stream

    registry = ToolRegistry()
    checker = PermissionChecker()
    agent = AgentLoop(llm=llm, tool_registry=registry, permission_checker=checker)

    args = _make_args(output_format="text", no_stream=False)
    mcp = MagicMock()
    mcp.disconnect_all = AsyncMock()

    buf = StringIO()
    with patch("loongcli.main.sys") as mock_sys:
        mock_sys.stdout = buf
        mock_sys.stderr = sys.stderr
        await _run_noninteractive(agent, "hi", args, mcp)

    output = buf.getvalue()
    assert "Hello World" in output


@pytest.mark.asyncio
async def test_noninteractive_text_no_stream():
    llm = LLMClient(api_key="test")
    text_chunks = _make_text_chunks(["Hello", " World"])

    async def mock_stream(**kwargs):
        for c in text_chunks:
            yield c

    llm.chat_stream = mock_stream

    registry = ToolRegistry()
    checker = PermissionChecker()
    agent = AgentLoop(llm=llm, tool_registry=registry, permission_checker=checker)

    args = _make_args(output_format="text", no_stream=True)
    mcp = MagicMock()
    mcp.disconnect_all = AsyncMock()

    buf = StringIO()
    with patch("loongcli.main.sys") as mock_sys:
        mock_sys.stdout = buf
        mock_sys.stderr = sys.stderr
        await _run_noninteractive(agent, "hi", args, mcp)

    output = buf.getvalue()
    assert output == "Hello World\n"


@pytest.mark.asyncio
async def test_noninteractive_json_output():
    llm = LLMClient(api_key="test")
    text_chunks = _make_text_chunks(["Hello"])

    async def mock_stream(**kwargs):
        for c in text_chunks:
            yield c

    llm.chat_stream = mock_stream

    registry = ToolRegistry()
    checker = PermissionChecker()
    agent = AgentLoop(llm=llm, tool_registry=registry, permission_checker=checker)

    args = _make_args(output_format="json")
    mcp = MagicMock()
    mcp.disconnect_all = AsyncMock()

    buf = StringIO()
    with patch("loongcli.main.sys") as mock_sys:
        mock_sys.stdout = buf
        mock_sys.stderr = sys.stderr
        await _run_noninteractive(agent, "hi", args, mcp)

    data = json.loads(buf.getvalue())
    assert data["content"] == "Hello"


@pytest.mark.asyncio
async def test_noninteractive_confirm_auto_denied():
    """ConfirmRequest should be auto-denied in non-interactive mode."""
    llm = LLMClient(api_key="test")

    tc_delta = MagicMock()
    tc_delta.index = 0
    tc_delta.id = "call_1"
    tc_delta.type = "function"
    tc_delta.function = MagicMock()
    tc_delta.function.name = "shell"
    tc_delta.function.arguments = json.dumps({"command": "rm -rf /tmp/test"})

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

    text_chunks = _make_text_chunks(["OK"])

    call_count = 0

    async def mock_stream(**kwargs):
        nonlocal call_count
        call_count += 1
        src = [chunk1, chunk2] if call_count == 1 else text_chunks
        for c in src:
            yield c

    llm.chat_stream = mock_stream

    from loongcli.tools.base import Tool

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

    registry = ToolRegistry()
    registry.register(ShellTool())
    checker = PermissionChecker()
    agent = AgentLoop(llm=llm, tool_registry=registry, permission_checker=checker)

    args = _make_args(verbose=True)
    mcp = MagicMock()
    mcp.disconnect_all = AsyncMock()

    buf = StringIO()
    err_buf = StringIO()
    with patch("loongcli.main.sys") as mock_sys:
        mock_sys.stdout = buf
        mock_sys.stderr = err_buf
        await _run_noninteractive(agent, "delete stuff", args, mcp)

    output = buf.getvalue()
    assert "OK" in output


@pytest.mark.asyncio
async def test_noninteractive_disconnects_mcp():
    llm = LLMClient(api_key="test")
    text_chunks = _make_text_chunks(["Done"])

    async def mock_stream(**kwargs):
        for c in text_chunks:
            yield c

    llm.chat_stream = mock_stream

    registry = ToolRegistry()
    checker = PermissionChecker()
    agent = AgentLoop(llm=llm, tool_registry=registry, permission_checker=checker)

    args = _make_args()
    mcp = MagicMock()
    mcp.disconnect_all = AsyncMock()

    buf = StringIO()
    with patch("loongcli.main.sys") as mock_sys:
        mock_sys.stdout = buf
        mock_sys.stderr = sys.stderr
        await _run_noninteractive(agent, "hi", args, mcp)

    mcp.disconnect_all.assert_called_once()


def _agent_with_stream(mock_stream):
    llm = LLMClient(api_key="test")
    llm.chat_stream = mock_stream
    return AgentLoop(llm=llm, tool_registry=ToolRegistry(), permission_checker=PermissionChecker())


async def _run_capture(agent, args):
    mcp = MagicMock()
    mcp.disconnect_all = AsyncMock()
    out, err = StringIO(), StringIO()
    with patch("loongcli.main.sys") as mock_sys:
        mock_sys.stdout = out
        mock_sys.stderr = err
        code = await _run_noninteractive(agent, "hi", args, mcp)
    return code, out.getvalue(), err.getvalue()


async def _failing_stream(**kwargs):
    raise RuntimeError("Error code: 402 - Insufficient Balance")
    yield  # 让它成为异步生成器


@pytest.mark.asyncio
async def test_noninteractive_success_exit_zero():
    async def ok(**kwargs):
        for c in _make_text_chunks(["Hello"]):
            yield c
    code, out, err = await _run_capture(_agent_with_stream(ok), _make_args())
    assert code == 0 and "Hello" in out and err == ""


@pytest.mark.asyncio
async def test_noninteractive_llm_failure_exit_nonzero_text():
    """模型调用失败（余额不足）→ 退出码 1，失败原因写 stderr，不混进 stdout 正文。"""
    code, out, err = await _run_capture(_agent_with_stream(_failing_stream), _make_args())
    assert code == 1
    assert "402" in err and "402" not in out


@pytest.mark.asyncio
async def test_noninteractive_llm_failure_json_error_field():
    code, out, err = await _run_capture(_agent_with_stream(_failing_stream), _make_args(output_format="json"))
    data = json.loads(out)
    assert code == 1
    assert "402" in data["error"]


@pytest.mark.asyncio
async def test_noninteractive_iteration_cap_note_shown_exit_zero():
    """达到迭代上限不算执行失败（退出 0），但上限提示要出现在输出里，此前被静默丢弃。"""
    agent = _agent_with_stream(_failing_stream)

    async def fake_run_stream(prompt, images=None):
        yield TextDelta(text="partial")
        yield AgentDone(content="⚠ 已达到迭代上限（30轮），自动停止。")

    agent.run_stream = fake_run_stream
    code, out, err = await _run_capture(agent, _make_args(output_format="json"))
    data = json.loads(out)
    assert code == 0 and "error" not in data
    assert data["content"].startswith("partial\n") and "迭代上限" in data["content"]


@pytest.mark.asyncio
async def test_noninteractive_exit_plan_mode_auto_cancels_without_deadlock(tmp_path):
    """#20：非交互模式下调用 exit_plan_mode 必须自动取消而非永远卡在 await approval_future。"""
    import asyncio
    from loongcli.plan.store import PlanStore, Plan, PlanStep
    from loongcli.tools.exit_plan_mode import ExitPlanModeTool

    store = PlanStore(base_dir=tmp_path / "plans")
    plan = Plan(title="NI Plan", approach="方案正文", steps=[PlanStep(index=0, description="s1")])
    store.save(plan)

    tc_delta = MagicMock()
    tc_delta.index = 0
    tc_delta.id = "call_exit"
    tc_delta.type = "function"
    tc_delta.function = MagicMock()
    tc_delta.function.name = "exit_plan_mode"
    tc_delta.function.arguments = json.dumps({"plan_id": plan.id})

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

    call_count = 0

    async def mock_stream(**kwargs):
        nonlocal call_count
        call_count += 1
        src = [chunk1, chunk2] if call_count == 1 else _make_text_chunks(["计划已取消结束"])
        for c in src:
            yield c

    llm = LLMClient(api_key="test")
    llm.chat_stream = mock_stream
    registry = ToolRegistry()
    exit_tool = ExitPlanModeTool()
    registry.register(exit_tool)
    agent = AgentLoop(llm=llm, tool_registry=registry, permission_checker=PermissionChecker())
    agent.plan_store = store
    exit_tool.bind_agent(agent)
    exit_tool.bind_plan_store(store)
    agent.enter_plan_mode()

    code, out, _ = await asyncio.wait_for(
        _run_capture(agent, _make_args(no_stream=True, verbose=True)),
        timeout=2.0,
    )
    assert code == 0
    assert "计划已取消结束" in out
    # 取消审批后自动退出规划模式，草稿标为 abandoned 防僵尸（对齐 ea5d54e 契约）
    assert agent.plan_mode is False
    assert store.load(plan.id).status == "abandoned"
    assert store.get_active_plans() == []
    tool_msgs = [m["content"] for m in agent.messages if m.get("role") == "tool"]
    assert any("用户取消了计划" in m and "abandoned" in m and "已退出规划模式" in m for m in tool_msgs)


@pytest.mark.asyncio
async def test_async_main_noninteractive_crash_still_disconnects_mcp(tmp_path, monkeypatch):
    """非交互模式执行中途抛异常退出时，_async_main 的 finally 仍必须调用 mcp.disconnect_all() 回收子进程。"""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from loongcli.main import _async_main

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    args = SimpleNamespace(
        prompt="run once",
        continue_session=False,
        resume=False,
        dangerously_skip_permissions=False,
        auto_permissions=False,
        output_format="text",
        no_stream=False,
        verbose=False,
        profile=None,
        image=None,
    )
    cfg = SimpleNamespace(
        providers={"ds": SimpleNamespace(api_key="k", base_url="https://api.deepseek.com")},
        role_bindings={},
        model_profiles={},
        skill_dirs=[],
        mcp_servers={},
        hooks={},
        compact_threshold=0,
        auto_recall=False,
        auto_extract=False,
        memory_reminder=False,
        verify_loop=False,
    )
    router = MagicMock()
    router.client.return_value = SimpleNamespace(model="deepseek-flash", thinking=False, reasoning_effort="high", vision=False)
    router.context_window_for_model = lambda m: 128000

    fake_mcp = MagicMock()
    fake_mcp.connect_all = AsyncMock(return_value=[])
    fake_mcp.disconnect_all = AsyncMock()
    fake_mcp.get_instructions_section.return_value = ""

    with (
        patch("loongcli.main._parse_args", return_value=args),
        patch("loongcli.main._build_prompt", return_value="run once"),
        patch("loongcli.main.Config.load", return_value=cfg),
        patch("loongcli.main.ModelRouter.from_config", return_value=router),
        patch("loongcli.main.MCPManager", return_value=fake_mcp),
        patch("loongcli.main._run_noninteractive", side_effect=RuntimeError("mid-turn boom")),
    ):
        with pytest.raises(RuntimeError, match="mid-turn boom"):
            await _async_main()

    fake_mcp.disconnect_all.assert_awaited_once()


@pytest.mark.asyncio
async def test_noninteractive_verbose_distinguishes_success_check_and_error_cross():
    """2026-12-28 批次 4 第 14 项：CLI --verbose 模式复用 _is_tool_error_result 区分 ✓ 与 ✗（且含方括号不崩 markup）。"""
    agent = _agent_with_stream(_failing_stream)

    async def fake_run_stream(prompt, images=None):
        yield ToolCallStart(tool_name="read_file", arguments={"path": "a.py"})
        yield ToolCallResult(tool_name="read_file", result="ok content")
        yield ToolCallStart(tool_name="shell", arguments={"command": "exit 1"})
        yield ToolCallResult(tool_name="shell", result="[exit code: 1 — 一般错误]\nboom")
        yield AgentDone(content="结束")

    agent.run_stream = fake_run_stream
    code, _, err = await _run_capture(agent, _make_args(verbose=True))
    assert code == 0
    assert "✓ read_file:" in err
    assert "✗ shell: [exit code: 1" in err
