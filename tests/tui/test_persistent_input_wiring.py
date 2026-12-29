"""常驻输入框接入 TUI（14c/14d）：提交分流、插话排队、StreamView 改走输入框动态区。"""
from __future__ import annotations

import asyncio
import io

import pytest
from prompt_toolkit.formatted_text import fragment_list_to_text, to_formatted_text
from rich.console import Console
from rich.spinner import Spinner
from rich.text import Text

from loongcli.tui.app import TUI
from loongcli.tui.input_bar import InputBar
from loongcli.tui.mdstream import StreamView

from tests.tui.test_input_bar import _Out


class _Agent:
    def __init__(self):
        self.queued: list[str] = []

    def queue_user_input(self, text):
        self.queued.append(text)


def _tui():
    tui = TUI()
    tui.console = Console(file=io.StringIO(), force_terminal=True, width=80)
    tui._bar = InputBar(input=None, output=_Out())
    tui._idle_inputs = asyncio.Queue()
    return tui


async def _route(tui, agent, *texts):
    task = asyncio.create_task(tui._route_submissions(agent))
    for t in texts:
        await tui._bar.submissions.put(t)
    await asyncio.sleep(0.05)
    task.cancel()


@pytest.mark.asyncio
async def test_idle_submission_goes_to_main_loop():
    tui, agent = _tui(), _Agent()
    await _route(tui, agent, "你好")
    assert tui._idle_inputs.get_nowait() == "你好"
    assert agent.queued == []


@pytest.mark.asyncio
async def test_busy_submission_becomes_interjection():
    tui, agent = _tui(), _Agent()
    tui._busy = True
    await _route(tui, agent, "顺便改一下 README")
    assert agent.queued == ["顺便改一下 README"]
    assert tui._idle_inputs.empty()
    assert "已排队" in tui.console.file.getvalue()


@pytest.mark.asyncio
async def test_slash_command_while_busy_rejected():
    tui, agent = _tui(), _Agent()
    tui._busy = True
    await _route(tui, agent, "/compact")
    assert agent.queued == [] and tui._idle_inputs.empty()
    assert "运行中不支持斜杠命令" in tui.console.file.getvalue()


@pytest.mark.asyncio
async def test_eof_forwarded_to_main_loop():
    tui, agent = _tui(), _Agent()
    tui._busy = True                     # 运行中按 Ctrl+D 也要能退出
    await _route(tui, agent, None)
    assert tui._idle_inputs.get_nowait() is None


def test_interrupt_key_idle_is_noop_and_busy_interrupts():
    tui = _tui()
    tui._on_interrupt_key()              # 空闲：什么都不发生
    hits = []
    tui._turn_interrupt = lambda: hits.append(1)
    tui._on_interrupt_key()
    assert hits == [1]


def test_streamview_with_live_target_never_builds_rich_live():
    targets = []
    buf = io.StringIO()
    view = StreamView(Console(file=buf, force_terminal=True, width=60),
                      live_target=lambda r, status=False: targets.append(r))
    view.status(Spinner("dots", text="思考中"))
    assert view._spinner is None and targets[-1] is not None
    for ch in "第一行\n\n第二行\n\n第三行\n\n第四行\n\n第五行\n\n第六行\n\n第七行\n\n第八行\n":
        view.append_text(ch)
    assert view._md is not None and view._md._live is None
    view.close()
    assert targets[-1] is None                        # 收尾清空动态区
    out = buf.getvalue()
    assert "第一行" in out and "第八行" in out        # 正文完整落进滚动区
    assert out.count("第一行") == 1


def test_input_bar_renders_rich_renderable_above_prompt():
    bar = InputBar(input=None, output=_Out())
    bar.set_live_renderable(Text("正文尾部"))
    text = fragment_list_to_text(to_formatted_text(bar._message()))
    assert text.index("正文尾部") < text.index("❯")
    bar.set_live_renderable(None)
    text = fragment_list_to_text(to_formatted_text(bar._message()))
    assert "正文尾部" not in text


def test_status_line_reflects_agent_state():
    from loongcli.tui.app import _fmt_tokens
    assert [_fmt_tokens(n) for n in (987, 45321, 1_000_000, 1_234_567)] == ["987", "45K", "1M", "1.2M"]

    class _LLM:
        model, thinking, reasoning_effort = "deepseek-v4-pro", True, "max"

    class _Comp:
        threshold = 987_000

    class _A:
        llm, compactor, _last_prompt_tokens, plan_mode = _LLM(), _Comp(), 45_321, True

    tui = _tui()
    tui._agent = _A()
    left, right = tui._status_line()
    assert "Shift+Tab" in left
    assert right == "deepseek-v4-pro · thinking max · 上下文 45K（压缩线 987K） · 规划模式"
    tui._busy = True
    assert "打字即插话" in tui._status_line()[0]


def test_status_line_shows_running_background_tasks_and_fits_narrow_width():
    """底栏仅在有 RUNNING 后台任务时追加「N 后台」，为 0 时原样不动，并兼容窄屏渐进降级。"""
    from prompt_toolkit.utils import get_cwidth
    from loongcli.core.task import Task, TaskManager, TaskStatus
    from loongcli.tui.input_bar import _fit_toolbar

    class _LLM:
        model, thinking, reasoning_effort = "deepseek-v4-pro", True, "max"

    class _Comp:
        threshold = 987_000

    tm = TaskManager()

    class _A:
        llm, compactor, _last_prompt_tokens, plan_mode = _LLM(), _Comp(), 45_321, False
        task_manager = tm

    tui = _tui()
    tui._agent = _A()

    # 0 个运行中（含已完成任务）：与原样完全一致
    tm.register(Task(prompt="done", status=TaskStatus.COMPLETED))
    left0, right0 = tui._status_line()
    assert right0 == "deepseek-v4-pro · thinking max · 上下文 45K（压缩线 987K）"
    assert "后台" not in right0

    # 2 个运行中：右侧追加「2 后台」
    tm.register(Task(prompt="r1", status=TaskStatus.RUNNING))
    tm.register(Task(prompt="r2", status=TaskStatus.RUNNING))
    left2, right2 = tui._status_line()
    assert right2 == "deepseek-v4-pro · thinking max · 上下文 45K（压缩线 987K） · 2 后台"

    # 兼容 _fit_toolbar 窄屏渐进降级：120 列保留完整，60 列平滑裁剪不越宽
    wide_bar = _fit_toolbar(left2, right2, 120)
    assert "2 后台" in wide_bar
    assert get_cwidth(wide_bar) <= 120
    narrow_bar = _fit_toolbar(left2, right2, 60)
    assert "deepseek-v4-pro" in narrow_bar
    assert get_cwidth(narrow_bar) <= 60


def test_prompt_shows_mode_and_follows_provider():
    """有模式名时提示符是品红「规划 ❯」；模式被别处清掉（计划批准自动退出）下一次重画就变回绿色「❯」。
    app 侧接线（Shift+Tab 进出）由 e2e guard_input_frame 覆盖。"""
    mode = ["规划"]
    bar = InputBar(input=None, output=_Out(), mode_provider=lambda: mode[0])
    assert bar._message().value.endswith("\x1b[1;35m规划 ❯ \x1b[0m") and bar._prompt_text() == "规划 ❯ "
    mode[0] = ""
    assert bar._message().value.endswith("\x1b[1;32m❯ \x1b[0m") and bar._prompt_text() == "❯ "
    bar.mode_provider = lambda: 1 / 0          # 取值出错当普通模式，不炸输入框
    assert bar._prompt_text() == "❯ "


def test_thinking_status_shows_elapsed_not_content(monkeypatch):
    """思考状态只显示「思考中… 计时」，秒数在渲染时现算（同一个对象挂着不动也会走）。"""
    from loongcli.tui import app as app_mod
    now = [100.0]
    monkeypatch.setattr(app_mod.time, "monotonic", lambda: now[0])
    status = app_mod._ThinkingStatus((0, 2))

    def render():
        buf = io.StringIO()
        Console(file=buf, width=60, force_terminal=False).print(status)
        return buf.getvalue()

    assert "思考中… 0s" in render()
    now[0] += 12
    assert "思考中… 12s" in render()
    now[0] += 60
    assert "思考中… 1m12s" in render()


def test_tool_exec_status_shows_elapsed_and_latest_shell_output(monkeypatch):
    """耗时工具执行行显示实时跳秒，收到流式输出时在次行展示最新进度而不覆盖转圈与计时。"""
    from loongcli.tui import app as app_mod

    now = [200.0]
    monkeypatch.setattr(app_mod.time, "monotonic", lambda: now[0])
    status = app_mod._ToolExecStatus("shell", {"command": "pytest -q"}, (0, 2))

    def render():
        buf = io.StringIO()
        Console(file=buf, width=80, force_terminal=False).print(status)
        return buf.getvalue()

    assert "shell(pytest -q) · 0s" in render()
    now[0] += 12
    out = render()
    assert "shell(pytest -q) · 12s" in out
    status.set_output("collecting 42 items", "stdout")
    now[0] += 5
    out2 = render()
    assert "shell(pytest -q) · 17s" in out2
    assert "collecting 42 items" in out2


@pytest.mark.asyncio
async def test_streamview_heartbeat_refreshes_during_silent_tool():
    """无输出耗时命令期间，StreamView 独立异步心跳持续触发刷新，停状态后立即停跳防泄漏。"""
    ticks = 0

    def on_tick():
        nonlocal ticks
        ticks += 1

    buf = io.StringIO()
    view = StreamView(
        Console(file=buf, force_terminal=True, width=80),
        live_target=lambda r, status=False: None,
        heartbeat_cb=on_tick,
        heartbeat_interval=0.02,
    )
    view.status(Text("shell(sleep 10) · 0s"))
    await asyncio.sleep(0.09)
    assert ticks >= 2
    view.stop_status()
    after_stop = ticks
    await asyncio.sleep(0.06)
    assert ticks == after_stop
    assert view._heartbeat_task is None


@pytest.mark.asyncio
async def test_agent_ensure_ready_awaits_warmup_and_degrades_on_error():
    """后台预热在首条消息构造请求前完成并暴露新工具；预热异常时安全降级不崩溃。"""
    from unittest.mock import MagicMock
    from loongcli.core.agent import AgentLoop, AgentServices
    from loongcli.core.events import AgentDone
    from loongcli.core.llm import LLMClient
    from loongcli.security.permissions import PermissionChecker
    from loongcli.tools.base import Tool, ToolRegistry

    class _LateTool(Tool):
        name = "late_mcp"
        description = "registered by warmup"
        parameters = {"type": "object", "properties": {}}

        async def execute(self) -> str:
            return "ok"

    seen_tools = []

    def _one_chunk(text):
        c = MagicMock()
        c.choices = [MagicMock()]
        c.choices[0].delta.content = text
        c.choices[0].delta.tool_calls = None
        c.choices[0].finish_reason = "stop"
        c.usage = None
        return c

    llm = LLMClient(api_key="test")

    async def fake_stream(messages, tools=None, **kw):
        seen_tools.append([t["function"]["name"] for t in (tools or [])])
        yield _one_chunk("done")

    llm.chat_stream = fake_stream
    registry = ToolRegistry()

    async def warmup():
        await asyncio.sleep(0.01)
        registry.register(_LateTool())

    agent = AgentLoop(
        llm=llm,
        tool_registry=registry,
        permission_checker=PermissionChecker(),
        services=AgentServices(ensure_ready=warmup),
    )
    events = [e async for e in agent.run_stream("hello")]
    assert any(isinstance(e, AgentDone) and e.content == "done" for e in events)
    assert seen_tools and "late_mcp" in seen_tools[0]

    # 预热异常安全降级，不崩溃
    async def broken_warmup():
        raise RuntimeError("mcp boom")

    agent_bad = AgentLoop(
        llm=llm,
        tool_registry=ToolRegistry(),
        permission_checker=PermissionChecker(),
        services=AgentServices(ensure_ready=broken_warmup),
    )
    events_bad = [e async for e in agent_bad.run_stream("hi")]
    assert any(isinstance(e, AgentDone) and e.content == "done" for e in events_bad)


@pytest.mark.asyncio
async def test_first_turn_cancel_during_slow_warmup_does_not_lock_second_turn():
    """回归：慢速 MCP 预热期用户按 Esc 中断首轮，shield 保护后台预热继续完成，第二轮仍可正常运行；
    若预热任务本身已被外部取消，后续轮次也安全清理降级而不锁死会话。"""
    from unittest.mock import MagicMock
    from loongcli.core.agent import AgentLoop, AgentServices
    from loongcli.core.events import AgentDone
    from loongcli.core.git_context import GitContext
    from loongcli.core.llm import LLMClient
    from loongcli.main import _WarmupController
    from loongcli.security.permissions import PermissionChecker
    from loongcli.tools.base import Tool, ToolRegistry

    class _SlowMcpTool(Tool):
        name = "slow_mcp_search"
        description = "registered after slow warmup"
        parameters = {"type": "object", "properties": {}}

        async def execute(self) -> str:
            return "ok"

    mcp_entered = asyncio.Event()
    release_mcp = asyncio.Event()

    class _SlowMCP:
        async def connect_all(self):
            mcp_entered.set()
            await release_mcp.wait()
            return [_SlowMcpTool()]

        def register_tools(self, reg: ToolRegistry):
            reg.register(_SlowMcpTool())

    def _one_chunk(text):
        c = MagicMock()
        c.choices = [MagicMock()]
        c.choices[0].delta.content = text
        c.choices[0].delta.tool_calls = None
        c.choices[0].finish_reason = "stop"
        c.usage = None
        return c

    seen_tools: list[list[str]] = []
    llm = LLMClient(api_key="test")

    async def fake_stream(messages, tools=None, **kw):
        seen_tools.append([t["function"]["name"] for t in (tools or [])])
        yield _one_chunk("second-turn-ok")

    llm.chat_stream = fake_stream
    registry = ToolRegistry()
    warmup_state = {"git_ctx": GitContext(is_repo=False, branch="")}
    warmup = _WarmupController(
        mcp=_SlowMCP(),  # type: ignore[arg-type]
        registry=registry,
        warmup_state=warmup_state,
        collect_git=lambda: GitContext(is_repo=True, branch="dev"),
    )
    agent = AgentLoop(
        llm=llm,
        tool_registry=registry,
        permission_checker=PermissionChecker(),
        services=AgentServices(ensure_ready=warmup.ensure_ready),
    )
    tui = _tui()

    # 首轮启动并卡在慢速 MCP 预热中，模拟用户按 Esc 中断当前回合
    warmup.start()
    await mcp_entered.wait()
    turn1 = asyncio.create_task(tui._handle_agent_response(agent, "第一轮提问"))
    await asyncio.sleep(0.02)
    tui._on_interrupt_key()
    interrupted = await turn1
    assert interrupted is True
    assert "回合已中断" in tui.console.file.getvalue()
    # shield 保护：后台预热任务未被首轮取消连坐杀死
    assert warmup.task is not None and not warmup.task.cancelled()

    # 放行慢速 MCP 预热，第二轮正常跑通且能拿到预热注册的 MCP 工具
    release_mcp.set()
    interrupted2 = await tui._handle_agent_response(agent, "第二轮提问")
    assert interrupted2 is False
    assert warmup.done is True
    assert warmup_state["git_ctx"].branch == "dev"
    assert seen_tools == [["slow_mcp_search"]]
    assert agent.messages[-1]["content"] == "second-turn-ok"

    # 兜底分支：若 warmup.task 本身被外部取消，ensure_ready 清理降级而非向后续轮抛 CancelledError
    never_finish = asyncio.Event()

    class _HangingMCP:
        async def connect_all(self):
            await never_finish.wait()
            return []

        def register_tools(self, reg):
            pass

    warmup2 = _WarmupController(
        mcp=_HangingMCP(),  # type: ignore[arg-type]
        registry=ToolRegistry(),
        warmup_state={"git_ctx": GitContext(is_repo=False, branch="")},
        collect_git=lambda: GitContext(is_repo=False, branch=""),
    )
    warmup2.start()
    await asyncio.sleep(0)
    assert warmup2.task is not None
    warmup2.task.cancel()
    try:
        await warmup2.task
    except asyncio.CancelledError:
        pass
    assert warmup2.task.cancelled()

    agent2 = AgentLoop(
        llm=llm,
        tool_registry=ToolRegistry(),
        permission_checker=PermissionChecker(),
        services=AgentServices(ensure_ready=warmup2.ensure_ready),
    )
    events2 = [e async for e in agent2.run_stream("降级后仍可提问")]
    assert any(isinstance(e, AgentDone) and e.content == "second-turn-ok" for e in events2)
    assert warmup2.done is True and warmup2.task is None
