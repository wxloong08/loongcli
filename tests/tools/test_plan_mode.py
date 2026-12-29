from __future__ import annotations

import asyncio
import json
import pytest
from unittest.mock import MagicMock, AsyncMock, patch
from pathlib import Path

from loongcli.core.agent import AgentLoop, PLAN_MODE_TOOLS
from loongcli.core.events import PlanApproval
from loongcli.core.messages import PLAN_MODE_REMINDER, PLAN_EXIT_REMINDER
from loongcli.tools.enter_plan_mode import EnterPlanModeTool
from loongcli.tools.exit_plan_mode import ExitPlanModeTool
from loongcli.tools.routing import AgentRole, SUBAGENT_BLACKLIST
from loongcli.tools.base import ToolRegistry
from loongcli.plan.store import PlanStore, Plan, PlanStep
from loongcli.security.permissions import PermissionChecker, PermissionMode


def _make_agent(**overrides):
    llm = MagicMock()
    llm.model = "deepseek-v4-flash"
    llm.chat_stream = AsyncMock()
    registry = ToolRegistry()
    for name in ["read_file", "write_file", "edit_file", "shell", "glob", "grep",
                 "plan", "enter_plan_mode", "exit_plan_mode"]:
        dummy = MagicMock()
        dummy.name = name
        dummy.is_mcp = False
        dummy.get_schema = MagicMock(return_value={
            "type": "function",
            "function": {"name": name, "parameters": {}},
        })
        registry.register(dummy)

    perm = PermissionChecker(PermissionMode.SKIP)
    agent = AgentLoop(
        llm=llm,
        tool_registry=registry,
        permission_checker=perm,
        system_prompt="test system prompt",
        **overrides,
    )
    return agent


# ── EnterPlanModeTool ──────────────────────────────────────────────


class TestEnterPlanMode:

    @pytest.mark.asyncio
    async def test_enter_plan_mode(self):
        agent = _make_agent()
        tool = EnterPlanModeTool()
        tool.bind_agent(agent)

        assert not agent.plan_mode
        result = await tool.execute()
        assert agent.plan_mode
        assert "规划模式" in result

    @pytest.mark.asyncio
    async def test_already_in_plan_mode(self):
        agent = _make_agent()
        tool = EnterPlanModeTool()
        tool.bind_agent(agent)

        agent.enter_plan_mode()
        result = await tool.execute()
        assert "已经处于规划模式" in result

    @pytest.mark.asyncio
    async def test_subagent_cannot_enter(self):
        agent = _make_agent(role=AgentRole.SUBAGENT)
        tool = EnterPlanModeTool()
        tool.bind_agent(agent)

        result = await tool.execute()
        assert "SubAgent" in result
        assert not agent.plan_mode

    @pytest.mark.asyncio
    async def test_no_agent_bound(self):
        tool = EnterPlanModeTool()
        result = await tool.execute()
        assert "未绑定" in result


# ── ExitPlanModeTool ───────────────────────────────────────────────


class TestExitPlanMode:

    def _make_store(self, tmp_path: Path) -> PlanStore:
        return PlanStore(base_dir=tmp_path / "plans")

    @pytest.mark.asyncio
    async def test_exit_returns_approval_marker(self, tmp_path):
        agent = _make_agent()
        agent.enter_plan_mode()
        store = self._make_store(tmp_path)
        plan = Plan(title="Test", steps=[PlanStep(index=0, description="step1")])
        store.save(plan)

        tool = ExitPlanModeTool()
        tool.bind_agent(agent)
        tool.bind_plan_store(store)

        result = await tool.execute(plan_id=plan.id)
        data = json.loads(result)
        assert data["__plan_approval__"] is True
        assert data["plan_id"] == plan.id
        assert "Test" in data["plan_summary"]

    @pytest.mark.asyncio
    async def test_not_in_plan_mode(self, tmp_path):
        agent = _make_agent()
        store = self._make_store(tmp_path)
        tool = ExitPlanModeTool()
        tool.bind_agent(agent)
        tool.bind_plan_store(store)

        result = await tool.execute(plan_id="xxx")
        assert "不在规划模式" in result

    @pytest.mark.asyncio
    async def test_plan_not_found(self, tmp_path):
        agent = _make_agent()
        agent.enter_plan_mode()
        store = self._make_store(tmp_path)
        tool = ExitPlanModeTool()
        tool.bind_agent(agent)
        tool.bind_plan_store(store)

        result = await tool.execute(plan_id="nonexistent")
        assert "未找到" in result

    @pytest.mark.asyncio
    async def test_empty_steps_rejected(self, tmp_path):
        agent = _make_agent()
        agent.enter_plan_mode()
        store = self._make_store(tmp_path)
        plan = Plan(title="Empty", steps=[])
        store.save(plan)

        tool = ExitPlanModeTool()
        tool.bind_agent(agent)
        tool.bind_plan_store(store)

        result = await tool.execute(plan_id=plan.id)
        assert "没有步骤" in result


# ── AgentLoop Plan Mode State ─────────────────────────────────────


class TestAgentPlanState:

    def test_initial_state(self):
        agent = _make_agent()
        assert not agent.plan_mode
        assert agent._active_plan_id is None

    def test_enter_exit(self):
        agent = _make_agent()
        agent.enter_plan_mode()
        assert agent.plan_mode

        agent.exit_plan_mode(plan_id="test-123")
        assert not agent.plan_mode
        assert agent._active_plan_id == "test-123"

    def test_exit_without_plan(self):
        agent = _make_agent()
        agent.enter_plan_mode()
        agent.exit_plan_mode()
        assert not agent.plan_mode
        assert agent._active_plan_id is None

    def test_manual_exit_preserves_existing_active_plan_id(self):
        """手动切出规划模式（plan_id=None）不得冲掉已批准的活跃计划 ID；新计划获批时正常替换。"""
        agent = _make_agent()
        agent.enter_plan_mode()
        agent.exit_plan_mode(plan_id="plan-approved-1")
        assert agent._active_plan_id == "plan-approved-1"
        assert agent._plan_exit_notice_pending is False

        # 执行中途再按 Shift+Tab / /plan 进出规划模式：保留既有活跃计划
        agent.enter_plan_mode()
        agent.exit_plan_mode()
        assert not agent.plan_mode
        assert agent._active_plan_id == "plan-approved-1"
        assert agent._plan_exit_notice_pending is True

        # 新计划审批通过：更新为新 plan_id
        agent.enter_plan_mode()
        agent.exit_plan_mode(plan_id="plan-approved-2")
        assert agent._active_plan_id == "plan-approved-2"
        assert agent._plan_exit_notice_pending is False


# ── Tool Filtering ────────────────────────────────────────────────


class TestPlanModeToolFiltering:

    def test_plan_mode_tools_constant(self):
        assert "read_file" in PLAN_MODE_TOOLS
        assert "shell" in PLAN_MODE_TOOLS          # 只读：执行层按白名单拦（2026-11-19 替代 glob/grep/lsp_*）
        assert "skill" in PLAN_MODE_TOOLS
        assert "web_search" in PLAN_MODE_TOOLS
        assert "web_fetch" in PLAN_MODE_TOOLS
        assert "delegate" in PLAN_MODE_TOOLS
        assert "batch_delegate" in PLAN_MODE_TOOLS
        assert "plan" in PLAN_MODE_TOOLS
        assert "exit_plan_mode" in PLAN_MODE_TOOLS
        assert "write_file" not in PLAN_MODE_TOOLS
        assert "edit_file" not in PLAN_MODE_TOOLS

    def test_normal_mode_all_tools(self):
        agent = _make_agent()
        schemas = agent.tool_registry.get_tool_schemas(role=agent.role)
        names = {s["function"]["name"] for s in schemas}
        assert "write_file" in names
        assert "shell" in names

    def test_plan_mode_filters_schemas(self):
        agent = _make_agent()
        agent.enter_plan_mode()
        schemas = agent.tool_registry.get_tool_schemas(role=agent.role)
        filtered = [s for s in schemas if s["function"]["name"] in PLAN_MODE_TOOLS]
        assert len(filtered) <= len(PLAN_MODE_TOOLS)
        for s in filtered:
            assert s["function"]["name"] in PLAN_MODE_TOOLS


# ── System Prompt Injection ───────────────────────────────────────


class TestPlanPromptInjection:
    """保前缀 KV 缓存：进出规划模式与活跃计划推进绝不改写 messages[0]。"""

    def test_plan_mode_does_not_mutate_system_prompt(self):
        agent = _make_agent()
        agent.enter_plan_mode()
        assert agent._build_plan_injection() == ""

    def test_active_plan_does_not_mutate_system_prompt(self, tmp_path):
        agent = _make_agent()
        store = PlanStore(base_dir=tmp_path / "plans")
        plan = Plan(title="My Plan", steps=[
            PlanStep(index=0, description="do thing"),
        ])
        store.save(plan)

        agent.plan_store = store
        agent._active_plan_id = plan.id
        assert agent._build_plan_injection() == ""

    def test_no_injection_normal_mode(self):
        agent = _make_agent()
        injection = agent._build_plan_injection()
        assert injection == ""

    def test_rebuild_keeps_base_prompt_unchanged_in_plan_mode(self):
        agent = _make_agent()
        agent._system_prompt_builder = lambda: "base prompt"
        agent.enter_plan_mode()
        agent._rebuild_system_prompt()

        assert agent.messages[0]["content"] == "base prompt"


# ── Routing Blacklist ─────────────────────────────────────────────


class TestPlanModeRouting:

    def test_plan_mode_tools_in_subagent_blacklist(self):
        assert "enter_plan_mode" in SUBAGENT_BLACKLIST
        assert "exit_plan_mode" in SUBAGENT_BLACKLIST


# ── PlanApproval Event ────────────────────────────────────────────


class TestPlanApprovalEvent:

    def test_event_fields(self):
        loop = asyncio.new_event_loop()
        future = loop.create_future()
        event = PlanApproval(
            plan_id="test",
            plan_summary="my plan",
            future=future,
        )
        assert event.plan_id == "test"
        assert event.plan_summary == "my plan"
        loop.close()


# ── /plan command ─────────────────────────────────────────────────


class TestPlanCommand:

    @pytest.mark.asyncio
    async def test_no_args_toggles_enter_plan_mode(self):
        from loongcli.tui.commands import PlanCommand, CommandContext
        from rich.console import Console
        from io import StringIO

        console = Console(file=StringIO(), force_terminal=True)
        agent = MagicMock()
        agent.plan_mode = False
        agent._active_plan_id = None
        agent.plan_store = None
        tui = MagicMock()
        tui._bar = None
        tui._handle_agent_response = AsyncMock()
        ctx = CommandContext(console=console, agent=agent, memory=None, registry=MagicMock(), tui=tui)

        cmd = PlanCommand()
        await cmd.run([], ctx)
        agent.enter_plan_mode.assert_called_once()
        tui._handle_agent_response.assert_not_called()
        output = console.file.getvalue()
        assert "已进入规划模式" in output

    @pytest.mark.asyncio
    async def test_no_args_in_plan_mode_toggles_exit(self):
        from loongcli.tui.commands import PlanCommand, CommandContext
        from rich.console import Console
        from io import StringIO

        console = Console(file=StringIO(), force_terminal=True)
        agent = MagicMock()
        agent.plan_mode = True
        tui = MagicMock()
        tui._bar = None
        tui._handle_agent_response = AsyncMock()
        ctx = CommandContext(console=console, agent=agent, memory=None, registry=MagicMock(), tui=tui)

        cmd = PlanCommand()
        await cmd.run([], ctx)
        agent.exit_plan_mode.assert_called_once()
        tui._handle_agent_response.assert_not_called()
        output = console.file.getvalue()
        assert "已退出规划模式" in output

    @pytest.mark.asyncio
    async def test_off_exits_plan_mode_without_sending_task(self):
        from loongcli.tui.commands import PlanCommand, CommandContext
        from rich.console import Console
        from io import StringIO

        console = Console(file=StringIO(), force_terminal=True)
        agent = MagicMock()
        agent.plan_mode = True
        tui = MagicMock()
        tui._bar = None
        tui._handle_agent_response = AsyncMock()
        ctx = CommandContext(console=console, agent=agent, memory=None, registry=MagicMock(), tui=tui)

        cmd = PlanCommand()
        await cmd.run(["off"], ctx)
        agent.exit_plan_mode.assert_called_once()
        tui._handle_agent_response.assert_not_called()
        assert "已退出规划模式" in console.file.getvalue()

    @pytest.mark.asyncio
    async def test_off_when_not_in_plan_mode_does_not_send_task(self):
        from loongcli.tui.commands import PlanCommand, CommandContext
        from rich.console import Console
        from io import StringIO

        console = Console(file=StringIO(), force_terminal=True)
        agent = MagicMock()
        agent.plan_mode = False
        tui = MagicMock()
        tui._bar = None
        tui._handle_agent_response = AsyncMock()
        ctx = CommandContext(console=console, agent=agent, memory=None, registry=MagicMock(), tui=tui)

        cmd = PlanCommand()
        await cmd.run(["off"], ctx)
        agent.enter_plan_mode.assert_not_called()
        tui._handle_agent_response.assert_not_called()
        assert "未处于规划模式" in console.file.getvalue()

    @pytest.mark.asyncio
    async def test_with_args_enters_plan_mode(self):
        from loongcli.tui.commands import PlanCommand, CommandContext
        from rich.console import Console
        from io import StringIO

        console = Console(file=StringIO(), force_terminal=True)
        agent = MagicMock()
        agent.plan_mode = False
        agent._active_plan_id = None
        agent.plan_store = None
        tui = MagicMock()
        tui._bar = None
        tui._handle_agent_response = AsyncMock()
        ctx = CommandContext(console=console, agent=agent, memory=None, registry=MagicMock(), tui=tui)

        cmd = PlanCommand()
        await cmd.run(["refactor", "auth"], ctx)

        agent.enter_plan_mode.assert_called_once()
        tui._handle_agent_response.assert_called_once()
        call_args = tui._handle_agent_response.call_args
        assert "refactor auth" in call_args[0][1]


# ── 活跃计划注入的前缀稳定性 ───────────────────────


class TestActivePlanInjectionCacheStability:
    """计划推进不得改写 messages[0]——前缀缓存的承重不变量。

    _rebuild_system_prompt 在计划执行期每轮触发。若活跃计划段携带
    format_summary()，每完成一步 messages[0] 就变一次，前缀缓存连同其后的
    全部对话历史一起作废。计划全貌改由 plan update_step 的返回值携带。
    """

    def _store_with_plan(self, tmp_path):
        store = PlanStore(base_dir=tmp_path / "plans")
        plan = Plan(
            title="Test", status="active",
            steps=[PlanStep(index=i, description=f"step {i}") for i in range(3)],
        )
        store.save(plan)
        return store, plan

    def test_injection_stable_across_step_progress(self, tmp_path):
        from loongcli.tools.plan_tool import PlanTool

        store, plan = self._store_with_plan(tmp_path)
        agent = _make_agent()
        agent.plan_store = store
        agent._active_plan_id = plan.id

        before = agent.messages[0]["content"]
        assert agent._build_plan_injection() == ""

        tool = PlanTool(store)
        asyncio.run(tool.execute(operation="update_step", plan_id=plan.id,
                                 step=1, step_status="completed"))

        assert agent._build_plan_injection() == ""
        assert agent.messages[0]["content"] == before, "计划推进后 messages[0] 必须字节不变"

    def test_update_step_result_carries_full_plan(self, tmp_path):
        """全貌改走工具返回值——落在对话尾部，走缓存，零额外代价。"""
        from loongcli.tools.plan_tool import PlanTool

        store, plan = self._store_with_plan(tmp_path)
        tool = PlanTool(store)
        result = asyncio.run(tool.execute(operation="update_step", plan_id=plan.id,
                                          step=2, step_status="completed"))
        assert "步骤 2 已更新" in result
        assert "step 0" in result and "step 2" in result, "返回值应含完整计划"
        assert "1/3" in result


def test_plan_mode_tail_reminders_replace_dead_system_injection():
    """规划模式改走消息尾注（PLAN_MODE_REMINDER / PLAN_EXIT_REMINDER），不再在 agent.py 保留死常量注入。"""
    import loongcli.core.agent as agent_mod

    assert not hasattr(agent_mod, "PLAN_MODE_SYSTEM_INJECTION")
    assert not hasattr(agent_mod, "ACTIVE_PLAN_INJECTION_TEMPLATE")
    assert "exit_plan_mode" in PLAN_MODE_REMINDER
    assert "已退出规划模式" in PLAN_EXIT_REMINDER


# ── 2026-12-20 安全与审批回归（#19, #21, #22, #23） ──


@pytest.mark.asyncio
async def test_enter_plan_mode_mid_turn_recomputes_turn_tools_and_blocks_writes():
    """#19 + 第三刀改造 A：回合中途进入规划模式立即收紧执行层 _turn_tool_names 封死写工具，
    同时保持发往模型的 _turn_tools 与 messages[0] 原样不变以保住 KV 缓存。"""
    agent = _make_agent()
    epm = EnterPlanModeTool()
    epm.bind_agent(agent)
    agent._prepare_turn_tools(False, None)
    before_schemas = list(agent._turn_tools or [])
    before_sys = agent.messages[0]["content"]
    assert "write_file" in agent._turn_tool_names
    assert "edit_file" in agent._turn_tool_names

    msg = await epm.execute()
    assert agent.plan_mode is True
    assert "write_file" not in agent._turn_tool_names
    assert "edit_file" not in agent._turn_tool_names
    assert agent._turn_tools == before_schemas
    assert agent.messages[0]["content"] == before_sys
    # #23：文案不再推荐已移除的 glob / grep
    assert "glob" not in msg and "grep" not in msg


@pytest.mark.asyncio
async def test_exit_plan_mode_includes_approach_and_requires_active_status(tmp_path):
    """#21 & #22：审批摘要携带 approach，且拒绝非 active 状态的计划。"""
    agent = _make_agent()
    agent.enter_plan_mode()
    store = PlanStore(base_dir=tmp_path / "plans")
    plan = Plan(
        title="Refactor",
        approach="## 背景与范围\n采用单点收口方案，放弃重复包装。",
        steps=[PlanStep(index=0, description="step1", criteria=["c1"])],
    )
    store.save(plan)

    tool = ExitPlanModeTool()
    tool.bind_agent(agent)
    tool.bind_plan_store(store)

    raw = await tool.execute(plan_id=plan.id)
    data = json.loads(raw)
    assert "采用单点收口方案" in data["plan_summary"]
    assert data["plan_summary"].index("采用单点收口方案") < data["plan_summary"].index("step1")

    for closed_status in ("completed", "abandoned"):
        plan.status = closed_status
        store.save(plan)
        err = await tool.execute(plan_id=plan.id)
        assert err.startswith("错误：") and closed_status in err


# ── 2026-12-26 纯调研出口、draft 审批升级、MCP 注解防线与前置硬闸不扣配额 ──


@pytest.mark.asyncio
async def test_pure_research_exit_clause_and_no_hardcoded_web_tools():
    """规划期三处提示统一去掉写死的 web_search/web_fetch，并明确纯调研免建计划直接输出结论。"""
    from loongcli.core.events import ToolCallResult
    from tests.core.test_agent import _make_text_chunks, _make_tool_call_chunks

    assert "web_search" not in PLAN_MODE_REMINDER and "web_fetch" not in PLAN_MODE_REMINDER
    assert "不要创建 plan，也不要调用 `exit_plan_mode`" in PLAN_MODE_REMINDER

    agent = _make_agent()
    epm = EnterPlanModeTool()
    epm.bind_agent(agent)
    enter_msg = await epm.execute()
    assert "web_search" not in enter_msg and "web_fetch" not in enter_msg
    assert "不要创建 plan，也不要调用 `exit_plan_mode`" in enter_msg

    script = [
        _make_tool_call_chunks("c_w", "write_file", {"path": "a.py", "content": "x"}),
        _make_text_chunks(["仅做只读汇报"]),
    ]

    async def fake_stream(**kw):
        for c in script.pop(0):
            yield c

    agent.llm.chat_stream = fake_stream
    results = [ev.result async for ev in agent.run_stream("看看代码") if isinstance(ev, ToolCallResult)]
    assert results and "web_search" not in results[0] and "web_fetch" not in results[0]
    assert "不要创建 plan" in results[0]


@pytest.mark.asyncio
async def test_approve_promotes_draft_to_active_and_pre_gates_do_not_consume_budget(tmp_path):
    """exit_plan_mode 接受 draft 提交并在批准后将其升级为 active；前置硬闸拦截不消耗 _tool_call_count；max_tool_calls<=0 安全拦截。"""
    from loongcli.core.events import ToolCallResult
    from loongcli.tools.base import Tool
    from loongcli.tools.plan_tool import PlanTool
    from tests.core.test_agent import _make_text_chunks, _make_tool_call_chunks

    store = PlanStore(base_dir=tmp_path / "plans")
    plan_tool = PlanTool(store)
    exit_tool = ExitPlanModeTool()
    exit_tool.bind_plan_store(store)

    class _StrictEcho(Tool):
        name = "read_file"
        description = "read"
        parameters = {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        }

        async def execute(self, path: str) -> str:
            return f"read:{path}"

    class _WriteTool(Tool):
        name = "write_file"
        description = "write"
        parameters = {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"],
        }

        async def execute(self, path: str, content: str) -> str:
            return "成功写入"

    class _ShellTool(Tool):
        name = "shell"
        description = "shell"
        parameters = {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        }

        async def execute(self, command: str) -> str:
            return "ran"

    reg = ToolRegistry()
    for t in (_StrictEcho(), _WriteTool(), _ShellTool(), plan_tool, exit_tool):
        reg.register(t)

    llm = MagicMock()
    llm.model = "deepseek-flash"
    script = [
        # 3 次前置硬闸拦截（写工具拦截、非只读 shell 拦截、schema 参数错误）：均不应消耗预算
        _make_tool_call_chunks("g1", "write_file", {"path": "a.py", "content": "x"}),
        _make_tool_call_chunks("g2", "shell", {"command": "echo x > out.txt"}),
        _make_tool_call_chunks("g3", "read_file", {"path": 123}),
        _make_text_chunks(["前置拦截测试完成"]),
    ]

    async def fake_stream(**kw):
        for c in script.pop(0):
            yield c

    llm.chat_stream = fake_stream
    agent = AgentLoop(
        llm=llm,
        tool_registry=reg,
        permission_checker=PermissionChecker(PermissionMode.SKIP),
        system_prompt="sys",
        max_tool_calls=5,
    )
    agent.plan_store = store
    plan_tool.bind_agent(agent)
    exit_tool.bind_agent(agent)
    agent.enter_plan_mode()

    async for _ in agent.run_stream("先试硬闸"):
        pass
    assert agent.turn_tool_calls == 0

    # 创建 draft → 提交 exit_plan_mode → 用户批准 → 磁盘状态由 draft 变为 active
    await plan_tool.execute(operation="create", title="升级测试", steps=["步骤1"])
    draft_id = store.list_plans()[0].id
    assert store.load(draft_id).status == "draft"

    script.extend([
        _make_tool_call_chunks("e1", "exit_plan_mode", {"plan_id": draft_id}),
        _make_text_chunks(["已批准进入执行"]),
    ])
    async for ev in agent.run_stream("提交草稿"):
        if isinstance(ev, PlanApproval):
            ev.future.set_result("approve")

    assert agent.plan_mode is False
    assert agent._active_plan_id == draft_id
    assert store.load(draft_id).status == "active"

    # 边界：max_tool_calls=0 时工具绝不执行
    agent_zero = AgentLoop(
        llm=llm,
        tool_registry=reg,
        permission_checker=PermissionChecker(PermissionMode.SKIP),
        system_prompt="sys",
        max_tool_calls=0,
    )
    script.extend([
        _make_tool_call_chunks("z1", "read_file", {"path": "README.md"}),
    ])
    zero_results = [ev.result async for ev in agent_zero.run_stream("零配额") if isinstance(ev, ToolCallResult)]
    assert zero_results and "上限" in zero_results[0]
    assert agent_zero.turn_tool_calls == 0


def test_mcp_annotations_exclude_destructive_or_non_readonly_in_plan_mode():
    """MCP 规划期零误伤防线：仅显式 destructiveHint=True 或 readOnlyHint=False 在规划期排除；未声明注解默认放行。"""
    from types import SimpleNamespace
    from loongcli.mcp.manager import MCPTool

    def _make_mcp(name: str, annotations):
        raw = MagicMock()
        raw.name = name
        raw.description = name
        raw.inputSchema = {"type": "object", "properties": {}}
        raw.annotations = annotations
        return MCPTool("srv", raw, MagicMock())

    t_unannotated = _make_mcp("searxng_search", None)
    t_readonly = _make_mcp("list_items", SimpleNamespace(readOnlyHint=True, destructiveHint=False))
    t_destructive = _make_mcp("drop_db", SimpleNamespace(destructiveHint=True))
    t_writable = _make_mcp("post_tweet", SimpleNamespace(readOnlyHint=False))

    assert t_unannotated.is_read_only_incompatible is False
    assert t_readonly.is_read_only_incompatible is False
    assert t_destructive.is_read_only_incompatible is True
    assert t_writable.is_read_only_incompatible is True

    agent = _make_agent()
    for t in (t_unannotated, t_readonly, t_destructive, t_writable):
        agent.tool_registry.register(t)

    agent._prepare_turn_tools(False, None)
    normal_schemas = list(agent._turn_tools or [])
    assert {"srv__searxng_search", "srv__list_items", "srv__drop_db", "srv__post_tweet"} <= agent._turn_tool_names

    agent.enter_plan_mode()
    # 发往模型的 tools schema 不变（保 KV 缓存），但执行层 _turn_tool_names 排除破坏性/写 MCP
    assert agent._turn_tools == normal_schemas
    assert "srv__searxng_search" in agent._turn_tool_names
    assert "srv__list_items" in agent._turn_tool_names
    assert "srv__drop_db" not in agent._turn_tool_names
    assert "srv__post_tweet" not in agent._turn_tool_names
