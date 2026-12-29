from __future__ import annotations

import asyncio
import json
import pytest
from unittest.mock import MagicMock, AsyncMock, patch

from loongcli.tools.agent_tool import AgentTool, COORDINATOR_SYSTEM_PROMPT, AUTO_TIMEOUT
from loongcli.tools.routing import AgentRole, SUBAGENT_BLACKLIST, COORDINATOR_ALLOWED
from loongcli.tools.base import ToolRegistry
from loongcli.core.task import TaskManager, Task, TaskStatus


def _make_registry():
    registry = ToolRegistry()
    for name in ["shell", "read_file", "glob", "grep", "write_file", "edit_file",
                 "delegate", "wait_tasks", "stop_task", "send_message", "task_status",
                 "memorize", "plan"]:
        dummy = MagicMock()
        dummy.name = name
        dummy.get_schema.return_value = {
            "type": "function",
            "function": {"name": name, "parameters": {}},
        }
        registry.register(dummy)
    return registry


def _make_tool(depth=0):
    tm = TaskManager()
    llm = MagicMock()
    registry = _make_registry()
    security = MagicMock()
    tool = AgentTool(
        task_manager=tm, llm=llm, parent_registry=registry,
        security=security, depth=depth,
    )
    return tool, tm


# ── Mode tests ──────────────────────────────────────────────────────


class TestBackgroundMode:

    @pytest.mark.asyncio
    async def test_background_returns_immediately(self):
        tool, tm = _make_tool()
        with patch.object(tm, "create_and_run", new_callable=AsyncMock) as mock_run:
            fake_task = Task(prompt="bg")
            fake_task._async_task = asyncio.create_task(asyncio.sleep(100))
            mock_run.return_value = fake_task

            result = await tool.execute(prompt="do stuff", mode="background")

            assert "task_id" in result
            assert fake_task.id in result
            assert "后台" in result

            fake_task._async_task.cancel()
            try:
                await fake_task._async_task
            except asyncio.CancelledError:
                pass


class TestAutoMode:

    @pytest.mark.asyncio
    async def test_auto_returns_result_if_fast(self):
        tool, tm = _make_tool()

        async def fast_run(prompt, agent_loop, depth, parent_id=None):
            task = Task(prompt=prompt)
            tm.register(task)

            async def quick():
                await asyncio.sleep(0.01)
                task.status = TaskStatus.COMPLETED
                task.result = "fast result"
                tm.push_notification(task)

            task._async_task = asyncio.create_task(quick())
            task._agent_loop = agent_loop
            return task

        tm.create_and_run = fast_run

        result = await tool.execute(prompt="quick task", mode="auto", timeout=5)
        parsed = json.loads(result)
        assert parsed["status"] == "completed"
        assert parsed["result"] == "fast result"
        # #2：快 auto 已内联返回结果，待注入通知必须已摘除（防回合末尾二次注入）
        assert tm.drain_notifications() == []

    @pytest.mark.asyncio
    async def test_auto_backgrounds_on_timeout(self):
        tool, tm = _make_tool()

        async def slow_run(prompt, agent_loop, depth, parent_id=None):
            task = Task(prompt=prompt)
            tm.register(task)
            task._async_task = asyncio.create_task(asyncio.sleep(100))
            task._agent_loop = agent_loop
            return task

        tm.create_and_run = slow_run

        result = await tool.execute(prompt="slow task", mode="auto", timeout=0.05)
        assert "自动转后台" in result
        assert "task_id" in result

        # Cleanup
        for t in tm._tasks.values():
            if t._async_task and not t._async_task.done():
                t._async_task.cancel()
                try:
                    await t._async_task
                except asyncio.CancelledError:
                    pass


class TestSyncMode:

    @pytest.mark.asyncio
    async def test_sync_returns_result(self):
        tool, tm = _make_tool()

        async def fast_run(prompt, agent_loop, depth, parent_id=None):
            task = Task(prompt=prompt)
            tm.register(task)

            async def quick():
                await asyncio.sleep(0.01)
                task.status = TaskStatus.COMPLETED
                task.result = "X" * 50000
                tm.push_notification(task)

            task._async_task = asyncio.create_task(quick())
            task._agent_loop = agent_loop
            return task

        tm.create_and_run = fast_run

        result = await tool.execute(prompt="sync task", mode="sync", timeout=5)
        parsed = json.loads(result)
        assert parsed["status"] == "completed"
        # #2：sync 已内联返回截断后结果，待注入通知必须已摘除，且不击穿 36K 预算
        assert len(parsed["result"]) <= 36000 + 200
        assert tm.drain_notifications() == []

    @pytest.mark.asyncio
    async def test_sync_timeout_returns_timeout_status(self):
        tool, tm = _make_tool()

        async def slow_run(prompt, agent_loop, depth, parent_id=None):
            task = Task(prompt=prompt)
            tm.register(task)
            task._async_task = asyncio.create_task(asyncio.sleep(100))
            task._agent_loop = agent_loop
            return task

        tm.create_and_run = slow_run

        result = await tool.execute(prompt="slow", mode="sync", timeout=0.05)
        parsed = json.loads(result)
        assert parsed["status"] == "timeout"

        for t in tm._tasks.values():
            if t._async_task and not t._async_task.done():
                t._async_task.cancel()
                try:
                    await t._async_task
                except asyncio.CancelledError:
                    pass


# ── Coordinator routing ─────────────────────────────────────────────


class TestCoordinatorRouting:

    def test_coordinator_registry_includes_coord_tools(self):
        tool, _ = _make_tool()
        reg = tool._build_coordinator_registry()
        names = {s["function"]["name"] for s in reg.get_tool_schemas()}
        assert "delegate" in names
        assert "wait_tasks" in names
        assert "stop_task" in names
        assert "send_message" in names
        assert "task_status" in names
        assert "read_file" in names
        assert "glob" in names
        assert "grep" in names

    def test_coordinator_registry_excludes_write_tools(self):
        tool, _ = _make_tool()
        reg = tool._build_coordinator_registry()
        names = {s["function"]["name"] for s in reg.get_tool_schemas()}
        assert "write_file" not in names
        assert "edit_file" not in names
        # shell 在协调者里只读（执行层闸），替代不再注册的 glob/grep——见 TestReadOnlyShellGate
        assert "memorize" not in names
        assert "plan" not in names

    def test_subagent_registry_excludes_coord_tools(self):
        tool, _ = _make_tool()
        reg = tool._build_sub_registry(None)
        names = {s["function"]["name"] for s in reg.get_tool_schemas()}
        assert "delegate" not in names
        assert "wait_tasks" not in names
        assert "stop_task" not in names
        assert "send_message" not in names
        assert "task_status" not in names
        assert "memorize" not in names

    def test_subagent_registry_keeps_execution_tools(self):
        tool, _ = _make_tool()
        reg = tool._build_sub_registry(None)
        names = {s["function"]["name"] for s in reg.get_tool_schemas()}
        assert "shell" in names
        assert "read_file" in names
        assert "write_file" in names
        assert "edit_file" in names
        assert "glob" in names
        assert "grep" in names


class TestCoordinatorPrompt:

    def test_coordinator_prompt_has_key_sections(self):
        assert "协调者" in COORDINATOR_SYSTEM_PROMPT
        assert "四阶段" in COORDINATOR_SYSTEM_PROMPT
        assert "调研" in COORDINATOR_SYSTEM_PROMPT
        assert "合成" in COORDINATOR_SYSTEM_PROMPT
        assert "实现" in COORDINATOR_SYSTEM_PROMPT
        assert "验证" in COORDINATOR_SYSTEM_PROMPT
        assert "并行" in COORDINATOR_SYSTEM_PROMPT
        assert "stop_task" in COORDINATOR_SYSTEM_PROMPT

    def test_coordinator_prompt_forbids_direct_execution(self):
        assert "不直接执行" in COORDINATOR_SYSTEM_PROMPT
        assert "不写文件" in COORDINATOR_SYSTEM_PROMPT

    def test_coordinator_prompt_does_not_reference_send_message(self):
        """#4：COORDINATOR_SYSTEM_PROMPT 不能再指引已下线的 send_message。"""
        assert "send_message" not in COORDINATOR_SYSTEM_PROMPT


class TestDepthLimit:

    @pytest.mark.asyncio
    async def test_depth_2_can_still_delegate(self):
        """Coordinator at depth 1 can spawn worker at depth 2 (MAX_DEPTH=3)."""
        tool, tm = _make_tool(depth=1)
        # depth+1 = 2 < MAX_DEPTH(3), should NOT be rejected
        assert tool._depth + 1 < TaskManager.MAX_DEPTH

    @pytest.mark.asyncio
    async def test_depth_at_max_rejected(self):
        tool, tm = _make_tool(depth=TaskManager.MAX_DEPTH - 1)
        result = await tool.execute(prompt="test")
        assert "最大嵌套深度" in result

    def test_coordinator_registry_delegate_carries_depth(self):
        """协调者注册表里的 delegate 必须携带自身层级，而非复用父级共享实例。

        回归：AgentTool 全仓只在主装配时构造一次（depth=0），若协调者注册表
        直接复用该实例，_depth 恒为 0，深度闸在真实装配路径上永远不可达。
        """
        tool, _ = _make_tool()
        d1 = tool._build_coordinator_registry()._tools["delegate"]
        assert d1 is not tool
        assert d1._depth == tool._depth + 1

    @pytest.mark.asyncio
    async def test_coordinator_chain_hits_depth_gate(self):
        """真实装配链路：主(0) → 协调者(1) → 协调者(2) 的 delegate 必须被深度闸拦下。"""
        tool, _ = _make_tool()
        d1 = tool._build_coordinator_registry()._tools["delegate"]
        d2 = d1._build_coordinator_registry()._tools["delegate"]
        assert d2._depth == 2
        result = await d2.execute(prompt="test")
        assert "最大嵌套深度" in result


# ── 2026-12-28 跨层审计批次 3：delegate 在 Esc 取消与 sync 超时时终止子代理防僵尸泄漏 ──


class TestDelegateZombiePrevention:

    @pytest.mark.asyncio
    async def test_external_cancel_stops_shielded_subagent(self):
        tool, tm = _make_tool()
        sub_started = asyncio.Event()
        sub_cancelled = asyncio.Event()

        async def slow_run(prompt, agent_loop, depth, parent_id=None):
            task = Task(prompt=prompt)
            tm.register(task)

            async def worker():
                sub_started.set()
                try:
                    await asyncio.sleep(60)
                except asyncio.CancelledError:
                    sub_cancelled.set()
                    raise

            task._async_task = asyncio.create_task(worker())
            task._agent_loop = agent_loop
            return task

        tm.create_and_run = slow_run

        parent_call = asyncio.create_task(tool.execute(prompt="long work", mode="auto", timeout=30))
        await sub_started.wait()
        parent_call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await parent_call

        assert sub_cancelled.is_set(), "父调用 Esc 取消后子代理不应因 shield 继续在后台僵尸运行"
        only_task = next(iter(tm._tasks.values()))
        assert only_task.status == TaskStatus.FAILED
        assert only_task._async_task.done()
        assert tm.drain_notifications() == []

    @pytest.mark.asyncio
    async def test_sync_timeout_stops_subagent_and_salvages_partial(self):
        tool, tm = _make_tool()
        sub_cancelled = asyncio.Event()

        async def slow_run(prompt, agent_loop, depth, parent_id=None):
            task = Task(prompt=prompt)
            agent_loop.messages = [
                {"role": "assistant", "content": "阶段发现 A", "tool_calls": [
                    {"id": "t1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"x.py"}'}},
                ]},
            ]
            tm.register(task)

            async def worker():
                try:
                    await asyncio.sleep(60)
                except asyncio.CancelledError:
                    sub_cancelled.set()
                    raise

            task._async_task = asyncio.create_task(worker())
            task._agent_loop = agent_loop
            return task

        tm.create_and_run = slow_run

        raw = await tool.execute(prompt="sync work", mode="sync", timeout=0.05)
        parsed = json.loads(raw)
        assert parsed["status"] == "timeout"
        assert sub_cancelled.is_set(), "sync 模式超时返回后必须停止后台子代理"
        only_task = next(iter(tm._tasks.values()))
        assert only_task._async_task.done()
        assert only_task.status == TaskStatus.TIMEOUT
        assert "read_file" in parsed["result"] and "阶段发现 A" in parsed["result"]
        assert tm.drain_notifications() == []
