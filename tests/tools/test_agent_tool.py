import pytest
from unittest.mock import MagicMock, AsyncMock, patch

from loongcli.tools.agent_tool import AgentTool
from loongcli.tools.routing import SUBAGENT_BLACKLIST
from loongcli.tools.send_message import SendMessageTool
from loongcli.tools.task_status import TaskStatusTool
from loongcli.tools.base import ToolRegistry
from loongcli.core.task import TaskManager, Task, TaskStatus


class TestAgentTool:
    def _make_tool(self, depth=0):
        tm = TaskManager()
        llm = MagicMock()
        registry = ToolRegistry()

        dummy = MagicMock()
        dummy.name = "shell"
        dummy.get_schema.return_value = {
            "type": "function",
            "function": {"name": "shell", "parameters": {}},
        }
        registry.register(dummy)

        delegate_dummy = MagicMock()
        delegate_dummy.name = "delegate"
        delegate_dummy.get_schema.return_value = {
            "type": "function",
            "function": {"name": "delegate", "parameters": {}},
        }
        registry.register(delegate_dummy)

        security = MagicMock()
        tool = AgentTool(
            task_manager=tm,
            llm=llm,
            parent_registry=registry,
            security=security,
            depth=depth,
        )
        return tool, tm

    @pytest.mark.asyncio
    async def test_max_depth_rejected(self):
        tool, tm = self._make_tool(depth=TaskManager.MAX_DEPTH - 1)
        result = await tool.execute(prompt="test")
        assert "最大嵌套深度" in result

    @pytest.mark.asyncio
    async def test_subagent_inherits_parent_checker_noninteractive(self):
        """SubAgents must reuse the parent's permission checker (not a blanket
        SKIP) and run non-interactively, so they can't bypass confirmation."""
        tool, tm = self._make_tool()
        captured = {}

        class FakeLoop:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        async def fake_create_and_run(prompt, agent_loop, depth, parent_id=None):
            return Task(prompt=prompt)

        with patch("loongcli.tools.agent_tool.AgentLoop", FakeLoop):
            tm.create_and_run = fake_create_and_run
            await tool.execute(prompt="do it", mode="background")

        assert captured["interactive"] is False
        assert captured["permission_checker"] is tool._permission_checker

    @pytest.mark.asyncio
    async def test_hook_manager_forwarded_to_subagent(self):
        """hook 当安全闸用时子代理不能是旁路——注入的 hook_manager 进 AgentServices。"""
        tm = TaskManager()
        registry = ToolRegistry()
        sentinel = object()
        tool = AgentTool(
            task_manager=tm,
            llm=MagicMock(),
            parent_registry=registry,
            security=MagicMock(),
            hook_manager=sentinel,
        )
        captured = {}

        class FakeLoop:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        async def fake_create_and_run(prompt, agent_loop, depth, parent_id=None):
            return Task(prompt=prompt)

        with patch("loongcli.tools.agent_tool.AgentLoop", FakeLoop):
            tm.create_and_run = fake_create_and_run
            await tool.execute(prompt="do it", mode="background")

        assert captured["services"].hook_manager is sentinel

    def test_build_sub_registry_excludes_blacklisted(self):
        tool, _ = self._make_tool()
        sub = tool._build_sub_registry(None)
        names = {s["function"]["name"] for s in sub.get_tool_schemas()}
        assert "shell" in names
        assert "delegate" not in names

    def test_build_sub_registry_with_allowed_filter(self):
        tool, _ = self._make_tool()
        sub = tool._build_sub_registry(["shell"])
        names = {s["function"]["name"] for s in sub.get_tool_schemas()}
        assert names == {"shell"}

    def test_build_sub_registry_empty_list_grants_no_tools(self):
        """#1：tools=[] 不能因 falsy 反转为授予全部工具，必须返回空工具集。"""
        tool, _ = self._make_tool()
        sub = tool._build_sub_registry([])
        assert sub._tools == {}
        assert sub.get_tool_schemas() == []

    @pytest.mark.asyncio
    async def test_delegate_empty_tools_via_registry_grants_no_tools(self):
        """#1：经 ToolRegistry 派发 delegate(tools=[]) 子代理工具集为空。"""
        tool, tm = self._make_tool()
        reg = ToolRegistry()
        reg.register(tool)
        captured = {}

        class CapturingLoop:
            def __init__(self, **kwargs):
                captured["tools"] = dict(kwargs["tool_registry"]._tools)

        async def fake_create_and_run(prompt, agent_loop, depth, parent_id=None):
            return Task(prompt=prompt)

        with patch("loongcli.tools.agent_tool.AgentLoop", CapturingLoop):
            tm.create_and_run = fake_create_and_run
            await reg.execute_by_name("delegate", {
                "prompt": "只做纯推理", "tools": [], "mode": "background",
            })

        assert captured["tools"] == {}

    @pytest.mark.asyncio
    async def test_delegate_rejects_bad_prompt_mode_and_timeout_before_spawning(self):
        """#3：空 prompt、非法 mode、timeout<=0 在派发前即报错且绝不启动后台子代理。"""
        from loongcli.core.agent import _is_tool_error_result

        tool, tm = self._make_tool()
        for kwargs in (
            {"prompt": ""},
            {"prompt": "   \n"},
            {"prompt": "ok", "mode": "bogus"},
            {"prompt": "ok", "mode": "sync", "timeout": 0},
            {"prompt": "ok", "mode": "sync", "timeout": -5},
            {"prompt": "ok", "mode": "auto", "timeout": float("nan")},
            {"prompt": "ok", "mode": "background", "timeout": 0},
        ):
            res = await tool.execute(**kwargs)
            assert res.startswith("错误："), f"{kwargs} -> {res}"
            assert _is_tool_error_result("delegate", res, False)
        assert tm._tasks == {}

    def test_sub_llm_defaults_to_llm(self):
        tool, _ = self._make_tool()
        assert tool._sub_llm is tool._llm

    def test_sub_llm_override(self):
        tm = TaskManager()
        llm = MagicMock()
        sub_llm = MagicMock()
        registry = ToolRegistry()
        security = MagicMock()
        tool = AgentTool(
            task_manager=tm, llm=llm, parent_registry=registry,
            security=security, sub_llm=sub_llm,
        )
        assert tool._sub_llm is sub_llm
        assert tool._sub_llm is not tool._llm

    def test_tool_schema(self):
        tool, _ = self._make_tool()
        reg = ToolRegistry()
        reg.register(tool)
        schemas = reg.get_tool_schemas()
        assert len(schemas) == 1
        assert schemas[0]["function"]["name"] == "delegate"
        assert "prompt" in schemas[0]["function"]["parameters"]["properties"]

    @pytest.mark.asyncio
    async def test_subagent_compact_threshold_tracks_model_window(self):
        """子代理压缩阈值 = 模型窗口 − 摘要预留，不再硬编码 16k。

        16k（≈1M 模型的 1.6%）会让子代理在子任务中途反复压缩，把父代理依赖的
        细节摘掉——与域 3 扇入精度直接冲突。子代理用同一个模型，阈值应与主 agent
        同策略，实际效果是子代理跑完整个子任务而不中途压缩。
        """
        from loongcli.core.compact import model_context_window, SUMMARY_TOKEN_RESERVE

        tm = TaskManager()
        llm = MagicMock()
        llm.model = "deepseek-v4-flash"
        tool = AgentTool(
            task_manager=tm, llm=llm,
            parent_registry=ToolRegistry(), security=MagicMock(),
        )
        captured = {}

        class FakeLoop:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        async def fake_create_and_run(prompt, agent_loop, depth, parent_id=None):
            return Task(prompt=prompt)

        with patch("loongcli.tools.agent_tool.AgentLoop", FakeLoop):
            tm.create_and_run = fake_create_and_run
            await tool.execute(prompt="do it", mode="background")

        expected = max(0, model_context_window("deepseek-v4-flash") - SUMMARY_TOKEN_RESERVE)
        assert captured["services"].compactor.threshold == expected
        assert captured["services"].compactor.threshold != 16000
        assert captured["services"].compactor.threshold > 16000


class TestSendMessageTool:
    @pytest.mark.asyncio
    async def test_send_message(self):
        tm = TaskManager()
        task = Task(prompt="test")
        tm.register(task)
        tool = SendMessageTool(tm)
        result = await tool.execute(task_id=task.id, message="hello")
        assert "已送达" in result
        assert task.mailbox == ["hello"]


class TestTaskStatusTool:
    @pytest.mark.asyncio
    async def test_status(self):
        tm = TaskManager()
        task = Task(prompt="check")
        tm.register(task)
        tool = TaskStatusTool(tm)
        result = await tool.execute(task_id=task.id)
        assert "running" in result
        assert task.id in result

    @pytest.mark.asyncio
    async def test_big_result_capped_with_trace_pointer(self):
        # 自管预算：入口豁免后无人兜底，超长结果须在这里截断并附 trace 指针
        # （入口一刀切时重调本工具会返回同样的截断——死循环陷阱）
        import json
        from loongcli.core.task import SINGLE_TASK_RESULT_CAP

        tm = TaskManager()
        task = Task(prompt="big")
        task.status = TaskStatus.COMPLETED
        task.result = "调研数据行\n" * 5000  # 30K chars
        loop = MagicMock()
        loop.conversation_store = MagicMock(
            base_dir="/tmp/tasks", session_id="cap000000001")
        task._agent_loop = loop
        tm.register(task)

        tool = TaskStatusTool(tm)
        info = json.loads(await tool.execute(task_id=task.id))
        assert len(info["result"]) <= SINGLE_TASK_RESULT_CAP + 200
        assert "结果已截断" in info["result"]
        assert "cap000000001.json" in info["result"]
        assert "重新调用工具" not in info["result"]

    @pytest.mark.asyncio
    async def test_task_status_clears_notification_preserves_result_and_trims_prompt(self):
        """#10/#12/#18：查终态清通知、保留 task.result 可重复读、截断长 prompt、未找到带错误前缀。"""
        import json
        from loongcli.core.agent import _is_tool_error_result

        tm = TaskManager()
        task = Task(prompt="超长提示" * 200, status=TaskStatus.COMPLETED, result="真实结果" * 100)
        tm.register(task)
        tm.push_notification(task)

        tool = TaskStatusTool(tm)
        first = json.loads(await tool.execute(task_id=task.id))
        assert first["result"] == task.result
        assert len(first["prompt"]) == 201 and first["prompt"].endswith("…")
        assert tm.drain_notifications() == []  # 已内联返回，通知已摘除

        # 再次查询仍能读到完整结果
        second = json.loads(await tool.execute(task_id=task.id))
        assert second["result"] == task.result

        # 未找到返回带「错误：」前缀
        missing = await tool.execute(task_id="ghost")
        assert missing.startswith("错误：")
        assert _is_tool_error_result("task_status", missing, False)
