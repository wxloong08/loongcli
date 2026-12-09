"""/goal 端到端集成测试（2026-12-04，todo 26.4 候选 7/8/9 的实机验证，Phase 2）。

和 test_goal.py 的区别：执行回合走真的 AgentLoop.run_stream（真的单次运行迭代上限、真的工具执行、
真的 ConversationStore 落盘、真的 events.jsonl 遥测），只有模型是脚本化的——按计划状态决定下一步。
「崩溃」= 丢掉 TUI / AgentLoop 对象，只凭磁盘上的会话文件和计划文件重建，等价于进程退出后 --continue。
规划回合仍直接建计划（规划不是这里要验的东西，test_goal.py 已覆盖）。
"""
import json
from io import StringIO
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from rich.console import Console

from loongcli.core.agent import AgentLoop, AgentServices
from loongcli.core.events import ConfirmRequest
from loongcli.core.intent import StopIntent
from loongcli.core.llm import LLMClient
from loongcli.core.telemetry import EventLogger
from loongcli.memory.conversation import ConversationStore
from loongcli.plan.store import Plan, PlanStep, PlanStore
from loongcli.security.permissions import PermissionChecker, PermissionMode
from loongcli.tools.base import Tool, ToolRegistry
from loongcli.tui.app import TUI

MAX_ITER = 3   # 单次运行的迭代上限压到 3，几轮就能撞上


def _chunk(content=None, tool=None, finish=None):
    c = MagicMock()
    c.choices = [MagicMock()]
    c.choices[0].delta.content = content
    c.choices[0].delta.tool_calls = [tool] if tool else None
    c.choices[0].finish_reason = finish
    c.usage = None
    return c


def _tool_call(call_id, name, args):
    tc = MagicMock()
    tc.index = 0
    tc.id = call_id
    tc.type = "function"
    tc.function = MagicMock()
    tc.function.name = name
    tc.function.arguments = json.dumps(args)
    return [_chunk(tool=tc), _chunk(finish="tool_calls")]


class AdvanceTool(Tool):
    """把计划的下一步标完成；最后一步完成时关闭计划。代替 plan(update_step)，绕开证据闸（那不是这里要验的）。"""
    name = "advance"
    description = "完成计划的下一步"
    parameters = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": []}

    def __init__(self, store: PlanStore, state: dict):
        self._store, self._state = store, state

    async def execute(self, n: int = 0) -> str:
        plan = self._store.load(self._state["plan_id"])
        nxt = plan.current_step()
        if nxt is None:
            return "没有待办步骤"
        nxt.status = "completed"
        if plan.current_step() is None:
            plan.status = "completed"
        self._store.save(plan)
        return f"步骤 {nxt.index} 完成"


class BusyTool(Tool):
    name = "busy"
    description = "原地忙活，不推进计划"
    parameters = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": []}

    async def execute(self, n: int = 0) -> str:
        return f"忙了一下 {n}"


class World:
    """一次「进程」：TUI + AgentLoop 都是新对象，只共享磁盘上的目录。"""

    def __init__(self, root, state, session_id=None):
        self.plan_store = PlanStore(base_dir=root / "plans")
        self.store = ConversationStore(base_dir=root / "sessions")
        messages = []
        if session_id:                                   # --continue：从磁盘恢复
            messages = self.store.resume(session_id) or []
        self.llm = LLMClient(api_key="test")
        self.llm.chat_stream = self._script
        registry = ToolRegistry()
        registry.register(AdvanceTool(self.plan_store, state))
        registry.register(BusyTool())
        self.agent = AgentLoop(
            llm=self.llm, tool_registry=registry,
            permission_checker=PermissionChecker(PermissionMode.SKIP), max_iterations=MAX_ITER,
            services=AgentServices(conversation_store=self.store,
                                   telemetry=EventLogger.for_session(self.store)))
        if messages:
            self.agent.messages = messages
        self.tui = TUI(plan_store=self.plan_store)
        self.tui.console = Console(file=StringIO(), force_terminal=True, width=200)
        self.tui._handle_agent_response = self._handle
        self.state = state
        self.calls = 0

    async def _script(self, **kwargs):
        """脚本化模型：mode=progress 每次调用推进一步、全部完成后文字收工；mode=stuck 一直原地忙。"""
        self.calls += 1
        plan = self.plan_store.load(self.state["plan_id"]) if self.state.get("plan_id") else None
        if plan is not None and plan.current_step() is None:
            for c in [_chunk(content="全部完成"), _chunk(finish="stop")]:
                yield c
            return
        name = "advance" if self.state["mode"] == "progress" else "busy"
        for c in _tool_call(f"call_{self.calls}", name, {"n": self.calls}):
            yield c
        if self.state.get("crash_after_calls") and self.calls >= self.state["crash_after_calls"]:
            raise SystemExit("模拟进程被杀")

    async def _handle(self, agent, prompt, allowed_tools=None, origin=None):
        if allowed_tools:                                # 规划回合：直接建计划
            plan = Plan(title="集成测试计划", steps=[PlanStep(index=i, description=f"步骤 {i}") for i in range(5)])
            self.plan_store.save(plan)
            self.state["plan_id"] = plan.id
            return False
        async for ev in agent.run_stream(prompt, allowed_tools=allowed_tools):
            if isinstance(ev, ConfirmRequest):
                ev.future.set_result(True)
        return False

    def goal_events(self):
        path = self.agent.telemetry.path
        rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return [r for r in rows if r["type"] == "goal"]

    def out(self):
        return self.tui.console.file.getvalue()


async def _start_goal(world):
    with patch.object(world.tui, "_ask_plan_approval", new_callable=AsyncMock, return_value=""), \
         patch("loongcli.tui.app.detect_stop_intent", AsyncMock(return_value=StopIntent.NEEDS_INPUT)):
        await world.tui.run_goal(world.agent, "集成测试目标")


@pytest.mark.asyncio
async def test_a_limit_hit_with_progress_auto_continues_to_completion(tmp_path):
    """(a) 每次运行只有 3 轮、计划 5 步：第一次运行推进 3 步撞上限 → 自动续跑 → 完成。全程不问人。"""
    state = {"mode": "progress"}
    w = World(tmp_path, state)
    await _start_goal(w)       # 意图判断被 patch 成「等用户」：若被调用就会暂停，完成说明没走它
    plan = w.plan_store.load(state["plan_id"])
    assert plan.status == "completed"
    assert w.tui._goal is None
    out = w.out()
    assert "自动续跑" in out and "目标完成" in out and "目标已暂停" not in out
    ev = w.goal_events()
    assert [e["phase"] for e in ev] == ["start", "iteration", "iteration", "end"]
    assert ev[1]["hit_limit"] is True and (ev[1]["steps_done_before"], ev[1]["steps_done_after"]) == (0, 3)
    assert ev[2]["steps_done_after"] == 5 and ev[-1]["outcome"] == "completed"
    assert w.store.meta.get("goal") is None              # 结束后会话里不留目标


@pytest.mark.asyncio
async def test_b_limit_hit_without_progress_pauses_with_reason(tmp_path):
    """(b) 一直原地忙、计划不动：撞上限后暂停，原因写明，会话 meta 里记成暂停。"""
    state = {"mode": "stuck"}
    w = World(tmp_path, state)
    await _start_goal(w)
    assert w.tui._goal.status == "paused"
    assert w.tui._goal.pause_reason == "单次运行触顶且计划无进展"
    saved = json.loads(w.store.session_path.read_text(encoding="utf-8"))["meta"]["goal"]
    assert saved["status"] == "paused" and saved["pause_reason"] == "单次运行触顶且计划无进展"
    ev = w.goal_events()
    assert [e["phase"] for e in ev] == ["start", "iteration", "pause"]
    assert ev[1]["hit_limit"] is True and ev[1]["steps_done_after"] == 0


@pytest.mark.asyncio
async def test_c_continue_after_pause_restores_and_resumes_cleanly(tmp_path):
    """(c) 暂停后退出 → --continue：目标还原成暂停（原因不变）→ 回复后续跑到完成。"""
    state = {"mode": "stuck"}
    w1 = World(tmp_path, state)
    await _start_goal(w1)
    sid = w1.store.session_id
    del w1                                                   # 进程退出

    state["mode"] = "progress"                               # 用户回来后，模型这次能推进了
    w2 = World(tmp_path, state, session_id=sid)
    w2.tui._restore_goal(w2.agent)                           # = start(resumed=True) 里做的事
    assert w2.tui._goal.status == "paused"
    assert w2.tui._goal.pause_reason == "单次运行触顶且计划无进展"
    assert "目标暂停中" in w2.out() and "回复即续跑" in w2.out()
    with patch("loongcli.tui.app.detect_stop_intent", AsyncMock(return_value=StopIntent.NEEDS_INPUT)):
        await w2.tui.resume_goal(w2.agent, "继续")
    assert w2.plan_store.load(state["plan_id"]).status == "completed"
    assert w2.tui._goal is None and w2.store.meta.get("goal") is None


@pytest.mark.asyncio
async def test_c2_crash_mid_run_restores_as_interrupted(tmp_path):
    """(c) 执行中进程被杀（meta 里还是 running）→ --continue 还原成「会话中断后恢复」。"""
    state = {"mode": "progress", "crash_after_calls": 2}
    w1 = World(tmp_path, state)
    with pytest.raises(SystemExit):
        await _start_goal(w1)
    sid = w1.store.session_id
    assert json.loads(w1.store.session_path.read_text(encoding="utf-8"))["meta"]["goal"]["status"] == "running"
    del w1

    state.pop("crash_after_calls")
    w2 = World(tmp_path, state, session_id=sid)
    w2.tui._restore_goal(w2.agent)
    assert w2.tui._goal.pause_reason == "会话中断后恢复"
    with patch("loongcli.tui.app.detect_stop_intent", AsyncMock(return_value=StopIntent.NEEDS_INPUT)):
        await w2.tui.resume_goal(w2.agent, "继续")
    assert w2.plan_store.load(state["plan_id"]).status == "completed"


@pytest.mark.asyncio
async def test_d_event_log_reconstructs_full_lifecycle_across_restart(tmp_path):
    """(d) 只看 events.jsonl 就能还原整个生命周期：开始 → 触顶无进展暂停 → 重启还原 → 续跑 → 触顶有进展自动续跑 → 完成。"""
    state = {"mode": "stuck"}
    w1 = World(tmp_path, state)
    await _start_goal(w1)
    sid = w1.store.session_id
    del w1
    state["mode"] = "progress"
    w2 = World(tmp_path, state, session_id=sid)
    w2.tui._restore_goal(w2.agent)
    with patch("loongcli.tui.app.detect_stop_intent", AsyncMock(return_value=StopIntent.NEEDS_INPUT)):
        await w2.tui.resume_goal(w2.agent, "继续")
    ev = w2.goal_events()                                     # 同一会话 → 同一个 events 文件，两个进程的事件都在
    phases = [e["phase"] for e in ev]
    assert phases == ["start", "iteration", "pause", "restore", "resume", "iteration", "iteration", "end"]
    pause, restore = ev[2], ev[3]
    assert pause["reason"] == restore["reason"] == "单次运行触顶且计划无进展"
    assert ev[5]["hit_limit"] and (ev[5]["steps_done_before"], ev[5]["steps_done_after"]) == (0, 3)
    assert ev[-1]["outcome"] == "completed"
    assert len({e["plan_id"] for e in ev}) == 1               # 全程同一个计划
    assert [e["iterations"] for e in ev if e["phase"] == "iteration"] == [1, 2, 3]   # 迭代数跨重启累加
