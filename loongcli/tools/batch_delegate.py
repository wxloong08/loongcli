from __future__ import annotations
import asyncio
import json
import logging
import math
from typing import TYPE_CHECKING, Callable

from loongcli.tools.base import Tool, ToolRegistry
from loongcli.tools.routing import AgentRole, filter_tools
from loongcli.tools.agent_tool import SUBAGENT_SYSTEM_PROMPT
from loongcli.core.task import (
    BATCH_RESULT_BUDGET,
    MIN_TASK_RESULT_CAP,
    TaskManager,
    TaskStatus,
    trace_path_of,
)
from loongcli.core.agent import AgentLoop, AgentServices
from loongcli.core.compact import Compactor, model_context_window, SUMMARY_TOKEN_RESERVE
from loongcli.core.events import BatchProgress
from loongcli.security.permissions import PermissionChecker

if TYPE_CHECKING:
    from loongcli.core.llm import LLMClient

logger = logging.getLogger(__name__)


class BatchDelegateTool(Tool):
    name = "batch_delegate"
    description = (
        "Dispatch multiple tasks to SubAgents in parallel, wait for all to complete. "
        "Use for fan-out/fan-in: parallel research, multi-file analysis, comparison tasks. "
        "Returns all results as structured JSON for synthesis."
    )
    parameters = {
        "type": "object",
        "properties": {
            "tasks": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "prompt": {
                            "type": "string",
                            "description": "Task description for the SubAgent",
                        },
                        "tools": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional: tool names the SubAgent can use",
                        },
                    },
                    "required": ["prompt"],
                },
                "description": "List of subtasks to run in parallel",
            },
            "timeout": {
                "type": "number",
                "description": (
                    "Soft deadline in seconds (default 300). Tasks still making "
                    "progress get exponentially backed-off extensions up to 3x total; "
                    "only stalled tasks (zero progress within a probe window) are "
                    "cancelled early as failed."
                ),
            },
        },
        "required": ["tasks"],
    }
    supports_progress = True

    # 进展探测参数：首个窗口必须长于内建工具自身的超时上限（shell 默认 120s），
    # 否则会把"正在跑长命令/长 LLM 调用"误判为卡死；窗口指数增长（退避），
    # 总时长硬顶 = 软超时 × HARD_CAP_FACTOR。
    PROBE_INITIAL = 150.0
    HARD_CAP_FACTOR = 3

    def __init__(
        self,
        task_manager: TaskManager,
        llm: LLMClient,
        parent_registry: ToolRegistry,
        security: PermissionChecker,
        depth: int = 0,
        sub_llm: LLMClient | None = None,
        telemetry=None,
        hook_manager=None,
    ):
        self._task_manager = task_manager
        self._llm = llm
        self._sub_llm = sub_llm or llm
        self._parent_registry = parent_registry
        self._permission_checker = security
        self._depth = depth
        # 主会话的事件流实例（可 None）：子代理共享同一文件，事件靠 role 字段区分主/子
        self._telemetry = telemetry
        # 用户 hook 同样约束子代理的工具调用——hook 当安全闸用时子代理不能是旁路
        self._hook_manager = hook_manager
        self._parent_task_id: str | None = None  # 委派树父任务（与 AgentTool 同语义）
        self._progress_callback: Callable[[BatchProgress], None] | None = None

    async def execute(self, tasks: list[dict], timeout: float | None = 300) -> str:
        if self._depth + 1 >= TaskManager.MAX_DEPTH:
            return "错误：已达到 SubAgent 最大嵌套深度"

        if timeout is None:
            timeout = 300
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            return f"错误：timeout 必须大于 0（当前值：{timeout}）"

        if not isinstance(tasks, list) or not tasks:
            return "错误：任务列表为空"

        # 派发前全量校验所有子任务结构与非空 prompt，避免中途抛错把已启动子代理变成孤儿
        validated_tasks: list[tuple[str, list[str] | None]] = []
        for i, t in enumerate(tasks):
            if not isinstance(t, dict):
                return f"错误：tasks[{i}] 必须是对象"
            prompt = t.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                return f"错误：tasks[{i}].prompt 不能为空"
            tools_arg = t.get("tools")
            if tools_arg is not None and (
                not isinstance(tools_arg, list)
                or not all(isinstance(x, str) for x in tools_arg)
            ):
                return f"错误：tasks[{i}].tools 必须是字符串列表"
            validated_tasks.append((prompt, tools_arg))

        total = len(validated_tasks)
        completed_count = 0
        task_objs: list[tuple[int, object, str]] = []
        hard_cap = float(timeout) * self.HARD_CAP_FACTOR
        stalled_ids: set[str] = set()
        timed_out_ids: set[str] = set()
        completed_normally = False

        try:
            for i, (prompt, tools_arg) in enumerate(validated_tasks):
                sub_registry = self._build_sub_registry(tools_arg)
                # 与主 agent 同策略（模型窗口 − 摘要预留），不再硬编码 16k——理由见
                # agent_tool.execute：16k 会让子代理中途反复压缩、摘掉父代理要的细节。
                sub_threshold = max(0, model_context_window(self._sub_llm.model) - SUMMARY_TOKEN_RESERVE)
                compactor = Compactor(llm=self._sub_llm, threshold=sub_threshold)

                # 继承父级 checker（而非一律 SKIP），并以非交互方式运行，
                # 使 CONFIRM 自动拒绝——详见 AgentTool.execute。
                sub_agent = AgentLoop(
                    llm=self._sub_llm,
                    tool_registry=sub_registry,
                    permission_checker=self._permission_checker,
                    system_prompt=SUBAGENT_SYSTEM_PROMPT,
                    max_iterations=30,
                    role=AgentRole.SUBAGENT,
                    interactive=False,
                    services=AgentServices(
                        compactor=compactor,
                        telemetry=self._telemetry,
                        hook_manager=self._hook_manager,
                    ),
                )

                task_obj = await self._task_manager.create_and_run(
                    prompt=prompt,
                    agent_loop=sub_agent,
                    depth=self._depth + 1,
                    parent_id=self._parent_task_id,
                )
                task_objs.append((i, task_obj, prompt))

                if self._progress_callback:
                    def _on_done(future, *, idx=i, p=prompt, tobj=task_obj):
                        nonlocal completed_count
                        completed_count += 1
                        self._progress_callback(BatchProgress(
                            completed=completed_count,
                            total=total,
                            task_index=idx,
                            task_prompt=p,
                            status=tobj.status.value,
                        ))
                    task_obj._async_task.add_done_callback(_on_done)

            async_tasks = [tobj._async_task for _, tobj, _ in task_objs]
            # 软超时 + 进展探测续期：timeout 到点不立即杀。仍在推进（消息数增长）的
            # 任务按指数退避窗口续命至硬顶；探测窗口内零进展 = 真卡住，立即取消并
            # 计为失败——超时不是失败，卡住才是。无效循环不在这层管：AgentLoop 自带
            # 循环检测 + max_iterations 会自行终止（三闸正交）。
            _, pending = await asyncio.wait(async_tasks, timeout=timeout)
            elapsed = float(timeout)
            probe = self.PROBE_INITIAL

            def _task_of(at):
                for _, tobj, _ in task_objs:
                    if tobj._async_task is at:
                        return tobj
                return None

            def _msg_count(tobj) -> int:
                return len(getattr(tobj._agent_loop, "messages", None) or [])

            while pending and elapsed < hard_cap:
                # 记录窗口开始前是否已拿到并发信号量与当前消息数：
                # 仍在信号量外排队（started=False）的任务尚未开始执行，不能误判为卡死。
                snapshot = {
                    t.id: (bool(getattr(t, "started", True)), _msg_count(t))
                    for t in map(_task_of, pending)
                    if t
                }
                window = min(probe, hard_cap - elapsed)
                _, pending = await asyncio.wait(list(pending), timeout=window)
                elapsed += window
                probe *= 2

                newly_stalled = []
                still_alive = set()
                for at in pending:
                    tobj = _task_of(at)
                    if tobj:
                        was_started, prev_count = snapshot.get(tobj.id, (False, 0))
                        if was_started and _msg_count(tobj) <= prev_count:
                            at.cancel()
                            stalled_ids.add(tobj.id)
                            newly_stalled.append(at)
                            continue
                    still_alive.add(at)
                if newly_stalled:
                    await asyncio.gather(*newly_stalled, return_exceptions=True)
                pending = still_alive

            if pending:  # 硬顶：仍在推进或仍在排队但总时长预算耗尽
                for at in pending:
                    at.cancel()
                    tobj = _task_of(at)
                    if tobj:
                        timed_out_ids.add(tobj.id)
                await asyncio.gather(*pending, return_exceptions=True)

            completed_normally = True
        finally:
            if not completed_normally and task_objs:
                # Esc 取消（CancelledError）或中途异常：回收所有已启动子代理，杜绝孤儿继续消耗 token
                to_cancel = []
                batch_ids = []
                for _, tobj, _ in task_objs:
                    batch_ids.append(tobj.id)
                    if tobj.status == TaskStatus.RUNNING:
                        tobj.status = TaskStatus.FAILED
                        tobj.result = "批次被取消"
                    if tobj._async_task and not tobj._async_task.done():
                        tobj._async_task.cancel()
                        to_cancel.append(tobj._async_task)
                if to_cancel:
                    try:
                        await asyncio.gather(*to_cancel, return_exceptions=True)
                    except asyncio.CancelledError:
                        pass
                self._task_manager.dismiss_notifications(batch_ids)

        for _, tobj, _ in task_objs:
            if tobj.id in stalled_ids:
                tobj.status = TaskStatus.FAILED
                tobj.result = self._salvage_partial(
                    tobj,
                    reason=f"探测窗口内零进展，判定卡死并取消（软超时 {timeout:.0f}s 后已续命探测）",
                )
            elif tobj.id in timed_out_ids:
                tobj.status = TaskStatus.TIMEOUT
                if not getattr(tobj, "started", True):
                    reason = f"仍在排队等待并发槽位，到达总时长硬顶 {hard_cap:.0f}s——超时不是失败"
                else:
                    reason = f"到达总时长硬顶 {hard_cap:.0f}s，取消时仍在推进——超时不是失败"
                tobj.result = self._salvage_partial(tobj, reason=reason)

        results = []
        n_completed = 0
        n_timed_out = 0
        n_failed = 0
        # 结果自管预算 + 统一摘除待注入通知（经 TaskManager.consume_result 收口）。
        # prompt 回显只留摘要——全文是主代理上一条消息里自己写的，纯重复。
        per_cap = max(MIN_TASK_RESULT_CAP, BATCH_RESULT_BUDGET // len(task_objs))
        for i, tobj, prompt in task_objs:
            if tobj.status == TaskStatus.COMPLETED:
                n_completed += 1
            elif tobj.status == TaskStatus.TIMEOUT:
                n_timed_out += 1
            else:
                n_failed += 1
            results.append({
                "index": i,
                "prompt": prompt if len(prompt) <= 200 else prompt[:200] + "…",
                "status": tobj.status.value,
                "result": self._task_manager.consume_result(tobj, per_cap),
            })

        # warning 放字典首位：合成纪律提醒挂在失败发生点，确定性文本比系统
        # 提示远水近得多——gomami 事故里主代理在 1/3 失败下宣布"信息够了"
        payload: dict = {}
        warning_parts = []
        if n_timed_out:
            warning_parts.append(
                f"{n_timed_out}/{total} 子任务到达时长硬顶（超时不是失败，取消前仍在推进）"
                "——其工具调用清单与 trace 路径已附在对应 result，可据此跟进"
            )
        if n_failed:
            warning_parts.append(
                f"{n_failed}/{total} 子任务失败或卡死——其结论不可依赖"
                "（卡死任务如有取消前成果已附在 result）"
            )
        if warning_parts:
            payload["warning"] = (
                "；".join(warning_parts)
                + "。缺口未补齐前禁止用假设/典型值填补，向用户说明缺口或重试。"
            )
        payload.update({
            "completed": n_completed,
            "timed_out": n_timed_out,
            "failed": n_failed,
            "results": results,
        })
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def _salvage_partial(self, task_obj, reason: str) -> str:
        """被取消任务的部分成果打捞——取消前的工具调用与产出仍有价值，不当零结果丢弃。

        确定性提取（不用 LLM 补摘要：会编、要钱）：工具调用清单（参数截断，
        URL 类通常完整保留）+ 最后一段文本输出 + trace 文件路径。"""
        loop = task_obj._agent_loop
        calls: list[str] = []
        last_text = ""
        for m in list(getattr(loop, "messages", None) or []):
            if m.get("role") != "assistant":
                continue
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", {})
                args = fn.get("arguments", "") or ""
                if len(args) > 200:
                    args = args[:200] + "…"
                calls.append(f"{fn.get('name', '?')} {args}")
            if m.get("content"):
                last_text = m["content"]

        lines = [reason + "。"]
        if calls:
            shown = calls[-30:]
            header = f"取消前已执行 {len(calls)} 次工具调用"
            if len(calls) > len(shown):
                header += f"（列出最近 {len(shown)} 次）"
            lines.append(header + "：")
            lines.extend(f"- {c}" for c in shown)
        else:
            lines.append("取消前未完成任何工具调用。")
        if last_text:
            if len(last_text) > 500:
                last_text = last_text[:500] + "…"
            lines.append(f"最后输出：{last_text}")
        trace = trace_path_of(task_obj)
        if trace:
            lines.append(f"完整现场：{trace}")
        return "\n".join(lines)

    def _build_sub_registry(self, allowed_tools: list[str] | None) -> ToolRegistry:
        visible = filter_tools(self._parent_registry._tools, AgentRole.SUBAGENT)
        sub_registry = ToolRegistry()
        for name, tool in visible.items():
            if allowed_tools is not None and name not in allowed_tools:
                continue
            sub_registry.register(tool)
        return sub_registry
