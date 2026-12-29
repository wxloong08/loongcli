from __future__ import annotations
import asyncio
import json
import logging
import re
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable

if TYPE_CHECKING:
    from loongcli.core.agent import AgentLoop

logger = logging.getLogger(__name__)

# delegate 类结果预算：这些结果不可重放（重跑子代理非确定且烧钱），由 batch_delegate/
# task_status/wait_tasks 按此预算自行截断，附 trace 指针可恢复（入口 ToolResultManager 只是
# 60K 保险丝，正常碰不到）。来由：旧入口截断 8000 → 2000 预览曾把 7 路子代理 37K 调研截到
# 合成层近盲（2026-07-20 真实会话事故）。
BATCH_RESULT_BUDGET = 36000     # 一批结果的总预算，按任务数均摊
MIN_TASK_RESULT_CAP = 2000      # 均摊下限：任务再多也保住可用的最小结果
SINGLE_TASK_RESULT_CAP = 16000  # 单任务查询（task_status）的上限


class TaskStatus(Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    # 超时≠失败：被超时取消的任务通常已有部分成果（工具调用、已读页面），
    # 与真正报错的任务必须可区分——gomami 事故里 8 篇已读测评被当零结果丢弃
    TIMEOUT = "timeout"


_STATUS_LABELS: dict[str, str] = {
    TaskStatus.COMPLETED.value: "已完成",
    TaskStatus.FAILED.value: "失败",
    TaskStatus.TIMEOUT.value: "已超时",
    "interrupted": "已中断",
}
_TERMINAL_TRACE_STATUSES = frozenset({
    TaskStatus.COMPLETED.value,
    TaskStatus.FAILED.value,
    TaskStatus.TIMEOUT.value,
})
_SAFE_TASK_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@dataclass
class Task:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    prompt: str = ""
    status: TaskStatus = TaskStatus.RUNNING
    result: str = ""
    depth: int = 1
    parent_id: str | None = None  # 委派树父任务；None = 根（主 agent 直接派发）
    started: bool = False  # 是否已拿到并发信号量进入执行（区分排队中与已开跑）
    mailbox: list[str] = field(default_factory=list)
    _async_task: asyncio.Task | None = field(default=None, repr=False)
    _agent_loop: AgentLoop | None = field(default=None, repr=False)

    def drain_mailbox(self) -> list[str]:
        msgs = list(self.mailbox)
        self.mailbox.clear()
        return msgs


def trace_path_of(task: Task | None) -> str | None:
    """子任务 trace 文件路径（<trace_dir>/<task_id>.json）；trace 未启用返回 None。"""
    loop = task._agent_loop if task else None
    store = getattr(loop, "conversation_store", None) if loop else None
    if store is None:
        return None
    try:
        return str(Path(store.base_dir) / f"{store.session_id}.json")
    except Exception:
        return None


def cap_task_result(text: str, cap: int, trace_path: str | None) -> str:
    """delegate 类结果的自管截断：换行边界截到 cap，提示指向 trace 恢复。
    绝不写"重新调用工具"——重跑子代理非确定且烧钱，是错误的恢复建议。"""
    if len(text) <= cap:
        return text
    kept = text[:cap]
    nl = kept.rfind("\n")
    if nl > cap * 0.7:
        kept = kept[:nl]
    if trace_path:
        notice = (
            f"\n\n[结果已截断：保留 {len(kept)}/{len(text)} 字符。"
            f"完整结果在 trace: {trace_path}，用 read_file 分页读取，不要重跑子任务]"
        )
    else:
        notice = (
            f"\n\n[结果已截断：保留 {len(kept)}/{len(text)} 字符。"
            f"trace 未启用，截断部分不可恢复]"
        )
    return kept + notice


_LIMIT_BANNER_PREFIXES = (
    "⚠ 已达到迭代上限",
    "⚠ 已达本次任务工具调用上限",
)


def salvage_partial_task(task_obj: Task, reason: str) -> str:
    """被取消或触及单次运行上限的子任务部分成果确定性打捞（工具调用清单 + 最后有效输出 + trace 路径）。"""
    loop = task_obj._agent_loop
    calls: list[str] = []
    last_text = ""
    for m in list(getattr(loop, "messages", None) or []):
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function", {}) if isinstance(tc, dict) else {}
            args = fn.get("arguments", "") or ""
            if len(args) > 200:
                args = args[:200] + "…"
            calls.append(f"{fn.get('name', '?')} {args}")
        content = m.get("content")
        if isinstance(content, str) and content.strip():
            if not content.lstrip().startswith(_LIMIT_BANNER_PREFIXES):
                last_text = content

    lines = [reason.rstrip("。") + "。"]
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


class TaskManager:
    MAX_DEPTH = 3
    MAX_CONCURRENT = 8

    def __init__(self, trace_dir: Path | None = None):
        self._tasks: dict[str, Task] = {}
        self._notifications: list[dict] = []
        self._semaphore = asyncio.Semaphore(self.MAX_CONCURRENT)
        # 子任务 trace 落盘目录；None = 不落盘（测试默认，主装配显式开启）
        self._trace_dir = trace_dir

    def register(self, task: Task):
        self._tasks[task.id] = task

    def get(self, task_id: str) -> Task | None:
        return self._tasks.get(task_id)

    @property
    def running_count(self) -> int:
        return sum(1 for t in self._tasks.values() if t.status == TaskStatus.RUNNING)

    def send_message(self, task_id: str, message: str) -> str:
        if not isinstance(message, str) or not message.strip():
            return "错误：消息内容不能为空"

        task = self._tasks.get(task_id)
        if not task:
            return f"错误：未找到任务 {task_id}"

        # RUNNING：塞信箱，由运行中的 agent 循环 drain。
        if task.status == TaskStatus.RUNNING:
            task.mailbox.append(message)
            return f"消息已送达任务 {task_id}"

        # COMPLETED 且可唤醒：仅走 resume_message，不再重复塞信箱，避免投递两次或残留。
        if task.status == TaskStatus.COMPLETED and task._agent_loop:
            task.started = False
            task.status = TaskStatus.RUNNING
            task._async_task = asyncio.create_task(
                self._run_agent_with_limit(task, resume_message=message)
            )
            return f"已唤醒任务 {task_id}，消息已送达"

        # FAILED，或 COMPLETED 但无 agent_loop 无法唤醒——不塞死信箱假成功，明确报错。
        return f"错误：任务 {task_id} 已结束（{task.status.value}），无法接收消息，请另派新任务"

    def _load_historical_trace(self, task_id: str) -> dict[str, Any] | None:
        """读取非当前活跃内存中的历史子任务 trace；残留 RUNNING 自动降级为 interrupted。"""
        if self._trace_dir is None or not isinstance(task_id, str) or not _SAFE_TASK_ID_RE.match(task_id):
            return None
        trace_file = self._trace_dir / f"{task_id}.json"
        if not trace_file.is_file():
            return None
        try:
            data = json.loads(trace_file.read_text(encoding="utf-8", errors="replace"))
        except (json.JSONDecodeError, OSError):
            return None
        if not isinstance(data, dict):
            return None
        meta = data.get("meta")
        if not isinstance(meta, dict):
            return None
        raw_status = str(meta.get("status") or TaskStatus.RUNNING.value)
        prompt = str(meta.get("prompt") or meta.get("title") or "")
        prompt_summary = prompt if len(prompt) <= 200 else prompt[:200] + "…"
        if raw_status not in _TERMINAL_TRACE_STATUSES:
            status = "interrupted"
            result = f"[上次会话已结束或异常中断，该后台子任务未完成（历史 trace: {trace_file}）]"
        else:
            status = raw_status
            stored_result = meta.get("result")
            if isinstance(stored_result, str) and stored_result:
                result = stored_result
            else:
                result = ""
                for m in reversed(data.get("messages") or []):
                    if isinstance(m, dict) and m.get("role") == "assistant" and isinstance(m.get("content"), str) and m["content"]:
                        result = m["content"]
                        break
        return {
            "task_id": task_id,
            "status": status,
            "prompt": prompt_summary,
            "result": result,
            "trace_path": str(trace_file),
        }

    def get_status(self, task_id: str) -> dict[str, Any]:
        task = self._tasks.get(task_id)
        if not task:
            hist = self._load_historical_trace(task_id)
            if hist is not None:
                return {
                    "task_id": hist["task_id"],
                    "status": hist["status"],
                    "prompt": hist["prompt"],
                    "result": hist["result"],
                }
            return {"error": f"未找到任务 {task_id}"}
        prompt_summary = task.prompt if len(task.prompt) <= 200 else task.prompt[:200] + "…"
        return {
            "task_id": task.id,
            "status": task.status.value,
            "prompt": prompt_summary,
            "result": task.result if task.status != TaskStatus.RUNNING else "(running)",
        }

    def dismiss_notifications(self, task_ids: Iterable[str]) -> None:
        """从待注入通知队列中摘除指定任务的通知。"""
        id_set = set(task_ids)
        if not id_set or not self._notifications:
            return
        self._notifications = [
            n for n in self._notifications if n["task_id"] not in id_set
        ]

    def consume_result(self, task_or_id: Task | str, cap: int) -> str:
        """获取任务的内联展示结果（按 cap 自管截断并附 trace 指针）。

        凡非 RUNNING 任务经工具内联返回结果时，统一在此摘除其待注入通知，
        同时保留 task.result 原文不动，确保多次查询 task_status 仍可读取结果。
        """
        task = task_or_id if isinstance(task_or_id, Task) else self._tasks.get(task_or_id)
        if task is None:
            if isinstance(task_or_id, str):
                hist = self._load_historical_trace(task_or_id)
                if hist is not None:
                    return cap_task_result(hist["result"] or "", cap, hist["trace_path"])
            return ""
        if task.status == TaskStatus.RUNNING:
            return "(running)"
        self.dismiss_notifications((task.id,))
        return cap_task_result(task.result or "", cap, trace_path_of(task))

    def push_notification(self, task: Task):
        self._notifications.append({
            "task_id": task.id,
            "status": task.status.value,
            "result": task.result,
        })

    def drain_notifications(self) -> list[dict]:
        notifs = list(self._notifications)
        self._notifications.clear()
        return notifs

    def format_notification(self, notif: dict) -> str:
        status = notif.get("status", TaskStatus.COMPLETED.value)
        label = _STATUS_LABELS.get(status, f"已结束（{status}）")
        return (
            f"[task-notification] 任务 {notif['task_id']} {label}。\n"
            f"结果：{notif['result']}"
        )

    def stop(self, task_id: str, reason: str) -> str:
        task = self._tasks.get(task_id)
        if not task:
            return f"错误：未找到任务 {task_id}"
        if task.status != TaskStatus.RUNNING:
            return f"任务 {task_id} 已结束 ({task.status.value})，无需停止"
        # 就地落定：stop 后紧跟 task_status 必须立即见 failed（真机 3.1 抓到
        # 推迟落定的时滞——取消送达要等下一个让出点，同一轮工具调用间没有）。
        # 执行协程的取消分支有幂等闸，不会二次落定/重复推送。
        # stop_task 已同步返回停止结果，不再 push_notification 避免重复注入。
        stopped_ids: list[str] = [task.id]
        task.status = TaskStatus.FAILED
        task.result = f"被停止: {reason}"
        if task._async_task and not task._async_task.done():
            task._async_task.cancel()
        else:
            self._persist_trace(task)

        # 级联停止该任务派生的所有运行中后代（协调者 → worker / 嵌套子协调者）
        frontier = {task.id}
        visited = {task.id}
        cascaded = 0
        while frontier:
            next_frontier: set[str] = set()
            for child in self._tasks.values():
                if child.parent_id in frontier and child.id not in visited:
                    visited.add(child.id)
                    next_frontier.add(child.id)
                    if child.status == TaskStatus.RUNNING:
                        child.status = TaskStatus.FAILED
                        child.result = f"父任务 {task_id} 被停止: {reason}"
                        if child._async_task and not child._async_task.done():
                            child._async_task.cancel()
                        else:
                            self._persist_trace(child)
                        stopped_ids.append(child.id)
                        cascaded += 1
            frontier = next_frontier

        self.dismiss_notifications(stopped_ids)
        if cascaded:
            return f"已停止任务 {task_id}（同时级联停止 {cascaded} 个子任务）"
        return f"已停止任务 {task_id}"

    async def wait(self, task_ids: list[str], timeout: float | None = 300) -> dict:
        if timeout is None:
            timeout = 300
        unique_ids = list(dict.fromkeys(task_ids))
        results = []
        pending_tasks = []

        for tid in unique_ids:
            task = self._tasks.get(tid)
            if not task:
                hist = self._load_historical_trace(tid)
                if hist is not None:
                    results.append({
                        "task_id": tid,
                        "status": hist["status"],
                        "result": hist["result"],
                    })
                else:
                    results.append({"task_id": tid, "status": "not_found", "result": ""})
            elif task.status != TaskStatus.RUNNING:
                results.append({
                    "task_id": tid,
                    "status": task.status.value,
                    "result": task.result,
                })
            else:
                pending_tasks.append(task)

        if pending_tasks:
            aws = [t._async_task for t in pending_tasks if t._async_task]
            if aws:
                await asyncio.wait(aws, timeout=timeout)

        timed_out = []
        for task in pending_tasks:
            entry = {
                "task_id": task.id,
                "status": task.status.value,
                "result": task.result,
            }
            if task.status == TaskStatus.RUNNING:
                entry["status"] = "running (timeout)"
                timed_out.append(task.id)
            results.append(entry)

        return {"results": results, "timed_out": timed_out}

    async def create_and_run(
        self,
        prompt: str,
        agent_loop: AgentLoop,
        depth: int = 1,
        parent_id: str | None = None,
    ) -> Task:
        task = Task(prompt=prompt, depth=depth, parent_id=parent_id)
        task._agent_loop = agent_loop
        agent_loop.task = task
        self.register(task)
        self._attach_trace(task, agent_loop)

        task._async_task = asyncio.create_task(
            self._run_agent_with_limit(task)
        )
        return task

    def _attach_trace(self, task: Task, agent_loop: AgentLoop) -> None:
        """给子 agent 挂 trace store：消息流复用会话持久化机制落盘为
        <trace_dir>/<task_id>.json，meta 记 parent_task_id 形成可回放的委派树。
        立即写一次——树结构先于执行存在，agent 跑挂了 trace 也不缺席。"""
        if self._trace_dir is None:
            return
        if getattr(agent_loop, "conversation_store", None) is not None:
            return
        from loongcli.memory.conversation import ConversationStore
        store = ConversationStore(
            base_dir=self._trace_dir,
            session_id=task.id,
            extra_meta={
                "task_id": task.id,
                "parent_task_id": task.parent_id,
                "depth": task.depth,
                "prompt": task.prompt[:200],
                "status": task.status.value,
            },
        )
        agent_loop.conversation_store = store
        try:
            store.save(list(getattr(agent_loop, "messages", []) or []))
        except Exception:
            logger.debug("task %s 初始 trace 落盘失败", task.id, exc_info=True)

    async def _run_agent_with_limit(self, task: Task, resume_message: str | None = None):
        try:
            async with self._semaphore:
                task.started = True
                await self._run_agent(task, resume_message)
        except asyncio.CancelledError:
            # 还在排队等并发闸就被停止：_run_agent 未进场，不兜这里的话
            # 任务会永远停在 RUNNING 且无通知
            self._finalize_stopped(task)

    def _finalize_stopped(self, task: Task):
        """取消路径的兜底落定，带幂等闸：stop() 已就地落定时跳过（单线程事件
        循环下确定性成立），只兜非 stop_task 的裸取消（如事件循环收尾）。"""
        if task.status != TaskStatus.RUNNING:
            self._persist_trace(task)
            return
        task.status = TaskStatus.FAILED
        task.result = "任务被取消"
        self.push_notification(task)
        self._persist_trace(task)

    def _persist_trace(self, task: Task) -> None:
        """终态/取消/异常中断时同步更新 trace meta.status 并尽力落盘现场。"""
        loop = task._agent_loop
        store = getattr(loop, "conversation_store", None) if loop is not None else None
        if store is None:
            return
        try:
            store._meta["status"] = task.status.value
            if task.status == TaskStatus.RUNNING:
                store._meta.pop("result", None)
            else:
                store._meta["result"] = task.result or ""
            store.save(list(loop.messages))
        except Exception:
            logger.debug("task %s trace 落盘失败", task.id, exc_info=True)

    async def _run_agent(self, task: Task, resume_message: str | None = None):
        try:
            if resume_message is not None:
                self._persist_trace(task)
            agent = task._agent_loop
            prompt = task.prompt if resume_message is None else resume_message
            final_text = ""
            agent_failed = False
            async for event in agent.run_stream(prompt):
                from loongcli.core.events import AgentDone
                if isinstance(event, AgentDone):
                    final_text = event.content
                    agent_failed = event.failed is True

            if agent_failed:
                task.status = TaskStatus.FAILED
                task.result = final_text or "子任务执行失败"
            elif getattr(agent, "run_hit_limit", False) is True:
                task.status = TaskStatus.TIMEOUT
                if getattr(agent, "_iteration_limit_hit", False) is True:
                    reason = f"子任务达到迭代上限（{getattr(agent, 'max_iterations', '?')} 轮），已保留已完成的部分成果"
                else:
                    reason = f"子任务达到工具调用上限（{getattr(agent, 'max_tool_calls', '?')} 次），已保留已完成的部分成果"
                task.result = salvage_partial_task(task, reason=reason)
            else:
                task.status = TaskStatus.COMPLETED
                task.result = final_text
            self._persist_trace(task)
        except asyncio.CancelledError:
            self._finalize_stopped(task)
            return
        except Exception as e:
            task.status = TaskStatus.FAILED
            task.result = f"任务失败: {e}"
            logger.error("Task %s failed: %s", task.id, e)
            self._persist_trace(task)

        self.push_notification(task)
