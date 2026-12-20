from __future__ import annotations

import json
import math
from loongcli.tools.base import Tool
from loongcli.core.task import (
    BATCH_RESULT_BUDGET,
    MIN_TASK_RESULT_CAP,
    TaskManager,
)


class WaitTasksTool(Tool):
    name = "wait_tasks"
    description = (
        "Wait for one or more background tasks to complete. "
        "Returns all results as JSON. Tasks that exceed timeout are NOT cancelled."
    )
    parameters = {
        "type": "object",
        "properties": {
            "task_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Task IDs to wait for",
            },
            "timeout": {
                "type": "number",
                "description": "Max seconds to wait (default 300)",
            },
        },
        "required": ["task_ids"],
    }

    def __init__(self, task_manager: TaskManager):
        self._task_manager = task_manager

    async def execute(self, task_ids: list[str], timeout: float | None = 300) -> str:
        if not task_ids:
            return "错误：task_ids 为空"
        if timeout is None:
            timeout = 300
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            return f"错误：timeout 必须大于 0（当前值：{timeout}）"

        data = await self._task_manager.wait(task_ids, timeout=timeout)
        # 自管预算：与 batch_delegate 同口径，分母只计有终态结果的真实任务（排除 not_found 与超时运行中），
        # 避免无效 ID 稀释真实任务预算；同时经 consume_result 统一摘除已内联任务的通知。
        entries = data.get("results", [])
        terminal_entries = [
            e for e in entries
            if e.get("status") not in ("not_found", "running (timeout)")
        ]
        per_cap = max(
            MIN_TASK_RESULT_CAP,
            BATCH_RESULT_BUDGET // max(len(terminal_entries), 1),
        )
        for entry in terminal_entries:
            entry["result"] = self._task_manager.consume_result(
                entry.get("task_id", ""), per_cap
            )
        return json.dumps(data, ensure_ascii=False, indent=2)
