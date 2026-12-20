from __future__ import annotations
import json

from loongcli.tools.base import Tool
from loongcli.core.task import (
    SINGLE_TASK_RESULT_CAP,
    TaskManager,
    TaskStatus,
)


class TaskStatusTool(Tool):
    name = "task_status"
    description = (
        "Check the status and result of a SubAgent task. "
        "Returns task_id, status (running/completed/failed), and result."
    )
    parameters = {
        "type": "object",
        "properties": {
            "task_id": {
                "type": "string",
                "description": "The task ID to check",
            },
        },
        "required": ["task_id"],
    }

    def __init__(self, task_manager: TaskManager):
        self._task_manager = task_manager

    async def execute(self, task_id: str) -> str:
        info = self._task_manager.get_status(task_id)
        if "error" in info:
            return f"错误：{info['error']}"
        # 统一收口：非 RUNNING 任务经 consume_result 自管截断并摘除待注入通知（保留 task.result 原文）
        if info.get("status") != TaskStatus.RUNNING.value:
            info["result"] = self._task_manager.consume_result(task_id, SINGLE_TASK_RESULT_CAP)
        return json.dumps(info, ensure_ascii=False, indent=2)
