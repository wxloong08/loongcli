from __future__ import annotations
from contextvars import ContextVar
from enum import Enum


class AgentRole(Enum):
    MAIN = "main"
    COORDINATOR = "coordinator"
    SUBAGENT = "subagent"
    BACKGROUND = "background"


# 规划模式下派发的只读调研子代理允许使用的工具白名单（严禁 write_file/edit_file/memorize）
SUBAGENT_READ_ONLY_TOOLS: frozenset[str] = frozenset({
    "read_file",
    "shell",
    "recall",
    "web_search",
    "web_fetch",
    "skill",
})

# 执行层在规划模式派发 delegate/batch_delegate 时置位，强制子代理只读（无写工具 + shell 只读）
PLAN_READ_ONLY_DELEGATE: ContextVar[bool] = ContextVar("PLAN_READ_ONLY_DELEGATE", default=False)


SUBAGENT_BLACKLIST: frozenset[str] = frozenset({
    "delegate",
    "batch_delegate",
    "send_message",
    "task_status",
    "wait_tasks",
    "stop_task",
    "memorize",
    "search_history",
    "plan",
    "enter_plan_mode",
    "exit_plan_mode",
})

BACKGROUND_WHITELIST: frozenset[str] = frozenset({
    "read_file",
    "write_file",
    "edit_file",
    "shell",
    "glob",
    "grep",
})

COORDINATOR_ALLOWED: frozenset[str] = frozenset({
    "delegate",
    "wait_tasks",
    "stop_task",
    "send_message",
    "task_status",
    "read_file",
    "shell",  # 协调者没有写工具：shell 只读，执行层按 is_read_only_command 拦（替代不再注册的 glob/grep）
    "glob",
    "grep",
    "lsp_goto_definition",
    "lsp_find_references",
    "lsp_symbol_search",
    "lsp_hover",
    "lsp_diagnostics",
})


def filter_tools(tools: dict[str, object], role: AgentRole) -> dict[str, object]:
    if not isinstance(role, AgentRole):
        raise ValueError(f"Unsupported AgentRole: {role!r}")
    if role == AgentRole.MAIN:
        return dict(tools)
    if role == AgentRole.COORDINATOR:
        return {n: t for n, t in tools.items() if n in COORDINATOR_ALLOWED}
    if role == AgentRole.SUBAGENT:
        return {n: t for n, t in tools.items() if n not in SUBAGENT_BLACKLIST}
    if role == AgentRole.BACKGROUND:
        return {n: t for n, t in tools.items() if n in BACKGROUND_WHITELIST}
    raise ValueError(f"Unsupported AgentRole: {role!r}")
