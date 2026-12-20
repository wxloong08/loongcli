from __future__ import annotations

from loongcli.tools.base import Tool
from loongcli.memory.markdown_store import MarkdownMemoryStore, MEMORY_TYPES, is_unsafe_memory_name


class RecallTool(Tool):
    name = "recall"
    description = (
        "Retrieve saved memories. "
        "No args: list all memories with descriptions. "
        "name: get full content of a specific memory. "
        "type: filter by memory type."
    )
    parameters = {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "Name of a specific memory to retrieve",
            },
            "type": {
                "type": "string",
                "enum": list(MEMORY_TYPES),
                "description": "Filter by memory type",
            },
        },
        "required": [],
    }

    def __init__(self, memory: MarkdownMemoryStore):
        self.memory = memory

    async def execute(
        self,
        name: str | None = None,
        type: str | None = None,
    ) -> str:
        if name is not None:
            clean_name = name.strip()
            if not clean_name:
                return "错误：记忆名称不能为空"
            if is_unsafe_memory_name(clean_name):
                return f"错误：非法的记忆名称: {name}"
            mem = self.memory.load(clean_name)
            if mem is None:
                return f"错误：未找到记忆: {clean_name}"
            return (
                f"[{mem['type']}] {mem['name']}\n"
                f"描述: {mem['description']}\n"
                f"创建: {mem['created_at']}\n"
                f"更新: {mem['updated_at']}\n"
                f"---\n{mem['content']}"
            )

        if type is not None and type not in MEMORY_TYPES:
            return f"错误：无效的记忆类型 {type!r}，可选值：{' / '.join(MEMORY_TYPES)}"

        entries = self.memory.list_all(type_filter=type)
        if not entries:
            return "（暂无记忆）" if not type else f"没有 {type} 类型的记忆"

        lines = []
        for e in entries:
            lines.append(f"- [{e['type']}] {e['name']} — {e['description']}")
        return "\n".join(lines)
