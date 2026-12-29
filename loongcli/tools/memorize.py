from __future__ import annotations

from loongcli.tools.base import Tool
from loongcli.memory.auto_extract import _NEGATIVE_CLAIM_RE
from loongcli.memory.markdown_store import MarkdownMemoryStore, MEMORY_TYPES, is_unsafe_memory_name


class MemorizeTool(Tool):
    name = "memorize"
    description = (
        "Save, update, or delete a persistent memory. "
        "Memories are stored as individual files and persist across sessions. "
        "Always recall first to check if a similar memory exists before saving."
    )
    parameters = {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "enum": ["save", "delete"],
                "description": "save: create/update a memory. delete: remove it.",
            },
            "name": {
                "type": "string",
                "description": "Short kebab-case identifier (e.g. 'user-role', 'no-comments')",
            },
            "description": {
                "type": "string",
                "description": "One-line summary used for relevance matching in future sessions",
            },
            "type": {
                "type": "string",
                "enum": list(MEMORY_TYPES),
                "description": "Memory type: user/feedback/project/reference",
            },
            "content": {
                "type": "string",
                "description": "Full memory content (markdown supported)",
            },
        },
        "required": ["operation", "name"],
    }

    def __init__(self, memory: MarkdownMemoryStore, session_provider=None):
        self.memory = memory
        # 溯源：与 auto-extract 同一套 source_session 机制，模型主动写入同样要留案底
        self._session_provider = session_provider

    def _source(self) -> str:
        sid = ""
        if self._session_provider:
            try:
                sid = str(self._session_provider() or "")
            except Exception:
                sid = ""
        return f"memorize:{sid}" if sid else "memorize"

    async def execute(
        self,
        operation: str,
        name: str,
        description: str | None = None,
        type: str = "project",
        content: str | None = None,
    ) -> str:
        if operation == "save":
            if not name or not name.strip():
                return "错误：记忆名称不能为空，请使用包含英文字母或数字的标识（如 'user-role'）。"
            if not content or not content.strip():
                return "错误：save 操作需要非空的 content 参数"
            if not description or not description.strip():
                return "错误：save 操作需要非空的 description 参数"
            if type not in MEMORY_TYPES:
                return f"错误：无效的记忆类型 {type!r}，可选值：{' / '.join(MEMORY_TYPES)}"
            # 与 auto_extract 闸 4 对齐：拦下「搜了没找到 → 不存在」式否定存在断言，防假阴性毒害后续会话
            if type == "project" and _NEGATIVE_CLAIM_RE.search(f"{name} {description} {content}"):
                return "错误：拒绝保存「未找到/不存在」式的否定存在断言——单次检索未命中不能证明事实不存在。"
            try:
                saved_name = self.memory.save(
                    name=name, description=description.strip(),
                    type=type, content=content,
                    source=self._source(),
                )
            except ValueError as e:
                if "reserved" in str(e).lower():
                    return "错误：'MEMORY' 是索引保留名，请更换其他名称（如 'memory-notes'）。"
                return (
                    f"错误：记忆名称 {name!r} 无效——名称必须包含至少一个英文字母或数字"
                    "（建议使用短横线英文标识，如 'user-role'、'no-comments'）。"
                )
            return f"已保存 [{type}] {saved_name}"

        if operation == "delete":
            if is_unsafe_memory_name(name):
                return f"错误：非法的记忆名称 {name!r}（不能包含路径分隔符/..，且不能删除保留索引 MEMORY）。"
            if self.memory.delete(name):
                return f"已删除 {name.strip()}"
            return f"错误：未找到记忆 {name}"

        return f"错误：未知操作: {operation}"
