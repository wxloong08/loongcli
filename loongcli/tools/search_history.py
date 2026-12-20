from __future__ import annotations

from loongcli.core.messages import message_text, strip_memory_reminder
from loongcli.tools.base import Tool

_SNIPPET_RADIUS = 200
_MAX_SNIPPET = 600
_ROLE_LABELS = {"user": "用户", "assistant": "助手", "tool": "工具结果", "system": "系统"}


def _message_text(msg: dict) -> str:
    """提取消息的可检索文本：复用 core/messages.message_text（支持多模态 list content），
    并剥离 user 消息末尾注入的记忆提醒行（避免搜「记忆」假命中），同时拼接工具调用参数。"""
    parts = []
    content_text = message_text(msg)
    if msg.get("role") == "user":
        content_text = strip_memory_reminder(content_text)
    if content_text:
        parts.append(content_text)
    for tc in msg.get("tool_calls") or []:
        func = tc.get("function", {})
        parts.append(f"{func.get('name', '')} {func.get('arguments', '')}")
    return "\n".join(p for p in parts if p)


def _find_orig_span(text: str, keyword: str) -> tuple[int, int]:
    """在大小写无关匹配下，把 lower() 命中区间映射回原串下标（兼容 İ 等变长小写字符）。"""
    lower_text = text.lower()
    idx = lower_text.find(keyword)
    if idx == -1:
        return 0, 0
    if len(lower_text) == len(text):
        return idx, idx + len(keyword)
    orig_pos: list[int] = []
    for orig_idx, ch in enumerate(text):
        orig_pos.extend([orig_idx] * len(ch.lower()))
    match_start = orig_pos[idx]
    if not keyword:
        return match_start, match_start
    last_idx = min(idx + len(keyword) - 1, len(orig_pos) - 1)
    return match_start, orig_pos[last_idx] + 1


def _snippet(text: str, keyword: str) -> str:
    match_start, match_end = _find_orig_span(text, keyword)
    start = max(0, match_start - _SNIPPET_RADIUS)
    end = min(len(text), match_end + _SNIPPET_RADIUS)
    snippet = text[start:end].strip()
    truncated_tail = False
    if len(snippet) > _MAX_SNIPPET:
        snippet = snippet[:_MAX_SNIPPET]
        truncated_tail = True
    prefix = "..." if start > 0 else ""
    suffix = "..." if (end < len(text) or truncated_tail) else ""
    return f"{prefix}{snippet}{suffix}"


class SearchHistoryTool(Tool):
    name = "search_history"
    description = (
        "检索本会话的完整对话历史。独特价值：能搜到已被 compact 压缩归档、"
        "已从当前上下文消失的早期内容——这是唯一能找回这些内容的工具，摘要里被浓缩掉的细节也能找。"
        "当你需要回忆早前的具体细节（报错原文、用户的原话、当时读到的文件内容、某个决策的依据），"
        "而当前上下文和摘要里都没有时使用。多个关键词用空格分隔（须同时命中）。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "检索关键词，空格分隔多个词（AND 关系），不区分大小写",
            },
            "limit": {
                "type": "integer",
                "description": "最多返回的匹配消息数（默认 5，返回最近的匹配）",
                "default": 5,
            },
        },
        "required": ["query"],
    }

    def __init__(self, conversation_store):
        self.store = conversation_store

    async def execute(self, query: str, limit: int = 5) -> str:
        keywords = [k.lower() for k in query.split() if k.strip()]
        if not keywords:
            return "错误：请提供至少一个检索关键词。"
        limit = max(1, min(int(limit), 20))

        history = self.store.full_history()
        if not history:
            return "当前会话还没有可检索的历史。"

        # 归档段与当前 messages 有重叠：按 (role, 完整文本) 去重并保留最新一条
        dedup: dict[tuple[str, str], tuple[int, dict, str]] = {}
        for i, msg in enumerate(history):
            text = _message_text(msg)
            if not text or len(text) < 2:
                continue
            lower = text.lower()
            if not all(k in lower for k in keywords):
                continue
            key = (msg.get("role", ""), text)
            dedup.pop(key, None)
            dedup[key] = (i, msg, text)

        matches = list(dedup.values())
        if not matches:
            return f"完整历史（{len(history)} 条消息）中没有匹配 '{query}' 的内容。"

        recent = matches[-limit:]
        lines = [f"在完整历史（{len(history)} 条消息）中找到 {len(matches)} 条匹配，显示最近 {len(recent)} 条：\n"]
        for i, msg, text in recent:
            role = _ROLE_LABELS.get(msg.get("role", ""), msg.get("role", "?"))
            lines.append(f"--- [#{i} {role}] ---")
            lines.append(_snippet(text, keywords[0]))
        return "\n".join(lines)
