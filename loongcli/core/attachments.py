from __future__ import annotations
import json
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

from loongcli.core.messages import ORIGIN_KEY

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from loongcli.plan.store import PlanStore
    from loongcli.core.task import TaskManager

POST_COMPACT_MAX_FILES = 5
POST_COMPACT_MAX_CHARS_PER_FILE = 5000
POST_COMPACT_CHAR_BUDGET = 50000

ATTACHMENT_MARKER = "[压缩后上下文恢复]"
ATTACHMENT_ACK = "好的，我已了解恢复的上下文信息，继续工作。"


def extract_recent_files(messages: list[dict]) -> list[str]:
    """Extract recently read file paths from messages, most recent first, deduplicated."""
    seen: set[str] = set()
    paths: list[str] = []
    for msg in reversed(messages):
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            func = tc.get("function", {})
            if func.get("name") != "read_file":
                continue
            try:
                args = json.loads(func.get("arguments", "{}"))
            except (json.JSONDecodeError, TypeError):
                continue
            path = args.get("path", "")
            if path and path not in seen:
                seen.add(path)
                paths.append(path)
            if len(paths) >= POST_COMPACT_MAX_FILES:
                return paths
    return paths


def restore_files(paths: list[str], budget: int | None = None) -> str:
    """把最近读过的文件原文重新挂回去。budget 是总字数上限——压缩时由压缩线换算（见 Compactor.attachment_budget），
    压缩线很小时文件不能比被压掉的还多（todo 44：压完反而变大，之后每次调用都再压）。"""
    if not paths:
        return ""
    if budget is None:                      # 调用时再取：默认值写成常量会在定义时就固定，改不了也测不了
        budget = POST_COMPACT_CHAR_BUDGET
    sections: list[str] = []
    for p in paths:
        try:
            fp = Path(p)
            if not fp.exists() or not fp.is_file():
                continue
            content = fp.read_text(encoding="utf-8")
            if len(content) > POST_COMPACT_MAX_CHARS_PER_FILE:
                content = content[:POST_COMPACT_MAX_CHARS_PER_FILE] + "\n[... 文件已截断]"
            if budget - len(content) < 0:
                break
            budget -= len(content)
            sections.append(f"### {p}\n```\n{content}\n```")
        except Exception:
            logger.debug("Failed to restore file %s", p, exc_info=True)
            continue
    if not sections:
        return ""
    return "## 最近文件\n" + "\n\n".join(sections)


MAX_SKILL_REINJECT_CHARS = 8000


def skill_section(skill_registry, active_skill: str | None) -> str:
    """压缩后从磁盘重读活跃技能原文。

    技能指令是契约类内容：被摘要成梗概会导致后续执行悄悄偏离（静默腐败），
    且模型不知道自己忘了什么、不会主动找回——必须结构性保活，不能依赖检索。
    """
    if not skill_registry or not active_skill:
        return ""
    content = skill_registry.load_content(active_skill)
    if not content:
        return ""
    if len(content) > MAX_SKILL_REINJECT_CHARS:
        content = content[:MAX_SKILL_REINJECT_CHARS] + "\n[... 技能原文已截断]"
    # 头部必须用 "## 技能: <name>" 规范格式——_detect_active_skill 靠它在下一次
    # 压缩时识别活跃技能。换成别的写法会导致重注入只存活一代（已踩过）。
    return (
        f"## 技能: {active_skill}\n"
        f"（活跃技能原文已重新挂载，以此为准，摘要中的梗概仅供参考）\n"
        f"{content}"
    )


def plan_status(plan_store) -> str:
    if not plan_store:
        return ""
    text = plan_store.format_for_prompt(max_chars=2000)
    if not text:
        return ""
    return f"## 计划进度\n{text}"


_RUNNING_TASK_LINE_RE = re.compile(r"^(\s*-\s*)\[运行中\](\s+[A-Za-z0-9_-]+\s*:)", re.MULTILINE)


def task_status(task_manager, *, allow_running: bool = True) -> str:
    if not task_manager:
        return ""
    from loongcli.core.task import TaskStatus
    running = [t for t in task_manager._tasks.values() if t.status == TaskStatus.RUNNING]
    completed_recent = [t for t in task_manager._tasks.values() if t.status == TaskStatus.COMPLETED][-3:]
    if not running and not completed_recent:
        return ""
    lines = ["## 子任务状态"]
    running_badge = "[运行中]" if allow_running else "[已中断（上次会话已结束）]"
    for t in running:
        lines.append(f"- {running_badge} {t.id}: {t.prompt[:80]}")
    for t in completed_recent:
        result_text = t.result or ""
        result_preview = result_text[:120] + "..." if len(result_text) > 120 else result_text
        lines.append(f"- [已完成] {t.id}: {result_preview}")
    return "\n".join(lines)


def format_interrupted_tasks(active_tasks: list[dict] | None) -> str:
    """将退出胶囊里遗留的未完成任务列表渲染为已中断状态（跨进程恢复时使用）。"""
    if not active_tasks:
        return ""
    lines = ["## 子任务状态"]
    for item in active_tasks:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        lines.append(f"- [已中断（上次会话已结束）] {item['id']}: {str(item.get('prompt') or '')[:80]}")
    return "\n".join(lines) if len(lines) > 1 else ""


def downgrade_stale_running_tasks(
    messages: list[dict],
    active_task_ids: set[str] | None = None,
) -> list[dict]:
    """跨会话恢复或 Web UI 读取时，将恢复附件里非当前活跃内存的『[运行中]』自动降级为已中断。"""
    if not messages:
        return []
    live_ids = active_task_ids or set()

    def _replace_match(m: re.Match) -> str:
        prefix, id_part = m.group(1), m.group(2)
        tid = id_part.split(":", 1)[0].strip()
        if tid in live_ids:
            return m.group(0)
        return f"{prefix}[已中断（上次会话已结束）]{id_part}"

    out: list[dict] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if (
            msg.get("role") == "user"
            and isinstance(content, str)
            and ATTACHMENT_MARKER in content
            and "[运行中]" in content
        ):
            new_content = _RUNNING_TASK_LINE_RE.sub(_replace_match, content)
            if new_content != content:
                out.append({**msg, "content": new_content})
                continue
        out.append(msg)
    return out


def build_attachments(
    messages: list[dict],
    plan_store: PlanStore | None = None,
    task_manager: TaskManager | None = None,
    skill_registry=None,
    active_skill: str | None = None,
    file_budget: int | None = None,
    allow_running_tasks: bool = True,
) -> list[dict]:
    sections: list[str] = []

    skill_text = skill_section(skill_registry, active_skill)
    if skill_text:
        sections.append(skill_text)

    file_paths = extract_recent_files(messages)
    file_section = restore_files(file_paths, file_budget)
    if file_section:
        sections.append(file_section)

    plan_section = plan_status(plan_store)
    if plan_section:
        sections.append(plan_section)

    task_section = task_status(task_manager, allow_running=allow_running_tasks)
    if task_section:
        sections.append(task_section)

    if not sections:
        return []

    content = f"{ATTACHMENT_MARKER}\n\n" + "\n\n".join(sections)
    return [
        {"role": "user", "content": content, ORIGIN_KEY: "attachment"},
        {"role": "assistant", "content": ATTACHMENT_ACK, ORIGIN_KEY: "attachment"},
    ]
