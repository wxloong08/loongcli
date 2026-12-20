from __future__ import annotations

from loongcli.tools.base import Tool
from loongcli.skills.registry import SkillRegistry, _FRONTMATTER_RE


# 技能清单刻意不嵌进 description：工具 schema 属于请求前缀的静态段，技能一增删
# 就打断最该稳定的前缀缓存。清单由 prompts.py 注入系统提示的易变段（「可用技能」节），
# 这里只保留静态指引；description 仅随「有无技能」这个布尔态变化，远比清单稳定。
SKILL_TOOL_DESC = """\
调用技能来获取特定任务的详细指令和工作流。
用 skill(name) 加载完整内容，可用技能清单见系统提示的「可用技能」一节。"""

NO_SKILLS_DESC = "当前没有可用的技能。"

# 技能内容自管上限（技能是指令，必须完整进上下文；入口 ToolResultManager 的 60K 保险丝
# 特意留在本上限 + 外层说明之上）。上限取宽：现存最大技能 45.9K，50K 全放行；
# 真超限时截断并指向源文件，绝不建议"重新调用"。
SKILL_CONTENT_CAP = 50000


def _body_line_offset(skill_path) -> tuple[int, int]:
    """返回 (正文在源文件中的 1-indexed 起始行号, 源文件总行数)，用于精确对齐 read_file(offset=...)。"""
    try:
        raw = skill_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return 1, 0
    total_lines = len(raw.splitlines())
    m = _FRONTMATTER_RE.match(raw)
    body_start = raw[:m.end()].count("\n") + 1 if m else 1
    return body_start, total_lines


class SkillTool(Tool):
    name = "skill"
    parameters = {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "要调用的技能名称",
            },
        },
        "required": ["name"],
    }

    def __init__(self, registry: SkillRegistry):
        self.registry = registry
        self._update_description()

    def _update_description(self):
        if self.registry.list_skills(include_model_disabled=False):
            self.description = SKILL_TOOL_DESC
        else:
            self.description = NO_SKILLS_DESC

    async def execute(self, name: str) -> str:
        clean_name = name.strip()
        if not clean_name:
            return "错误：技能名称不能为空。"

        meta = self.registry.get(clean_name)
        if not meta and ":" in clean_name:
            # Claude Code 插件惯例 namespace:skill（如 superpowers:writing-plans）——
            # 外部技能内容里的交叉引用带命名空间，模型会照抄调用，剥前缀重试
            meta = self.registry.get(clean_name.rsplit(":", 1)[-1].strip())
        if not meta:
            available = ", ".join(
                s.name for s in self.registry.list_skills(include_model_disabled=False)
            )
            if available:
                return f"错误：未找到技能 '{clean_name}'。可用技能: {available}"
            return f"错误：未找到技能 '{clean_name}'，当前没有可用技能。"

        if meta.disable_model_invocation:
            return (
                f"错误：技能 '{meta.name}' 禁止模型主动调用"
                f"（仅限用户通过 /{meta.name} 手动触发）。"
            )

        content = self.registry.load_content(meta.name)
        if not content:
            return f"错误：无法加载技能 '{meta.name}' 的内容。"

        if len(content) > SKILL_CONTENT_CAP:
            kept = content[:SKILL_CONTENT_CAP]
            nl = kept.rfind("\n")
            cut_at_newline = nl > SKILL_CONTENT_CAP * 0.7
            if cut_at_newline:
                kept = kept[:nl]
            body_start_line, total_lines = _body_line_offset(meta.path)
            last_line = body_start_line + kept.count("\n")
            next_offset = last_line + 1 if cut_at_newline else last_line
            total_hint = f"/{total_lines}" if total_lines else ""
            content = kept + (
                f"\n\n[技能原文超长已截断：已显示至源文件第 {last_line}{total_hint} 行"
                f"（{len(kept)}/{len(content)} 字符）。"
                f"剩余部分用 read_file(path={meta.path}, offset={next_offset}) 续读，"
                f"不要重新调用 skill 工具]"
            )

        header = f"## 技能: {meta.name}\n{meta.description}\n\n"
        instruction = "请按照以下指令执行：\n\n"
        return header + instruction + content
