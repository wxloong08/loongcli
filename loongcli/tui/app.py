from __future__ import annotations
import asyncio
import logging
import re
import time
import signal
import unicodedata
from typing import Callable
from rich.console import Console, Group
from rich.cells import cell_len
from rich.markup import escape
from loongcli import __version__
from loongcli.tui.mdstream import LeftMarkdown as Markdown, StreamView, safe_warning_display
from loongcli.tui.cards import BRAND_GOLD, LOGO_WIDTH, logo, section
from loongcli.tui.clipboard_image import grab_clipboard_images
from loongcli.tui.dropped_paths import split_dropped_paths
from loongcli.tui.tool_display import (
    EXPLORE_TOOLS,
    arg_summary,
    explore_progress_prefix,
    format_compact_tool_block,
    format_explore_group,
     is_interrupted_result,
    is_mergeable_explore,
    result_lines,
)
from rich.table import Table
from rich.text import Text
from rich.spinner import Spinner
from rich.padding import Padding
from prompt_toolkit import PromptSession
from prompt_toolkit.application import get_app
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.keys import Keys
from prompt_toolkit.patch_stdout import patch_stdout

from loongcli.core.agent import AgentLoop, _is_tool_error_result
from loongcli.core.events import TextDelta, ThinkingDelta, ToolCallProgress, ToolCallStart, ToolCallResult, AgentDone, CompactStart, CompactNotice, TaskNotification, ConfirmRequest, BatchProgress, ShellOutput, PlanApproval, QueuedInputInjected
from loongcli.core.messages import (
    message_text, extract_image_paths, is_image_file, strip_memory_reminder, is_injected, is_real_user,
)
from loongcli.memory.markdown_store import MarkdownMemoryStore
from loongcli.memory.conversation import ConversationStore
from loongcli.tui.commands import CommandContext, CommandRegistry, create_default_registry
from loongcli.tui.detail_viewer import DetailStore, DetailViewer
from loongcli.tui.input_bar import InputBar
from loongcli.core.sanitize import repair_surrogates


_BUILTIN_COMMANDS = [
    ("exit", "退出"),
]


_PLACEHOLDER = r"\[(?:Image #\d+|Pasted text #\d+ \+\d+ lines(?: · [^\[\]\r\n]+)?)\]"
_PLACEHOLDER_END = re.compile(_PLACEHOLDER + r"$")
_PLACEHOLDER_START = re.compile(_PLACEHOLDER)


def _fmt_elapsed(secs: int) -> str:
    """运行耗时格式化：9s / 1m12s。"""
    secs = max(0, int(secs))
    return f"{secs}s" if secs < 60 else f"{secs // 60}m{secs % 60:02d}s"


class _ThinkingStatus:
    """「思考中… 12s」转圈状态：秒数在每次渲染时现算，挂上去之后不用再换内容，靠定时刷新自己走。"""

    def __init__(self, padding):
        self._start = time.monotonic()
        self._spinner = Spinner("dots", text="")
        self._padding = padding

    def _label(self) -> str:
        return "思考中…"

    def __rich_console__(self, console, options):
        elapsed = _fmt_elapsed(int(time.monotonic() - self._start))
        self._spinner.update(text=Text(f"{self._label()} {elapsed}", style="dim"))
        yield Padding(self._spinner, self._padding)


class _ToolExecStatus:
    """「⠹ shell(...) · 12s」工具执行期动态状态：独立心跳持续旋转 + 实时跳秒；
    shell 有流式输出时在次行单行展示最新进度，不覆盖转圈和计时，防静默命令“视觉假死”。"""

    def __init__(self, tool_name: str, arguments: dict, padding, *, verbose: bool = False, prefix: str = ""):
        self.tool_name = tool_name
        self.summary = arg_summary(tool_name, arguments)
        self._padding = padding
        self._verbose = verbose
        self._prefix = prefix
        self._start = time.monotonic()
        self._spinner = Spinner("dots", text="")
        self.latest_line: str = ""
        self.latest_stream: str = "stdout"

    def set_output(self, line: str, stream: str = "stdout") -> None:
        cleaned = line.strip()
        if cleaned:
            self.latest_line = cleaned
            self.latest_stream = stream

    def __rich_console__(self, console, options):
        elapsed = _fmt_elapsed(int(time.monotonic() - self._start))
        width = getattr(options, "max_width", 0) or console.width
        avail = max(20, width - self._padding[1] * 2 - 2)  # 2 = spinner 字形 + 空格
        tail = f" · {elapsed}"
        if self._verbose:
            head = _fit_cells(f"{self.tool_name} 执行中…", max(4, avail - cell_len(tail)))
        else:
            head = _fit_cells(f"{self._prefix}{self.tool_name}({self.summary})", max(4, avail - cell_len(tail)))
        self._spinner.update(text=Text(f"{head}{tail}", style="dim"))
        if self.latest_line:
            style = "dim" if self.latest_stream == "stdout" else "dim red"
            out_budget = max(10, width - self._padding[1] * 2 - 4)  # 4 = "  ⎿ "
            out_line = Text(f"  ⎿ {_fit_cells(self.latest_line, out_budget)}", style=style)
            yield Padding(Group(self._spinner, out_line), self._padding)
        else:
            yield Padding(self._spinner, self._padding)


class _ToolArgsStatus(_ThinkingStatus):
    """「正在生成 write_file 调用… 3.2K 字 12s」：模型流式写工具参数期间的状态（写大文件时要几十秒）。
    字数由 ToolCallProgress 直接改 chars，渲染时现取，不用每来一片参数就换一次动态区内容。"""

    def __init__(self, tool_name: str, padding):
        super().__init__(padding)
        self.tool_name = tool_name
        self.chars = 0
        self.calls = 1
        self.complete = False

    def _label(self) -> str:
        n = self.chars
        size = f"{n} 字" if n < 1000 else f"{n / 1000:.1f}K 字"
        if self.complete:
            # 当前调用已完整到达、流还没结束：模型在生成下一个调用或收尾。Gemini 的调用整个一次性到达，
            # 下一个调用生成期间没有分片——此前状态行停在上一个调用的字数上，计时一直涨，看着像卡死
            return f"已生成 {self.calls} 个调用（最近一个 {self.tool_name} {size}），继续生成中…"
        nth = f"第 {self.calls} 个 " if self.calls > 1 else ""
        return f"正在生成 {nth}{self.tool_name} 调用… {size}"


_PLAN_STATUS_ZH = {"completed": "完成", "in_progress": "进行中", "skipped": "跳过", "pending": "待办",
                   "abandoned": "放弃", "active": "进行中", "draft": "草稿", "failed": "失败"}


def _plan_progress_line(args: dict, result: str) -> Text:
    """plan 工具的一行展示「◆ 计划：步骤 1 已更新 → 完成（进度 1/4）」——结果首行本就是摘要，英文状态词翻成中文。"""
    if args.get("operation") == "create" and args.get("title"):
        summary = f"已创建「{args['title']}」（{len(args.get('steps') or [])} 步）"
    else:
        summary = (result.splitlines() or [""])[0]
        for en, zh in _PLAN_STATUS_ZH.items():
            summary = summary.replace(f"→ {en}", f"→ {zh}").replace(f"标记为 {en}", f"标记为{zh}")
    line = Text("◆ ", style="cyan")
    line.append("计划：", style="cyan")
    line.append(summary, style="dim")
    if summary.endswith(("：", ":")):
        # 被拒的情况（「不能标为完成：」「未标完成：」）首行只是引子，原因在后面几行，得一并显示
        for detail in [l for l in result.splitlines()[1:] if l.strip()][:4]:
            line.append(f"\n    {detail.strip()}", style="yellow")
    return line



def _user_echo(text: str) -> Table:
    """滚动区里用户输入的回显「❯ 原文」：两列表格，折行的续行对齐到 ❯ 后面（单个 Text 折行会回到第 0 列，真机）。
    原文按纯文字显示——用户输入里的 [ ] 不能被当成 Rich 标记。"""
    return _hang(Text("❯ ", style="bold green"), Text(text))


def _hang(prefix: Text, body: Text) -> Table:
    """悬挂缩进：前缀一列、正文一列，正文折行后续行对齐到前缀后面。"""
    grid = Table.grid()
    grid.add_column(width=cell_len(prefix.plain), no_wrap=True)
    grid.add_column(overflow="fold")      # 默认 ellipsis 会把恰好填满列宽的那行也截成「…」（Rich 的怪癖，实测）
    grid.add_row(prefix, body)
    return grid


def _fmt_tokens(n: int) -> str:
    """状态行里的 token 数：987 / 45K / 1.2M。"""
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}".rstrip("0").rstrip(".") + "M"
    if n >= 1000:
        return f"{round(n / 1000)}K"
    return str(n)


def _sanitize_cells(s: str) -> str:
    """剥离会让 cell_len 与终端实际渲染宽度不一致的字符。

    _fit_cells 的"单行"承诺依赖 Rich 宽度表 == 终端渲染宽度，以下字符会打破它：
    - VS16(U+FE0F)：把 ⚠ 这类窄字符翻成双宽 emoji——Rich 记 1 格、终端画 2 格，
      行超宽换行 → 活动区高度抖动 → 残影（2026-07-17 截图思考行堆叠的真凶）；
    - \\t：终端展开到制表位（最多 8 格），Rich 记 1 格；
    - ZWJ 等格式字符：多个 emoji 合成单字形，宽度无法静态预测。
    只往安全方向偏：宁可高估宽度提前截断，绝不低估导致换行。"""
    s = safe_warning_display(s)
    out: list[str] = []
    for ch in s:
        o = ord(ch)
        if ch == "\t":
            out.append(" ")
        elif 0xFE00 <= o <= 0xFE0F or 0xE0100 <= o <= 0xE01EF:  # 变体选择符
            continue
        elif unicodedata.category(ch) in ("Cc", "Cf"):  # 控制/格式字符（含 ZWJ）
            continue
        else:
            out.append(ch)
    return "".join(out)


def _fit_cells(s: str, budget: int) -> str:
    """按显示宽度（cell）截断字符串到 budget 列内，超出补省略号。

    必须按 cell 而非字符数截断：中文/emoji 是双宽字符，用 len() 计数会让状态行
    实际宽度翻倍、超出终端换行——多行 transient Live 高度抖动会在 scrollback
    留下残影（思考行反复堆叠的真凶）。"""
    if budget <= 0:
        return ""
    s = _sanitize_cells(s)
    if cell_len(s) <= budget:
        return s
    budget -= 1  # 留 1 列给省略号
    out: list[str] = []
    used = 0
    for ch in s:
        w = cell_len(ch)
        if used + w > budget:
            break
        out.append(ch)
        used += w
    return "".join(out) + "…"


def _fit_cells_tail(s: str, budget: int) -> str:
    """按显示宽度（cell）保留末尾 budget 列，超出在开头补省略号。"""
    if budget <= 0:
        return ""
    s = _sanitize_cells(s)
    if cell_len(s) <= budget:
        return s
    budget -= 1  # 留 1 列给开头省略号
    out: list[str] = []
    used = 0
    for ch in reversed(s):
        w = cell_len(ch)
        if used + w > budget:
            break
        out.append(ch)
        used += w
    return "…" + "".join(reversed(out))


def _inline_paste_preview(lines: list[str], max_cells: int = 16) -> str:
    """提取粘贴块首条非空行的简短单行预览；剥离换行与 [] 防止破坏占位符整体退格/Delete 正则。"""
    first = next((l.strip() for l in lines if l.strip()), "")
    if not first:
        return ""
    cleaned = " ".join(first.replace("[", "").replace("]", "").split())
    cleaned = _sanitize_cells(repair_surrogates(cleaned)).strip()
    if not cleaned:
        return ""
    if cell_len(cleaned) <= max_cells:
        return cleaned
    return _fit_cells(cleaned, max_cells + 1)


def _build_paste_echo_previews(
    active_pastes: list[tuple[int, str]],
    width: int,
    pad_x: int = 2,
) -> list[Text]:
    """生成回车回显 `❯` 下方的 1-2 行浅灰缩进首尾预览（超长截断，不倾倒全文）。"""
    if not active_pastes:
        return []
    multi = len(active_pastes) > 1
    out: list[Text] = []
    for num, data in active_pastes:
        cleaned_data = repair_surrogates(data)
        non_empty = [
            _sanitize_cells(" ".join(l.strip().split()))
            for l in cleaned_data.splitlines()
            if l.strip()
        ]
        non_empty = [l for l in non_empty if l]
        if not non_empty:
            continue
        tag = f"#{num} " if multi else ""
        head_prefix = f"⎿ {tag}首行: "
        tail_prefix = " " * cell_len(f"⎿ {tag}") + "末行: "
        budget = min(72, max(16, width - pad_x * 2 - cell_len(head_prefix) - 1))
        if len(non_empty) == 1:
            only = non_empty[0]
            if cell_len(only) <= budget:
                out.append(Text(f"{head_prefix}{only}", style="dim"))
            else:
                seg_head = f"⎿ {tag}首段: "
                seg_tail = " " * cell_len(f"⎿ {tag}") + "末段: "
                out.append(Text(f"{seg_head}{_fit_cells(only, budget)}", style="dim"))
                out.append(Text(f"{seg_tail}{_fit_cells_tail(only, budget)}", style="dim"))
        else:
            first, last = non_empty[0], non_empty[-1]
            out.append(Text(f"{head_prefix}{_fit_cells(first, budget)}", style="dim"))
            out.append(Text(f"{tail_prefix}{_fit_cells_tail(last, budget)}", style="dim"))
    return out





_STATUS_SEP = " · "
_WELCOME_ICON_MIN_WIDTH = 60
_WELCOME_ICON_GAP = 3


def _is_welcome_notice_item(item: str) -> bool:
    """判定状态条目是否属于第 3 行的高亮警示/权限提示（与第 2 行暗灰路径/分支分离）。"""
    return item.lstrip().startswith(("⚠", "权限：", "权限:", "permissions:"))


def _pack_status_rows(items: list[str], width: int, sep: str = _STATUS_SEP) -> list[list[str]]:
    """banner 状态条目按条目边界分组为多行（保留条目粒度，供差异化高亮渲染）。"""
    rows: list[list[str]] = []
    current: list[str] = []
    current_w = 0
    sep_w = cell_len(sep)
    for raw in items:
        item = safe_warning_display(raw)
        item_w = cell_len(item)
        if current and current_w + sep_w + item_w > width:
            rows.append(current)
            current = [item]
            current_w = item_w
        else:
            current_w = (current_w + sep_w + item_w) if current else item_w
            current.append(item)
    if current:
        rows.append(current)
    return rows


def _pack_status_lines(items: list[str], width: int, sep: str = _STATUS_SEP) -> list[str]:
    """banner 状态条目打包成行：**只在条目边界断行**。

    整行 join 后交给 Rich 自动换行会在条目内部的空格处断开——真机截图实锤：
    「⚠ permissions: skip」被拆成行尾悬空的 ⚠ 和下一行的说明，警告变谜语。
    按 cell 宽度打包（未来条目可能含中文），单条目超宽也不拆、独占一行。"""
    return [sep.join(row) for row in _pack_status_rows(items, width, sep=sep)]


def _build_welcome_text(
    status_items: list[str],
    width: int,
    *,
    resumed: bool = False,
    session_id: str = "",
    version: str | None = None,
) -> Text:
    """组装欢迎页右侧 3-4 行紧凑正文（纯 Text，不走 markup 解析防路径里的 [ ] 被误解析）。

    第 1 行：loongcli（主金加粗）+ v{version}（暗灰）
    第 2 行：{cwd} · 分支 {branch}（非 git 仓库仅 {cwd}，暗灰）
    第 3 行（按需）：跳过权限/自动审核高亮警示 或 会话恢复提示（复用全局 ⚠ 防盖字处理）
    末行：/help 查看命令 · /exit 退出
    """
    ver = __version__ if version is None else version
    out = Text(overflow="fold")
    out.append("loongcli", style=f"bold {BRAND_GOLD}")
    out.append(f" v{ver}\n", style="dim")

    env_items = [it for it in status_items if not _is_welcome_notice_item(it)]
    notice_items = [it for it in status_items if _is_welcome_notice_item(it)]

    for row in _pack_status_rows(env_items, width):
        for i, item in enumerate(row):
            if i:
                out.append(_STATUS_SEP, style="dim")
            out.append(item, style="dim")
        out.append("\n")

    notices: list[Text] = []
    for raw in notice_items:
        safe = safe_warning_display(raw)
        style = "bold yellow" if safe.lstrip().startswith("⚠") else "yellow"
        notices.append(Text(safe, style=style))
    if resumed:
        resumed_txt = Text("已恢复会话", style="cyan")
        if session_id:
            resumed_txt.append(" ", style="cyan")
            resumed_txt.append(safe_warning_display(session_id), style="bold")
        notices.append(resumed_txt)

    if notices:
        sep_w = cell_len(_STATUS_SEP)
        cur_row: list[Text] = []
        cur_w = 0
        notice_rows: list[list[Text]] = []
        for nt in notices:
            w = cell_len(nt.plain)
            if cur_row and cur_w + sep_w + w > width:
                notice_rows.append(cur_row)
                cur_row = [nt]
                cur_w = w
            else:
                cur_w = (cur_w + sep_w + w) if cur_row else w
                cur_row.append(nt)
        if cur_row:
            notice_rows.append(cur_row)
        for nrow in notice_rows:
            for i, nt in enumerate(nrow):
                if i:
                    out.append(_STATUS_SEP, style="dim")
                out.append_text(nt)
            out.append("\n")

    out.append("/help", style="bold")
    out.append(" 查看命令 · ", style="dim")
    out.append("/exit", style="bold")
    out.append(" 退出", style="dim")
    return out


def _build_welcome_banner(
    status_items: list[str],
    term_width: int,
    *,
    pad_x: int = 2,
    resumed: bool = False,
    session_id: str = "",
    version: str | None = None,
) -> Table | Text:
    """欢迎页「左图标、右信息」并排布局；终端宽度 < 60 列时自动隐藏龙角图标防路径折行错乱。"""
    if term_width < _WELCOME_ICON_MIN_WIDTH:
        right_width = max(20, term_width - pad_x * 2)
        return _build_welcome_text(
            status_items, right_width, resumed=resumed, session_id=session_id, version=version,
        )
    right_width = max(20, term_width - pad_x * 2 - LOGO_WIDTH - _WELCOME_ICON_GAP)
    body = _build_welcome_text(
        status_items, right_width, resumed=resumed, session_id=session_id, version=version,
    )
    grid = Table.grid(padding=(0, _WELCOME_ICON_GAP, 0, 0))
    grid.add_column(no_wrap=True)
    grid.add_column(overflow="fold")
    grid.add_row(logo(), body)
    return grid


class SlashCompleter(Completer):
    def __init__(self, command_registry, skill_registry=None):
        self._command_registry = command_registry
        self._skill_registry = skill_registry

    def get_completions(self, document, complete_event):
        text = document.text_before_cursor
        if not text.startswith("/"):
            return

        prefix = text[1:].lower()
        seen = set()

        for name, desc in _BUILTIN_COMMANDS:
            if name.startswith(prefix):
                seen.add(name)
                yield Completion(
                    f"/{name}",
                    start_position=-len(text),
                    display_meta=desc,
                )

        for cmd in self._command_registry.all_commands():
            if cmd.name.startswith(prefix):
                seen.add(cmd.name)
                yield Completion(
                    f"/{cmd.name}",
                    start_position=-len(text),
                    display_meta=cmd.description,
                )

        if self._skill_registry:
            for skill in self._skill_registry.list_skills():
                if skill.name not in seen and skill.name.startswith(prefix):
                    desc = skill.description[:40] + "..." if len(skill.description) > 40 else skill.description
                    yield Completion(
                        f"/{skill.name}",
                        start_position=-len(text),
                        display_meta=f"[skill] {desc}",
                    )


logger = logging.getLogger(__name__)


class TUI:
    MAX_TOOL_RESULT_DISPLAY = 200
    PADDING = (0, 2)

    # 大块粘贴折叠阈值（仿 Claude Code）：超过则在输入区显示占位符，提交时还原完整原文
    PASTE_COLLAPSE_LINES = 4
    PASTE_COLLAPSE_CHARS = 300

    def __init__(
        self,
        memory: MarkdownMemoryStore | None = None,
        command_registry: CommandRegistry | None = None,
        config=None,
        skill_registry=None,
        plan_store=None,
    ):
        self.console = Console()
        self.memory = memory
        self.config = config
        self.command_registry = command_registry or create_default_registry()
        self.skill_registry = skill_registry
        self.plan_store = plan_store
        self._bar: InputBar | None = None   # 常驻输入框，start() 里建
        self._turn_interrupt = None          # 回合进行中：中断它的回调；空闲为 None
        self._busy: bool = False             # 正在跑回合：此时的提交是插话
        # 常驻输入框是否在跑（start() 期间为 True）。不用 app.is_running：每次提交后输入框会短暂退出再重进
        # prompt_async，回合恰好在这个间隙开始，用它判断会误判成「没有输入框」而另建 Rich Live / 第二个输入框
        self._bar_active: bool = False
        self._pastes: dict[str, str] = {}   # 占位符 -> 完整粘贴原文
        self._paste_counter: int = 0
        self._paste_images: dict[str, str] = {}   # [Image #N] 占位符 -> 真实图片路径
        self._image_counter: int = 0
        # 工具输出降噪：默认折叠模式（● 工具行 + ⎿ 统计/diff），/verbose 切回详细
        self.verbose: bool = False
        self._active_tool_name: str | None = None
        self._active_tool_args: dict = {}   # ToolCallStart 记在途工具与参数，Result / 中断留痕时渲染用
        self._at_gap: bool = False          # 上一次输出是否已是空行（块间距统一为恰好 1 行）
        self._last_block_was_tool: bool = False  # 连续工具块之间紧凑排列不插空行
        self._pending_explore: list[tuple[str, dict, str]] = []  # 连续成功只读探索缓冲，遇非探索/正文边界归并落盘
        self._seg_thinking_start: float | None = None
        self._pending_thinking_secs: float = 0.0
        self._pending_thinking_has_content: bool = False
        self._tool_started_at: float | None = None
        self.detail_store: DetailStore = DetailStore()

    def _maybe_collapse_paste(self, data: str) -> str:
        """大块粘贴 → 折叠成占位符（存原文）；小块 → 原样返回。供 BracketedPaste 绑定调用。"""
        data = data.replace("\r\n", "\n").replace("\r", "\n")
        # 拖入文件（终端当一次粘贴送来，可能是一串路径）：图片折叠成 [Image #N] 占位符（显示友好、存真实路径），
        # 其它文件保留成路径交给模型自己读。只认一张图时，多张一起拖会变成一串裸路径（真机）——格式见 dropped_paths.py
        paths = split_dropped_paths(data)
        if paths and any(is_image_file(p) for p in paths):
            parts = [self._image_placeholder(p) if is_image_file(p) else (f'"{p}"' if " " in p else p)
                     for p in paths]
            out = parts[0]
            for prev, cur in zip(parts, parts[1:]):
                out += ("" if prev.startswith("[Image #") and cur.startswith("[Image #") else " ") + cur
            return out
        lines = data.splitlines()
        if len(lines) >= self.PASTE_COLLAPSE_LINES or len(data) >= self.PASTE_COLLAPSE_CHARS:
            self._paste_counter += 1
            preview = _inline_paste_preview(lines)
            suffix = f" · {preview}" if preview else ""
            placeholder = f"[Pasted text #{self._paste_counter} +{len(lines)} lines{suffix}]"
            self._pastes[placeholder] = data
            return placeholder
        return data

    def _paste_clipboard(self, buf) -> None:
        """Alt+V：剪贴板里的图插成 [Image #N]（和拖入同一套占位符）；没图 / 缺 Pillow 时在输入框上方提示一行。"""
        paths, hint = grab_clipboard_images()
        if paths:
            buf.insert_text("".join(self._image_placeholder(p) for p in paths))
            return
        self.console.print(Padding(Text(hint, style="dim"), self.PADDING))

    def _image_placeholder(self, path: str) -> str:
        """图片路径 → 占位符；同一张图再拖一次复用原占位符，不重复附图。"""
        for ph, known in self._paste_images.items():
            if known == path:
                return ph
        self._image_counter += 1
        placeholder = f"[Image #{self._image_counter}]"
        self._paste_images[placeholder] = path
        return placeholder

    def _collect_active_pastes(self, raw: str) -> list[tuple[int, str]]:
        """按在输入文本中出现的顺序收集未删掉的折叠粘贴原文（须在 _expand_pastes 清表前调用）。"""
        if not self._pastes:
            return []
        matched: list[tuple[int, int, str]] = []
        for ph, real in self._pastes.items():
            pos = raw.find(ph)
            if pos != -1:
                m = re.search(r"#(\d+)\b", ph)
                num = int(m.group(1)) if m else len(matched) + 1
                matched.append((pos, num, real))
        matched.sort(key=lambda item: item[0])
        return [(num, real) for _, num, real in matched]

    def _print_paste_previews(self, active_pastes: list[tuple[int, str]]) -> None:
        for line in _build_paste_echo_previews(active_pastes, self.console.width, self.PADDING[1]):
            self.console.print(Padding(line, self.PADDING, expand=False))

    def _expand_pastes(self, text: str) -> str:
        """提交时把占位符还原成完整原文，发给 LLM 的是全文。"""
        if self._pastes:
            for placeholder, real in self._pastes.items():
                text = text.replace(placeholder, real)
            self._pastes.clear()
        return text

    def _resolve_images(self, text: str, vision: bool) -> tuple[str, list[str]]:
        """把输入里的图片解析成图片列表：拖入的 [Image #N] 占位符 + 打字的裸路径。

        vision=True：占位符/路径抽成图片、从文本移除。
        vision=False：占位符还原成路径文本、不抽图（当普通文本，别乱附）。
        """
        images: list[str] = []
        if self._paste_images:
            for ph, path in self._paste_images.items():
                if ph not in text:
                    continue
                if vision:
                    images.append(path)
                    text = text.replace(ph, "")
                else:
                    text = text.replace(ph, path)
            self._paste_images.clear()
        if vision:
            text, more = extract_image_paths(text)
            images += more
        return text.strip(), images

    def _count_images_in_input(self, text: str) -> int:
        """输入里有几张图（拖入的占位符 + 真实存在的图片路径）。只数不改——
        vision 关闭时用来决定要不要提示用户「图没发出去」。必须在 _resolve_images
        之前调用（后者会清空占位符表）。"""
        n = sum(1 for ph in self._paste_images if ph in text)
        _, typed = extract_image_paths(text)
        return n + len(typed)

    def _get_bar(self) -> InputBar:
        """整个会话唯一的常驻输入框（空闲与模型运行期间共用）。Ctrl+J/Shift+Enter 换行、
        显示行上下导航、Esc/Ctrl+C 中断由 InputBar 自带；这里补粘贴折叠与 Shift+Tab。"""
        if self._bar is None:
            kb = KeyBindings()

            @kb.add(Keys.BracketedPaste)
            def _(event):
                event.current_buffer.insert_text(self._maybe_collapse_paste(event.data))

            # 占位符（[Image #N]、[Pasted text #N +M lines]）当一个整体删：原先退格一个字一个字删，删到一半剩个「[Image」
            # 残片，既不是图也不是原文（真机）。光标紧挨着一个完整占位符时，退格 / Delete 一次删掉整个
            from prompt_toolkit.filters import Condition  # noqa: E402  只在建输入框时用

            before = Condition(lambda: bool(_PLACEHOLDER_END.search(
                get_app().current_buffer.document.text_before_cursor)))
            after = Condition(lambda: bool(_PLACEHOLDER_START.match(
                get_app().current_buffer.document.text_after_cursor)))

            @kb.add("backspace", filter=before)
            def _(event):
                buf = event.current_buffer
                buf.delete_before_cursor(len(_PLACEHOLDER_END.search(buf.document.text_before_cursor).group(0)))

            @kb.add("delete", filter=after)
            def _(event):
                buf = event.current_buffer
                buf.delete(len(_PLACEHOLDER_START.match(buf.document.text_after_cursor).group(0)))

            @kb.add("escape", "v")              # Alt+V：贴剪贴板里的截图（Ctrl+V 有图时被 Windows Terminal 吃掉）
            def _(event):
                self._paste_clipboard(event.current_buffer)

            @kb.add("s-tab")
            def _(event):
                # Shift+Tab 切换规划模式（Claude Code 式模式循环的最小版）。直接调、不走 run_in_terminal：
                # 那会先把输入框整块擦掉、打完再重画（输入框消失一下）；打印走 InputBar.write 合批，同帧写出
                self._toggle_plan_mode()

            @kb.add("c-o")
            def _(event):
                # Ctrl+O 打开/关闭全屏只读详情页（基于终端备选屏幕缓冲，不改写主屏 scrollback）
                if self._bar is not None:
                    self._bar.toggle_viewer(lambda: DetailViewer(self.detail_store))

            # FileHistory：输入历史按项目落盘，新会话方向键直接可翻到过去的输入。
            # 此前 InMemoryHistory 只活在进程内，开新会话历史为空（真机反馈）。
            from loongcli.memory.conversation import input_history_path
            hist_path = input_history_path()
            hist_path.parent.mkdir(parents=True, exist_ok=True)
            self._bar = InputBar(
                history=FileHistory(str(hist_path)),
                completer=SlashCompleter(self.command_registry, self.skill_registry),
                key_bindings=kb,
                on_interrupt=self._on_interrupt_key,
                status_provider=self._status_line,
                # 规划模式除了 Shift+Tab，计划批准后也会被 agent 自动退出——所以每次重画现查，不在切换处推送
                mode_provider=lambda: "规划" if getattr(getattr(self, "_agent", None), "plan_mode", False) else "",
            )
        return self._bar

    def _status_line(self) -> tuple[str, str]:
        """输入框下方状态行：左边按键提示（空闲 / 运行中不同），右边模型、思考档位、上下文占用、规划模式。每次重画都取。"""
        busy = self._busy
        if self._bar is not None and self._bar.asking:
            left = ""                    # 对话框 / 提问自带操作提示，这里不再给（此时打字不会成为插话）
        elif busy:
            left = "打字即插话 · Ctrl+O 详情 · Esc 中断 · Shift+Enter 换行"
        elif getattr(getattr(self, "_agent", None), "plan_mode", False):
            # 切换时不再往滚动区打说明，含义放这里：一直保持到计划批准或再按 Shift+Tab
            left = "规划模式：先调研再出计划 · Ctrl+O 详情 · Shift+Tab 退出"
        else:
            left = "Shift+Enter 换行 · Ctrl+O 详情 · / 命令 · Alt+V 贴图 · Shift+Tab 规划模式"
        agent = getattr(self, "_agent", None)
        llm = getattr(agent, "llm", None)
        if llm is None:
            return left, ""
        bits = [str(getattr(llm, "model", ""))]
        bits.append(f"thinking {llm.reasoning_effort}" if getattr(llm, "thinking", False) else "thinking off")
        tokens = getattr(agent, "_last_prompt_tokens", 0)
        compactor = getattr(agent, "compactor", None)
        if tokens:
            # 分母用自动压缩的触发线而不是模型窗口：到这里就会压缩，对用户才有意义（且跟着 compact_threshold 配置走）
            line = f"上下文 {_fmt_tokens(tokens)}"
            if compactor is not None and getattr(compactor, "threshold", 0):
                line += f"（压缩线 {_fmt_tokens(compactor.threshold)}）"
            bits.append(line)
        tm = getattr(agent, "task_manager", None)
        running = getattr(tm, "running_count", 0) if tm is not None else 0
        if isinstance(running, int) and running > 0:
            bits.append(f"{running} 后台")
        if getattr(agent, "plan_mode", False):
            bits.append("规划模式")
        return left, " · ".join(b for b in bits if b)

    def _on_interrupt_key(self) -> None:
        """输入框里按了 Esc / Ctrl+C：回合进行中就中断它；空闲时什么也不做（退出用 /exit 或 Ctrl+D）。"""
        if self._turn_interrupt is not None:
            self._turn_interrupt()

    async def _ask(self, question: str) -> str | None:
        """文字提问、等用户回答；返回 None = 用户按 Esc 取消。

        常驻输入框在跑就切成提问模式；没有（非交互、测试）就临时开一个输入框。
        问答都留一行在滚动区——提问模式答完就收起，不留痕事后看不出当时答了什么（14e 真机）。"""
        if self._bar_active:
            answer = await self._bar.ask(question)
        else:
            session: PromptSession = PromptSession()
            with patch_stdout():
                answer = await session.prompt_async(f"  {question} ")
        shown = "（Esc 取消）" if answer is None else (answer.strip() or "（回车）")
        trace = Text(f"{question} → ", style="dim")
        trace.append(shown)
        self.console.print(Padding(trace, self.PADDING))
        return answer

    async def _choose(self, title: str, options: list[str], *,
                      input_last: bool = False) -> tuple[int, str] | None:
        """选项对话框（Claude Code 式，占据输入框位置）：返回 (选中项下标, 输入项文字)，None = Esc 取消。
        input_last：最后一项是输入项，选中后直接在那一行打字。滚动区留一行所选结果。

        常驻输入框不在（非交互、测试）就退回「输入编号」的一次性输入框，选到输入项再问一句文字。"""
        if self._bar_active:
            picked = await self._bar.choose(title, options, input_last=input_last)
        else:
            menu = "  ".join(f"{i + 1}. {o}" for i, o in enumerate(options))
            session: PromptSession = PromptSession()
            with patch_stdout():
                raw = (await session.prompt_async(f"  {title}  {menu}\n  输入编号: ")).strip()
                index = int(raw) - 1 if raw.isdigit() and 1 <= int(raw) <= len(options) else None
                text = ""
                if input_last and index == len(options) - 1:
                    text = await session.prompt_async(f"  {options[index]}：")
            picked = None if index is None else (index, text)
        trace = Text(f"{title} → ", style="dim")
        if picked is None:
            trace.append("（Esc 取消）")
        else:
            trace.append(options[picked[0]] + (f"：{picked[1].strip()}" if picked[1].strip() else ""))
        self.console.print(Padding(trace, self.PADDING))
        return picked

    def _toggle_plan_mode(self) -> None:
        """Shift+Tab 切换规划模式。执行回合期间禁用切换，防止运行期状态撕裂。"""
        agent = getattr(self, "_agent", None)
        if agent is None:
            return
        if self._busy:
            self.console.print(Padding(Text(
                "执行回合期间暂不支持切换规划模式——请等待回合结束或按 Esc 中断后再按 Shift+Tab",
                style="dim",
            ), self.PADDING))
            return
        # 空闲切换不往滚动区打提示：提示符变「规划 ❯」、状态行写明规划模式含义（且不重建 messages[0]，保 KV 缓存）
        if agent.plan_mode:
            agent.exit_plan_mode()
        else:
            agent.enter_plan_mode()
        if self._bar is not None:
            self._bar._invalidate()

    _HISTORY_BACKFILL_MAX = 200

    def _backfill_input_history(self, store) -> None:
        """首次启用持久输入历史时，把项目历史会话的用户消息一次性回填进历史文件，
        让新会话立刻能用方向键翻旧输入。文件已存在则不动——正常输入由 FileHistory
        实时追加，重复回填会造成条目翻倍。"""
        from loongcli.memory.conversation import input_history_path
        path = input_history_path()
        if store is None or path.exists():
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            hist = FileHistory(str(path))
            entries: list[str] = []
            # list_sessions 新→旧，回填要旧→新（方向键↑先出最近的）
            for meta in reversed(store.list_sessions(limit=20)):
                sid = meta.get("session_id")
                if not sid:
                    continue
                for msg in store.full_history(sid):
                    # 只回填真实用户输入，并去掉末尾的记忆提醒（按 ↑ 不该翻出系统注入或提醒尾巴，todo 46）
                    if not is_real_user(msg):
                        continue
                    content = strip_memory_reminder(message_text(msg))  # 多模态 list 取纯文本
                    if content:
                        entries.append(content)
            for entry in entries[-self._HISTORY_BACKFILL_MAX:]:
                hist.append_string(entry)
        except OSError:
            pass  # 回填失败不阻塞启动，历史从本次输入开始积累

    def render_history(self, messages: list[dict], max_recent: int = 5):
        conversations: list[tuple[str, str]] = []
        for msg in messages:
            role = msg.get("role", "")
            content = message_text(msg)  # 多模态 list 取纯文本，图片计 [图片]
            if role in ("system", "tool"):
                continue
            if is_injected(msg):         # 压缩摘要、恢复附件、时间标记、验证提醒等（含旧会话的前缀判断，todo 46）
                continue
            if role == "user":
                conversations.append(("user", strip_memory_reminder(content or "")))
            elif role == "assistant" and content:
                conversations.append(("assistant", content))

        if not conversations:
            return

        if len(conversations) > max_recent * 2:
            skipped = len(conversations) - max_recent * 2
            self.console.print(f"  [dim]... 还有 {skipped} 条历史消息 ...[/dim]\n")
            conversations = conversations[-(max_recent * 2):]

        # 回放与实时渲染同规矩：消息之间恰好一个空行，assistant 正文同款左缩进
        #（真机反馈：--continue 回放曾挤成一坨，正文段无间隔粘连）
        for role, content in conversations:
            self.console.print()
            if role == "user":
                self.console.print(_user_echo(content))
            elif role == "assistant":
                text = content if len(content) <= 500 else content[:500] + "..."
                try:
                    self.console.print(Padding(Markdown(text), self.PADDING))
                except Exception:
                    self.console.print(Padding(Text(safe_warning_display(text)), self.PADDING))
        self.console.print()

    @staticmethod
    def _format_local_time(iso_str: str) -> str:
        if not iso_str:
            return "?"
        try:
            from datetime import datetime, timezone
            dt = datetime.fromisoformat(iso_str)
            if dt.tzinfo is not None:
                dt = dt.astimezone()
            return dt.strftime("%Y-%m-%d %H:%M:%S")
        except (ValueError, OSError):
            return iso_str[:19].replace("T", " ") if len(iso_str) > 19 else iso_str

    async def pick_session(self, conversation: ConversationStore) -> str | None:
        from loongcli.tui.session_picker import SessionPicker
        picker = SessionPicker(self.console, conversation)
        return await picker.pick()

    async def start(
        self,
        agent: AgentLoop,
        resumed: bool = False,
        status_items: list[str] | None = None,
        on_started: Callable[[], None] | None = None,
    ):
        # 欢迎页：左 5×10 金色龙角像素标 + 右 3-4 行精简信息并排（<60 列自动隐藏图标防路径折行错乱）。
        # 不加满宽边框：打出去就进了终端历史、程序没法重画，窗口拉窄时满宽框会被终端折碎（真机）。
        self.console.print()
        session_id = getattr(getattr(agent, "conversation_store", None), "session_id", "") or ""
        welcome_banner = _build_welcome_banner(
            status_items or [],
            self.console.width,
            pad_x=self.PADDING[1],
            resumed=resumed,
            session_id=session_id,
        )
        self.console.print(Padding(welcome_banner, self.PADDING, expand=False))

        if resumed:
            self.detail_store.load_from_messages(agent.messages)
            self.render_history(agent.messages)
        # 欢迎页末行与输入框顶边横线 ──── 之间固定留 1 行空行（resume 已由 render_history 结尾补空行）
        if not resumed:
            self.console.print()
        # 必须在 _get_bar 建 FileHistory 之前回填，否则首个 prompt 读到的还是空文件
        self._backfill_input_history(agent.conversation_store)

        ctx = CommandContext(
            console=self.console,
            agent=agent,
            memory=self.memory,
            registry=self.command_registry,
            tui=self,
            config=self.config,
        )
        self._agent = agent  # Shift+Tab 切换规划模式的键绑定要用
        bar = self._get_bar()
        # 空闲时的提交（新消息 / 命令）走这个队列；运行中的提交由 _route_submissions 转成插话
        self._idle_inputs: asyncio.Queue[str | None] = asyncio.Queue()

        # raw=True：Rich 的颜色转义码原样透传（原型 v1/v2 在 Windows Terminal 验证）
        # patch_stdout 只兜底零散的 print / 日志；Rich 的输出直接交给输入框整块写出（见 InputBar.write）
        with patch_stdout(raw=True):
            bar_task = asyncio.create_task(bar.run())
            router = asyncio.create_task(self._route_submissions(agent))
            self._bar_active = True
            console_file = self.console.file
            self.console.file = bar
            if on_started is not None:
                # 让输入框先完成首帧 ❯ 绘制，再启动后台预热（git 上下文 + MCP 连接）
                await asyncio.sleep(0)
                on_started()
            try:
                while True:
                    raw = await self._idle_inputs.get()
                    if raw is None:              # Ctrl+D
                        self.console.print(Padding(Text.from_markup(self._farewell(agent)), self.PADDING, expand=False))
                        break
                    if not await self._process_input(agent, ctx, raw):
                        break
                    # 回合收尾期间提交、没赶上注入的插话：当作下一条消息处理
                    for leftover in agent.take_queued_inputs():
                        self._idle_inputs.put_nowait(leftover)
            finally:
                bar._emit()                      # 收尾前把还在合批窗口里的输出写掉（告别语等）
                self.console.file = console_file
                self._bar_active = False
                router.cancel()
                bar.stop()
                try:
                    await asyncio.wait_for(bar_task, 2)
                except (Exception, asyncio.CancelledError):
                    pass

    async def _route_submissions(self, agent: AgentLoop) -> None:
        """输入框的每次提交在这里分流：运行中 → 排队成插话（下一迭代边界注入）；空闲 → 交给主循环。"""
        while True:
            text = await self._bar.submissions.get()
            if text is None:
                await self._idle_inputs.put(None)
                return
            if self._busy:
                self._queue_interjection(agent, text)
            else:
                await self._idle_inputs.put(text)

    def _queue_interjection(self, agent: AgentLoop, raw: str) -> None:
        active_pastes = self._collect_active_pastes(raw)
        text = repair_surrogates(self._expand_pastes(raw)).strip()
        if not text:
            return
        if text.startswith("/"):
            # 运行中跑斜杠命令会和正在进行的回合抢状态（/compact 等），先不支持
            self.console.print(Padding(Text(
                f"运行中不支持斜杠命令（{text.split()[0]}）——按 Esc 中断当前回合后再用", style="yellow",
            ), self.PADDING))
            return
        agent.queue_user_input(text)
        line = Text("❯ ", style="green")
        line.append(repair_surrogates(raw).strip())
        line.append("  （已排队，模型下一步之前注入）", style="dim")
        self.console.print(Padding(line, (0, 0)))
        self._print_paste_previews(active_pastes)

    async def _process_input(self, agent: AgentLoop, ctx: CommandContext, raw: str) -> bool:
        """处理一条空闲时的输入。返回 False 表示要退出。"""
        # 还原折叠的大块粘贴：输入区显示的是占位符，发给 agent 的是完整原文。
        # 源头修复：Windows 控制台粘贴 emoji 会以 UTF-16 代理对传入，原样下传会污染
        # 历史/记忆并在存盘与 LLM 请求的 UTF-8 编码处崩溃。把代理对解码回真 emoji
        # （孤立代理丢弃），下游全拿到干净且忠实的输入。
        active_pastes = self._collect_active_pastes(raw)
        user_input = repair_surrogates(self._expand_pastes(raw)).strip()
        if not user_input:
            return True                         # 空提交：输入框已自清（erase_when_done），无需擦屏
        # 输入框提交后清掉自己那一行（避免回显两次），滚动区的 ❯ 原文由这里打印；显示的是折叠后的样子
        # 回合之间只空一行、不画满宽分隔线：满宽线进了终端历史，窗口拉窄时会被折成一长一短两截（真机）
        self.console.print()
        self.console.print(_user_echo(repair_surrogates(raw).strip()))
        self._print_paste_previews(active_pastes)
        if user_input == "/exit":
            self.console.print(Padding(Text.from_markup(self._farewell(agent)), self.PADDING, expand=False))
            return False

        if user_input.startswith("/"):
            parts = user_input.split(maxsplit=3)
            cmd_name = parts[0][1:].lower()
            cmd = self.command_registry.get(cmd_name)
            if cmd:
                await cmd.run(parts[1:], ctx)
                return True
            if self.skill_registry:
                skill_content = self.skill_registry.load_content(cmd_name)
                if skill_content is not None:
                    meta = self.skill_registry.get(cmd_name)
                    skill_args = " ".join(parts[1:]) if len(parts) > 1 else ""
                    prompt = f"请按照以下技能指令执行：\n\n## 技能: {meta.name}\n{meta.description}\n\n{skill_content}"
                    if skill_args:
                        prompt += f"\n\n用户参数: {skill_args}"
                    await self._handle_agent_response(agent, prompt)
                    return True
            self.console.print(Padding(
                Text.from_markup(f"[yellow]未知命令: /{escape(cmd_name)}。输入 /help 查看可用命令。[/yellow]"),
                self.PADDING,
                expand=False,
            ))
            return True

        await self._handle_agent_response(agent, user_input)
        return True

    def _farewell(self, agent: AgentLoop) -> str:
        """退出致辞。空会话（一轮都没跑过，_persist 从未触发、会话文件不存在）不能
        说"已保存"——那是撒谎，且会误导用户 --continue（恢复的会是上一个会话）。
        以会话文件是否落盘为准，不猜内存状态。"""
        store = agent.conversation_store
        if store and store.session_path.exists():
            return (
                f"[dim]再见！会话 [cyan]{store.session_id}[/cyan] 已保存，"
                f"[cyan]loongcli --continue[/cyan] 可继续[/dim]"
            )
        return "[dim]再见！（空会话，未保存）[/dim]"

    async def _handle_agent_response(
        self,
        agent: AgentLoop,
        user_input: str,
    ) -> bool:
        """回合外壳：把回合跑成可取消任务，Esc / Ctrl+C 中断回合而非崩出应用。返回是否被用户中断。

        中断键由常驻输入框的按键绑定接住（_on_interrupt_key → _turn_interrupt），回合期间输入框照常可用，
        提交的内容由 _route_submissions 排队成插话。取消传播复用 stop_task 同一条链：CancelledError 打进
        run_stream → _exec_tool_stream finally 收编 exec_task → shell 子进程随 Job 全灭。
        """
        # while 循环：轮正常结束后若插话队列有剩余（最后一次 drain 之后才提交的），
        # 逐条自动作为新轮发出——用户按了 Enter 就是提交意图，不该被吃掉。
        pending: str | None = user_input
        auto_send = False
        while pending is not None:
            if auto_send:
                # 自动发出的消息补一行 ❯ 回显，scrollback 上与手敲提交同构
                line = Text("❯ ", style="bold green")
                line.append(pending)
                self.console.print(line)

            turn = asyncio.create_task(
                self._run_turn_impl(agent, pending)
            )
            loop = asyncio.get_running_loop()
            interrupted = False

            def _request_interrupt():
                nonlocal interrupted
                interrupted = True
                loop.call_soon_threadsafe(turn.cancel)

            self._turn_interrupt = _request_interrupt
            self._busy = True
            # SIGINT 兜底：常驻输入框在跑时 Ctrl+C 是按键（raw 模式不产生 SIGINT），这里只防输入框不在的场合
            prev_handler = signal.signal(signal.SIGINT, lambda *_: _request_interrupt())
            try:
                await turn
            except asyncio.CancelledError:
                if not interrupted:
                    raise  # 非用户中断的外部取消（如应用收尾），照常传播
                agent.abort_turn()
                self._flush_interrupted_tool()
                self._gap()
                self.console.print(Padding(Text.from_markup(
                    "[yellow]✗ 回合已中断——消息现场已修复，可继续输入[/yellow]"
                ), self.PADDING))
                self._at_gap = False
                self._last_block_was_tool = False
                # 中断路径：还没注入的插话放回输入框，不替用户发——用户刚按 Esc，此刻替他发消息违背中断意图
                self._stash_prefill(agent)
                return True
            finally:
                self._turn_interrupt = None
                self._busy = False
                signal.signal(signal.SIGINT, prev_handler)

            leftovers = agent.take_queued_inputs()
            if leftovers:
                pending = leftovers[0]
                for extra in leftovers[1:]:
                    agent.queue_user_input(extra)  # 重新排队，下一轮迭代边界注入
                auto_send = True
            else:
                pending = None
        return False

    def _stash_prefill(self, agent: AgentLoop) -> None:
        """中断时还没注入的插话：放回输入框（接在用户正在打的内容后面），由用户决定改不改、发不发。"""
        parts = agent.take_queued_inputs()
        if not parts or self._bar is None:
            return
        buf = self._bar.session.default_buffer
        buf.insert_text(("\n" if buf.text else "") + "\n".join(parts))

    async def _run_turn_impl(
        self,
        agent: AgentLoop,
        user_input: str,
    ):
        self.console.print()      # 原满宽分隔线 + 空行；分隔线去掉（同上），只留空行
        self._at_gap = True
        self._last_block_was_tool = False
        self._active_tool_name = None
        self._active_tool_args = {}
        self._pending_explore.clear()
        self._seg_thinking_start = None
        self._pending_thinking_secs = 0.0
        self._pending_thinking_has_content = False
        self._tool_started_at = None
        self.detail_store.start_turn(strip_memory_reminder(user_input))

        # 写入可见化：上一轮后台自动记忆的落库结果，在新一轮开头曝光
        # （人眼是第五道闸——毒记忆从"潜伏到发作"变成"落地即曝光"）
        notices = getattr(agent, "memory_notices", None)
        if notices:
            for n in notices:
                desc = f" — {n.get('description', '')}" if n.get("description") else ""
                self.console.print(Padding(Text(
                    f"已记忆: {n.get('name', '')}{desc}（不妥可 /forget {n.get('name', '')}）",
                    style="dim",
                ), self.PADDING))
            notices.clear()
            self._at_gap = False
        usage_before = {k: v for k, v in agent.token_usage.items()}
        cost_before = agent.cost_tracker.total_cost if agent.cost_tracker else 0
        # 常驻输入框在跑：正文尾部与转圈状态画在输入框上方的动态区，不建 Rich Live（与 patch_stdout 冲突）；
        # 输入框不在（非交互、测试）则退回 Rich Live。
        bar_live = self._bar_active
        view = StreamView(
            self.console, left_pad=self.PADDING[1],
            live_target=self._bar.set_live_renderable if bar_live else None,
            heartbeat_cb=self._bar.refresh_live if bar_live else None,
        )
        view.status(_ThinkingStatus(self.PADDING))

        # 拖图/贴路径自动附图：[Image #N] 占位符（拖入）+ 裸路径（打字）一起解析。
        vision = bool(getattr(getattr(agent, "llm", None), "vision", False))
        # vision 关闭但输入里带了图：此前静默把路径当普通文本，模型拿到路径去 read_file，
        # 再被门控挡回，最后把「配置没开」转述成「模型不支持」（2026-11-09 真机）。
        # 配置问题在入口就该让用户看见，而不是绕模型一圈。
        if not vision:
            blocked = self._count_images_in_input(user_input)
            if blocked:
                self.console.print(Padding(Text(
                    safe_warning_display(
                        f"⚠ 检测到 {blocked} 张图片，但当前角色的 vision 开关未开启，图片不会发给模型"
                        "（只当作路径文本）。若所用模型支持视觉：在 ~/.loongcli/config.json 把 "
                        "roles.main.vision 设为 true 后重启。"
                    ),
                    style="yellow",
                ), self.PADDING))
        user_input, images = self._resolve_images(user_input, vision)
        images = images or None
        if images:
            self.console.print(Padding(
                Text.from_markup(f"[dim]已附加 {len(images)} 张图片[/dim]"),
                self.PADDING,
            ))

        try:
            async for event in agent.run_stream(user_input, images=images):
                if isinstance(event, ThinkingDelta):
                    # 思考内容不逐字上屏：动态区转圈跳秒，同时累积静默思考耗时，在冲刷工具块或正文前留一行 ○ 思考了 Ns
                    if event.text:
                        self._pending_thinking_has_content = True
                        if self._seg_thinking_start is None:
                            self._seg_thinking_start = time.monotonic()
                        self.detail_store.append_thinking(event.text)
                        if self._bar is not None and self._bar.viewing:
                            self._bar._invalidate()
                    if not isinstance(view.current_status, _ThinkingStatus):
                        view.status(_ThinkingStatus(self.PADDING))

                elif isinstance(event, TextDelta):
                    self._flush_pending_traces()
                    if not view.has_text:
                        self._gap()  # 新正文块与上一个块之间恰好一个空行
                    view.append_text(event.text)
                    self._at_gap = False
                    self._last_block_was_tool = False

                elif isinstance(event, ToolCallStart):
                    self._end_thinking_burst()
                    view.flush_text()
                    self._active_tool_name = event.tool_name
                    self._active_tool_args = event.arguments
                    self._tool_started_at = time.monotonic()
                    self.detail_store.start_tool(event.tool_name, event.arguments)
                    if self._bar is not None and self._bar.viewing:
                        self._bar._invalidate()
                    if self.verbose:
                        self._flush_pending_traces()
                        self.console.print(Padding(
                            Text.assemble(
                                (f"⚙ {event.tool_name}", "yellow"),
                                (f" ({safe_warning_display(self._brief_args(event.arguments))})", "dim"),
                            ), self.PADDING,
                        ))
                        self._at_gap = False
                        prefix = ""
                    else:
                        if event.tool_name not in EXPLORE_TOOLS:
                            # 非只读探索工具即将开始（如耗时 shell/edit_file）：先把前面缓冲的只读探索组落入 scrollback
                            self._flush_pending_traces()
                            prefix = ""
                        else:
                            prefix = explore_progress_prefix(self._pending_explore)
                    # 无论折叠还是 verbose 模式，运行中的工具行都挂独立动态状态（持续转圈 + 实时跳秒）
                    view.status(_ToolExecStatus(
                        event.tool_name, event.arguments, self.PADDING, verbose=self.verbose, prefix=prefix,
                    ))

                elif isinstance(event, ToolCallResult):
                    view.stop_status()
                    tool_elapsed = (
                        max(0.0, time.monotonic() - self._tool_started_at)
                        if self._tool_started_at is not None else None
                    )
                    self._tool_started_at = None
                    self._active_tool_name = None
                    self.detail_store.finish_tool(event.tool_name, event.result, elapsed_secs=tool_elapsed)
                    if self._bar is not None and self._bar.viewing:
                        self._bar._invalidate()
                    if event.tool_name == "exit_plan_mode" and self._bar is not None:
                        self._bar._invalidate()
                    if self.verbose:
                        self._active_tool_args = {}
                        display = safe_warning_display(self._format_tool_result(event.tool_name, event.result))
                        if is_interrupted_result(event.result):
                            mark, mark_style = "✗", "yellow"
                        elif _is_tool_error_result(event.tool_name, event.result, False):
                            mark, mark_style = "✗", "red"
                        else:
                            mark, mark_style = "✓", "green"
                        self.console.print(Padding(
                            Text.assemble(
                                (f"{mark} {event.tool_name}", mark_style),
                                (f" {display}" if display else "", ""),
                            ),
                            self.PADDING,
                        ))
                        self._at_gap = False
                        self._last_block_was_tool = True
                    else:
                        self._print_tool_block(event.tool_name, event.result)
                    # 工具跑完到模型下一步出字之间也挂上转圈：模型不先输出思考时，这段原本一片空白（真机：以为卡死）
                    view.status(_ThinkingStatus(self.PADDING))

                elif isinstance(event, ToolCallProgress):
                    self._end_thinking_burst()
                    # 模型在流式写工具参数：同一个状态对象挂着不动，只更新字数（渲染时现取），不随每片参数重画动态区
                    st = view.current_status
                    if not (isinstance(st, _ToolArgsStatus) and st.tool_name == event.tool_name):
                        st = _ToolArgsStatus(event.tool_name, self.PADDING)
                        view.status(st)
                    st.chars = event.chars
                    st.calls = event.calls
                    st.complete = event.complete

                elif isinstance(event, CompactStart):
                    self._end_thinking_burst()
                    view.status(Padding(
                        Spinner("dots", text=f"[cyan]压缩上下文中... ({event.message_count} 条消息)[/cyan]"),
                        self.PADDING,
                    ))

                elif isinstance(event, CompactNotice):
                    view.stop_status()
                    self._flush_pending_traces()
                    self._gap()
                    if event.after < event.before:
                        notice = f"[cyan]上下文已压缩: {event.before} → {event.after} 条消息[/cyan]"
                    else:
                        notice = f"[cyan]上下文已压缩（已归档 {event.before} 条历史消息并生成摘要）[/cyan]"
                    self.console.print(Padding(
                        Text.from_markup(notice),
                        self.PADDING,
                    ))
                    self._at_gap = False
                    self._last_block_was_tool = False

                elif isinstance(event, TaskNotification):
                    view.stop_status()
                    self._flush_pending_traces()
                    self._gap()
                    line = Text(f"SubAgent {event.task_id} 完成 ", style="magenta")
                    line.append(safe_warning_display(self._truncate(event.result, 200)))
                    self.console.print(Padding(line, self.PADDING))
                    self._at_gap = False
                    self._last_block_was_tool = False

                elif isinstance(event, QueuedInputInjected):
                    # 执行中插话已注入：提交时已回显过「❯ 原文（已排队）」，这里只给一行简短确认。
                    # 用户文本是任意内容，纯 Text 组装防 [ ] 被当 markup 解析。
                    view.flush_text()
                    view.stop_status()
                    self._flush_pending_traces()
                    self._gap()
                    preview = event.text.replace("\n", " ")
                    line = Text("↳ 插话已注入：", style="dim")
                    line.append(preview[:60] + ("…" if len(preview) > 60 else ""), style="dim")
                    self.console.print(Padding(line, self.PADDING))
                    self._at_gap = False
                    self._last_block_was_tool = False

                elif isinstance(event, ShellOutput):
                    self.detail_store.append_live_output(event.line)
                    if self._bar is not None and self._bar.viewing:
                        self._bar._invalidate()
                    st = view.current_status
                    if isinstance(st, _ToolExecStatus):
                        # 保留工具执行转圈与实时跳秒，只在次行更新最新一行输出进度
                        st.set_output(event.line, event.stream)
                        view.refresh_status()
                    else:
                        style = "dim" if event.stream == "stdout" else "dim red"
                        # 命令输出是任意文本：纯 Text 组装防 [ ] 被当标记解析，
                        # 按 cell 截断防双宽字符撑到两行留残影（与思考行同一根因）。
                        budget = self.console.width - self.PADDING[1] * 2 - 2  # 2 = 左侧缩进
                        view.status(Padding(
                            Text("  " + _fit_cells(event.line, budget), style=style),
                            self.PADDING,
                        ))

                elif isinstance(event, BatchProgress):
                    status_style = "green" if event.status == "completed" else "red"
                    line = Text()
                    line.append(f"并行任务 {event.completed}/{event.total} ", style="cyan")
                    line.append(f"{event.status} ", style=status_style)
                    # 任务 prompt 多为中文/自由文本：按 cell 补满剩余预算并纯 Text
                    # 组装，保证状态行恒为一行且 [ ] 不被当标记解析。
                    budget = self.console.width - self.PADDING[1] * 2 - line.cell_len
                    line.append(_fit_cells(event.task_prompt, budget), style="dim")
                    view.status(Padding(line, self.PADDING))

                elif isinstance(event, ConfirmRequest):
                    view.flush_text()
                    view.stop_status()
                    self._flush_pending_traces()
                    self._gap()
                    self.console.print(Padding(
                        Text.assemble(
                            (safe_warning_display("⚠ 风险操作:"), "bold red"),
                            (f" {event.tool_name} — {safe_warning_display(event.risk_reason)}", ""),
                        ), self.PADDING,
                    ))
                    self._at_gap = False
                    # 确认框是安全闸：参数展示不走 _brief_args 的 40 字符截断——
                    # 看不全的命令没法判断是否安全，等于让用户盲签。
                    self.console.print(Padding(
                        self._confirm_args_display(event.arguments), self.PADDING,
                    ))
                    # 选项对话框占据输入框（Claude Code 式）；Esc = 拒绝（不会中断整个回合）。
                    # 选「不执行」可以在那一行直接写一句说明，作为拒绝理由回给它（只拒不说，模型往往换个写法再试一遍）；
                    # 不写直接回车 = 只拒绝
                    feedback = ""
                    try:
                        picked = await self._choose(
                            "要执行这个操作吗？", ["执行", "不执行，告诉模型怎么改"], input_last=True)
                        approved = picked is not None and picked[0] == 0
                        if picked is not None and picked[0] == 1:
                            feedback = picked[1].strip()
                    except (EOFError, KeyboardInterrupt):
                        approved = False
                    event.future.set_result(True if approved else (feedback or False))
                    self._at_gap = False
                    self._last_block_was_tool = False
                    # 不再另打「✓ 已确认 / ✗ 已拒绝」：_choose 留的「要执行这个操作吗？ → 执行」已经说了（真机：一件事说两遍）
                    if approved:
                        # 重挂执行动效——确认框弹出前 stop_status 掐掉了 spinner，
                        # 管道类命令（如 pytest | tail）到结束前零输出、也没有
                        # ShellOutput 兜底，不重挂会呈现"卡死"假象。
                        view.status(_ToolExecStatus(
                            event.tool_name, event.arguments, self.PADDING, verbose=self.verbose,
                        ))

                elif isinstance(event, PlanApproval):
                    view.flush_text()
                    view.stop_status()
                    self._flush_pending_traces()
                    self._gap()
                    # 标题 + 缩进内容，不画框（cards.py）：满宽框在窗口拉窄时会被终端折碎
                    self.console.print(section(Markdown(event.plan_summary), title="执行计划"))
                    try:
                        # 「提修改建议（留在规划模式）」是输入项，放最后一项（输入行只能接在对话框最后一行后面）
                        picked = await self._choose("批准这个计划吗？", [
                            "批准执行",
                            "批准并自动接受编辑（敏感路径仍确认）",
                            "取消并退出规划模式",
                            "提修改建议（留在规划模式）",
                        ], input_last=True)
                        choice = None if picked is None else picked[0]
                        answer = {0: "1", 1: "2", 2: "4", None: "4"}.get(choice, "")    # Esc = 取消并退出规划模式
                        if choice == 3:
                            answer = picked[1].strip()
                            # 选了「提修改建议」又留空 → 视为取消，不把空串喂给模型
                        # 结果不再另打一行：「批准这个计划吗？ → 批准执行 / 提修改建议：……」已经说了（真机：说两遍）
                        if answer == "1":
                            event.future.set_result("approve")
                        elif answer == "2":
                            event.future.set_result("approve_auto_edits")
                        elif answer in ("4", ""):
                            event.future.set_result("cancel")
                            if answer == "":           # 只有这种问答留痕看不出来：选了提建议却没写
                                self.console.print("  [yellow]建议为空，计划已取消并退出规划模式[/yellow]")
                        else:
                            event.future.set_result(answer)
                    except (EOFError, KeyboardInterrupt):
                        event.future.set_result("cancel")
                        self.console.print("  [yellow]✗ 计划已取消并退出规划模式[/yellow]")
                    self._at_gap = False
                    self._last_block_was_tool = False

                elif isinstance(event, AgentDone):
                    view.flush_text()
                    view.stop_status()
                    self._flush_pending_traces()
                    # 正文内容已由 TextDelta 流式上屏（displayed=True）；错误/告警/
                    # 上限提示等从未上屏的终局消息在此补显——此前一律 pass，
                    # "LLM 调用失败"“空响应"等在 TUI 里无声无息（2026-07-17 事故）。
                    if event.content and not event.displayed:
                        self._gap()
                        # 纯 Text 组装：错误文本可能含异常原文的 [ ]，不能走 markup
                        self.console.print(Padding(
                            Text(safe_warning_display(event.content), style="yellow"), self.PADDING,
                        ))
                        self._at_gap = False
                        self._last_block_was_tool = False
            self._flush_pending_traces()
        finally:
            self._end_thinking_burst()
            self._flush_pending_traces()
            view.close()

        u = agent.token_usage
        delta = {k: u[k] - usage_before[k] for k in u}
        # 只在 /verbose 下打：状态行已有上下文占用，/usage 随时可查（Claude Code / Codex 都不按轮打，用户嫌输出太多）
        if self.verbose and delta["total_tokens"] > 0:
            self._gap()  # 统计行与正文之间同样恰好一个空行
            parts = [f"tokens: {delta['total_tokens']:,}"]
            prompt_detail = f"prompt {delta['prompt_tokens']:,}"
            if delta["prompt_cache_hit_tokens"] > 0:
                prompt_detail += f" (cache hit {delta['prompt_cache_hit_tokens']:,})"
            parts.append(prompt_detail)
            comp_detail = f"completion {delta['completion_tokens']:,}"
            if delta["reasoning_tokens"] > 0:
                comp_detail += f" (thinking {delta['reasoning_tokens']:,})"
            parts.append(comp_detail)
            if agent.cost_tracker:
                turn_cost = agent.cost_tracker.total_cost - cost_before
                if turn_cost > 0:
                    # 拿不到缓存字段时是上限（todo 34），用「≤」标出来
                    le = "≤" if agent.cost_tracker.is_upper_bound else ""
                    parts.append(f"cost: {le}{agent.cost_tracker.format_cost(turn_cost)}")
            self.console.print(Padding(
                Text.from_markup(f"[dim]{' | '.join(parts)}[/dim]"),
                self.PADDING,
            ))

        self.console.print()

    def _gap(self) -> None:
        """块间距统一收口：需要时补恰好一个空行，已在空行处则不动（幂等）。"""
        if not self._at_gap:
            self.console.print()
            self._at_gap = True

    def _end_thinking_burst(self) -> float:
        """闭合当前正在计时的思考段，把耗时累加进待冲刷静默思考秒数。"""
        if self._seg_thinking_start is None:
            return 0.0
        dt = max(0.0, time.monotonic() - self._seg_thinking_start)
        self._pending_thinking_secs += dt
        self._seg_thinking_start = None
        self.detail_store.finish_thinking(dt)
        return dt

    def _flush_pending_traces(self) -> None:
        """冲刷当前累积的静默思考耗时行（>= 1s 时打印 `○ 思考了 Ns`，亚秒微思考主屏免打扰、全文仍在 Ctrl+O）
        与连续只读探索归并摘要（幂等）。"""
        self._end_thinking_burst()
        if self._pending_thinking_has_content:
            secs = self._pending_thinking_secs
            self._pending_thinking_secs = 0.0
            self._pending_thinking_has_content = False
            if not self.verbose and secs >= 1.0:
                dur = _fmt_elapsed(max(1, round(secs)))
                if not self._last_block_was_tool:
                    self._gap()
                self.console.print(Padding(Text(f"○ 思考了 {dur}", style="dim"), self.PADDING))
                self._at_gap = False
                self._last_block_was_tool = True
        if self._pending_explore:
            items = list(self._pending_explore)
            self._pending_explore.clear()
            if not self._last_block_was_tool:
                self._gap()
            avail = max(30, self.console.width - self.PADDING[1] * 2)
            self.console.print(Padding(format_explore_group(items, max_width=avail), self.PADDING))
            self._at_gap = False
            self._last_block_was_tool = True

    def _flush_interrupted_tool(self) -> None:
        """用户中断回合时，先冲刷已完成但尚在缓冲的探索/思考留痕，再补打在途未完成工具块。"""
        self._flush_pending_traces()
        if not self._active_tool_name:
            return
        tool_name = self._active_tool_name
        self._active_tool_name = None
        placeholder = "[用户中断，该调用未执行完成]"
        tool_elapsed = (
            max(0.0, time.monotonic() - self._tool_started_at)
            if self._tool_started_at is not None else None
        )
        self._tool_started_at = None
        self.detail_store.finish_tool(tool_name, placeholder, elapsed_secs=tool_elapsed)
        if self.verbose:
            self._active_tool_args = {}
            self.console.print(Padding(
                Text.assemble((f"✗ {tool_name}", "yellow"), (f" {placeholder}", "yellow")),
                self.PADDING,
            ))
            self._at_gap = False
            self._last_block_was_tool = True
        else:
            self._print_tool_block(tool_name, placeholder)

    def _print_tool_block(self, tool_name: str, result: str) -> None:
        """`agy` 风格工具结果块：
        - 连续成功的只读探索工具先推入 _pending_explore 缓冲归并；
        - 其余成功工具单行展示（edit_file 保留亮色精简 diff，plan 保留进度行）；
        - 任何报错/中断工具先冲刷缓冲，再以红/黄 ✗ + 缩进 ⎿ 错因立即上屏。"""
        args = self._active_tool_args or {}
        self._active_tool_args = {}
        avail = max(30, self.console.width - self.PADDING[1] * 2)
        ok, header, sub_lines = format_compact_tool_block(tool_name, args, result or "", max_width=avail)
        if is_mergeable_explore(tool_name, args, result or "", ok):
            self._pending_explore.append((tool_name, args, result or ""))
            return
        self._flush_pending_traces()
        if not self._last_block_was_tool:
            self._gap()
        if tool_name == "plan" and ok:
            self.console.print(Padding(_plan_progress_line(args, result or ""), self.PADDING))
            self._at_gap = False
            self._last_block_was_tool = True
            return
        self.console.print(Padding(header, self.PADDING))
        for i, line in enumerate(sub_lines):
            # 前缀单独一列、只给它 dim（基础 dim 会叠加到 diff/错误文字上，把 #ffffff 压成灰——三轮发灰的真凶）；
            # 两列排版让长结果折行后对齐到 ⎿ 后面，不再回到最左边（真机）
            prefix = Text("  ⎿ " if i == 0 else "    ", style="dim")
            self.console.print(Padding(_hang(prefix, line), self.PADDING))
        self._at_gap = False
        self._last_block_was_tool = True

    # 确认框里非 command 参数的单值预览上限。command 永不截断（安全判断的全部依据）；
    # write_file 的 content 等长值给足预览即可——风险判断主要看路径，不需要整文件。
    CONFIRM_ARG_PREVIEW = 500

    def _confirm_args_display(self, args: dict) -> Text:
        """确认框参数展示：command 完整输出（自动换行），其余长值截 500 并标注总长。"""
        text = Text()
        for i, (k, v) in enumerate(args.items()):
            s = str(v)
            if k != "command" and len(s) > self.CONFIRM_ARG_PREVIEW:
                s = s[: self.CONFIRM_ARG_PREVIEW] + f"\n…（共 {len(str(v))} 字符，已截断预览）"
            if i:
                text.append("\n")
            text.append(f"{k}=", style="dim")
            text.append(s, style="bold" if k == "command" else "dim")
        return text

    def _tool_spinner(self, tool_name: str, arguments: dict) -> Spinner:
        """折叠模式的工具执行动效：整行按显示宽度压进单行。

        参数摘要是模型生成的自由文本——纯 Text 组装防 [ ] 被当标记解析，
        _fit_cells 防长参数/双宽字符撑到两行留残影（与思考行同一根因）。"""
        summary = arg_summary(tool_name, arguments)
        budget = self.console.width - self.PADDING[1] * 2 - 2  # 2 = spinner 字形 + 空格
        line = Text(_fit_cells(f"● {tool_name}({summary})", budget), style="dim")
        return Spinner("dots", text=line)

    def _brief_args(self, args: dict) -> str:
        parts = []
        for k, v in args.items():
            s = str(v)
            if len(s) > 40:
                s = s[:40] + "..."
            parts.append(f"{k}={s}")
        return ", ".join(parts)

    def _format_tool_result(self, tool_name: str, result: str) -> str:
        if not result:
            return ""
        if tool_name == "read_file":
            line_count = len(result.splitlines())
            return f"({line_count} 行)"
        if tool_name == "shell":
            lines = [l for l in result.strip().splitlines() if l.strip()]
            if lines:
                for line in reversed(lines):
                    stripped = line.strip().strip("=").strip("-").strip()
                    if any(kw in stripped for kw in ("passed", "failed", "error")):
                        if len(stripped) > 120:
                            stripped = stripped[:120] + "..."
                        return stripped
                last = lines[-1].strip()
                if last.startswith("[exit code:"):
                    last = lines[-2].strip() if len(lines) >= 2 else last
                if len(last) > 120:
                    last = last[:120] + "..."
                return last
        if len(result) > self.MAX_TOOL_RESULT_DISPLAY:
            return result[:self.MAX_TOOL_RESULT_DISPLAY] + "\n... (截断)"
        return result

    def _truncate(self, text: str, limit: int) -> str:
        if len(text) > limit:
            return text[:limit] + "..."
        return text
