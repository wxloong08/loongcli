"""工具调用的 TUI 展示摘要器（方案 A：● 工具行 + ⎿ 折叠结果）。

纯函数层，与渲染解耦便于测试。原则：
- 参数只留核心值（相对路径、pattern、命令），丢 k=v 键名与大段字符串倾倒；
- 结果统计化（grep→N 处 M 文件、read→N 行、edit→真 diff），原文倾倒只留给错误；
- edit_file 的 diff 由 args 里的 old_string/new_string 本地 difflib 计算，
  不改工具协议、不多喂 LLM 一个字。
"""
from __future__ import annotations

import difflib
import json
import re
from pathlib import Path

from rich.cells import cell_len
from rich.text import Text

from loongcli.tui.mdstream import safe_warning_display

# 展示上限
DIFF_MAX_LINES = 12
DIFF_ADD_STYLE = "#33ff33"   # 新增行：亮绿字，无底色
DIFF_DEL_STYLE = "#ff3333"   # 删除行：亮红字，无底色
ERROR_MAX_LINES = 5
DEFAULT_MAX_CHARS = 100
_ERROR_PREFIXES = ("错误：", "⚠", "未找到技能 ", "MCP tool error")
_NON_SHELL_ERROR_PREFIXES = ("Error:", "Error ", "Failed to ")
_INTERRUPTED_PREFIXES = (
    "[用户中断，该调用未执行完成]",
    "[上次会话异常中断，该工具调用未完成]",
)
_TASK_JSON_TOOLS = ("delegate", "batch_delegate", "task_status", "wait_tasks")
_WAIT_NON_SUCCESS_STATUSES = ("failed", "timeout", "not_found", "running (timeout)")
_TOP_STATUS_FALLBACK_RE = re.compile(r'"status"\s*:\s*"(failed|timeout)"')
_BATCH_ZERO_COMPLETED_RE = re.compile(r'"completed"\s*:\s*0\b')
_BATCH_NONZERO_FAILED_RE = re.compile(r'"failed"\s*:\s*[1-9]\d*')
_BATCH_NONZERO_TIMEOUT_RE = re.compile(r'"timed_out"\s*:\s*[1-9]\d*')
_WAIT_SUCCESS_OR_LIVE_RE = re.compile(r'"status"\s*:\s*"(?:completed|running)"')
_WAIT_FAIL_KIND_RE = re.compile(r'"status"\s*:\s*"(?:failed|not_found)"')
_WAIT_TIMEOUT_KIND_RE = re.compile(r'"status"\s*:\s*"(?:timeout|running \(timeout\))"')

# grep 输出行型：rel:line: content（rel 可能带 Windows 盘符，用 :数字: 锚定）
_GREP_LINE_RE = re.compile(r"^(.+?):(\d+): ")


def relpath(path: str) -> str:
    """cwd 内的路径相对化展示，库外原样返回。"""
    try:
        return str(Path(path).resolve().relative_to(Path.cwd().resolve()))
    except (ValueError, OSError):
        return path


def _clip(s: str, limit: int) -> str:
    # 先压成一行：带换行的参数（heredoc 命令、多行 pattern）原样进摘要，● 工具行会断成好几行——
    # 执行中转圈行忽高忽低，输入框跟着跳（真机：执行工具时 ❯ 闪）
    s = safe_warning_display(" ".join(s.split()))
    # 按显示宽度截：中文占两列，按字数截 60 个字最多 120 列，● 工具行照样折成两行（真机）
    if cell_len(s) <= limit:
        return s
    out, used = [], 0
    for ch in s:
        w = cell_len(ch)
        if used + w > limit:
            break
        out.append(ch)
        used += w
    return "".join(out) + "…"


def arg_summary(tool_name: str, args: dict) -> str:
    """工具参数的一行摘要：只留核心值。"""
    if tool_name in ("read_file", "write_file", "edit_file"):
        path = relpath(str(args.get("path", "")))
        if tool_name == "read_file" and (args.get("offset") or args.get("limit")):
            start = int(args.get("offset") or 1)
            limit = args.get("limit")
            span = f":{start}-{start + int(limit) - 1}" if limit else f":{start}-"
            return f"{path}{span}"
        return path
    if tool_name == "grep":
        pattern = _clip(str(args.get("pattern", "")), 40)
        path = relpath(str(args.get("path", ""))) if args.get("path") else ""
        return f"{pattern}, {path}" if path else pattern
    if tool_name == "glob":
        return _clip(str(args.get("pattern", "")), 60)
    if tool_name == "shell":
        return _clip(str(args.get("command", "")), 60)
    # 未知 / MCP 工具：值序列，各截 40，丢键名
    return ", ".join(_clip(str(v), 40) for v in args.values() if v is not None)


def is_interrupted_result(result: str) -> bool:
    return isinstance(result, str) and result.lstrip().startswith(_INTERRUPTED_PREFIXES)


def _truncated_task_failure_kind(tool_name: str, text: str) -> str | None:
    if tool_name == "wait_tasks":
        if _WAIT_SUCCESS_OR_LIVE_RE.search(text):
            return None
        if _WAIT_FAIL_KIND_RE.search(text):
            return "failed"
        if _WAIT_TIMEOUT_KIND_RE.search(text):
            return "timeout"
        return None

    top_head = re.split(r'"results?"\s*:', text[:600], maxsplit=1)[0][:400]
    m = _TOP_STATUS_FALLBACK_RE.search(top_head)
    if m:
        return m.group(1)
    if tool_name == "batch_delegate" and _BATCH_ZERO_COMPLETED_RE.search(top_head):
        if _BATCH_NONZERO_FAILED_RE.search(top_head):
            return "failed"
        if _BATCH_NONZERO_TIMEOUT_RE.search(top_head):
            return "timeout"
    return None


def _delegate_display(tool_name: str, result: str) -> tuple[bool, list[Text]] | None:
    """解析 delegate / batch_delegate / task_status / wait_tasks JSON 返回：与 agent.py 遥测及 Web UI 口径对齐。"""
    t = result.lstrip()
    if tool_name not in _TASK_JSON_TOOLS or not t.startswith("{"):
        return None
    try:
        data = json.loads(t)
    except (json.JSONDecodeError, TypeError):
        kind = _truncated_task_failure_kind(tool_name, t)
        if not kind:
            return None
        label = "失败" if kind == "failed" else "已超时"
        return False, [Text(f"{label}：{_clip(t, DEFAULT_MAX_CHARS)}", style="red")]
    if not isinstance(data, dict):
        return None
    if tool_name in ("delegate", "task_status"):
        status = data.get("status")
        if status in ("failed", "timeout"):
            label = "失败" if status == "failed" else "已超时"
            detail = str(data.get("message") or data.get("result") or "").strip()
            first = detail.splitlines()[0].strip() if detail else ""
            text = f"{label}：{first}" if first and not first.startswith(label) else (first or label)
            return False, [Text(_clip(text, 120), style="red")]
        if status == "completed":
            detail = str(data.get("result") or "").strip()
            first = detail.splitlines()[0].strip() if detail else "已完成"
            text = _clip(first, DEFAULT_MAX_CHARS)
            if "\n" in detail and not text.endswith("…"):
                text += " …"
            return True, [Text(text, style="dim")]
        if isinstance(status, str) and status:
            return True, [Text(f"状态：{status}", style="dim")]
    if tool_name == "batch_delegate" and isinstance(data.get("completed"), int):
        completed = data.get("completed") or 0
        failed = data.get("failed") or 0
        timed_out = data.get("timed_out") or 0
        total = completed + failed + timed_out
        notes: list[str] = []
        if failed:
            notes.append(f"{failed} 失败")
        if timed_out:
            notes.append(f"{timed_out} 超时")
        suffix = f"（{'，'.join(notes)}）" if notes else ""
        summary = f"{completed}/{total} 完成{suffix}"
        if completed == 0 and (failed > 0 or timed_out > 0):
            return False, [Text(summary, style="red")]
        return True, [Text(summary, style="dim")]
    if tool_name == "wait_tasks" and isinstance(data.get("results"), list):
        entries = [e for e in data["results"] if isinstance(e, dict)]
        if entries:
            total = len(entries)
            completed = sum(1 for e in entries if e.get("status") == "completed")
            failed = sum(1 for e in entries if e.get("status") in ("failed", "not_found"))
            timed_out = sum(1 for e in entries if e.get("status") in ("timeout", "running (timeout)"))
            notes = []
            if failed:
                notes.append(f"{failed} 失败")
            if timed_out:
                notes.append(f"{timed_out} 超时")
            suffix = f"（{'，'.join(notes)}）" if notes else ""
            summary = f"{completed}/{total} 完成{suffix}"
            if all(e.get("status") in _WAIT_NON_SUCCESS_STATUSES for e in entries):
                return False, [Text(summary, style="red")]
            return True, [Text(summary, style="dim")]
    return None


def _is_error(result: str, tool_name: str = "") -> bool:
    t = result.lstrip()
    if t.startswith(_ERROR_PREFIXES):
        return True
    if tool_name != "shell" and t.startswith(_NON_SHELL_ERROR_PREFIXES):
        return True
    del_res = _delegate_display(tool_name, result)
    if del_res is not None and not del_res[0]:
        return True
    return False


def _error_lines(result: str) -> list[Text]:
    lines = [l for l in result.splitlines() if l.strip()][:ERROR_MAX_LINES]
    return [Text(safe_warning_display(l), style="red") for l in lines]


def _edit_diff_lines(args: dict) -> list[Text]:
    """old_string → new_string 的 unified diff（去头），+ 绿 - 红上下文暗。"""
    old = str(args.get("old_string", "")).splitlines()
    new = str(args.get("new_string", "")).splitlines()
    raw = [
        l for l in difflib.unified_diff(old, new, lineterm="", n=1)
        if not l.startswith(("---", "+++", "@@"))
    ]
    out: list[Text] = []
    for l in raw[:DIFF_MAX_LINES]:
        # 增删行只用字色、不铺底色（2026-11-20 用户从 4 种方案里选了这种：此前加粗白字 + 饱和底色太冲）。
        # 显式十六进制：调色板名（green/red/bright_*）经终端主题映射后亮度不可控（真机反馈两轮都发灰）；
        # 用接近纯色的亮红/亮绿——纯 #00ff00 在深色背景上发荧光刺眼。
        disp = safe_warning_display(l)
        if l.startswith("+"):
            out.append(Text(disp, style=DIFF_ADD_STYLE))
        elif l.startswith("-"):
            out.append(Text(disp, style=DIFF_DEL_STYLE))
        else:
            out.append(Text(disp, style="dim"))
    if len(raw) > DIFF_MAX_LINES:
        out.append(Text(f"… 还有 {len(raw) - DIFF_MAX_LINES} 行", style="dim"))
    return out


SHELL_HEAD_LINES = 3
_SHELL_EXIT_HEADER_RE = re.compile(r"^\[exit code: (-?\d+)\b")
# 本地轻量测试命令正则（刻意不 import 休眠模块 verify_loop.py）：仅在跑测试命令时才对测试统计行标红，
# 防止普通日志含 "2 errors" 被误标红叉。
_LOCAL_TEST_CMD_RE = re.compile(
    r"\b(?:pytest|py\.test|unittest|nosetests|tox|nox|cargo\s+test|go\s+test|"
    r"npm\s+(?:run\s+)?test|pnpm\s+(?:run\s+)?test|yarn\s+(?:run\s+)?test|bun\s+test|"
    r"vitest|jest|mocha|ctest)\b",
    re.IGNORECASE,
)
_TEST_SUMMARY = re.compile(r"\b\d+\s+(?:passed|failed|errors?)\b", re.IGNORECASE)
_TEST_FAILURE_RE = re.compile(r"\b[1-9]\d*\s+(?:failed|errors?)\b", re.IGNORECASE)


def _shell_lines(result: str, command: str = "") -> tuple[bool, list[Text]]:
    """shell 结果的 ⎿ 块：退出码仅认首行 `[exit code: N]`；测试命令才启用测试统计行标红。"""
    lines = [l.rstrip() for l in result.strip().splitlines() if l.strip()]
    exit_line = ""
    body = lines
    if lines:
        first_stripped = lines[0].strip()
        m_exit = _SHELL_EXIT_HEADER_RE.match(first_stripped)
        if m_exit:
            body = lines[1:]
            if m_exit.group(1) != "0":
                exit_line = first_stripped

    is_test_cmd = bool(command and _LOCAL_TEST_CMD_RE.search(command))
    out: list[Text] = []
    summary = ""
    summary_failed = False
    if is_test_cmd:
        summary = next((l for l in reversed(body) if _TEST_SUMMARY.search(l)), "")
        summary_failed = bool(summary and _TEST_FAILURE_RE.search(summary))
    elif not command:
        # 兼容未传 command 的纯摘要提取单测（仅限纯通过统计行，不对无命令上下文的 errors 标红）
        cand = next((l for l in reversed(body) if _TEST_SUMMARY.search(l)), "")
        if cand and not _TEST_FAILURE_RE.search(cand):
            summary = cand

    if summary:
        out.append(Text(
            _clip(summary.strip().strip("=").strip("-").strip(), 120),
            style="red" if summary_failed else "dim",
        ))
    else:
        out += [Text(_clip(l.strip(), 120), style="dim") for l in body[:SHELL_HEAD_LINES]]
        if len(body) > SHELL_HEAD_LINES:
            out.append(Text(f"… +{len(body) - SHELL_HEAD_LINES} 行", style="dim"))
    if exit_line:
        out.append(Text(_clip(exit_line, 120), style="red"))
    return (not exit_line and not summary_failed), out


def result_lines(tool_name: str, args: dict, result: str) -> tuple[bool, list[Text]]:
    """工具结果 → (是否成功, ⎿ 块展示行)。"""
    if not result:
        return True, []
    if is_interrupted_result(result):
        return False, [Text(safe_warning_display(result.strip()), style="yellow")]
    del_res = _delegate_display(tool_name, result)
    if del_res is not None:
        return del_res
    if _is_error(result, tool_name):
        return False, _error_lines(result)

    if tool_name == "read_file":
        first = result.splitlines()[0] if result.splitlines() else ""
        # 短占位文本（如图片提示）原样透传——必须限单行，否则 read_file 带
        # [第 a-b 行] 范围头的多行结果会整段漏进折叠块（真机：正文顶格泄露）
        if result.startswith("[") and "\n" not in result and len(result) <= DEFAULT_MAX_CHARS:
            return True, [Text(safe_warning_display(result), style="dim")]
        # 带范围头的读取直接用范围头当摘要（比行数统计更准，不把头行算进行数）
        if first.startswith("[第") or first.startswith("[编码"):
            return True, [Text(_clip(first, DEFAULT_MAX_CHARS), style="dim")]
        return True, [Text(f"{len(result.splitlines())} 行", style="dim")]

    if tool_name == "glob":
        if result.startswith("未找到"):
            return True, [Text(safe_warning_display(result.splitlines()[0]), style="dim")]
        return True, [Text(f"{len(result.splitlines())} 个文件", style="dim")]

    if tool_name == "grep":
        lines_ = result.splitlines()
        files: set[str] = set()
        hits = 0
        for line in lines_:
            m = _GREP_LINE_RE.match(line)
            if m:
                hits += 1
                files.add(m.group(1))
        if hits:
            return True, [Text(f"{hits} 处匹配 · {len(files)} 个文件", style="dim")]
        # "未找到"行可能在 [搜索根: …] 头之后，不一定是首行
        nf = next((l for l in lines_ if l.startswith("未找到")), None)
        if nf:
            return True, [Text(_clip(nf, DEFAULT_MAX_CHARS), style="dim")]
        return True, [Text(_clip(lines_[0], DEFAULT_MAX_CHARS), style="dim")]

    if tool_name == "edit_file":
        lines: list[Text] = []
        m = re.search(r"（(fuzzy \d+%)", result)
        if m:
            lines.append(Text(m.group(1), style="yellow"))
        lines.extend(_edit_diff_lines(args))
        return True, lines

    if tool_name == "write_file":
        n = len(str(args.get("content", "")).splitlines())
        return True, [Text(f"写入 {n} 行", style="dim")]

    if tool_name == "shell":
        cmd_str = str(args.get("command", "")) if isinstance(args, dict) else ""
        return _shell_lines(result, cmd_str)

    # 默认 / MCP 工具：首行截断
    first = result.splitlines()[0].strip() if result.strip() else ""
    text = _clip(first, DEFAULT_MAX_CHARS)
    if "\n" in result.strip() and not text.endswith("…"):
        text += " …"
    return True, [Text(text, style="dim")]


# ── agy 风格主界面极简降噪与连续只读探索归并 ──────────────────────────

EXPLORE_TOOLS = frozenset({"read_file", "glob", "grep", "recall", "search_history"})
_SEARCH_TOOLS = frozenset({"glob", "grep", "search_history"})
_INLINE_SUMMARY_MAX = 48


def is_mergeable_explore(tool_name: str, args: dict, result: str, ok: bool) -> bool:
    """判断该调用是否可并入连续只读探索组（报错/中断与读图多模态占位绝不归并）。"""
    if not ok or tool_name not in EXPLORE_TOOLS:
        return False
    if tool_name == "read_file" and isinstance(result, str):
        stripped = result.strip()
        if stripped.startswith("[") and "\n" not in stripped and len(stripped) <= DEFAULT_MAX_CHARS:
            return False
    return True


def inline_result_summary(tool_name: str, args: dict, result: str) -> str:
    """成功工具的单行内联尾巴（拼在 `● tool(arg) · <tail>` 后，0 行 ⎿ 正文倾倒）。"""
    if not result or not result.strip():
        if tool_name == "write_file":
            n = len(str(args.get("content", "")).splitlines())
            return f"写入 {n} 行"
        return ""

    del_res = _delegate_display(tool_name, result)
    if del_res is not None and del_res[0] and del_res[1]:
        return _clip(del_res[1][0].plain, _INLINE_SUMMARY_MAX)

    if tool_name == "read_file":
        lines = result.splitlines()
        first = lines[0].strip() if lines else ""
        if result.startswith("[") and "\n" not in result and len(result) <= DEFAULT_MAX_CHARS:
            return _clip(result.strip(), _INLINE_SUMMARY_MAX)
        if first.startswith("[第") or first.startswith("[编码"):
            return _clip(first.strip("[]"), _INLINE_SUMMARY_MAX)
        return f"{len(lines)} 行"

    if tool_name == "write_file":
        n = len(str(args.get("content", "")).splitlines())
        return f"写入 {n} 行"

    if tool_name == "glob":
        if result.startswith("未找到"):
            return _clip(result.splitlines()[0], _INLINE_SUMMARY_MAX)
        return f"{len(result.splitlines())} 个文件"

    if tool_name == "grep":
        lines_ = result.splitlines()
        files: set[str] = set()
        hits = 0
        for line in lines_:
            m = _GREP_LINE_RE.match(line)
            if m:
                hits += 1
                files.add(m.group(1))
        if hits:
            return f"{hits} 处匹配 · {len(files)} 个文件"
        nf = next((l for l in lines_ if l.startswith("未找到")), None)
        return _clip(nf or lines_[0], _INLINE_SUMMARY_MAX)

    if tool_name == "shell":
        raw_lines = [l.rstrip() for l in result.strip().splitlines() if l.strip()]
        body = raw_lines
        if raw_lines and _SHELL_EXIT_HEADER_RE.match(raw_lines[0].strip()):
            body = raw_lines[1:]
        if not body:
            return ""
        cmd_str = str(args.get("command", "")) if isinstance(args, dict) else ""
        is_test_cmd = bool(cmd_str and _LOCAL_TEST_CMD_RE.search(cmd_str))
        if is_test_cmd:
            summary = next((l for l in reversed(body) if _TEST_SUMMARY.search(l)), "")
            if summary:
                return _clip(summary.strip().strip("=").strip("-").strip(), 60)
        cand = next((l for l in reversed(body) if _TEST_SUMMARY.search(l) and not _TEST_FAILURE_RE.search(l)), "")
        if cand:
            return _clip(cand.strip().strip("=").strip("-").strip(), 60)
        if len(body) == 1:
            only = body[0].strip()
            if cell_len(safe_warning_display(only)) <= _INLINE_SUMMARY_MAX:
                return _clip(only, _INLINE_SUMMARY_MAX)
        return f"{len(body)} 行输出"

    first = result.strip().splitlines()[0].strip()
    return _clip(first, _INLINE_SUMMARY_MAX)


def format_compact_tool_block(
    tool_name: str, args: dict, result: str, *, max_width: int = 120,
) -> tuple[bool, Text, list[Text]]:
    """主界面工具块构造：返回 (ok, 首行 header, 次行 ⎿ 列表)。

    降噪规则：
    - 报错 / 中断（ok=False）：红/黄 `✗ tool(arg)` + 缩进 `⎿` 错因行（绝不折叠隐藏）；
    - edit_file 成功：`● edit_file(path)` + 亮绿/亮红精简 `⎿` diff 行；
    - 其余成功工具：一律单行 `● tool(arg) · <简短统计>`，次行列表为空（完整输出按 Ctrl+O 查看）。
    """
    ok, sub_lines = result_lines(tool_name, args, result or "")
    if ok:
        icon, style = "●", "green"
    elif is_interrupted_result(result or ""):
        icon, style = "✗", "yellow"
    else:
        icon, style = "✗", "red"

    arg_str = arg_summary(tool_name, args)
    if not ok or tool_name == "edit_file":
        header = Text.assemble(
            (f"{icon} ", style), (tool_name, "bold"),
            ("(", "dim"), (arg_str, "dim"), (")", "dim"),
        )
        return ok, header, sub_lines

    tail = inline_result_summary(tool_name, args, result or "")
    # 按终端可用宽度优先保住工具名与尾部统计，压缩过长的参数摘要以保证恒为单行
    base_used = 2 + cell_len(tool_name) + 2 + (3 + cell_len(tail) if tail else 0)
    arg_budget = max(12, max_width - base_used)
    fitted_arg = _clip(arg_str, arg_budget)
    parts: list[tuple[str, str]] = [
        (f"{icon} ", style), (tool_name, "bold"),
        ("(", "dim"), (fitted_arg, "dim"), (")", "dim"),
    ]
    if tail:
        parts.append((f" · {tail}", "dim"))
    return True, Text.assemble(*parts), []


def _unique_ordered(seq: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in seq:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def explore_progress_prefix(items: list[tuple[str, dict, str]]) -> str:
    """运行期动态状态前缀：体现当前已累积的只读探索进度。"""
    if not items:
        return ""
    names = {t for t, _, _ in items}
    if names == {"read_file"}:
        files = _unique_ordered([relpath(str(a.get("path", ""))) for _, a, _ in items])
        n = len(files) or len(items)
        return f"已读取 {n} 个文件 · "
    return f"已探索 {len(items)} 步 · "


def format_explore_group(items: list[tuple[str, dict, str]], *, max_width: int = 120) -> Text:
    """将连续 >=2 个成功的只读探索调用合成为一行 `agy` 风格紧凑摘要。"""
    if len(items) == 1:
        t, a, r = items[0]
        _, header, _ = format_compact_tool_block(t, a, r, max_width=max_width)
        return header

    names = [t for t, _, _ in items]
    name_set = set(names)

    if name_set == {"read_file"}:
        raw_paths = [relpath(str(a.get("path", ""))) for _, a, _ in items]
        uniq = _unique_ordered(raw_paths)
        file_count = len(uniq) or len(items)
        seg_note = f" · {len(items)} 段" if len(items) > file_count else ""
        shown = uniq[:3]
        more = f", +{file_count - 3}" if file_count > 3 else ""
        detail = ", ".join(shown) + more
        title = f"已读取 {file_count} 个文件{seg_note}"
    elif name_set <= _SEARCH_TOOLS:
        queries = [arg_summary(t, a) for t, a, _ in items]
        shown = [_clip(q, 24) for q in queries[:3] if q]
        more = f", +{len(items) - 3}" if len(items) > 3 else ""
        detail = ", ".join(shown) + more
        title = f"已搜索 {len(items)} 次"
    else:
        read_files = _unique_ordered([relpath(str(a.get("path", ""))) for t, a, _ in items if t == "read_file"])
        n_read_calls = sum(1 for t in names if t == "read_file")
        n_search = sum(1 for t in names if t in _SEARCH_TOOLS)
        n_recall = sum(1 for t in names if t == "recall")
        parts: list[str] = []
        if n_read_calls:
            parts.append(f"读取 {len(read_files) or n_read_calls} 个文件")
        if n_search:
            parts.append(f"搜索 {n_search} 次")
        if n_recall:
            parts.append(f"召回记忆 {n_recall} 次")
        detail = " · ".join(parts)
        title = f"已探索 {len(items)} 步"

    base_used = 2 + cell_len(title) + (3 if detail else 0)
    detail_budget = max(10, max_width - base_used)
    fitted_detail = _clip(detail, detail_budget) if detail else ""
    out = Text.assemble(("● ", "green"), (title, "bold"))
    if fitted_detail:
        out.append(f" ({fitted_detail})", style="dim")
    return out
