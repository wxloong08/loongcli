"""Ctrl+O 全屏只读详情视图（纯状态机 + ANSI 行渲染器，零 prompt_toolkit 依赖）。

职责：
1. DetailStore：记录每轮用户提问、完整思考过程（含耗时）与每个工具调用的完整参数及原始输出；
   支持实时流式写入（运行中按 Ctrl+O 也能看到在途思考/命令输出），并支持 --continue / --resume
   启动时从 agent.messages（_reasoning + tool_calls + tool 结果）自动回填历史轮次。
2. DetailViewer：分页滚动、按步骤跳转（[ / ]）、关键词过滤高亮（/）、本轮/全会话切换（a），
   输出严格限宽（<= width - 1 列）的固定行数 ANSI 帧，由单实例 InputBar 在终端备选屏幕缓冲中渲染。
"""
from __future__ import annotations

import difflib
import json
import re
import unicodedata
from dataclasses import dataclass, field

from rich.cells import cell_len

from loongcli.core.agent import _is_tool_error_result
from loongcli.core.messages import is_injected, is_real_user, message_text, strip_memory_reminder
from loongcli.tui.mdstream import safe_warning_display
from loongcli.tui.tool_display import arg_summary, is_interrupted_result

MAX_ITEM_BODY_LINES = 500
MAX_ARG_VALUE_CHARS = 2000
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def _fmt_secs(secs: float | None) -> str:
    if secs is None:
        return ""
    if secs < 1.0:
        return "<1s"
    s = int(round(secs))
    return f"{s}s" if s < 60 else f"{s // 60}m{s % 60:02d}s"


def _clean_line(s: str) -> str:
    """规范化单行文本：确保 cell_len 与终端实际渲染列宽一致（防 VS16/ZWJ/Tab/控制字符撑破行宽）。"""
    s = safe_warning_display(s.replace("\r", ""))
    out: list[str] = []
    for ch in s:
        o = ord(ch)
        if ch == "\t":
            out.append("    ")
        elif 0xFE00 <= o <= 0xFE0F or 0xE0100 <= o <= 0xE01EF:
            continue
        elif unicodedata.category(ch) in ("Cc", "Cf"):
            continue
        else:
            out.append(ch)
    return "".join(out)


def _wrap_plain(text: str, budget: int) -> list[str]:
    """按显示宽度（cell）折行，确保返回每行 cell_len <= budget。"""
    budget = max(8, budget)
    cleaned = _clean_line(text)
    if not cleaned:
        return [""]
    if cell_len(cleaned) <= budget:
        return [cleaned]
    lines: list[str] = []
    cur: list[str] = []
    used = 0
    for ch in cleaned:
        w = max(1, cell_len(ch))
        if used + w > budget and cur:
            lines.append("".join(cur))
            cur = [ch]
            used = w
        else:
            cur.append(ch)
            used += w
    if cur:
        lines.append("".join(cur))
    return lines or [""]


def _clip_plain(text: str, budget: int) -> str:
    if budget <= 0:
        return ""
    cleaned = _clean_line(text)
    if cell_len(cleaned) <= budget:
        return cleaned
    if budget <= 1:
        return "…"
    limit = budget - 1
    out: list[str] = []
    used = 0
    for ch in cleaned:
        w = max(1, cell_len(ch))
        if used + w > limit:
            break
        out.append(ch)
        used += w
    return "".join(out) + "…"


def _highlight_query(plain: str, query: str, base_sgr: str = "") -> str:
    """在已限宽纯文本行上对不区分大小写的搜索词加亮（反色黄），不改变显示列宽。"""
    reset = "\x1b[0m"
    prefix = f"\x1b[{base_sgr}m" if base_sgr else ""
    if not query:
        return f"{prefix}{plain}{reset}" if base_sgr else plain
    pattern = re.compile(re.escape(query), re.IGNORECASE)
    parts: list[str] = []
    pos = 0
    for m in pattern.finditer(plain):
        if m.start() > pos:
            seg = plain[pos:m.start()]
            parts.append(f"{prefix}{seg}{reset}" if base_sgr else seg)
        parts.append(f"\x1b[7;33m{plain[m.start():m.end()]}{reset}")
        pos = m.end()
    if pos < len(plain):
        tail = plain[pos:]
        parts.append(f"{prefix}{tail}{reset}" if base_sgr else tail)
    if not parts:
        return f"{prefix}{plain}{reset}" if base_sgr else plain
    return "".join(parts)


@dataclass
class DetailItem:
    kind: str                           # "thinking" | "tool"
    title: str
    tool_name: str = ""
    arguments: dict = field(default_factory=dict)
    body: str = ""
    status: str = "ok"                  # "running" | "ok" | "error" | "interrupted"
    elapsed_secs: float | None = None
    live_lines: list[str] = field(default_factory=list)


@dataclass
class TurnDetail:
    turn_index: int
    user_prompt: str
    items: list[DetailItem] = field(default_factory=list)


class DetailStore:
    """按轮次存储思考与工具调用完整记录，供 Ctrl+O 随时查阅。"""

    def __init__(self) -> None:
        self.turns: list[TurnDetail] = []
        self._active_thinking: DetailItem | None = None
        self._active_tool: DetailItem | None = None
        self.version: int = 0

    def _bump(self) -> None:
        self.version += 1

    def clear(self) -> None:
        self.turns.clear()
        self._active_thinking = None
        self._active_tool = None
        self._bump()

    def _ensure_turn(self, prompt: str = "") -> TurnDetail:
        if not self.turns:
            self.turns.append(TurnDetail(turn_index=1, user_prompt=prompt or "(当前回合)"))
        return self.turns[-1]

    def start_turn(self, user_prompt: str) -> TurnDetail:
        self._active_thinking = None
        self._active_tool = None
        one_line = " ".join((user_prompt or "").split())
        turn = TurnDetail(turn_index=len(self.turns) + 1, user_prompt=one_line)
        self.turns.append(turn)
        self._bump()
        return turn

    def append_thinking(self, delta: str) -> None:
        if not delta:
            return
        turn = self._ensure_turn()
        if self._active_thinking is None:
            item = DetailItem(kind="thinking", title="思考过程", body=delta, status="running")
            turn.items.append(item)
            self._active_thinking = item
        else:
            self._active_thinking.body += delta
        self._bump()

    def finish_thinking(self, elapsed_secs: float | None = None) -> None:
        if self._active_thinking is not None:
            self._active_thinking.status = "ok"
            if elapsed_secs is not None:
                self._active_thinking.elapsed_secs = elapsed_secs
            self._active_thinking = None
            self._bump()

    def start_tool(self, tool_name: str, arguments: dict | None = None) -> DetailItem:
        self.finish_thinking()
        args = dict(arguments or {})
        turn = self._ensure_turn()
        summary = arg_summary(tool_name, args)
        title = f"{tool_name}({summary})" if summary else tool_name
        item = DetailItem(
            kind="tool",
            title=title,
            tool_name=tool_name,
            arguments=args,
            status="running",
        )
        turn.items.append(item)
        self._active_tool = item
        self._bump()
        return item

    def append_live_output(self, line: str) -> None:
        if self._active_tool is not None and line:
            self._active_tool.live_lines.append(line)
            if len(self._active_tool.live_lines) > 200:
                self._active_tool.live_lines = self._active_tool.live_lines[-200:]
            self._bump()

    def finish_tool(
        self,
        tool_name: str,
        result: str,
        *,
        elapsed_secs: float | None = None,
    ) -> None:
        raw = result if isinstance(result, str) else str(result or "")
        interrupted = is_interrupted_result(raw)
        is_err = (not interrupted) and _is_tool_error_result(tool_name, raw, False)
        status = "interrupted" if interrupted else ("error" if is_err else "ok")
        item = self._active_tool
        if item is None or item.tool_name != tool_name:
            item = self.start_tool(tool_name, {})
        item.body = raw
        item.status = status
        item.live_lines.clear()
        if elapsed_secs is not None:
            item.elapsed_secs = elapsed_secs
        self._active_tool = None
        self._bump()

    def load_from_messages(self, messages: list[dict]) -> None:
        """从持久化会话消息（--continue / --resume）回填历史轮次的 _reasoning 与工具调用详情。"""
        self.clear()
        if not messages:
            return
        tool_results: dict[str, str] = {}
        for m in messages:
            if isinstance(m, dict) and m.get("role") == "tool" and m.get("tool_call_id"):
                c = m.get("content")
                tool_results[str(m["tool_call_id"])] = message_text(m) if isinstance(c, list) else str(c or "")

        cur_turn: TurnDetail | None = None
        for m in messages:
            if not isinstance(m, dict):
                continue
            role = m.get("role", "")
            if role in ("system", "tool") or is_injected(m):
                continue
            if role == "user" and is_real_user(m):
                prompt = strip_memory_reminder(message_text(m)).strip()
                cur_turn = self.start_turn(prompt)
            elif role == "assistant":
                reasoning = m.get("_reasoning")
                tcs = m.get("tool_calls") or []
                if not reasoning and not tcs:
                    continue
                if cur_turn is None:
                    cur_turn = self.start_turn("(恢复的历史回合)")
                if isinstance(reasoning, str) and reasoning.strip():
                    cur_turn.items.append(DetailItem(
                        kind="thinking",
                        title="思考过程",
                        body=reasoning,
                        status="ok",
                    ))
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") or {}
                    tname = str(fn.get("name") or "tool")
                    raw_args = fn.get("arguments") or "{}"
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                        if not isinstance(parsed_args, dict):
                            parsed_args = {"raw": str(raw_args)}
                    except Exception:
                        parsed_args = {"raw": str(raw_args)}
                    tid = str(tc.get("id") or "")
                    res_text = tool_results.get(tid, "")
                    summary = arg_summary(tname, parsed_args)
                    title = f"{tname}({summary})" if summary else tname
                    interrupted = is_interrupted_result(res_text)
                    is_err = (not interrupted) and _is_tool_error_result(tname, res_text, False)
                    status = "interrupted" if interrupted else ("error" if is_err else "ok")
                    cur_turn.items.append(DetailItem(
                        kind="tool",
                        title=title,
                        tool_name=tname,
                        arguments=parsed_args,
                        body=res_text,
                        status=status,
                    ))
        self._bump()


def _format_item_lines(
    step_no: int,
    item: DetailItem,
    body_width: int,
    query: str,
) -> tuple[str, list[tuple[str, str]]]:
    """生成单个步骤的 (ANSI 标题行, [(纯文本行, SGR 样式码), ...])。"""
    dur = _fmt_secs(item.elapsed_secs)
    if item.kind == "thinking":
        state_note = "思考中…" if item.status == "running" else (dur or f"{len(item.body)} 字")
        plain_hdr = _clip_plain(f"  [{step_no}] ○ 思考过程 ({state_note})", body_width)
        hdr_ansi = _highlight_query(plain_hdr, query, "1;36")
        raw_lines = item.body.splitlines() or ["(空)"]
        styled_body: list[tuple[str, str]] = []
        for ln in raw_lines[:MAX_ITEM_BODY_LINES]:
            for wln in _wrap_plain(ln, body_width - 6):
                styled_body.append(("      " + wln, "2"))
        if len(raw_lines) > MAX_ITEM_BODY_LINES:
            styled_body.append((f"      … 其余 {len(raw_lines) - MAX_ITEM_BODY_LINES} 行已省略", "2"))
        return hdr_ansi, styled_body

    # tool 步骤
    if item.status == "running":
        icon, hdr_sgr = "⠋", "1;36"
    elif item.status == "ok":
        icon, hdr_sgr = "●", "1;32"
    elif item.status == "interrupted":
        icon, hdr_sgr = "✗", "1;33"
    else:
        icon, hdr_sgr = "✗", "1;31"
    dur_suffix = f" · {dur}" if dur else (" · 执行中…" if item.status == "running" else "")
    plain_hdr = _clip_plain(f"  [{step_no}] {icon} {item.title}{dur_suffix}", body_width)
    hdr_ansi = _highlight_query(plain_hdr, query, hdr_sgr)

    styled_body = []
    # 展示关键未截断参数（如完整 shell 命令或文件路径；edit_file 单独画 unified diff）
    if item.tool_name == "shell" and item.arguments.get("command"):
        cmd_full = str(item.arguments["command"])
        for i, wln in enumerate(_wrap_plain(cmd_full, body_width - 8)):
            prefix = "      $ " if i == 0 else "        "
            styled_body.append((prefix + wln, "1"))
    elif item.tool_name == "edit_file":
        path_val = str(item.arguments.get("path", ""))
        if path_val:
            styled_body.append(("      文件: " + _clip_plain(path_val, body_width - 12), "2"))
        old_s = str(item.arguments.get("old_string", "")).splitlines()
        new_s = str(item.arguments.get("new_string", "")).splitlines()
        diff_raw = [
            l for l in difflib.unified_diff(old_s, new_s, lineterm="", n=2)
            if not l.startswith(("---", "+++"))
        ]
        for dl in diff_raw[:MAX_ITEM_BODY_LINES]:
            sgr = "92" if dl.startswith("+") else ("91" if dl.startswith("-") else "2")
            for wln in _wrap_plain(dl, body_width - 6):
                styled_body.append(("      " + wln, sgr))
        if len(diff_raw) > MAX_ITEM_BODY_LINES:
            styled_body.append((f"      … diff 其余 {len(diff_raw) - MAX_ITEM_BODY_LINES} 行已省略", "2"))
    elif item.arguments and item.tool_name not in ("read_file",):
        for k, v in item.arguments.items():
            if k == "content" and item.tool_name == "write_file":
                continue
            sv = str(v)
            if len(sv) > MAX_ARG_VALUE_CHARS:
                sv = sv[:MAX_ARG_VALUE_CHARS] + f"…（共 {len(str(v))} 字）"
            for i, wln in enumerate(_wrap_plain(f"{k}: {sv}", body_width - 6)):
                styled_body.append(("      " + wln, "2"))

    # 工具输出正文（或运行中的实时流式行）
    source_text = "\n".join(item.live_lines) if (item.status == "running" and item.live_lines) else item.body
    if item.tool_name == "write_file" and item.arguments.get("content") and item.status == "ok":
        content_lines = str(item.arguments["content"]).splitlines()
        if source_text:
            styled_body.append(("      " + _clip_plain(source_text.splitlines()[0], body_width - 6), "2"))
        for cl in content_lines[:MAX_ITEM_BODY_LINES]:
            for wln in _wrap_plain(cl, body_width - 6):
                styled_body.append(("      " + wln, ""))
        if len(content_lines) > MAX_ITEM_BODY_LINES:
            styled_body.append((f"      … 写入内容其余 {len(content_lines) - MAX_ITEM_BODY_LINES} 行已省略", "2"))
    elif source_text:
        raw_out = source_text.splitlines()
        err_sgr = "31" if item.status == "error" else ("33" if item.status == "interrupted" else "")
        for ol in raw_out[:MAX_ITEM_BODY_LINES]:
            for wln in _wrap_plain(ol, body_width - 6):
                styled_body.append(("      " + wln, err_sgr))
        if len(raw_out) > MAX_ITEM_BODY_LINES:
            styled_body.append((f"      … 输出其余 {len(raw_out) - MAX_ITEM_BODY_LINES} 行已省略", "2"))
    elif item.status == "ok" and item.tool_name != "edit_file":
        styled_body.append(("      (无输出)", "2"))

    return hdr_ansi, styled_body


class DetailViewer:
    """Ctrl+O 全屏只读详情分页状态机。"""

    HINT_BROWSE = "↑↓/jk 滚动 · PgUp/PgDn 翻页 · [/] 跳步 · / 搜索 · a 本轮/全部 · Esc/Ctrl+O 返回"

    def __init__(self, store: DetailStore, *, all_turns: bool = False) -> None:
        self.store = store
        self.all_turns = all_turns
        self.scroll_offset: int = 0
        self.query: str = ""
        self.searching: bool = False
        self._last_page_size: int = 20
        self._last_total_lines: int = 0
        self._step_offsets: list[int] = []
        self._cache_key: tuple | None = None
        self._cached_lines: list[str] = []

    # ── 按键状态变更 ──
    def scroll(self, delta: int) -> None:
        max_off = max(0, self._last_total_lines - self._last_page_size)
        self.scroll_offset = max(0, min(max_off, self.scroll_offset + delta))

    def page(self, direction: int) -> None:
        step = max(1, self._last_page_size - 2)
        self.scroll(direction * step)

    def scroll_to_top(self) -> None:
        self.scroll_offset = 0

    def scroll_to_bottom(self) -> None:
        self.scroll_offset = max(0, self._last_total_lines - self._last_page_size)

    def jump_step(self, direction: int) -> None:
        if not self._step_offsets:
            return
        max_off = max(0, self._last_total_lines - self._last_page_size)
        if direction > 0:
            # 首屏顶部第 1 步已在轮次标题正下方（offset <= 3），首次按 ] 直接跳到第 2 步，省一次空跳
            candidates = [
                o for i, o in enumerate(self._step_offsets)
                if o > self.scroll_offset and not (i == 0 and self.scroll_offset == 0 and o <= 3)
            ]
            nxt = candidates[0] if candidates else self._step_offsets[-1]
        else:
            prevs = [o for o in self._step_offsets if o < self.scroll_offset]
            nxt = (0 if len(prevs) == 1 and prevs[0] <= 3 else prevs[-1]) if prevs else 0
        self.scroll_offset = max(0, min(max_off, nxt))

    def toggle_scope(self) -> None:
        self.all_turns = not self.all_turns
        self.scroll_offset = 0
        self._cache_key = None

    def start_search(self) -> None:
        self.searching = True

    def type_search(self, ch: str) -> None:
        self.query += ch
        self.scroll_offset = 0
        self._cache_key = None

    def backspace_search(self) -> None:
        self.query = self.query[:-1]
        self.scroll_offset = 0
        self._cache_key = None

    def commit_search(self) -> None:
        self.searching = False

    def cancel_search(self) -> None:
        self.searching = False
        if self.query:
            self.query = ""
            self.scroll_offset = 0
            self._cache_key = None

    def toolbar_left(self) -> str:
        if self.searching:
            return f"搜索：{self.query}█  （Enter 确认 · Esc 清除）"
        if self.query:
            return f"[过滤: {self.query}]  " + self.HINT_BROWSE
        return self.HINT_BROWSE

    # ── 构建内容行 ──
    def _selected_turns(self) -> list[TurnDetail]:
        non_empty = [t for t in self.store.turns if t.items or t is self.store.turns[-1]]
        if not non_empty:
            return []
        return non_empty if self.all_turns else [non_empty[-1]]

    def _build_lines(self, body_width: int) -> list[str]:
        key = (self.store.version, body_width, self.all_turns, self.query)
        if self._cache_key == key:
            return self._cached_lines

        turns = self._selected_turns()
        step_offsets: list[int] = []
        lines: list[str] = []
        q = self.query.strip().lower()

        if not turns or not any(t.items for t in turns):
            lines.append("  \x1b[2m当前会话还没有可展开的思考过程或工具调用记录。\x1b[0m")
            lines.append("  \x1b[2m提问并触发模型思考或工具调用后，随时按 Ctrl+O 查看完整输出。\x1b[0m")
            self._step_offsets = []
            self._cache_key = key
            self._cached_lines = lines
            return lines

        step_no = 0
        matched_steps = 0
        for t_idx, turn in enumerate(turns):
            turn_lines: list[str] = []
            turn_step_rel_offsets: list[int] = []
            prompt_str = _clip_plain(f"  ❯ 第 {turn.turn_index} 轮：{turn.user_prompt}", body_width)

            for item in turn.items:
                step_no += 1
                hdr_ansi, body_pairs = _format_item_lines(step_no, item, body_width, self.query.strip())
                hdr_plain = _ANSI_RE.sub("", hdr_ansi)
                if q:
                    hdr_hit = q in hdr_plain.lower()
                    hit_indices = [idx for idx, (pln, _) in enumerate(body_pairs) if q in pln.lower()]
                    if not hdr_hit and not hit_indices:
                        continue
                    matched_steps += 1
                    turn_step_rel_offsets.append(len(turn_lines))
                    turn_lines.append(hdr_ansi)
                    if hdr_hit and not hit_indices:
                        for pln, sgr in body_pairs[:10]:
                            turn_lines.append(_highlight_query(pln, self.query.strip(), sgr))
                        if len(body_pairs) > 10:
                            turn_lines.append("      \x1b[2m…\x1b[0m")
                    else:
                        keep: set[int] = set()
                        for hi in hit_indices:
                            for nb in (hi - 1, hi, hi + 1):
                                if 0 <= nb < len(body_pairs):
                                    keep.add(nb)
                        prev_i = -1
                        for ki in sorted(keep):
                            if prev_i != -1 and ki > prev_i + 1:
                                turn_lines.append("      \x1b[2m…\x1b[0m")
                            pln, sgr = body_pairs[ki]
                            turn_lines.append(_highlight_query(pln, self.query.strip(), sgr))
                            prev_i = ki
                    turn_lines.append("")
                else:
                    matched_steps += 1
                    turn_step_rel_offsets.append(len(turn_lines))
                    turn_lines.append(hdr_ansi)
                    for pln, sgr in body_pairs:
                        turn_lines.append(f"\x1b[{sgr}m{pln}\x1b[0m" if sgr else pln)
                    turn_lines.append("")

            if turn_lines:
                if lines and lines[-1] != "":
                    lines.append("")
                lines.append(f"\x1b[1;32m{prompt_str}\x1b[0m")
                lines.append("")
                base = len(lines)
                for rel in turn_step_rel_offsets:
                    step_offsets.append(base + rel)
                lines.extend(turn_lines)

        if q and matched_steps == 0:
            bad_q = _clip_plain(self.query.strip(), max(12, body_width - 36))
            lines = [f"  \x1b[33m没有匹配「{bad_q}」的步骤或输出（按 Esc 清除搜索）\x1b[0m"]
            step_offsets = []

        while lines and lines[-1] == "":
            lines.pop()

        self._step_offsets = step_offsets
        self._cache_key = key
        self._cached_lines = lines
        return lines

    def render(self, width: int, rows: int) -> str:
        """渲染完整一屏 ANSI 文本（占 max(4, rows - 2) 行，底栏 2 行由 InputBar._toolbar 绘制）。"""
        safe_w = max(24, width - 1)
        viewport_rows = max(4, rows - 2)
        body_rows = max(2, viewport_rows - 2)
        self._last_page_size = body_rows

        all_lines = self._build_lines(safe_w)
        total = len(all_lines)
        self._last_total_lines = total
        max_off = max(0, total - body_rows)
        if self.scroll_offset > max_off:
            self.scroll_offset = max_off

        turns = self.store.turns
        total_turns = len(turns)
        if not total_turns:
            scope_txt = "暂无记录"
        elif self.all_turns:
            total_steps = sum(len(t.items) for t in turns)
            scope_txt = f"全部 {total_turns} 轮 · 共 {total_steps} 步"
        else:
            last = turns[-1]
            scope_txt = f"本轮 #{last.turn_index}/{total_turns} · 共 {len(last.items)} 步"

        start_ln = min(total, self.scroll_offset + 1) if total else 0
        end_ln = min(total, self.scroll_offset + body_rows) if total else 0
        pos_txt = f"[{start_ln}-{end_ln}/{total}]" if total else "[0/0]"

        left_hdr = f"  loongcli 详情视图 · {scope_txt}"
        if self.query.strip():
            left_hdr += f" · 搜索: {_clip_plain(self.query.strip(), 16)}"
        avail_left = max(12, safe_w - cell_len(pos_txt) - 2)
        left_clipped = _clip_plain(left_hdr, avail_left)
        gap = max(1, safe_w - cell_len(left_clipped) - cell_len(pos_txt))
        header_line = f"\x1b[1;33m{left_clipped}\x1b[0m" + (" " * gap) + f"\x1b[2m{pos_txt}\x1b[0m"
        divider_line = "  \x1b[2m" + ("─" * max(12, min(72, safe_w - 4))) + "\x1b[0m"

        visible = list(all_lines[self.scroll_offset:self.scroll_offset + body_rows])
        if len(visible) < body_rows:
            visible.extend([""] * (body_rows - len(visible)))

        return "\n".join([header_line, divider_line, *visible])
