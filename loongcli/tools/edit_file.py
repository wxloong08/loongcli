from __future__ import annotations

import re
from difflib import SequenceMatcher
from pathlib import Path

from loongcli.tools.base import Tool
from loongcli.tools.syntax_check import check_syntax
from loongcli.tools.text_io import read_text_file, write_text_file

FUZZY_AUTO_THRESHOLD = 0.85
FUZZY_CANDIDATE_MIN = 0.6
FUZZY_AMBIGUITY_GAP = 0.1
MAX_SCAN_LINES = 5000
MAX_OLD_STRING_LEN = 1000


class EditFileTool(Tool):
    name = "edit_file"
    description = "Edit a file by replacing an exact string match. The old_string must appear exactly once in the file."
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Path to the file to edit",
            },
            "old_string": {
                "type": "string",
                "description": "The exact string to find and replace (must be unique in the file)",
            },
            "new_string": {
                "type": "string",
                "description": "The replacement string",
            },
        },
        "required": ["path", "old_string", "new_string"],
    }

    async def execute(self, path: str, old_string: str, new_string: str) -> str:
        try:
            p = Path(path)
            if not p.exists():
                return f"错误：文件不存在 '{path}'"
            if not p.is_file():
                return f"错误：'{path}' 不是文件"

            if old_string == "":
                return "错误：old_string 不能为空。如需向空文件写入内容，请使用 write_file。"

            old_norm = old_string.replace("\r\n", "\n")
            new_norm = new_string.replace("\r\n", "\n")
            if old_string == new_string or old_norm == new_norm:
                return "错误：old_string 与 new_string 完全相同，无需修改"

            state = read_text_file(p)
            content = state.content
            enc = state.encoding
            nl = state.newline_style

            result = self._try_exact(content, p, path, old_norm, new_norm, enc, nl)
            if result:
                return result

            # 纯空白 old_string（如 "\n\n"）禁止进入 strip / normalize / fuzzy 回退，
            # 否则 strip 后变空串会产生 N+1 处假匹配或往空文件静默写入。
            if not old_norm.strip():
                if not content:
                    return "错误：未找到目标字符串（文件为空）"
                return "错误：未找到目标空白字符串。请附带相邻代码行作为上下文使其唯一匹配。"

            result = self._try_stripped(content, p, path, old_norm, new_norm, enc, nl)
            if result:
                return result

            old_normalized = _normalize_whitespace(old_norm)
            if old_normalized not in (old_norm, old_norm.strip()):
                result = self._try_exact(content, p, path, old_normalized, new_norm, enc, nl)
                if result:
                    return result

            return self._fuzzy_replace(content, p, path, old_norm, new_norm, enc, nl)

        except Exception as e:
            return f"错误：{e}"

    def _try_exact(
        self,
        content: str,
        p: Path,
        path: str,
        old: str,
        new: str,
        enc: str = "utf-8",
        nl: str | None = None,
    ) -> str | None:
        """Try exact replacement. Returns result on success/error, None if not found."""
        if not old:
            return None
        count = content.count(old)
        if count == 0:
            return None
        if count > 1:
            return (
                f"错误：目标字符串有 {count} 处匹配（多处匹配），"
                f"需要唯一匹配。请提供更多上下文使其唯一。"
            )
        start = content.find(old)
        end = start + len(old)
        return _apply_edit(content, start, end, new, p, path, enc, nl)

    def _try_stripped(
        self,
        content: str,
        p: Path,
        path: str,
        old_norm: str,
        new_norm: str,
        enc: str = "utf-8",
        nl: str | None = None,
    ) -> str | None:
        """处理 old_string 首尾多带空行或缩进偏差的回退匹配，对齐替换边界防止双倍缩进与多余空行。"""
        # 第一级：仅剥离首尾换行（保留首行缩进）
        old_nl = old_norm.strip("\n")
        if old_nl and old_nl != old_norm:
            count = content.count(old_nl)
            if count > 1:
                return (
                    f"错误：目标字符串有 {count} 处匹配（多处匹配），"
                    f"需要唯一匹配。请提供更多上下文使其唯一。"
                )
            if count == 1:
                start = content.find(old_nl)
                end = start + len(old_nl)
                r_start, r_end, rep = _align_stripped_edit(
                    content, start, end, old_norm, new_norm, stripped_horizontal=False,
                )
                return _apply_edit(content, r_start, r_end, rep, p, path, enc, nl)

        # 第二级：剥离首尾全部空白（含首行前导空格/Tab 与行尾空格）
        old_stripped = old_norm.strip()
        if not old_stripped or old_stripped in (old_norm, old_nl):
            return None
        count = content.count(old_stripped)
        if count == 0:
            return None
        if count > 1:
            return (
                f"错误：目标字符串有 {count} 处匹配（多处匹配），"
                f"需要唯一匹配。请提供更多上下文使其唯一。"
            )
        start = content.find(old_stripped)
        end = start + len(old_stripped)
        r_start, r_end, rep = _align_stripped_edit(
            content, start, end, old_norm, new_norm, stripped_horizontal=True,
        )
        return _apply_edit(content, r_start, r_end, rep, p, path, enc, nl)

    def _fuzzy_replace(
        self,
        content: str,
        p: Path,
        path: str,
        old_string: str,
        new_string: str,
        enc: str = "utf-8",
        nl: str | None = None,
    ) -> str:
        """Fuzzy match fallback after exact/strip/normalize all failed."""
        if len(old_string) > MAX_OLD_STRING_LEN:
            return self._closest_lines_error(content, old_string)

        file_lines = content.splitlines(keepends=True)
        if len(file_lines) > MAX_SCAN_LINES:
            file_lines = file_lines[:MAX_SCAN_LINES]

        matches = _fuzzy_locate(file_lines, old_string)
        if not matches:
            return self._closest_lines_error(content, old_string)

        best = matches[0]
        _, best_ratio, best_start, best_end = best
        second_ratio = matches[1][1] if len(matches) >= 2 else 0.0
        is_ambiguous = (best_ratio - second_ratio) < FUZZY_AMBIGUITY_GAP

        if best_ratio > FUZZY_AUTO_THRESHOLD and not is_ambiguous:
            # Preserve trailing newline if old_string didn't include one and new_string doesn't either
            start, end = best_start, best_end
            matched_text = content[start:end]
            if matched_text.endswith("\n") and not old_string.endswith("\n") and not new_string.endswith("\n"):
                end -= len(matched_text) - len(matched_text.rstrip("\n"))
            return _apply_edit(
                content, start, end, new_string, p, path, enc, nl, fuzzy_ratio=best_ratio,
            )

        if best_ratio >= FUZZY_CANDIDATE_MIN:
            matched_text = content[best_start:best_end]
            lines = []
            lines.append(f"错误：未找到精确匹配。文件中有疑似目标（相似度 {best_ratio:.0%}）：")
            lines.append(f"<<<文件中的内容>>>\n{matched_text}<<<")
            if is_ambiguous and len(matches) >= 2:
                alt_text = content[matches[1][2]:matches[1][3]]
                alt_ratio = matches[1][1]
                lines.append(f"\n另有疑似候选（相似度 {alt_ratio:.0%}）：")
                lines.append(f"<<<\n{alt_text}>>>")
            lines.append("请确认这是否是你要替换的内容，或提供更精确的 old_string。")
            lines.append("（注：文件未被修改）")
            return "\n".join(lines)

        return self._closest_lines_error(content, old_string)

    def _closest_lines_error(self, content: str, old_string: str) -> str:
        """Build error with top-3 most similar lines."""
        lines = content.splitlines()
        if not lines:
            return "错误：未找到目标字符串（文件为空）"

        scored = []
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            ratio = SequenceMatcher(None, line, old_string).ratio()
            scored.append((ratio, i + 1, line[:120]))
        scored.sort(reverse=True)
        top3 = scored[:3]

        if not top3:
            return "错误：未找到目标字符串"

        lines_msg = "\n".join(
            f"  第 {idx} 行 (相似度 {ratio:.0%}): {line}"
            for ratio, idx, line in top3
        )
        return (
            f"错误：未找到目标字符串。文件中最相似的行：\n"
            f"{lines_msg}\n"
            f"请检查 old_string 是否与文件内容一致（注意空格、缩进、引号）。"
        )


def _align_stripped_edit(
    content: str,
    start: int,
    end: int,
    old_norm: str,
    new_norm: str,
    *,
    stripped_horizontal: bool,
) -> tuple[int, int, str]:
    """对齐 strip 回退匹配的起止边界与替换文本，避免残留原缩进导致缩进翻倍或边界 \\n 叠加出空行。"""
    old_no_lead_nl = old_norm.lstrip("\n")
    lead_nls = len(old_norm) - len(old_no_lead_nl)
    old_first_indent = old_no_lead_nl[: len(old_no_lead_nl) - len(old_no_lead_nl.lstrip(" \t"))]

    old_no_tail_nl = old_norm.rstrip("\n")
    tail_nls = len(old_norm) - len(old_no_tail_nl)

    line_start = content.rfind("\n", 0, start) + 1
    prefix_on_line = content[line_start:start]
    is_line_head = all(c in " \t" for c in prefix_on_line)

    nl_pos = content.find("\n", end)
    line_end = len(content) if nl_pos == -1 else nl_pos
    suffix_on_line = content[end:line_end]
    is_line_tail = all(c in " \t" for c in suffix_on_line)

    rep = new_norm
    r_start = start
    r_end = line_end if (stripped_horizontal and is_line_tail) else end

    # 剥掉 new_norm 开头仅用于镜像 old_norm 外框的前导空行
    if is_line_head and lead_nls > 0 and rep.startswith("\n"):
        at_line_boundary = (line_start == 0) or (content[line_start - 1] == "\n")
        if at_line_boundary:
            new_lead_nls = len(rep) - len(rep.lstrip("\n"))
            rep = rep[min(lead_nls, new_lead_nls) :]

    # 剥掉 new_norm 末尾仅用于镜像 old_norm 外框的尾随换行（文件 r_end 处已紧邻换行或 EOF）
    if is_line_tail and tail_nls > 0 and rep.endswith("\n"):
        r_end = line_end
        if r_end == len(content) or content[r_end] == "\n":
            new_tail_nls = len(rep) - len(rep.rstrip("\n"))
            rep = rep[: len(rep) - min(tail_nls, new_tail_nls)]

    if stripped_horizontal and is_line_head:
        file_indent = prefix_on_line
        if rep == "":
            # 整行删除（old_norm 带尾换行而 new_norm 为空）：连同行首缩进与该行换行一并移除
            if tail_nls > 0 and is_line_tail and r_end < len(content) and content[r_end] == "\n":
                r_start = line_start
                r_end += 1
        else:
            new_first_indent = rep[: len(rep) - len(rep.lstrip(" \t"))]
            if new_first_indent:
                # 替换串首行已自带缩进：从行首替换以吸收原行的 file_indent，杜绝缩进翻倍
                r_start = line_start
                if (
                    old_first_indent
                    and old_first_indent != file_indent
                    and rep.startswith(old_first_indent)
                ):
                    rep = _reindent_block(rep, old_first_indent, file_indent)
            elif old_first_indent and file_indent == "" and rep.startswith(old_first_indent):
                rep = _reindent_block(rep, old_first_indent, "")

    return r_start, r_end, rep


def _reindent_block(text: str, src_indent: str, dst_indent: str) -> str:
    """将块内以 src_indent 开头的非空行重对齐为 dst_indent。"""
    out_lines = []
    for line in text.splitlines(keepends=True):
        if line.strip() and line.startswith(src_indent):
            out_lines.append(dst_indent + line[len(src_indent) :])
        else:
            out_lines.append(line)
    return "".join(out_lines)


def _apply_edit(
    content: str,
    start: int,
    end: int,
    replacement: str,
    p: Path,
    path: str,
    enc: str,
    nl: str | None,
    *,
    fuzzy_ratio: float | None = None,
) -> str:
    """拼接新内容、执行语法校验与保真写盘，并基于实际变更行区间生成准确的增删行统计。"""
    new_content = content[:start] + replacement + content[end:]
    verr = _write_validated(p, new_content, enc, nl, content)
    if verr:
        return verr
    stats = _region_diff_stats(content, start, end, replacement)
    if fuzzy_ratio is not None:
        extra = f"，{stats}" if stats else ""
        return f"成功编辑 {path}（fuzzy {fuzzy_ratio:.0%}{extra}）"
    if stats:
        return f"成功编辑 {path}（{stats}）"
    return f"成功编辑 {path}"


def _write_validated(
    p: Path, new_content: str, enc: str, nl: str | None, original: str,
) -> str | None:
    """写盘前语法校验：新内容非法且原内容本身合法 → 拒绝（防把好文件改坏）；
    原内容本就非法 → 放行（允许修复性编辑，避免锁死）。通过则按原编码与换行风格写盘。"""
    err = check_syntax(str(p), new_content)
    if err and check_syntax(str(p), original) is None:
        return f"错误：本次编辑会破坏文件语法，已拒绝写入（文件未修改）。{err}"
    return write_text_file(p, new_content, encoding=enc, newline_style=nl)


def _region_diff_stats(content: str, start: int, end: int, replacement: str) -> str:
    """把被替换区间扩张到完整行边界后计算行级增删统计，确保行内删词、拆合行与 fuzzy 跨行窗口全部准确。"""
    line_start = content.rfind("\n", 0, start) + 1
    nl_pos = content.find("\n", end)
    line_end = len(content) if nl_pos == -1 else nl_pos + 1
    before_region = content[line_start:line_end]
    after_region = content[line_start:start] + replacement + content[end:line_end]
    return _diff_stats(before_region, after_region)


def _diff_stats(old_string: str, new_string: str) -> str:
    old_lines = old_string.splitlines()
    new_lines = new_string.splitlines()
    sm = SequenceMatcher(None, old_lines, new_lines)
    added = 0
    removed = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "replace":
            removed += i2 - i1
            added += j2 - j1
        elif tag == "delete":
            removed += i2 - i1
        elif tag == "insert":
            added += j2 - j1
    parts = []
    if added:
        parts.append(f"添加 {added} 行")
    if removed:
        parts.append(f"删除 {removed} 行")
    return "，".join(parts)


def _normalize_whitespace(s: str) -> str:
    return re.sub(r"\s+", " ", s)


def _fuzzy_locate(file_lines: list[str], old_string: str) -> list[tuple[str, float, int, int]]:
    """Find best matching regions in file_lines for old_string.
    Returns up to 2 non-overlapping matches sorted by ratio desc: [(text, ratio, start_char, end_char), ...].
    """
    if not old_string or not file_lines:
        return []
    old_lines = old_string.splitlines(keepends=True)
    if not old_lines:
        return []
    if len(old_lines) == 1:
        return _fuzzy_locate_single_line(file_lines, old_string)
    return _fuzzy_locate_multi_line(file_lines, old_lines, old_string)


def _prefix_offsets(file_lines: list[str]) -> list[int]:
    """Precompute cumulative character offsets for O(1) lookup."""
    offsets = [0]
    for line in file_lines:
        offsets.append(offsets[-1] + len(line))
    return offsets


def _fuzzy_locate_single_line(file_lines: list[str], target: str) -> list[tuple[str, float, int, int]]:
    """Find best matching single line in file."""
    offsets = _prefix_offsets(file_lines)
    scored = []
    for i, line in enumerate(file_lines):
        ratio = SequenceMatcher(None, line, target).ratio()
        if ratio >= FUZZY_CANDIDATE_MIN:
            scored.append((line, ratio, offsets[i], offsets[i] + len(line)))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:2]


def _fuzzy_locate_multi_line(
    file_lines: list[str], old_lines: list[str], old_string: str
) -> list[tuple[str, float, int, int]]:
    """Find best matching N-line window in file."""
    n = len(old_lines)
    if n == 0 or n > len(file_lines):
        return []

    offsets = _prefix_offsets(file_lines)

    cands_per_line = []
    for ol in old_lines:
        cands = []
        for i, fl in enumerate(file_lines):
            ratio = SequenceMatcher(None, fl, ol).ratio()
            if ratio >= FUZZY_CANDIDATE_MIN:
                cands.append((i, ratio))
        if not cands:
            return []
        cands_per_line.append(cands)

    windows = []
    for start_idx, start_ratio in cands_per_line[0]:
        chain = [(start_idx, start_ratio)]
        cur = start_idx
        for line_idx in range(1, n):
            best = None
            for idx, ratio in cands_per_line[line_idx]:
                if idx > cur and idx - cur <= 3:
                    if best is None or ratio > best[1]:
                        best = (idx, ratio)
            if best is None:
                break
            chain.append(best)
            cur = best[0]

        if len(chain) == n:
            first = chain[0][0]
            last = chain[-1][0] + 1
            window_text = "".join(file_lines[first:last])
            ratio = SequenceMatcher(None, window_text, old_string).ratio()
            if ratio >= FUZZY_CANDIDATE_MIN:
                windows.append((window_text, ratio, offsets[first], offsets[last]))

    # 按相似度降序排列（同分时优先取长度更接近 old_string 的紧凑窗口），
    # 再剔除与更高分窗口字符区间重叠的变体，防止同一目标被自身重叠子/超窗口误判为歧义。
    target_len = len(old_string)
    windows.sort(key=lambda x: (x[1], -abs((x[3] - x[2]) - target_len)), reverse=True)
    deduped: list[tuple[str, float, int, int]] = []
    for win in windows:
        _, _, s, e = win
        if any(max(s, ks) < min(e, ke) for _, _, ks, ke in deduped):
            continue
        deduped.append(win)
        if len(deduped) >= 2:
            break
    return deduped
