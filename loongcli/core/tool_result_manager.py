"""工具结果的统一兜底：单个结果超过 HARD_CAP 就全文落盘，上下文只留头尾预览 + 文件路径。

定位是保险丝，不是调节阀——「每个工具该返回多少」由工具自己决定（read_file 按行分页、
delegate 族按任务数均摊并附 trace 指针、skill 自管上限），这里只防失控的巨型结果
（一条命令吐出几 MB 日志、某个 MCP 返回整页 HTML）把上下文撑爆。

2026-11-19 由「8000 字符一刀切 + 豁免名单」改成现在这样。旧设计用一个小阈值替所有工具决定
返回量，不合适的就开豁免（delegate、batch_delegate、task_status、wait_tasks、skill、read_file），
名单越开越长；全部 152 个历史会话里它截过的 48 次全是 8K–40K 的正常大小结果，「每次回复累计 30K」
闸从未触发，原文超 40K 的一次都没有——它防的东西没出现，截掉的却是模型要的内容。
别家同样是保险丝思路：Gemini CLI 40,000 字符、OpenHands 30,000 字符、Codex 约 1 万 token，
超限都是写盘给路径或掐中段；「请重新调用工具」这条恢复路径没有一家用（对不可重放的工具它是死循环）。
"""
from __future__ import annotations
import logging
import re
import uuid
from pathlib import Path

logger = logging.getLogger(__name__)

# 高于所有自管上限（skill 内容 50K + 外层说明、read_file 40K、delegate 族 36K），正常结果碰不到。
HARD_CAP = 60_000
PREVIEW_HEAD = 3_000   # 头部：命令、输入回显、首部报错
PREVIEW_TAIL = 1_000   # 尾部：测试总结行、traceback 里真正的错误行常在末尾
# 与 tools/read_file.py 的硬顶保持一致：超界时落盘提示直接分流到 shell，避免给出必败的 read_file offset 指针。
_READ_FILE_MAX_LINES = 100_000
_READ_FILE_MAX_BYTES = 20 * 1024 * 1024
_READ_FILE_MAX_LINE_CHARS = 40_000
_STREAM_CAPPED_MARKER = "... (输出过多，后续内容已丢弃)"


def _line_coords(result: str) -> tuple[int, int, int, int, int]:
    """计算 (总行数, 前段截止行号, 续读起始 offset 行号, 末段起始行号, 最长单行字符数)，行号均为 1-based。"""
    lines = result.splitlines()
    total_lines = len(lines) or 1
    max_line_len = max((len(line) for line in lines), default=0)
    head = result[:PREVIEW_HEAD]
    if head.endswith("\n"):
        head_end_line = max(1, head.count("\n"))
        next_offset = min(total_lines, head_end_line + 1)
    else:
        head_end_line = head.count("\n") + 1
        # 前段在行中截断：从该行重读，避免丢掉该行后半段
        next_offset = head_end_line
    tail_start_line = result[:-PREVIEW_TAIL].count("\n") + 1
    return total_lines, head_end_line, next_offset, tail_start_line, max_line_len


class ToolResultManager:
    def __init__(self, spill_dir: Path | None = None):
        # 落盘目录；None = 不落盘（测试默认），超限时只给头尾预览并如实说明。
        self._spill_dir = spill_dir

    def process(self, tool_name: str, result: str | list) -> str | list:
        """结果不超过 HARD_CAP 原样返回；超过则全文落盘，返回头尾预览 + 文件路径。

        兼容多模态 list content（如 read_file / MCP 返回的 [text, image_url]）：
        仅对超长的 text 块做 60K 截断落盘，保留 list 结构与 image_url 块不变。
        """
        if isinstance(result, list):
            changed = False
            out: list = []
            for block in result:
                if (
                    isinstance(block, dict)
                    and block.get("type") == "text"
                    and isinstance(block.get("text"), str)
                    and len(block["text"]) > HARD_CAP
                ):
                    out.append({**block, "text": self.process(tool_name, block["text"])})
                    changed = True
                else:
                    out.append(block)
            return out if changed else result
        if not isinstance(result, str) or len(result) <= HARD_CAP:
            return result
        total_lines, head_end_line, next_offset, tail_start_line, max_line_len = _line_coords(result)
        path = self._spill(tool_name, result)
        if path:
            saved_label = (
                f"已捕获结果已落盘（超出单流上限的尾部已在采集期丢弃）：{path}"
                if _STREAM_CAPPED_MARKER in result
                else f"完整结果已落盘：{path}"
            )
            byte_size = len(result.encode("utf-8", errors="replace"))
            # 恢复指引严格对齐当前实际注册的工具（read_file 与 shell）：
            # 内置 grep/glob 已下线，搜索一律指引 shell，绝不指向不存在的工具或必败的 read_file 路径。
            if total_lines == 1:
                how = (
                    f"该结果只有 1 行超长文本，read_file 单行仅显示前 {_READ_FILE_MAX_LINE_CHARS} 字符；"
                    "找特定内容或按字符分段读取请用 shell（如 rg / grep / python 切片）处理"
                )
            elif total_lines > _READ_FILE_MAX_LINES or byte_size > _READ_FILE_MAX_BYTES:
                how = (
                    f"该文件（{total_lines} 行）超出 read_file 的分页上限（100000 行 / 20 MB），"
                    "请用 shell（如 rg / grep 搜关键字或 sed -n / python 按行分段）读取"
                )
            elif max_line_len > _READ_FILE_MAX_LINE_CHARS:
                how = (
                    f"该文件含超长单行（最长 {max_line_len} 字符），read_file 对单行超过 "
                    f"{_READ_FILE_MAX_LINE_CHARS} 字符的部分会截断；"
                    "定位或分段读取超长行请用 shell（如 rg / grep / python 切片），"
                    f"其余普通行可用 read_file（offset={next_offset}）分页读取"
                )
            else:
                how = (
                    "找特定内容（报错、失败用例）用 shell（如 rg / grep）在该文件里搜关键字，"
                    f"要从中段继续通读用 read_file（offset={next_offset}）分页读取"
                )
            recovery = f"{saved_label}。{how}；不要重跑本工具（结果还是这么大）"
        else:
            recovery = "完整结果未能落盘；需要被省略的部分，请缩小范围重新获取（加过滤条件或分段参数）"
        return _head_tail_preview(
            result, recovery,
            total_lines=total_lines,
            head_end_line=head_end_line,
            tail_start_line=tail_start_line,
        )

    def _spill(self, tool_name: str, result: str) -> str | None:
        """把完整结果写入落盘目录，返回文件路径；无目录或写盘失败返回 None。

        文件名 = 工具名（清洗成文件名安全字符）+ uuid——主/子代理共用同一项目级目录，
        uuid 保证无碰撞；工具名来自外部 MCP 服务器时不能带路径分隔符。目录懒建，首次落盘才 mkdir。"""
        if self._spill_dir is None:
            return None
        try:
            self._spill_dir.mkdir(parents=True, exist_ok=True)
            prefix = re.sub(r"[^A-Za-z0-9_-]", "_", tool_name)[:40] or "tool"
            path = self._spill_dir / f"{prefix}-{uuid.uuid4().hex[:12]}.txt"
            # 先在内存按 errors="replace" 编码再 write_bytes：
            # 1) 遇孤立 surrogate 不会抛 UnicodeEncodeError 丢数据，也不留 0 字节残文件；
            # 2) 绕开 Windows 文本模式换行翻译，原文 \r\n 与 \n 字节级保真不翻倍成 \r\r\n。
            raw = result.encode("utf-8", errors="replace")
            path.write_bytes(raw)
            return str(path)
        except Exception:
            logger.debug("工具结果落盘失败，回落纯头尾预览", exc_info=True)
            return None


def _head_tail_preview(
    result: str,
    recovery: str,
    *,
    total_lines: int = 1,
    head_end_line: int = 1,
    tail_start_line: int = 1,
) -> str:
    """留头 PREVIEW_HEAD + 尾 PREVIEW_TAIL，中段换成「已截断」标记（含省略字数、原文总字数与行号区间）。

    标记必须显式给出行号：read_file 的 offset 是行号而非字符数，只给字符数会诱导模型把字符偏移当行号传越界。"""
    total = len(result)
    omitted = total - PREVIEW_HEAD - PREVIEW_TAIL
    line_span = (
        f"原文共 {total} 字符 / {total_lines} 行；前段至第 {head_end_line} 行，末段自第 {tail_start_line} 行起"
        if total_lines > 1
        else f"原文共 {total} 字符 / 1 行"
    )
    marker = f"\n\n[... 已截断：中段省略 {omitted} 字符（{line_span}）。{recovery} ...]\n\n"
    return result[:PREVIEW_HEAD] + marker + result[-PREVIEW_TAIL:]
