"""工具结果保险丝：单个结果超过 HARD_CAP 才全文落盘 + 头尾预览，所有工具一个规则，没有豁免名单。"""
import pytest

from loongcli.core.tool_result_manager import (
    HARD_CAP,
    PREVIEW_HEAD,
    PREVIEW_TAIL,
    ToolResultManager,
)


def test_short_result_passes_through_unchanged():
    assert ToolResultManager().process("echo", "hello world") == "hello world"


def test_exactly_at_cap_not_truncated():
    text = "x" * HARD_CAP
    assert ToolResultManager().process("tool", text) == text


def test_one_over_cap_is_truncated():
    result = ToolResultManager().process("tool", "x" * (HARD_CAP + 1))
    assert "已截断" in result


def test_truncated_result_keeps_head_and_tail_with_explicit_marker():
    head, tail = "H" * PREVIEW_HEAD, "T" * PREVIEW_TAIL
    full = head + "M" * HARD_CAP + tail
    result = ToolResultManager().process("tool", full)
    assert result.startswith(head) and result.endswith(tail)
    assert str(len(full)) in result                                   # 原文总字数
    assert str(len(full) - PREVIEW_HEAD - PREVIEW_TAIL) in result     # 省略字数
    assert len(result) < 6000


@pytest.mark.parametrize("size", [8_871, 11_209, 13_620, 39_000])
def test_normal_sized_results_no_longer_cut(size):
    """回归：旧设计在 8000 处截断，历史 48 次截断全是 8K–40K 的正常结果（read_file、搜索、shell）。"""
    text = "y" * size
    assert ToolResultManager().process("searxng__web_search", text) == text


def test_no_per_response_cumulative_cap():
    """累计闸已删（152 个会话从未触发）：连续多个大结果各自只看单条上限。"""
    mgr = ToolResultManager()
    for _ in range(5):
        assert "已截断" not in mgr.process("read_file", "z" * 40_000)


@pytest.mark.parametrize("tool_name", ["shell", "read_file", "delegate", "skill", "searxng__url_read", "grep"])
def test_every_tool_spills_the_same_way(tool_name, tmp_path):
    """一个规则管所有工具：超限一律全文落盘 + 指针，没有按工具名分支，也没有「重新调用」。"""
    full = "A" * PREVIEW_HEAD + "M" * HARD_CAP + "Z" * PREVIEW_TAIL
    result = ToolResultManager(spill_dir=tmp_path).process(tool_name, full)
    spilled = list(tmp_path.glob("*.txt"))
    assert len(spilled) == 1
    assert spilled[0].read_text(encoding="utf-8") == full            # 落的是完整原文
    assert str(spilled[0]) in result and "read_file" in result
    assert "grep" in result                                           # 长日志找失败点，搜比分页读快
    assert "不要重跑" in result
    assert "重新调用" not in result


def test_small_result_not_spilled(tmp_path):
    ToolResultManager(spill_dir=tmp_path).process("shell", "ok\n" * 100)
    assert list(tmp_path.glob("*.txt")) == []


def test_no_spill_dir_falls_back_to_preview_and_says_so():
    result = ToolResultManager().process("shell", "x" * (HARD_CAP + 500))
    assert "已截断" in result and "未能落盘" in result
    assert "read_file 的 offset" not in result


def test_spill_write_failure_falls_back(tmp_path):
    """落盘失败（目录路径被文件占位，mkdir 抛错）→ 回落纯头尾预览，不崩。"""
    blocker = tmp_path / "blocked"
    blocker.write_text("i am a file, not a dir", encoding="utf-8")
    result = ToolResultManager(spill_dir=blocker).process("shell", "x" * (HARD_CAP + 500))
    assert "已截断" in result and "未能落盘" in result


def test_spill_filename_sanitizes_tool_name(tmp_path):
    """工具名进文件名前清洗：MCP 工具名来自外部服务器，不能让它带路径分隔符落盘。"""
    ToolResultManager(spill_dir=tmp_path).process("evil/../..\\name", "x" * (HARD_CAP + 500))
    spilled = list(tmp_path.rglob("*.txt"))
    assert len(spilled) == 1 and spilled[0].parent == tmp_path


def test_cap_sits_above_every_self_budget():
    """保险丝必须高于各工具自管上限，否则正常结果会被它截——那就又回到「中央替工具决定返回量」。"""
    from loongcli.core.task import BATCH_RESULT_BUDGET, SINGLE_TASK_RESULT_CAP
    from loongcli.tools.read_file import READ_CHAR_BUDGET
    from loongcli.tools.skill import SKILL_CONTENT_CAP
    for budget in (BATCH_RESULT_BUDGET, SINGLE_TASK_RESULT_CAP, READ_CHAR_BUDGET, SKILL_CONTENT_CAP):
        assert budget + 5_000 <= HARD_CAP   # 留出外层说明文字的余量


@pytest.mark.asyncio
async def test_multiline_spill_provides_valid_read_file_offset_coordinate(tmp_path):
    """多行大输出落盘必须给出真实行号区间与可续读的 offset，不能只给字符数诱导模型传错 offset。"""
    import re
    from loongcli.tools.read_file import ReadFileTool

    lines = [f"row-{i:04d}-" + ("x" * 70) for i in range(1, 1001)]  # 1000 行，约 80KB
    full = "\n".join(lines)
    preview = ToolResultManager(spill_dir=tmp_path).process("shell", full)
    assert "/ 1000 行" in preview
    m = re.search(r"offset=(\d+)", preview)
    assert m is not None
    offset = int(m.group(1))
    assert 1 < offset < 1000

    spilled = list(tmp_path.glob("*.txt"))[0]
    page = await ReadFileTool().execute(str(spilled), offset=offset, limit=5)
    assert not page.startswith("错误：") and "偏移超出" not in page
    assert f"row-{offset:04d}-" in page


def test_over_100k_lines_and_stream_capped_spill_guidance(tmp_path):
    """超 10 万行不能误导调必败的 read_file offset；含单流丢弃标记时不得谎称『完整结果已落盘』。"""
    huge_lines = "\n".join(f"L{i}" for i in range(1, 105_001))
    preview_105k = ToolResultManager(spill_dir=tmp_path).process("shell", huge_lines)
    assert "超出 read_file 的分页上限" in preview_105k
    assert "offset=" not in preview_105k

    capped_out = ("A" * HARD_CAP) + "\n... (输出过多，后续内容已丢弃)"
    preview_capped = ToolResultManager(spill_dir=tmp_path).process("shell", capped_out)
    assert "已捕获结果已落盘" in preview_capped
    assert "完整结果已落盘" not in preview_capped


def test_spill_handles_lone_surrogate_without_data_loss(tmp_path):
    """含孤立 surrogate 字符时应安全替换编码落盘，不丢中段数据、不留 0 字节残文件。"""
    full = ("A" * (HARD_CAP + 100)) + "\ud800" + "TAIL_MARKER"
    preview = ToolResultManager(spill_dir=tmp_path).process("shell", full)
    assert "未能落盘" not in preview
    spilled = list(tmp_path.glob("*.txt"))
    assert len(spilled) == 1
    assert spilled[0].stat().st_size > HARD_CAP
    decoded = spilled[0].read_bytes().decode("utf-8")
    assert "?TAIL_MARKER" in decoded
    assert decoded.startswith("A" * 100)


def test_spill_preserves_newlines_without_crlf_doubling(tmp_path):
    """Windows 下落盘不得把 \\r\\n 翻倍成 \\r\\r\\n，纯 \\n 也应原样保持。"""
    crlf_dir = tmp_path / "crlf"
    crlf_full = "hello\r\n" * 12_000
    ToolResultManager(spill_dir=crlf_dir).process("shell", crlf_full)
    crlf_raw = list(crlf_dir.glob("*.txt"))[0].read_bytes()
    assert b"\r\r\n" not in crlf_raw
    assert crlf_raw == crlf_full.encode("utf-8")

    lf_dir = tmp_path / "lf"
    lf_full = "hello\n" * 12_000
    ToolResultManager(spill_dir=lf_dir).process("shell", lf_full)
    lf_raw = list(lf_dir.glob("*.txt"))[0].read_bytes()
    assert b"\r\n" not in lf_raw
    assert lf_raw == lf_full.encode("utf-8")


def test_multiline_with_overlong_line_warns_and_guides_to_shell(tmp_path):
    """多行输出若含超过 read_file 单行 40K 上限的超长行，必须明示截断并指引走 shell。"""
    long_line = "needle_" + ("x" * 80_000)
    full = f"header1\nheader2\n{long_line}\nfooter\n"
    preview = ToolResultManager(spill_dir=tmp_path).process("shell", full)
    assert "含超长单行" in preview
    assert "40000 字符" in preview
    assert "shell" in preview
    assert "offset=" in preview


def test_read_file_limit_constants_stay_in_sync():
    """ToolResultManager 的分流阈值必须与 ReadFileTool 的真实上限一致，防契约漂移。"""
    from loongcli.core.tool_result_manager import (
        _READ_FILE_MAX_BYTES,
        _READ_FILE_MAX_LINE_CHARS,
        _READ_FILE_MAX_LINES,
    )
    from loongcli.tools.read_file import (
        READ_CHAR_BUDGET,
        _MAX_FILE_MB,
        _MAX_LINES_SKIP,
    )

    assert _READ_FILE_MAX_LINE_CHARS == READ_CHAR_BUDGET
    assert _READ_FILE_MAX_LINES == _MAX_LINES_SKIP
    assert _READ_FILE_MAX_BYTES == _MAX_FILE_MB * 1024 * 1024
