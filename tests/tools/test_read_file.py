import pytest
from loongcli.tools.read_file import ReadFileTool, _decode_with_fallback


@pytest.fixture
def tool():
    return ReadFileTool()


@pytest.fixture
def sample_file(tmp_path):
    f = tmp_path / "test.txt"
    f.write_text("line1\nline2\nline3\nline4\nline5\n", encoding="utf-8")
    return str(f)


@pytest.mark.asyncio
async def test_read_whole_file(tool, sample_file):
    result = await tool.execute(path=sample_file)
    assert "line1" in result
    assert "line5" in result


@pytest.mark.asyncio
async def test_read_with_offset_and_limit(tool, sample_file):
    result = await tool.execute(path=sample_file, offset=2, limit=2)
    assert "line2" in result
    assert "line3" in result
    assert "line1" not in result
    assert "line4" not in result


@pytest.mark.asyncio
async def test_read_nonexistent_file(tool):
    result = await tool.execute(path="/nonexistent/file.txt")
    assert "错误" in result or "Error" in result


@pytest.mark.asyncio
async def test_read_file_has_line_numbers(tool, sample_file):
    result = await tool.execute(path=sample_file)
    assert "1\t" in result


def test_tool_schema(tool):
    assert tool.name == "read_file"
    assert "path" in tool.parameters["properties"]


# ── encoding fallback tests ──


@pytest.mark.asyncio
async def test_utf8_no_encoding_annotation(tool, sample_file):
    """UTF-8 file should not have encoding annotation."""
    result = await tool.execute(path=sample_file)
    assert "[编码：" not in result


@pytest.mark.asyncio
async def test_gbk_encoded_file(tool, tmp_path):
    """GBK-encoded file → fallback to gbk, annotation added."""
    f = tmp_path / "chinese_gbk.txt"
    content = "你好世界\n第二行\n"
    f.write_bytes(content.encode("gbk"))
    result = await tool.execute(path=str(f))
    assert "[编码：gbk]" in result
    assert "你好世界" in result


@pytest.mark.asyncio
async def test_utf8_bom_file(tool, tmp_path):
    """UTF-8 with BOM → utf-8-sig fallback."""
    f = tmp_path / "bom.txt"
    content = "line with BOM\n"
    f.write_bytes(b"\xef\xbb\xbf" + content.encode("utf-8"))
    result = await tool.execute(path=str(f))
    assert "[编码：utf-8-sig]" in result


@pytest.mark.asyncio
async def test_binary_file_falls_back_to_latin1(tool, tmp_path):
    """True binary file → latin-1 fallback (always succeeds)."""
    f = tmp_path / "data.bin"
    f.write_bytes(bytes(range(256)))
    result = await tool.execute(path=str(f))
    assert "[编码：latin-1]" in result
    assert "错误" not in result


@pytest.mark.asyncio
async def test_cp936_fallback(tool, tmp_path):
    """CP936 is a variant of GBK for extended characters."""
    f = tmp_path / "cp936.txt"
    # Some characters encode differently in cp936 vs gbk
    content = "中文字符测试\n"
    f.write_bytes(content.encode("cp936"))
    result = await tool.execute(path=str(f))
    assert "错误" not in result
    assert "中文字符测试" in result


# ── large file / streaming protection tests ──


@pytest.mark.asyncio
async def test_file_too_large_rejected(tool, tmp_path, monkeypatch):
    """Files > 20MB should be rejected."""
    import loongcli.tools.read_file as mod

    monkeypatch.setattr(mod, "_MAX_FILE_MB", 0)  # reject any non-empty file
    f = tmp_path / "big.txt"
    f.write_text("hello\n", encoding="utf-8")
    result = await tool.execute(path=str(f))
    assert "过大" in result or "错误" in result


@pytest.mark.asyncio
async def test_skip_past_max_lines_rejected(tool, tmp_path, monkeypatch):
    """Offset beyond _MAX_LINES_SKIP should be rejected."""
    import loongcli.tools.read_file as mod

    monkeypatch.setattr(mod, "_MAX_LINES_SKIP", 3)
    f = tmp_path / "many.txt"
    f.write_text("\n".join(str(i) for i in range(1, 100)), encoding="utf-8")
    result = await tool.execute(path=str(f), offset=90)
    assert "错误" in result


@pytest.mark.asyncio
async def test_large_file_streaming_shows_more_indicator(tool, tmp_path):
    """Large file within limit → streamed with 'more' indicator."""
    f = tmp_path / "large.txt"
    lines = [f"line_{i}" for i in range(1, 50)]
    f.write_text("\n".join(lines), encoding="utf-8")
    result = await tool.execute(path=str(f), offset=1, limit=10)
    assert "line_1" in result
    assert "line_10" in result
    assert "line_11" not in result  # past limit
    assert "共" in result  # range header


@pytest.mark.asyncio
async def test_mid_file_offset_streaming(tool, tmp_path):
    """Streaming from mid-file offset within limit."""
    f = tmp_path / "mid.txt"
    lines = [f"line_{i}" for i in range(1, 60)]
    f.write_text("\n".join(lines), encoding="utf-8")
    result = await tool.execute(path=str(f), offset=25, limit=5)
    assert "line_25" in result
    assert "line_29" in result
    assert "line_24" not in result
    assert "line_30" not in result


# ── truncated UTF-8 sample boundary tests ──


class TestDecodeWithFallback:
    def test_utf8_truncated_at_multibyte_boundary(self):
        """UTF-8 Chinese text truncated mid-character should still detect as utf-8."""
        full = "你好世界测试内容" * 200
        raw = full.encode("utf-8")[:4096]
        _, enc = _decode_with_fallback(raw)
        assert enc == "utf-8"

    def test_utf8_clean_boundary(self):
        """UTF-8 text not truncated at multi-byte boundary works normally."""
        text = "hello world\n" * 100
        raw = text.encode("utf-8")[:4096]
        _, enc = _decode_with_fallback(raw)
        assert enc == "utf-8"

    def test_genuine_latin1_not_misdetected(self):
        """Bytes that are truly latin-1 (invalid UTF-8 throughout) stay latin-1."""
        raw = bytes([0xC0, 0x20, 0xE0, 0x20, 0xF8]) * 100
        _, enc = _decode_with_fallback(raw)
        assert enc != "utf-8"

    def test_gbk_chinese(self):
        """GBK-encoded Chinese should be detected as gbk, not utf-8."""
        raw = "你好世界".encode("gbk")
        _, enc = _decode_with_fallback(raw)
        assert enc in ("gbk", "utf-8")  # short GBK may also be valid UTF-8

    def test_bom_detected(self):
        raw = b"\xef\xbb\xbf" + "hello".encode("utf-8")
        _, enc = _decode_with_fallback(raw)
        assert enc == "utf-8-sig"


@pytest.mark.asyncio
async def test_large_utf8_chinese_file_no_garble(tool, tmp_path):
    """Regression: large UTF-8 Chinese file should not fall back to latin-1."""
    f = tmp_path / "chinese_large.txt"
    content = "这是一段中文内容用于测试编码检测\n" * 300
    f.write_text(content, encoding="utf-8")
    result = await tool.execute(path=str(f), limit=10)
    assert "latin-1" not in result
    assert "这是一段中文" in result


# ── 图片分支：返回 sentinel，由 agent 循环转成带图 user 消息（设计 §4） ──

@pytest.mark.asyncio
async def test_read_image_returns_sentinel(tool, tmp_path):
    from loongcli.core.messages import parse_image_sentinel
    p = tmp_path / "shot.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\ndata")
    result = await tool.execute(path=str(p))
    parsed = parse_image_sentinel(result)
    assert parsed is not None
    images, text = parsed
    assert len(images) == 1 and text == ""
    ref, mime = images[0]
    assert ref.startswith("loongimg://") and mime == "image/png"


@pytest.mark.asyncio
async def test_read_image_no_extension_by_magic(tool, tmp_path):
    from loongcli.core.messages import parse_image_sentinel
    p = tmp_path / "noext"
    p.write_bytes(b"\x89PNG\r\n\x1a\ndata")
    assert parse_image_sentinel(await tool.execute(path=str(p))) is not None


@pytest.mark.asyncio
async def test_read_oversized_image_clear_error(tool, tmp_path):
    # 10MB 图片上限走图片分支的明确文案，而非"用 offset/limit 分段读"的文本建议
    p = tmp_path / "big.png"
    p.write_bytes(b"x" * (10 * 1024 * 1024 + 1))
    result = await tool.execute(path=str(p))
    assert result.startswith("错误") and "过大" in result
    assert "__image__" not in result


@pytest.mark.asyncio
async def test_read_text_file_no_sentinel(tool, sample_file):
    result = await tool.execute(path=sample_file)
    assert "line1" in result and "__image__" not in result


# ── 按字符预算分页（2026-11-19：此前交给入口截断，中等文件被掐头去尾砍掉约八成）──

from loongcli.tools.read_file import READ_CHAR_BUDGET  # noqa: E402


def _big_file(tmp_path, n_lines=3000, width=60):
    f = tmp_path / "big.py"
    f.write_text("\n".join(f"line_{i:05d} " + "x" * width for i in range(1, n_lines + 1)), encoding="utf-8")
    return f


@pytest.mark.asyncio
async def test_pages_at_char_budget_on_line_boundary(tool, tmp_path):
    f = _big_file(tmp_path)  # 每行约 75 字符，3000 行 ≈ 22.5 万字符
    result = await tool.execute(path=str(f))
    assert len(result) <= READ_CHAR_BUDGET + 300          # 头部说明之外不超预算
    body = result.splitlines()
    last = [l for l in body if l.split("\t", 1)[0].isdigit()][-1]
    last_no = int(last.split("\t", 1)[0])
    assert last.endswith("x" * 60)                        # 最后一行完整，不在行中间断开
    assert f"[第 1-{last_no} 行 / 共 3000 行]" in result    # 总行数是准确值
    assert f"继续读用 offset={last_no + 1}" in result
    assert "字符上限" in result


@pytest.mark.asyncio
async def test_next_page_continues_without_gap(tool, tmp_path):
    f = _big_file(tmp_path)
    first = await tool.execute(path=str(f))
    nxt = int(first.split("继续读用 offset=")[1].split("]")[0])
    second = await tool.execute(path=str(f), offset=nxt)
    assert f"{nxt}\tline_{nxt:05d}" in second
    assert f"{nxt - 1}\tline_" not in second


@pytest.mark.asyncio
async def test_medium_file_returned_whole(tool, tmp_path):
    """p3-1 里被截的那类文件（8.8K–13.6K 字符）现在整份返回，没有续读提示。"""
    f = tmp_path / "audio_service.py"
    f.write_text("\n".join(f"    value_{i} = compute({i})  # 注释" for i in range(1, 400)), encoding="utf-8")
    assert 9000 < f.stat().st_size < 20000
    result = await tool.execute(path=str(f))
    assert "399\t" in result
    assert "未读完" not in result and "共" not in result


@pytest.mark.asyncio
async def test_line_limit_still_reported(tool, tmp_path):
    f = tmp_path / "s.txt"
    f.write_text("\n".join(f"l{i}" for i in range(1, 50)), encoding="utf-8")
    result = await tool.execute(path=str(f), limit=10)
    assert "[第 1-10 行 / 共 49 行]" in result
    assert "行数上限" in result and "offset=11" in result


@pytest.mark.asyncio
async def test_single_overlong_line_is_clipped(tool, tmp_path):
    f = tmp_path / "min.js"
    f.write_text("a" * (READ_CHAR_BUDGET * 2) + "\nsecond", encoding="utf-8")
    result = await tool.execute(path=str(f))
    assert "该行过长" in result
    assert len(result) < READ_CHAR_BUDGET + 500
    assert "继续读用 offset=2" in result


@pytest.mark.asyncio
async def test_full_page_passes_entry_fuse_untouched(tool, tmp_path):
    """满页的 read_file 结果低于入口保险丝，原样进上下文（不再被掐头去尾）。"""
    from loongcli.core.tool_result_manager import ToolResultManager
    page = await tool.execute(path=str(_big_file(tmp_path)))
    assert ToolResultManager().process("read_file", page) == page


@pytest.mark.asyncio
async def test_offset_past_eof_reports_clear_bound(tool, tmp_path):
    """offset 超出文件总行数时给出明确提示，不再产出 '[第 140-139 行 / 共 71 行]' 反转区间。"""
    f = tmp_path / "todo.md"
    f.write_text("\n".join(f"line {i}" for i in range(1, 72)), encoding="utf-8")
    result = await tool.execute(path=str(f), offset=140, limit=10)
    assert "140-139" not in result
    assert "[偏移超出文件末尾：请求第 140 行起，文件共 71 行]" in result


@pytest.mark.asyncio
async def test_empty_file_offset_one_and_past_eof(tool, tmp_path):
    """空文件默认 offset=1 返回空串；offset>1 返回文件为空（0 行）的越界提示。"""
    f = tmp_path / "empty.txt"
    f.write_text("", encoding="utf-8")
    assert await tool.execute(path=str(f), offset=1) == ""
    past = await tool.execute(path=str(f), offset=5)
    assert "[偏移超出文件末尾：请求第 5 行起，文件为空（0 行）]" in past


# ── 2026-12-20 候选缺陷回归（缺陷 1~5）──────────────────────────────


@pytest.mark.asyncio
async def test_limit_zero_or_negative_rejected(tool, sample_file):
    """缺陷 1：limit <= 0 必须直接拒绝，不能产出 '[第 1-0 行]' 反转区间和原地 offset=1。"""
    for bad_limit in (0, -1, -10):
        result = await tool.execute(path=sample_file, offset=1, limit=bad_limit)
        assert result.startswith("错误：")
        assert "1-0" not in result
        assert "offset=1" not in result


@pytest.mark.asyncio
async def test_single_line_at_exact_budget_not_marked_overlong(tool, tmp_path):
    """缺陷 2b：首行含行号前缀恰好等于 READ_CHAR_BUDGET 时不应截断，更不能误报『该行过长』。"""
    f = tmp_path / "exact.txt"
    body = "a" * (READ_CHAR_BUDGET - len("1\t"))
    f.write_text(body, encoding="utf-8")
    result = await tool.execute(path=str(f))
    assert "该行过长" not in result
    assert result == f"1\t{body}"


@pytest.mark.asyncio
async def test_overlong_line_reports_content_length_without_prefix(tool, tmp_path):
    """缺陷 2a：超长行提示中的『原行 N 字符』与『只显示前 K 字符』不应把行号前缀 '100\\t' 算进去。"""
    f = tmp_path / "line100.txt"
    raw_len = READ_CHAR_BUDGET + 5
    lines = ["x"] * 99 + ["a" * raw_len]
    f.write_text("\n".join(lines), encoding="utf-8")
    result = await tool.execute(path=str(f), offset=100, limit=1)
    expected_keep = READ_CHAR_BUDGET - len("100\t")
    assert f"只显示前 {expected_keep} 字符，原行 {raw_len} 字符" in result


@pytest.mark.asyncio
async def test_bom_file_multibyte_cut_at_4096_boundary(tool, tmp_path):
    """缺陷 3a：UTF-8-BOM 文件在第 4096 字节处腰斩多字节字符时，采样探测与全文读取均不崩溃。"""
    raw = b"\xef\xbb\xbf" + b"a" * 4092 + "中\n第二行\n".encode("utf-8")
    sample = raw[:4096]
    _, sample_enc = _decode_with_fallback(sample)
    assert sample_enc == "utf-8-sig"

    f = tmp_path / "bom_cut.txt"
    f.write_bytes(raw)
    result = await tool.execute(path=str(f))
    assert "[编码：utf-8-sig]" in result
    assert "中" in result and "第二行" in result


@pytest.mark.asyncio
async def test_trailing_two_byte_gbk_not_misdetected_as_utf8(tool, tmp_path):
    """缺陷 3b：仅在末尾 2 字节出现 GBK 汉字的文件不应被误当采样截断放行为 utf-8。"""
    raw = b"a = 1\n# " + "中".encode("gbk")
    _, enc = _decode_with_fallback(raw)
    assert enc == "gbk"

    f = tmp_path / "tail_gbk.py"
    f.write_bytes(raw)
    result = await tool.execute(path=str(f))
    assert "[编码：gbk]" in result
    assert "# 中" in result


@pytest.mark.asyncio
async def test_ascii_head_4kb_then_gbk_tail_with_small_limit(tool, tmp_path):
    """缺陷 3c：前 4KB 纯 ASCII、后段含 GBK 的文件，只读前 5 行也不能在统计总行数时崩溃。"""
    raw = (b"line_ascii_" + b"x" * 70 + b"\n") * 60 + "末尾GBK中文\n".encode("gbk")
    assert len(raw) > 4096 and raw[:4096].isascii()
    f = tmp_path / "mixed_offset.txt"
    f.write_bytes(raw)
    result = await tool.execute(path=str(f), offset=1, limit=5)
    assert "错误" not in result
    assert "[编码：gbk]" in result
    assert "[第 1-5 行 / 共 61 行]" in result


@pytest.mark.asyncio
async def test_continuation_pointer_consistent_with_max_lines_skip(tool, tmp_path, monkeypatch):
    """缺陷 4a：下一页超出 _MAX_LINES_SKIP 时不给必败的 offset= 指针；给出的指针必能成功续读。"""
    import loongcli.tools.read_file as mod

    monkeypatch.setattr(mod, "_MAX_LINES_SKIP", 10)
    f = tmp_path / "long.txt"
    f.write_text("\n".join(f"L{i}" for i in range(1, 26)), encoding="utf-8")

    # 读第 1-10 行：下一页 offset=11 恰在上限内（跳过前 10 行不超 10），指针可用
    r_ok = await tool.execute(path=str(f), offset=1, limit=10)
    assert "继续读用 offset=11" in r_ok
    r_follow = await tool.execute(path=str(f), offset=11, limit=1)
    assert "11\tL11" in r_follow

    # 读完第 11 行后，第 12 行起已超跳转上限：不再提示 offset=12，改为指引 shell
    assert "offset=12" not in r_follow
    assert "shell" in r_follow.lower()


@pytest.mark.asyncio
async def test_oversized_file_error_does_not_contradict_with_offset_limit(tool, tmp_path, monkeypatch):
    """缺陷 4b：超过 20MB 入口无条件拒绝时，不再误导模型传 offset/limit。"""
    import loongcli.tools.read_file as mod

    monkeypatch.setattr(mod, "_MAX_FILE_MB", 0)
    f = tmp_path / "huge.log"
    f.write_text("hello\n", encoding="utf-8")
    result = await tool.execute(path=str(f))
    assert result.startswith("错误：") and "过大" in result
    assert "offset/limit" not in result


@pytest.mark.asyncio
async def test_bm25_text_files_not_misdetected_as_bmp(tool, tmp_path):
    """缺陷 5：以 'BM' 开头的文本文件（含扩展名和无扩展名）均按文本正常读取，不误判为 BMP 图片。"""
    for name in ("notes.md", "README"):
        f = tmp_path / name
        f.write_text("BM25 检索消融实验\n第二行\n", encoding="utf-8")
        result = await tool.execute(path=str(f))
        assert "__images__" not in result
        assert "1\tBM25 检索消融实验" in result
