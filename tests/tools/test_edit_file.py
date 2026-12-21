import pytest
from pathlib import Path
from loongcli.tools.edit_file import EditFileTool, _diff_stats


@pytest.fixture
def tool():
    return EditFileTool()


@pytest.fixture
def sample_file(tmp_path):
    f = tmp_path / "code.py"
    f.write_text("def hello():\n    print('hello')\n    return True\n", encoding="utf-8")
    return str(f)


@pytest.mark.asyncio
async def test_edit_replaces_string(tool, sample_file):
    result = await tool.execute(path=sample_file, old_string="print('hello')", new_string="print('world')")
    assert "成功" in result
    content = Path(sample_file).read_text(encoding="utf-8")
    assert "print('world')" in content
    assert "print('hello')" not in content


@pytest.mark.asyncio
async def test_edit_old_string_not_found(tool, sample_file):
    result = await tool.execute(path=sample_file, old_string="nonexistent string", new_string="replacement")
    assert "未找到" in result


@pytest.mark.asyncio
async def test_edit_multiple_matches_fails(tool, tmp_path):
    f = tmp_path / "dup.txt"
    f.write_text("aaa\nbbb\naaa\n", encoding="utf-8")
    result = await tool.execute(path=str(f), old_string="aaa", new_string="ccc")
    assert "多处匹配" in result or "2" in result


@pytest.mark.asyncio
async def test_edit_nonexistent_file(tool):
    result = await tool.execute(path="/nonexistent/file.txt", old_string="a", new_string="b")
    assert "错误" in result


def test_tool_schema(tool):
    assert tool.name == "edit_file"
    assert "old_string" in tool.parameters["properties"]
    assert "new_string" in tool.parameters["properties"]


# ── fuzzy match tests ──


@pytest.mark.asyncio
async def test_strip_match_finds_whitespace_variant(tool, tmp_path):
    """old_string with extra surrounding whitespace should match after strip."""
    f = tmp_path / "code.py"
    f.write_text("def hello():\n    print('hello')\n", encoding="utf-8")
    # original has no leading space, old_string has extra spaces
    result = await tool.execute(
        path=str(f),
        old_string="  print('hello')  ",
        new_string="print('world')",
    )
    assert "成功" in result
    assert "print('world')" in f.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_normalize_whitespace_match(tool, tmp_path):
    """Collapsed whitespace should match spread-out whitespace."""
    f = tmp_path / "code.py"
    f.write_text("def   hello(  ):\n    return   True\n", encoding="utf-8")
    result = await tool.execute(
        path=str(f),
        old_string="def hello( ):",
        new_string="def hello():",
    )
    assert "成功" in result
    content = f.read_text(encoding="utf-8")
    assert "def hello():" in content


@pytest.mark.asyncio
async def test_fuzzy_auto_replace_high_similarity(tool, tmp_path):
    """High similarity (> 0.85) single-line match → auto-replace."""
    f = tmp_path / "code.py"
    f.write_text("import os\nimport systeem\nimport json\n", encoding="utf-8")
    result = await tool.execute(
        path=str(f),
        old_string="import system",
        new_string="import sys",
    )
    assert "成功" in result
    assert "fuzzy" in result.lower()
    content = f.read_text(encoding="utf-8")
    assert "import sys\n" in content
    assert "import systeem" not in content


@pytest.mark.asyncio
async def test_fuzzy_candidate_shown_medium_similarity(tool, tmp_path):
    """Medium similarity (0.6-0.85) → show candidate, don't modify."""
    f = tmp_path / "code.py"
    original = "def calculate_total(items):\n    return sum(items)\n"
    f.write_text(original, encoding="utf-8")
    result = await tool.execute(
        path=str(f),
        old_string="def compute_total(elements):",  # different words
        new_string="def calc_total(items):",
    )
    assert "未找到精确匹配" in result or "疑似" in result
    assert "文件未被修改" in result
    assert f.read_text(encoding="utf-8") == original


@pytest.mark.asyncio
async def test_fuzzy_below_threshold_shows_closest_lines(tool, tmp_path):
    """Very low similarity (< 0.6) → error with closest lines."""
    f = tmp_path / "code.py"
    f.write_text("x = 1\ny = 2\nz = 3\n", encoding="utf-8")
    result = await tool.execute(
        path=str(f),
        old_string="def main():",
        new_string="def run():",
    )
    assert "未找到" in result or "错误" in result
    # Should mention line numbers or content hints
    assert any(word in result for word in ["行", "line", "x", "y"])


@pytest.mark.asyncio
async def test_fuzzy_ambiguous_two_close_matches(tool, tmp_path):
    """Two matches with close scores → ambiguous, show both."""
    f = tmp_path / "code.py"
    f.write_text(
        "def handle_request(req):\n    pass\n\ndef handle_response(res):\n    pass\n",
        encoding="utf-8",
    )
    result = await tool.execute(
        path=str(f),
        old_string="def handle_event(evt):",
        new_string="def handle(evt):",
    )
    # Should show candidates, not auto-replace
    assert "文件未被修改" in result
    assert "候" in result  # 候选


@pytest.mark.asyncio
async def test_fuzzy_multi_line_auto_replace(tool, tmp_path):
    """Multi-line fuzzy match with high similarity → auto-replace."""
    f = tmp_path / "code.py"
    f.write_text(
        "def greet(name):\n"
        "    # say hello\n"
        "    print('hello', name)\n"
        "    return True\n",
        encoding="utf-8",
    )
    result = await tool.execute(
        path=str(f),
        old_string="def greet(name):\n    # say hello\n    print('hello', name)",
        new_string="def greet(name, lang='en'):\n    # greet\n    print('hello', name, lang)",
    )
    assert "成功" in result
    content = f.read_text(encoding="utf-8")
    assert "def greet(name, lang='en')" in content


@pytest.mark.asyncio
async def test_fuzzy_skips_when_old_string_too_long(tool, tmp_path):
    """old_string > 1000 chars → skip fuzzy, direct error."""
    f = tmp_path / "code.py"
    f.write_text("short\n", encoding="utf-8")
    huge_old = "x" * 1001
    result = await tool.execute(path=str(f), old_string=huge_old, new_string="y")
    assert "未找到" in result or "错误" in result
    assert "fuzzy" not in result.lower()


@pytest.mark.asyncio
async def test_fuzzy_empty_file(tool, tmp_path):
    """Empty file → clean error."""
    f = tmp_path / "empty.py"
    f.write_text("", encoding="utf-8")
    result = await tool.execute(path=str(f), old_string="anything", new_string="x")
    assert "空" in result or "错误" in result


class TestDiffStats:
    def test_pure_addition(self):
        result = _diff_stats("a\n", "a\nb\nc\n")
        assert "添加 2 行" in result
        assert "删除" not in result

    def test_pure_deletion(self):
        result = _diff_stats("a\nb\nc\n", "a\n")
        assert "删除 2 行" in result
        assert "添加" not in result

    def test_replacement(self):
        result = _diff_stats("old line\n", "new line\n")
        assert "添加 1 行" in result
        assert "删除 1 行" in result

    def test_mixed_add_and_delete(self):
        result = _diff_stats("a\nb\nc\n", "a\nx\ny\nz\n")
        assert "添加" in result
        assert "删除" in result

    def test_no_change(self):
        result = _diff_stats("same\n", "same\n")
        assert result == ""

    def test_empty_to_content(self):
        result = _diff_stats("", "new\nlines\n")
        assert "添加 2 行" in result

    def test_content_to_empty(self):
        result = _diff_stats("old\nlines\n", "")
        assert "删除 2 行" in result

    def test_both_empty(self):
        assert _diff_stats("", "") == ""


# ── 编码一致性（GBK / UTF-8-BOM 往返）──────────────────────────────

@pytest.mark.asyncio
async def test_edit_gbk_file_preserves_gbk(tool, tmp_path):
    """GBK 文件能改，且写回仍是 GBK（此前硬编码 utf-8 会 UnicodeDecodeError）。"""
    f = tmp_path / "gbk.py"
    f.write_bytes("# 你好\nx = 1\n".encode("gbk"))
    result = await tool.execute(path=str(f), old_string="x = 1", new_string="x = 2")
    assert "成功" in result
    # 仍是合法 GBK 且中文完好、修改生效
    text = f.read_bytes().decode("gbk")
    assert "你好" in text
    assert "x = 2" in text


@pytest.mark.asyncio
async def test_edit_utf8_bom_preserves_bom(tool, tmp_path):
    """UTF-8-BOM 文件编辑后 BOM 不被剥离。"""
    f = tmp_path / "bom.py"
    f.write_bytes(b"\xef\xbb\xbf" + "s = 'a'\n".encode("utf-8"))
    result = await tool.execute(path=str(f), old_string="s = 'a'", new_string="s = 'b'")
    assert "成功" in result
    raw = f.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")  # BOM 保留
    assert "s = 'b'" in raw.decode("utf-8-sig")


# ── 2026-12-20 候选缺陷回归（缺陷 8~13 + 方案 B 编码越界保护）─────────


@pytest.mark.asyncio
async def test_edit_empty_or_whitespace_only_old_string_rejected_cleanly(tool, tmp_path):
    """缺陷 8：old_string 为 '' 或纯空白 '\\n\\n' 时，不产生 N+1 假匹配，也不向空文件静默写入。"""
    non_empty = tmp_path / "a.txt"
    non_empty.write_text("x" * 200, encoding="utf-8")
    r_empty_old = await tool.execute(path=str(non_empty), old_string="", new_string="injected")
    assert r_empty_old.startswith("错误：") and "201" not in r_empty_old

    r_ws_old = await tool.execute(path=str(non_empty), old_string="\n\n", new_string="injected")
    assert r_ws_old.startswith("错误：") and "201" not in r_ws_old
    assert non_empty.read_text(encoding="utf-8") == "x" * 200

    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("", encoding="utf-8")
    for bad_old in ("", "\n\n", "   "):
        res = await tool.execute(path=str(empty_file), old_string=bad_old, new_string="injected")
        assert res.startswith("错误：")
        assert empty_file.read_text(encoding="utf-8") == ""


@pytest.mark.asyncio
async def test_edit_strip_match_aligns_indentation_and_newlines(tool, tmp_path):
    """缺陷 9：strip 回退匹配成功时，既不让原有缩进翻倍，也不在首尾多产生空行。"""
    js = tmp_path / "app.js"
    js.write_bytes(b"function foo() {\n    const x = 1;\n    return x;\n}\n")
    res = await tool.execute(
        path=str(js),
        old_string="\n    const x = 1;\n\n",
        new_string="    const x = 2;\n",
    )
    assert "成功" in res
    assert js.read_bytes() == b"function foo() {\n    const x = 2;\n    return x;\n}\n"

    # 模型把 4 空格缩进错写成 6 空格时，也能重对齐回原文件的 4 空格而不翻倍成 10 空格
    py = tmp_path / "indent.py"
    py.write_bytes(b"def f():\n    a = 1\n    return a\n")
    res2 = await tool.execute(
        path=str(py),
        old_string="      a = 1\n",
        new_string="      a = 2\n",
    )
    assert "成功" in res2
    assert py.read_bytes() == b"def f():\n    a = 2\n    return a\n"


@pytest.mark.asyncio
async def test_edit_preserves_lf_crlf_and_prevents_double_cr_or_double_bom(tool, tmp_path):
    """缺陷 10：LF 文件在 Windows 上不被改成 CRLF；new_string 含 \\r\\n 不变 \\r\\r\\n；首字符 \\ufeff 不写出双 BOM。"""
    lf = tmp_path / "lf.py"
    lf.write_bytes(b"a = 1\nb = 2\n")
    await tool.execute(path=str(lf), old_string="a = 1", new_string="a = 10")
    assert lf.read_bytes() == b"a = 10\nb = 2\n"

    crlf = tmp_path / "crlf.py"
    crlf.write_bytes(b"a = 1\r\nb = 2\r\n")
    await tool.execute(path=str(crlf), old_string="a = 1", new_string="a = 10\r\nc = 3")
    assert crlf.read_bytes() == b"a = 10\r\nc = 3\r\nb = 2\r\n"

    bom = tmp_path / "bom.txt"
    bom.write_bytes(b"\xef\xbb\xbfhello\n")
    await tool.execute(path=str(bom), old_string="hello", new_string="\ufeffworld")
    assert bom.read_bytes() == b"\xef\xbb\xbfworld\n"


@pytest.mark.asyncio
async def test_edit_gbk_unencodable_char_rejects_without_modifying(tool, tmp_path):
    """方案 B：编辑 GBK 文件引入超界字符时返回明确错误且原文件字节不变。"""
    f = tmp_path / "gbk_cfg.txt"
    orig = "标题=测试\n状态=正常\n".encode("gbk")
    f.write_bytes(orig)

    res = await tool.execute(path=str(f), old_string="状态=正常", new_string="状态=完成 ✓")
    assert res.startswith("错误：") and "gbk" in res and "U+2713" in res
    assert f.read_bytes() == orig


@pytest.mark.asyncio
async def test_edit_identical_old_and_new_short_circuits_without_fuzzy_mutation(tool, tmp_path):
    """缺陷 11：old_string == new_string 时直接短路报错，不写盘，更不能经 fuzzy 篡改近似行。"""
    f_exact = tmp_path / "exact.py"
    f_exact.write_bytes(b"x = 1\n")
    r1 = await tool.execute(path=str(f_exact), old_string="x = 1", new_string="x = 1")
    assert r1.startswith("错误：")
    assert f_exact.read_bytes() == b"x = 1\n"

    f_fuzzy = tmp_path / "approx.py"
    f_fuzzy.write_bytes(b"import systeem\n")
    r2 = await tool.execute(path=str(f_fuzzy), old_string="import system", new_string="import system")
    assert r2.startswith("错误：")
    assert f_fuzzy.read_bytes() == b"import systeem\n"


@pytest.mark.asyncio
async def test_edit_diff_stats_accurate_on_inline_delete_split_merge_and_fuzzy_gap(tool, tmp_path):
    """缺陷 12：行内删词、通过尾 \\n 拆合行、以及 fuzzy 跨空行窗口均报告真实行增删数。"""
    # 12a: 行内删掉修饰词 "async "，文件仍是 1 行被改（+1/-1），不能错报成「删除 1 行」
    f1 = tmp_path / "inline.py"
    f1.write_text("async def run():\n    pass\n", encoding="utf-8")
    r1 = await tool.execute(path=str(f1), old_string="async ", new_string="")
    assert "添加 1 行，删除 1 行" in r1

    # 12b: 尾 \n 拆行（1 行拆成 2 行 → 添加 2 行，删除 1 行）
    f2 = tmp_path / "split.txt"
    f2.write_text("alpha beta\n", encoding="utf-8")
    r2 = await tool.execute(path=str(f2), old_string="alpha ", new_string="alpha\n")
    assert "添加 2 行，删除 1 行" in r2

    # 12c: 删 \n 合行（2 行合成 1 行 → 添加 1 行，删除 2 行）
    r3 = await tool.execute(path=str(f2), old_string="alpha\n", new_string="alpha ")
    assert "添加 1 行，删除 2 行" in r3

    # 12d: fuzzy 跨空行窗口（文件中 3 行被替换为 2 行 → 添加 1 行，删除 2 行）
    f4 = tmp_path / "fuzzy_gap.py"
    f4.write_text(
        "def very_long_function_name_for_high_similarity(arg_one, arg_two):\n"
        "\n"
        "    return arg_one + arg_two + 100\n",
        encoding="utf-8",
    )
    r4 = await tool.execute(
        path=str(f4),
        old_string=(
            "def very_long_function_name_for_high_similarity(arg_one, arg_two):\n"
            "    return arg_one + arg_two + 100"
        ),
        new_string=(
            "def very_long_function_name_for_high_similarity(arg_one, arg_two):\n"
            "    return arg_one + arg_two + 200"
        ),
    )
    assert "成功" in r4 and "添加 1 行，删除 2 行" in r4


@pytest.mark.asyncio
async def test_fuzzy_locate_empty_string_and_overlapping_window_dedup(tool, tmp_path):
    """缺陷 13：_fuzzy_locate 空串不抛 IndexError；重叠多行窗口去重后不再把唯一匹配误判为歧义。"""
    from loongcli.tools.edit_file import _fuzzy_locate

    assert _fuzzy_locate(["hello\n", "world\n"], "") == []
    assert _fuzzy_locate([], "hello\n") == []

    file_lines = [
        "# calc\n",
        "# calc\n",
        "def compute_extremely_important_metric_value(x, y, z):\n",
        "    return (x * 100 + y * 200 + z * 300) / 600\n",
    ]
    old = (
        "# calc\n"
        "def compute_extremely_important_metric_value(x, y, z):\n"
        "    return (x * 100 + y * 200 + z * 300) / 601\n"
    )
    matches = _fuzzy_locate(file_lines, old)
    assert len(matches) == 1

    f = tmp_path / "overlap.py"
    f.write_text("".join(file_lines), encoding="utf-8")
    res = await tool.execute(path=str(f), old_string=old, new_string=old.replace("601", "700"))
    assert "成功" in res
    assert "/ 700\n" in f.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_fuzzy_candidate_and_ambiguous_rejections_have_error_prefix_and_no_fake_tui_diff(tool, tmp_path):
    """模糊匹配疑似候选或双候选歧义拒改时必须带『错误：』前缀，避免遥测漏记与 TUI 假成功绿点/伪 diff。"""
    from loongcli.core.agent import _is_tool_error_result
    from loongcli.tui.tool_display import result_lines

    f1 = tmp_path / "cand.py"
    f1.write_text("def calculate_total(items):\n    return sum(items)\n", encoding="utf-8")
    args1 = {
        "path": str(f1),
        "old_string": "def compute_total(elements):",
        "new_string": "def calc_total(items):",
    }
    res1 = await tool.execute(**args1)
    assert res1.startswith("错误：未找到精确匹配。")
    assert _is_tool_error_result("edit_file", res1, False) is True
    ok1, _ = result_lines("edit_file", args1, res1)
    assert ok1 is False

    f2 = tmp_path / "ambig.py"
    f2.write_text(
        "def handle_request(req):\n    pass\n\ndef handle_response(res):\n    pass\n",
        encoding="utf-8",
    )
    args2 = {
        "path": str(f2),
        "old_string": "def handle_event(evt):",
        "new_string": "def handle(evt):",
    }
    res2 = await tool.execute(**args2)
    assert res2.startswith("错误：未找到精确匹配。")
    assert _is_tool_error_result("edit_file", res2, False) is True
    ok2, _ = result_lines("edit_file", args2, res2)
    assert ok2 is False
