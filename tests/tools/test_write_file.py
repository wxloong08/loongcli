import pytest
from pathlib import Path
from loongcli.tools.write_file import WriteFileTool


@pytest.fixture
def tool():
    return WriteFileTool()


@pytest.mark.asyncio
async def test_write_new_file(tool, tmp_path):
    target = str(tmp_path / "new.txt")
    result = await tool.execute(path=target, content="hello world")
    assert "成功" in result
    assert Path(target).read_text(encoding="utf-8") == "hello world"


@pytest.mark.asyncio
async def test_write_creates_parent_dirs(tool, tmp_path):
    target = str(tmp_path / "sub" / "deep" / "file.txt")
    result = await tool.execute(path=target, content="nested")
    assert Path(target).exists()
    assert Path(target).read_text(encoding="utf-8") == "nested"


@pytest.mark.asyncio
async def test_write_overwrites_existing(tool, tmp_path):
    target = tmp_path / "exist.txt"
    target.write_text("old", encoding="utf-8")
    result = await tool.execute(path=str(target), content="new")
    assert target.read_text(encoding="utf-8") == "new"


def test_tool_schema(tool):
    assert tool.name == "write_file"
    assert "path" in tool.parameters["properties"]
    assert "content" in tool.parameters["properties"]


@pytest.mark.asyncio
async def test_write_rejects_oversized_content(tool, tmp_path, monkeypatch):
    """Content exceeding _MAX_CONTENT_SIZE should be rejected."""
    import loongcli.tools.write_file as mod

    monkeypatch.setattr(mod, "_MAX_CONTENT_SIZE", 100)
    result = await tool.execute(
        path=str(tmp_path / "big.txt"),
        content="x" * 200,
    )
    assert "过大" in result or "错误" in result
    assert not (tmp_path / "big.txt").exists()


# ── 2026-12-20 候选缺陷回归（缺陷 6、7 + 方案 B 编码越界保护）──────────


@pytest.mark.asyncio
async def test_write_directory_and_empty_path_return_non_retryable_error(tool, tmp_path):
    """缺陷 6a：目录、空串、空白串或末尾斜杠路径直接返回『错误：...』，不抛可重试 ToolError。"""
    sub = tmp_path / "adir"
    sub.mkdir()
    for bad in ("", "   ", ".", str(sub), str(tmp_path / "trailing") + "/"):
        result = await tool.execute(path=bad, content="hello")
        assert result.startswith("错误：")


def test_windows_reserved_device_detection():
    """缺陷 6b：Windows 保留设备名（裸名、带扩展名、子目录组件、NTFS 流）准确识别，正常文件名不误杀。"""
    from loongcli.tools.text_io import is_windows_reserved_path

    for reserved in ("NUL", "con", "PRN", "aux", "COM1", "LPT9", "CONIN$", r"a\b\nul.txt", "sub/CON.py", "NUL:stream"):
        assert is_windows_reserved_path(reserved), f"should reject {reserved}"

    for normal in ("null.txt", "config.py", "auxiliary.md", "com10.txt", "a/b/normal.py"):
        assert not is_windows_reserved_path(normal), f"should allow {normal}"


@pytest.mark.asyncio
async def test_write_windows_device_names_rejected(tool, tmp_path):
    """缺陷 6b：Windows 下向 NUL / CON / nul.txt 写入必须拒绝，不能丢进设备黑洞后谎报成功。"""
    import os

    if os.name != "nt":
        pytest.skip("Windows-only device reservation check")
    for dev in ("NUL", "CON", str(tmp_path / "NUL"), str(tmp_path / "nul.txt")):
        result = await tool.execute(path=dev, content="hello")
        assert result.startswith("错误：") and "保留设备名" in result


@pytest.mark.asyncio
async def test_write_new_file_preserves_lf_and_does_not_double_crlf(tool, tmp_path):
    """缺陷 7a：新建 .sh 保持纯 LF（不被 Windows 默认改 CRLF），显式 \\r\\n 内容也不变成 \\r\\r\\n。"""
    sh = tmp_path / "deploy.sh"
    res_sh = await tool.execute(path=str(sh), content="#!/bin/bash\necho ok\n")
    assert "成功" in res_sh
    assert sh.read_bytes() == b"#!/bin/bash\necho ok\n"

    crlf = tmp_path / "win.bat"
    res_bat = await tool.execute(path=str(crlf), content="@echo off\r\necho hi\r\n")
    assert "成功" in res_bat
    assert crlf.read_bytes() == b"@echo off\r\necho hi\r\n"


@pytest.mark.asyncio
async def test_write_overwrite_preserves_existing_newline_bom_and_gbk(tool, tmp_path):
    """缺陷 7b：覆写已有 LF / CRLF / utf-8-sig / GBK 文件时，保留原换行风格、单 BOM 与原编码。"""
    lf = tmp_path / "lf.py"
    lf.write_bytes(b"a = 1\nb = 2\n")
    await tool.execute(path=str(lf), content="a = 10\r\nb = 20\r\n")
    assert lf.read_bytes() == b"a = 10\nb = 20\n"

    crlf = tmp_path / "crlf.py"
    crlf.write_bytes(b"a = 1\r\nb = 2\r\n")
    await tool.execute(path=str(crlf), content="a = 10\nb = 20\n")
    assert crlf.read_bytes() == b"a = 10\r\nb = 20\r\n"

    bom = tmp_path / "bom.txt"
    bom.write_bytes(b"\xef\xbb\xbfold\nline\n")
    # 即便新内容开头自带 \ufeff 也不写出双 BOM
    await tool.execute(path=str(bom), content="\ufeffnew\nline\n")
    assert bom.read_bytes() == b"\xef\xbb\xbfnew\nline\n"

    gbk = tmp_path / "gbk.txt"
    gbk.write_bytes("旧内容\r\n第二行\r\n".encode("gbk"))
    await tool.execute(path=str(gbk), content="新内容\n第二行\n")
    assert gbk.read_bytes() == "新内容\r\n第二行\r\n".encode("gbk")


@pytest.mark.asyncio
async def test_write_overwrite_gbk_unencodable_char_rejects_without_truncating(tool, tmp_path):
    """方案 B：覆写 GBK 文件时若含 GBK 不支持的字符（如 U+2713 '✓'），报错指明字符且原文件零损坏。"""
    gbk = tmp_path / "legacy.txt"
    original_bytes = "中文配置项=1\r\n".encode("gbk")
    gbk.write_bytes(original_bytes)

    result = await tool.execute(path=str(gbk), content="中文配置项=1 ✓\n")
    assert result.startswith("错误：")
    assert "gbk" in result and "U+2713" in result
    assert gbk.read_bytes() == original_bytes
