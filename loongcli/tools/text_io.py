"""文件读写工具共用的文本编码探测、换行风格保真与可写路径校验。

统一收口 read_file / write_file / edit_file 的字节级读写行为：
1. 编码探测默认基于完整文件字节（allow_truncated=False），避免 4KB 采样截断或后段 GBK 崩溃；
2. 读取已有文件时记录原 encoding 与 newline_style（LF / CRLF / None）；
3. 写回时先在内存中完成换行归一与目标编码序列化，通过后再落盘，既消除 Windows 默认
   CRLF 改写、\\r\\r\\n 与双 BOM，也保证出现超界字符（UnicodeEncodeError）时原文件零截断损坏。
"""
from __future__ import annotations

import ntpath
import os
import re
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

_FALLBACK_ENCODINGS = ("utf-8", "gbk", "cp936", "latin-1")

# Windows Win32 命名空间保留设备名（兼容 Python 3.12 无 ntpath.isreserved 的环境，含上标 ¹²³）
_WIN_RESERVED_RE = re.compile(
    r"^(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9\xb9\xb2\xb3])(?:\..*)?$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class TextFileState:
    """已存在文本文件的读取快照。"""

    raw_text: str
    content: str  # 统一将 \r\n 归一为 \n 后的文本，供匹配与编辑使用
    encoding: str
    newline_style: str | None  # "\r\n" | "\n" | None（无换行单行或空文件）


def decode_bytes(raw: bytes, *, allow_truncated: bool = False) -> tuple[str, str]:
    """按回退链解码字节流，返回 (解码文本, 实际编码名)。

    allow_truncated 仅用于固定长度头部采样（如旧单测的 4KB 样本探测）：
    只有当解码器报告 'unexpected end of data' 且错误终点恰在缓冲区末尾时，
    才视为多字节 UTF-8 字符在采样边界被腰斩；完整文件读取必须传 False。
    """
    if raw.startswith(b"\xef\xbb\xbf"):
        try:
            return raw.decode("utf-8-sig"), "utf-8-sig"
        except UnicodeDecodeError as e:
            if allow_truncated and e.reason == "unexpected end of data" and e.end == len(e.object):
                return e.object[: e.start].decode("utf-8"), "utf-8-sig"

    for enc in _FALLBACK_ENCODINGS:
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError as e:
            if (
                enc == "utf-8"
                and allow_truncated
                and e.reason == "unexpected end of data"
                and e.end == len(e.object)
            ):
                return e.object[: e.start].decode("utf-8"), "utf-8"
            continue
        except LookupError:
            continue
    return raw.decode("latin-1"), "latin-1"


def detect_newline_style(raw_text: str) -> str | None:
    """识别原文本的主导换行风格；不含任何 \\n 时返回 None。"""
    crlf = raw_text.count("\r\n")
    lf = raw_text.count("\n") - crlf
    if crlf == 0 and lf == 0:
        return None
    return "\r\n" if crlf > lf else "\n"


def read_text_file(p: Path) -> TextFileState:
    """一次性读取并完整解码已有文本文件，记录原编码与换行风格。"""
    raw = p.read_bytes()
    raw_text, enc = decode_bytes(raw, allow_truncated=False)
    nl = detect_newline_style(raw_text)
    return TextFileState(
        raw_text=raw_text,
        content=raw_text.replace("\r\n", "\n"),
        encoding=enc,
        newline_style=nl,
    )


def write_text_file(
    p: Path,
    content: str,
    *,
    encoding: str = "utf-8",
    newline_style: str | None = None,
) -> str | None:
    """按指定编码与换行风格保真落盘。成功返回 None，编码越界返回『错误：...』且不触碰原文件。"""
    if newline_style == "\r\n":
        out = content.replace("\r\n", "\n").replace("\n", "\r\n")
    elif newline_style == "\n":
        out = content.replace("\r\n", "\n")
    else:
        # 新文件或原文件无换行：保持调用方传入的 \n 或 \r\n 原样落盘，不触发系统默认转换
        out = content

    # utf-8-sig 编码器会无条件前置 BOM；若文本开头已带 U+FEFF，剥掉一个防止写出双 BOM
    if encoding == "utf-8-sig" and out.startswith("\ufeff"):
        out = out[1:]

    # 先在内存中完成编码：若出现原编码（如 gbk/latin-1）不支持的字符，立即报错返回，
    # 绝不先 open("w") 把磁盘原文件截断成 0 字节再抛异常。
    try:
        raw_out = out.encode(encoding)
    except UnicodeEncodeError as e:
        bad_ch = e.object[e.start : e.end]
        codepoints = " ".join(f"U+{ord(c):04X}" for c in bad_ch)
        return (
            f"错误：原文件编码为 {encoding}，新内容包含无法按 {encoding} 编码的字符 "
            f"{bad_ch!r}（{codepoints}），文件未修改。"
            f"请移除或替换该字符后重试，或使用 shell 工具显式转换文件编码。"
        )

    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(raw_out)
    return None


def is_windows_reserved_path(path: str) -> bool:
    """判断路径中是否包含 Windows Win32 保留设备名（NUL/CON/PRN/AUX/COM1..9/LPT1..9 等）。"""
    if hasattr(ntpath, "isreserved") and ntpath.isreserved(path):
        return True
    win_path = PureWindowsPath(path)
    anchor = win_path.anchor
    for part in win_path.parts:
        if part == anchor:
            continue
        # 去掉 NTFS 备用数据流后缀（如 NUL:stream）与末尾空格/句点（Win32 路径归一规则）
        stem = part.split(":", 1)[0].rstrip(" .")
        if _WIN_RESERVED_RE.match(stem):
            return True
    return False


def validate_writable_path(path: str) -> str | None:
    """写文件前的目标路径合法性检查。合法返回 None，非法返回『错误：...』。"""
    if not path or not path.strip():
        return "错误：文件路径不能为空"
    if path.endswith("/") or (os.name == "nt" and path.endswith("\\")):
        return f"错误：'{path}' 是目录路径，无法作为文件写入"
    if os.name == "nt" and is_windows_reserved_path(path):
        return f"错误：'{path}' 包含 Windows 保留设备名，无法作为普通文件写入"
    p = Path(path)
    if p.is_dir():
        return f"错误：'{path}' 是目录，无法作为文件写入"
    if p.exists() and not p.is_file():
        return f"错误：'{path}' 不是普通文件，无法写入"
    return None
