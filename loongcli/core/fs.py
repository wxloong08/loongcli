"""跨平台原子文件写入辅助：同目录临时文件 + os.replace + Windows 瞬时读锁/杀软占用短退避重试。"""
from __future__ import annotations

import os
import time
import uuid
from pathlib import Path

# Windows 下 /web 多线程并发读取或 Defender 实时扫描会短暂锁住目标文件，触发 WinError 5/32 PermissionError
_REPLACE_RETRY_DELAYS = (0.015, 0.04, 0.10)


def replace_with_retry(src: Path, dst: Path) -> None:
    """执行 os.replace(src, dst)；遇瞬时 PermissionError 时按 15ms / 40ms / 100ms 短退避重试 3 次。"""
    for delay in _REPLACE_RETRY_DELAYS:
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            time.sleep(delay)
    os.replace(src, dst)


def atomic_write_text(path: Path, content: str, *, ensure_parent: bool = False) -> None:
    """同目录 .tmp 写入 + replace_with_retry 原子替换，失败时尽力清理临时文件防残留。"""
    if ensure_parent:
        path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(content, encoding="utf-8", newline="\n")
        replace_with_retry(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
