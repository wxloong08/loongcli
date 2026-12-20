"""TUI 测试夹具：屏蔽宿主环境 TERM=dumb 对 Rich 渲染的干扰。"""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_tui_term(monkeypatch):
    """非交互 shell（如 CI / 后台执行器）常将 TERM 设为 dumb，会导致 Rich：
    1. 忽略仅传 width 未传 height 的 Console(width=...) 强退为 80 列折行；
    2. 禁用 ANSI 光标控制使 Live 退化为追加空行。
    TUI 测试统一在标准 xterm-256color 下运行，保证结果与宿主终端无关。
    """
    monkeypatch.setenv("TERM", "xterm-256color")
