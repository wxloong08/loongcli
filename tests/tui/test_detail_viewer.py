"""Ctrl+O 全屏详情视图（DetailStore + DetailViewer）单测。"""
from __future__ import annotations

import json
import re

from rich.cells import cell_len

from loongcli.core.messages import injected
from loongcli.tui.detail_viewer import DetailStore, DetailViewer

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def _strip(s: str) -> str:
    return _ANSI_RE.sub("", s)


def test_empty_store_renders_friendly_hint_within_viewport():
    store = DetailStore()
    viewer = DetailViewer(store)
    frame = viewer.render(width=80, rows=24)
    lines = frame.split("\n")
    # viewport_rows = rows - 2 = 22（底栏 2 行归 InputBar._toolbar）
    assert len(lines) == 22
    plain = _strip(frame)
    assert "loongcli 详情视图" in plain
    assert "还没有可展开的思考过程或工具调用记录" in plain
    assert all(cell_len(_strip(l)) <= 79 for l in lines)


def test_live_turn_records_thinking_tools_diff_and_navigation():
    store = DetailStore()
    store.start_turn("排查 parser 转义竖线 bug")
    store.append_thinking("第一段推理：检查 split_row。\n")
    store.append_thinking("第二段推理：反斜杠计数奇偶。")
    store.finish_thinking(3.4)

    store.start_tool("read_file", {"path": "mdtable/parser.py"})
    store.finish_tool("read_file", "\n".join(f"{i}\tline_{i}" for i in range(1, 45)), elapsed_secs=0.1)

    store.start_tool("edit_file", {
        "path": "mdtable/parser.py",
        "old_string": "parts = row.split('|')",
        "new_string": "parts = _split_escaped(row)",
    })
    store.finish_tool("edit_file", "成功编辑 mdtable/parser.py", elapsed_secs=0.2)

    store.start_tool("shell", {"command": "python -m pytest -q --tb=short"})
    store.append_live_output("running pytest...")
    # 运行中途滚到底部也应能看到实时输出行
    viewer = DetailViewer(store)
    _ = viewer.render(width=90, rows=20)
    viewer.scroll_to_bottom()
    mid_plain = _strip(viewer.render(width=90, rows=20))
    assert "running pytest..." in mid_plain and "执行中…" in mid_plain

    store.finish_tool("shell", "...............\n15 passed in 0.04s\n[exit code: 0]", elapsed_secs=1.2)

    from pathlib import Path

    viewer.scroll_to_top()
    full_plain = _strip(viewer.render(width=90, rows=24))
    assert "本轮 #1/1 · 共 4 步" in full_plain
    assert "[1] ○ 思考过程 (3s)" in full_plain
    assert "第二段推理：反斜杠计数奇偶" in full_plain
    assert f"[2] ● read_file({Path('mdtable') / 'parser.py'})" in full_plain

    # 跳步：] 依次跳到第 2、3、4 步
    assert viewer.scroll_offset == 0
    viewer.jump_step(1)
    off2 = viewer.scroll_offset
    assert off2 > 0
    viewer.jump_step(1)
    off3 = viewer.scroll_offset
    assert off3 > off2
    p3 = _strip(viewer.render(width=90, rows=16))
    assert "-parts = row.split('|')" in p3 or "+parts = _split_escaped(row)" in p3
    viewer.jump_step(-1)
    assert viewer.scroll_offset == off2

    # 首尾滚动
    viewer.scroll_to_bottom()
    bottom_plain = _strip(viewer.render(width=90, rows=16))
    assert "15 passed in 0.04s" in bottom_plain
    viewer.scroll_to_top()
    assert viewer.scroll_offset == 0


def test_scope_toggle_and_search_filter():
    store = DetailStore()
    store.start_turn("第一轮只读调研")
    store.start_tool("read_file", {"path": "alpha.py"})
    store.finish_tool("read_file", "ALPHA_UNIQUE_TOKEN = 1")

    store.start_turn("第二轮跑测试")
    store.start_tool("shell", {"command": "pytest"})
    store.finish_tool("shell", "[exit code: 1]\nAssertionError: BETA_FAILURE_ANCHOR")

    viewer = DetailViewer(store)
    # 默认只看最新一轮（第 2 轮）
    p_latest = _strip(viewer.render(width=90, rows=20))
    assert "本轮 #2/2" in p_latest
    assert "BETA_FAILURE_ANCHOR" in p_latest
    assert "ALPHA_UNIQUE_TOKEN" not in p_latest

    # 按 a 切换到全部轮次
    viewer.toggle_scope()
    p_all = _strip(viewer.render(width=90, rows=30))
    assert "全部 2 轮 · 共 2 步" in p_all
    assert "ALPHA_UNIQUE_TOKEN" in p_all and "BETA_FAILURE_ANCHOR" in p_all

    # 搜索过滤：只命中含 BETA_FAILURE_ANCHOR 的步骤并高亮
    viewer.start_search()
    for ch in "BETA_FAILURE":
        viewer.type_search(ch)
    assert "搜索：BETA_FAILURE█" in viewer.toolbar_left()
    viewer.commit_search()
    raw_filtered = viewer.render(width=90, rows=24)
    p_filtered = _strip(raw_filtered)
    assert "ALPHA_UNIQUE_TOKEN" not in p_filtered
    assert "BETA_FAILURE_ANCHOR" in p_filtered
    assert "\x1b[7;33mBETA_FAILURE\x1b[0m" in raw_filtered

    # 无匹配搜索提示 + cancel_search 恢复
    viewer.start_search()
    viewer.query = "NO_SUCH_KEYWORD_XYZ"
    p_none = _strip(viewer.render(width=90, rows=20))
    assert "没有匹配「NO_SUCH_KEYWORD_XYZ」" in p_none
    viewer.cancel_search()
    assert viewer.query == "" and not viewer.searching


def test_load_from_messages_restores_reasoning_and_skips_injected():
    from loongcli.core.messages import MEMORY_REMINDER, PLAN_MODE_REMINDER

    messages = [
        {"role": "system", "content": "sys"},
        injected("user", "[对话历史摘要]\n旧摘要", "compact"),
        injected("assistant", "好的", "compact"),
        {"role": "user", "content": "修一下端口检查" + MEMORY_REMINDER + PLAN_MODE_REMINDER},
        {
            "role": "assistant",
            "content": None,
            "_reasoning": "先用只读命令看监听端口",
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "shell", "arguments": json.dumps({"command": "netstat -ano"})},
            }],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "TCP 127.0.0.1:8765 LISTENING"},
        {"role": "assistant", "content": "8765 正在监听。"},
    ]
    store = DetailStore()
    store.load_from_messages(messages)
    assert len(store.turns) == 1
    assert store.turns[0].user_prompt == "修一下端口检查"
    assert len(store.turns[0].items) == 2
    assert store.turns[0].items[0].kind == "thinking"
    assert "先用只读命令看监听端口" in store.turns[0].items[0].body
    assert store.turns[0].items[1].tool_name == "shell"
    assert "8765 LISTENING" in store.turns[0].items[1].body


def test_cjk_and_warning_glyph_wrapping_never_exceeds_safe_width():
    store = DetailStore()
    store.start_turn("测试超长中文与⚠️防盖字折行" * 4)
    store.start_tool("shell", {"command": "echo " + "中文双宽字符与⚠️告警混合参数\t制表符" * 5})
    store.finish_tool("shell", "⚠️紧贴中文输出行" * 12)

    viewer = DetailViewer(store)
    for width in (50, 80, 120):
        frame = viewer.render(width=width, rows=24)
        rows = frame.split("\n")
        assert len(rows) == 22
        for ln in rows:
            plain = _strip(ln)
            assert "\ufe0f" not in plain and "\t" not in plain
            assert cell_len(plain) <= width - 1, (width, cell_len(plain), plain)
