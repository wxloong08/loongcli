import pytest

from loongcli.core.messages import is_injected
from loongcli.tui.app import TUI


def test_tui_init():
    tui = TUI()
    assert tui.console is not None


class TestFormatToolResult:
    def setup_method(self):
        self.tui = TUI()

    def test_empty_result(self):
        assert self.tui._format_tool_result("shell", "") == ""

    def test_read_file_shows_line_count(self):
        content = "line1\nline2\nline3\n"
        result = self.tui._format_tool_result("read_file", content)
        assert "(3 行)" in result

    def test_read_file_single_line(self):
        result = self.tui._format_tool_result("read_file", "only one line")
        assert "(1 行)" in result

    def test_shell_pytest_passed(self):
        output = (
            "tests/test_foo.py ...\n"
            "=============== 4 passed in 0.02s ===============\n"
            "[exit code: 0]"
        )
        result = self.tui._format_tool_result("shell", output)
        assert "passed" in result
        assert "4 passed" in result

    def test_shell_pytest_failed(self):
        output = (
            "FAILED tests/test_foo.py::test_bar\n"
            "=============== 1 failed, 3 passed in 0.05s ===============\n"
            "[exit code: 1 — 一般错误]"
        )
        result = self.tui._format_tool_result("shell", output)
        assert "failed" in result

    def test_shell_error_keyword(self):
        output = "SyntaxError: invalid syntax\n[exit code: 1]"
        result = self.tui._format_tool_result("shell", output)
        assert "error" in result.lower()

    def test_shell_fallback_last_line(self):
        output = "building project...\nDone in 2.3s"
        result = self.tui._format_tool_result("shell", output)
        assert "Done in 2.3s" in result

    def test_shell_skips_exit_code_line(self):
        output = "All good\n[exit code: 0]"
        result = self.tui._format_tool_result("shell", output)
        assert "All good" in result
        assert "[exit code" not in result

    def test_shell_long_line_truncated(self):
        output = "x" * 200 + " passed\n[exit code: 0]"
        result = self.tui._format_tool_result("shell", output)
        assert len(result) <= 124
        assert result.endswith("...")

    def test_shell_deprecation_warning_skipped(self):
        output = (
            "tests/test_foo.py ....\n"
            "=============== 4 passed in 0.02s ===============\n"
            "DeprecationWarning: some old API\n"
            "[exit code: 1 — 一般错误]"
        )
        result = self.tui._format_tool_result("shell", output)
        assert "passed" in result
        assert "Deprecation" not in result

    def test_other_tool_short_result(self):
        result = self.tui._format_tool_result("grep", "hello world")
        assert "hello world" in result

    def test_other_tool_long_result_truncated(self):
        long_result = "x" * 2000
        result = self.tui._format_tool_result("grep", long_result)
        assert len(result) < len(long_result)
        assert "截断" in result


class TestPasteCollapse:
    def setup_method(self):
        self.tui = TUI()

    def test_large_multiline_paste_collapsed(self):
        data = "\n".join(f"line {i}" for i in range(40))
        out = self.tui._maybe_collapse_paste(data)
        assert out == "[Pasted text #1 +40 lines · line 0]"
        assert self.tui._pastes[out] == data  # 完整原文被保存

    def test_paste_placeholder_preview_truncates_cjk_and_strips_brackets(self):
        from loongcli.tui.app import _PLACEHOLDER_END, _PLACEHOLDER_START

        data = "\n\n  [ERROR] 首行前16列超长后续内容用于测试截断  \n第二行\n第三行\n第四行"
        out = self.tui._maybe_collapse_paste(data)
        # 首条非空行剥离 [] 并截断在 16 列 + 省略号，不含嵌套方括号
        assert out.startswith("[Pasted text #1 +6 lines · ERROR ")
        assert out.endswith("…]")
        assert "[" not in out[1:-1] and "]" not in out[1:-1]
        # 相邻两个占位符做退格 / Delete 匹配时只命中紧邻的那一个，不跨占位符误吞
        second = self.tui._maybe_collapse_paste("a\nb\nc\nd")
        combo = f"{out}{second}"
        assert _PLACEHOLDER_END.search(combo).group(0) == second
        assert _PLACEHOLDER_START.match(combo).group(0) == out

    def test_long_singleline_paste_collapsed(self):
        data = "x" * 400
        out = self.tui._maybe_collapse_paste(data)
        assert out.startswith("[Pasted text #")
        assert self.tui._pastes[out] == data

    def test_small_paste_not_collapsed(self):
        out = self.tui._maybe_collapse_paste("短文本 a b c")
        assert out == "短文本 a b c"
        assert self.tui._pastes == {}

    def test_image_paste_collapses_to_placeholder(self, tmp_path):
        p = tmp_path / "shot.png"
        p.write_bytes(b"\x89PNG\r\n\x1a\ndata")
        out = self.tui._maybe_collapse_paste(str(p))
        assert out == "[Image #1]"
        assert self.tui._paste_images["[Image #1]"] == str(p)

    def test_quoted_image_paste_collapses(self, tmp_path):
        d = tmp_path / "my shots"
        d.mkdir()
        p = d / "a.png"
        p.write_bytes(b"\x89PNG\r\n\x1a\ndata")
        out = self.tui._maybe_collapse_paste(f'"{p}"')
        assert out == "[Image #1]"
        assert self.tui._paste_images["[Image #1]"] == str(p)


class TestDropManyFiles:
    """一次拖进多个文件：终端粘贴过来的是一串路径（真机：两张图一起拖，变成两段裸路径）。
    各种来源的格式都要认：空格分隔、带引号含空格、每行一个、file:/// URI、/c/ 风格，图片和非图片混着。"""

    def setup_method(self):
        self.tui = TUI()

    @staticmethod
    def _img(d, name):
        p = d / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"\x89PNG\r\n\x1a\ndata")
        return p

    def test_space_separated_unquoted(self, tmp_path):
        a, b = self._img(tmp_path, "a.png"), self._img(tmp_path, "b.png")
        out = self.tui._maybe_collapse_paste(f"{a} {b}")
        assert out == "[Image #1][Image #2]"
        assert self.tui._paste_images == {"[Image #1]": str(a), "[Image #2]": str(b)}

    def test_quoted_with_spaces_mixed(self, tmp_path):
        a, b = self._img(tmp_path, "my shots/a b.png"), self._img(tmp_path, "c.png")
        out = self.tui._maybe_collapse_paste(f'"{a}" {b}')
        assert out == "[Image #1][Image #2]"
        assert self.tui._paste_images["[Image #1]"] == str(a)

    def test_one_per_line(self, tmp_path):
        a, b = self._img(tmp_path, "a.png"), self._img(tmp_path, "b.jpg")
        out = self.tui._maybe_collapse_paste(f"{a}\r\n{b}\r\n")
        assert out == "[Image #1][Image #2]"

    def test_file_uri_and_percent_encoding(self, tmp_path):
        a = self._img(tmp_path, "截图 1.png")
        from urllib.parse import quote
        uri = "file:///" + quote(str(a).replace("\\", "/"))
        out = self.tui._maybe_collapse_paste(uri)
        assert out == "[Image #1]" and self.tui._paste_images["[Image #1]"] == str(a)

    def test_images_and_other_files_mixed(self, tmp_path):
        a = self._img(tmp_path, "a.png")
        py = tmp_path / "x y.py"
        py.write_text("print(1)")
        out = self.tui._maybe_collapse_paste(f'{a} "{py}"')
        # 图片变占位符；非图片文件保留成路径（含空格的加引号），交给模型自己读
        assert out == f'[Image #1] "{py}"'

    def test_same_image_twice_reuses_placeholder(self, tmp_path):
        a = self._img(tmp_path, "a.png")
        assert self.tui._maybe_collapse_paste(str(a)) == "[Image #1]"
        assert self.tui._maybe_collapse_paste(f'"{a}"') == "[Image #1]"
        assert len(self.tui._paste_images) == 1

    def test_unquoted_path_with_spaces_as_whole(self, tmp_path):
        a = self._img(tmp_path, "my shots/a b.png")
        assert self.tui._maybe_collapse_paste(str(a)) == "[Image #1]"

    def test_text_mentioning_a_path_is_not_a_drop(self, tmp_path):
        a = self._img(tmp_path, "a.png")
        text = f"看看 {a} 这张"
        assert self.tui._maybe_collapse_paste(text) == text      # 不是纯路径就不是拖文件，交给提交时的路径识别

    def test_nonexistent_paths_untouched(self):
        text = r"C:\nope\a.png C:\nope\b.png"
        assert self.tui._maybe_collapse_paste(text) == text


class TestResolveImages:
    def setup_method(self):
        self.tui = TUI()

    def test_placeholder_vision_extracts(self, tmp_path):
        p = tmp_path / "x.png"
        p.write_bytes(b"\x89PNGd")
        self.tui._paste_images["[Image #1]"] = str(p)
        text, imgs = self.tui._resolve_images("这是什么 [Image #1]", vision=True)
        assert imgs == [str(p)]
        assert text == "这是什么"
        assert self.tui._paste_images == {}  # 已清空

    def test_placeholder_no_vision_restores_path(self, tmp_path):
        p = tmp_path / "x.png"
        p.write_bytes(b"\x89PNGd")
        self.tui._paste_images["[Image #1]"] = str(p)
        text, imgs = self.tui._resolve_images("看 [Image #1]", vision=False)
        assert imgs == []
        assert str(p) in text  # 占位符还原成路径文本

    def test_typed_path_vision(self, tmp_path):
        p = tmp_path / "y.png"
        p.write_bytes(b"\x89PNGd")
        text, imgs = self.tui._resolve_images(f"描述 {p}", vision=True)
        assert imgs == [str(p)]
        assert text == "描述"

    def test_no_images(self):
        assert self.tui._resolve_images("hello", vision=True) == ("hello", [])

    def test_crlf_normalized(self):
        out = self.tui._maybe_collapse_paste("a\r\nb\r\nc\r\nd\r\ne")
        assert "\r" not in self.tui._pastes[out]

    def test_expand_restores_full_text_and_clears(self):
        data = "\n".join(["广告"] * 40)
        ph = self.tui._maybe_collapse_paste(data)
        expanded = self.tui._expand_pastes(f"我的问题？{ph}")
        assert data in expanded
        assert ph not in expanded
        assert self.tui._pastes == {}  # 提交后清空

    def test_expand_noop_without_pastes(self):
        assert self.tui._expand_pastes("普通输入") == "普通输入"

    def test_multiple_pastes_each_expanded(self):
        a = self.tui._maybe_collapse_paste("\n".join(["A"] * 10))
        b = self.tui._maybe_collapse_paste("\n".join(["B"] * 10))
        assert a != b  # 计数器递增
        out = self.tui._expand_pastes(f"{a} 和 {b}")
        assert "A\nA" in out and "B\nB" in out


class TestIsInjectedLegacy:
    """旧会话没有 _origin 标记：TUI 回放靠共享的前缀 / 固定应答判断（原 TUI._is_internal_message，todo 46 合并进 messages.is_injected）。"""

    @staticmethod
    def _u(text):
        return {"role": "user", "content": text}

    @staticmethod
    def _a(text):
        return {"role": "assistant", "content": text}

    def test_compact_boundary(self):
        assert is_injected(self._u("[compact-boundary] mode=auto | pre_tokens=100"))

    def test_context_recovery(self):
        assert is_injected(self._u("[压缩后上下文恢复]\n\n## 最近文件\n..."))

    def test_summary_marker(self):
        assert is_injected(self._u("[对话历史摘要]\n## 1. 主要意图\n..."))

    def test_summary_ack(self):
        assert is_injected(self._a("好的，我已了解之前的对话内容。请继续。"))

    def test_attachment_ack(self):
        assert is_injected(self._a("好的，我已了解恢复的上下文信息，继续工作。"))

    def test_short_ack(self):
        assert is_injected(self._a("好的，已了解。"))

    def test_snip_marker(self):
        assert is_injected(self._u("[snip] 已删除 10 条远古消息"))

    def test_tool_placeholder(self):
        assert is_injected(self._u("[工具结果已省略]"))

    def test_verify_prompt(self):
        assert is_injected(self._u("## 验证\n\n本轮修改了 3 个文件:"))

    def test_verify_retry(self):
        assert is_injected(self._u("## 验证 — 第 2 轮重试\n\n上一轮验证失败。"))

    def test_resume_gap_marker(self):
        """原 TUI 表里漏了它：resume 后「[会话恢复]」显示成用户敲的话（todo 46）。"""
        assert is_injected(self._u("[会话恢复] 上次活动 2026-12-07 00:44，距今 3 天。"))

    def test_normal_user_message(self):
        assert not is_injected(self._u("给loongcli加一个 /status 命令"))

    def test_empty_content(self):
        assert not is_injected(self._u(""))

    def test_none_content(self):
        assert not is_injected(self._u(None))


def test_render_history_skips_internal_messages():
    """resume 回放只显示真实对话：压缩摘要、恢复附件、验证提醒、时间标记、带 _origin 的注入都不显示（todo 46）。"""
    from io import StringIO
    from rich.console import Console
    tui = TUI()
    tui.console = Console(file=StringIO(), width=200, force_terminal=False)
    messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi there"},
        {"role": "user", "content": "[compact-boundary] mode=auto | pre_tokens=1000 | pre_messages=50"},
        {"role": "user", "content": "[对话历史摘要]\n## 1. 主要意图\nUser wants X"},
        {"role": "assistant", "content": "好的，我已了解之前的对话内容。请继续。"},
        {"role": "user", "content": "[压缩后上下文恢复]\n\n## 最近文件\n### foo.py\n```\ncode\n```"},
        {"role": "assistant", "content": "好的，我已了解恢复的上下文信息，继续工作。"},
        {"role": "tool", "content": "file contents here"},
        {"role": "user", "content": "## 验证\n\n本轮修改了 2 个文件:\n- src/foo.py"},
        {"role": "user", "content": "子代理发来的消息", "_origin": "notify"},
        {"role": "user", "content": "continue working"},
        {"role": "user", "content": "[会话恢复] 上次活动 2026-12-07 00:44，距今 3 天。"},
        {"role": "assistant", "content": "好的，我已注意到这段时间跳跃，历史中的相对时间按当时理解。"},
    ]
    tui.render_history(messages)
    out = tui.console.file.getvalue()
    assert "hello" in out and "hi there" in out and "continue working" in out
    for hidden in ("compact-boundary", "对话历史摘要", "压缩后上下文恢复", "## 验证", "子代理发来的消息",
                   "会话恢复", "时间跳跃", "我已了解"):
        assert hidden not in out, hidden
def test_toggle_plan_mode_roundtrip():
    from io import StringIO
    from unittest.mock import MagicMock
    from rich.console import Console
    from loongcli.tui.app import TUI

    tui = TUI()
    buf = StringIO()
    tui.console = Console(file=buf, force_terminal=True, width=80)

    tui._toggle_plan_mode()  # 无 agent → 静默 no-op
    assert buf.getvalue() == ""

    agent = MagicMock()
    agent.plan_mode = False
    agent.llm = None                    # 状态行右半边（模型、上下文）不取，只看左边的说明
    tui._agent = agent
    tui._toggle_plan_mode()
    agent.enter_plan_mode.assert_called_once()
    assert buf.getvalue() == ""

    agent.plan_mode = True
    assert "规划模式：先调研再出计划" in tui._status_line()[0]   # 含义写在状态行
    tui._toggle_plan_mode()
    agent.exit_plan_mode.assert_called_once()
    agent._rebuild_system_prompt.assert_not_called()    # 退出不重建系统提示，保 KV 缓存
    assert buf.getvalue() == ""                         # 空闲切换不往滚动区打字（真机：切三回打出 6 行）


def test_toggle_plan_mode_blocked_while_busy():
    """执行回合期间按 Shift+Tab 禁用模式切换并给轻量提示，防运行期状态撕裂。"""
    from io import StringIO
    from unittest.mock import MagicMock
    from rich.console import Console
    from loongcli.tui.app import TUI

    tui = TUI()
    buf = StringIO()
    tui.console = Console(file=buf, force_terminal=True, width=100)
    agent = MagicMock()
    agent.plan_mode = False
    tui._agent = agent
    tui._busy = True

    tui._toggle_plan_mode()
    agent.enter_plan_mode.assert_not_called()
    agent.exit_plan_mode.assert_not_called()
    out = buf.getvalue()
    assert "暂不支持切换规划模式" in out


class TestCountImagesInInput:
    """vision 关闭时用来决定要不要提示「图没发出去」（只数不改）。"""

    def setup_method(self):
        self.tui = TUI()

    def test_counts_typed_path_and_placeholder(self, tmp_path):
        a = tmp_path / "a.png"
        a.write_bytes(b"\x89PNGd")
        b = tmp_path / "b.png"
        b.write_bytes(b"\x89PNGd")
        self.tui._paste_images["[Image #1]"] = str(a)
        assert self.tui._count_images_in_input(f"看 [Image #1] 和 {b}") == 2
        # 只数不改：占位符表原样，后续 _resolve_images 仍能还原路径
        assert self.tui._paste_images == {"[Image #1]": str(a)}

    def test_zero_for_plain_text_or_missing_file(self, tmp_path):
        assert self.tui._count_images_in_input("hello") == 0
        assert self.tui._count_images_in_input(f"看 {tmp_path / 'nope.png'}") == 0


@pytest.mark.asyncio
async def test_task_notification_renders_plain_text_without_markup_injection():
    """SubAgent 完成通知必须纯 Text 拼接 + ⚠ 安全间距：结果含 [red]/[/bad]/[0] 不吞字不抛 MarkupError。"""
    from io import StringIO
    from unittest.mock import MagicMock
    from rich.console import Console
    from loongcli.core.events import AgentDone, TaskNotification

    buf = StringIO()
    tui = TUI()
    tui.console = Console(file=buf, width=200, color_system=None)

    agent = MagicMock()
    agent.token_usage = {
        "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
        "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 0, "reasoning_tokens": 0,
    }
    agent.cost_tracker = None
    agent.memory_notices = []
    agent.llm = MagicMock(vision=False)

    raw_result = "诊断完成：[red]错误码[/bad] items[0] [exit code: 1] ⚠门槛"

    async def fake_run_stream(user_input, images=None):
        yield TaskNotification(task_id="sub-42", result=raw_result)
        yield AgentDone(content="已汇总", displayed=True)

    agent.run_stream = fake_run_stream

    await tui._run_turn_impl(agent, "跑子代理")
    out = buf.getvalue()
    assert "SubAgent sub-42 完成" in out
    assert "[red]错误码[/bad]" in out
    assert "items[0]" in out
    assert "[exit code: 1]" in out
    assert "⚠  门槛" in out


@pytest.mark.asyncio
async def test_process_input_echoes_collapsed_paste_head_and_tail_preview():
    """回车提交折叠粘贴时：`❯` 下方显示 1-2 行浅灰缩进的首行/末行预览（超长截断不倾倒全文），且发给 agent 的是完整原文。"""
    from io import StringIO
    from unittest.mock import AsyncMock, MagicMock
    from rich.console import Console
    from loongcli.tui.commands import CommandContext

    buf = StringIO()
    tui = TUI()
    tui.console = Console(file=buf, width=90, force_terminal=False)

    sent: list[str] = []
    tui._handle_agent_response = AsyncMock(side_effect=lambda ag, text: sent.append(text) or False)
    agent = MagicMock()
    ctx = CommandContext(console=tui.console, agent=agent, registry=tui.command_registry, tui=tui)

    middle = [f"middle_secret_line_{i}" for i in range(30)]
    data = "\n".join([
        "HEAD_ANCHOR: [red] start of config " + "A" * 120,
        *middle,
        "x" * 120 + " TAIL_ANCHOR: [/bad] end_ok",
    ])
    ph = tui._maybe_collapse_paste(data)
    await tui._process_input(agent, ctx, f"帮我检查 {ph}")

    # 发给 agent 的是完整还原后的原文
    assert len(sent) == 1
    assert "middle_secret_line_15" in sent[0]
    assert ph not in sent[0]

    # 滚动区回显：保留折叠占位符，下方紧跟 2 格缩进的首行/末行截断预览，不倾倒中间全文
    out = buf.getvalue()
    lines = [l.rstrip() for l in out.splitlines() if l.strip()]
    assert lines[0].startswith("❯ 帮我检查 [Pasted text #1 +32 lines · HEAD_ANCHOR:")
    assert lines[1].startswith("  ⎿ 首行: HEAD_ANCHOR: [red] start of config")
    assert lines[1].endswith("…")
    assert lines[2].startswith("    末行: …")
    assert lines[2].endswith("TAIL_ANCHOR: [/bad] end_ok")
    assert "middle_secret_line_15" not in out

    # 超长单行粘贴回显：同样给出首段 / 末段两行预览，方便核对尾部未截断
    buf2 = StringIO()
    tui.console = Console(file=buf2, width=90, force_terminal=False)
    long_single = "SINGLE_START_" + ("z" * 350) + "_SINGLE_END"
    ph2 = tui._maybe_collapse_paste(long_single)
    await tui._process_input(agent, ctx, ph2)
    lines2 = [l.rstrip() for l in buf2.getvalue().splitlines() if l.strip()]
    assert lines2[0].startswith("❯ [Pasted text #2 +1 lines · SINGLE_START_")
    assert lines2[1].startswith("  ⎿ 首段: SINGLE_START_") and lines2[1].endswith("…")
    assert lines2[2].startswith("    末段: …") and lines2[2].endswith("_SINGLE_END")


@pytest.mark.asyncio
async def test_process_input_deleted_paste_placeholder_skips_preview_and_unknown_cmd_indented():
    """粘贴后又删掉占位符再提交时不残留旧预览；未知斜杠命令反馈同样带 2 格左缩进。"""
    from io import StringIO
    from unittest.mock import MagicMock
    from rich.console import Console
    from loongcli.tui.commands import CommandContext

    buf = StringIO()
    tui = TUI()
    tui.console = Console(file=buf, width=90, force_terminal=False)
    agent = MagicMock()
    ctx = CommandContext(console=tui.console, agent=agent, registry=tui.command_registry, tui=tui)

    tui._maybe_collapse_paste("\n".join(f"stale_line_{i}" for i in range(10)))
    # 用户退格删掉了占位符，改敲未知斜杠命令提交
    await tui._process_input(agent, ctx, "/nosuchcmd")

    out = buf.getvalue()
    assert "stale_line" not in out
    assert "首行:" not in out
    cmd_feedback = [l for l in out.splitlines() if "未知命令" in l]
    assert len(cmd_feedback) == 1
    assert cmd_feedback[0].startswith("  未知命令: /nosuchcmd")


@pytest.mark.asyncio
async def test_consecutive_tool_blocks_compact_without_extra_blank_lines():
    """连续的工具调用（含 plan 进度行）之间紧挨排列不插空行；穿插正文后仍保持恰好 1 行空行。"""
    from io import StringIO
    from unittest.mock import MagicMock
    from rich.console import Console
    from loongcli.core.events import AgentDone, TextDelta, ToolCallResult, ToolCallStart

    buf = StringIO()
    tui = TUI()
    tui.console = Console(file=buf, width=120, color_system=None, force_terminal=False)

    agent = MagicMock()
    agent.token_usage = {
        "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
        "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 0, "reasoning_tokens": 0,
    }
    agent.cost_tracker = None
    agent.memory_notices = []
    agent.llm = MagicMock(vision=False)

    async def fake_run_stream(user_input, images=None):
        yield ToolCallStart(tool_name="read_file", arguments={"path": "a.py"})
        yield ToolCallResult(tool_name="read_file", result="1\tx = 1\n2\ty = 2")
        yield ToolCallStart(tool_name="plan", arguments={"operation": "create", "title": "修复方案", "steps": ["s1", "s2"]})
        yield ToolCallResult(tool_name="plan", result="计划已创建: p1\n**修复方案**（0/2 完成）")
        yield ToolCallStart(tool_name="read_file", arguments={"path": "b.py"})
        yield ToolCallResult(tool_name="read_file", result="1\tz = 3")
        yield TextDelta(text="调研完毕。")
        yield ToolCallStart(tool_name="read_file", arguments={"path": "c.py"})
        yield ToolCallResult(tool_name="read_file", result="1\tw = 4")
        yield AgentDone(content="调研完毕。", displayed=True)

    agent.run_stream = fake_run_stream
    await tui._run_turn_impl(agent, "连续读文件")

    raw_lines = [l.rstrip() for l in buf.getvalue().splitlines()]
    idx_a = next(i for i, l in enumerate(raw_lines) if "read_file(a.py) · 2 行" in l)
    idx_plan = next(i for i, l in enumerate(raw_lines) if "◆ 计划：" in l)
    idx_b = next(i for i, l in enumerate(raw_lines) if "read_file(b.py) · 1 行" in l)
    idx_text = next(i for i, l in enumerate(raw_lines) if "调研完毕。" in l)
    idx_c = next(i for i, l in enumerate(raw_lines) if "read_file(c.py) · 1 行" in l)

    # 连续工具块之间零空行（且单次 read_file 自身也收紧为 1 行）
    assert idx_plan == idx_a + 1
    assert idx_b == idx_plan + 1
    # 工具块与正文块、正文块与后续工具块之间各保留 1 行空行
    assert idx_text == idx_b + 2 and raw_lines[idx_b + 1] == ""
    assert idx_c == idx_text + 2 and raw_lines[idx_text + 1] == ""


@pytest.mark.asyncio
async def test_plan_approval_menu_explicit_cancel_and_revision_labels():
    """审批框选项明确标注「取消并退出规划模式」与「提修改建议（留在规划模式）」，选取消或 Esc 均传回 cancel。"""
    from io import StringIO
    from unittest.mock import AsyncMock, MagicMock
    from rich.console import Console
    from loongcli.core.events import AgentDone, PlanApproval

    tui = TUI()
    tui.console = Console(file=StringIO(), width=120, color_system=None, force_terminal=False)
    captured_options: list[list[str]] = []

    async def fake_choose(title, options, *, input_last=False):
        captured_options.append(list(options))
        return (2, "")  # 选中第 3 项「取消并退出规划模式」

    tui._choose = AsyncMock(side_effect=fake_choose)

    agent = MagicMock()
    agent.token_usage = {
        "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
        "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 0, "reasoning_tokens": 0,
    }
    agent.cost_tracker = None
    agent.memory_notices = []
    agent.llm = MagicMock(vision=False)

    resolved: list[str] = []

    async def fake_run_stream(user_input, images=None):
        fut = asyncio.get_running_loop().create_future()
        yield PlanApproval(plan_id="p1", plan_summary="**测试计划**", future=fut)
        resolved.append(await fut)
        yield AgentDone(content="已取消", displayed=True)

    import asyncio
    agent.run_stream = fake_run_stream
    await tui._run_turn_impl(agent, "审批")

    assert captured_options == [[
        "批准执行",
        "批准并自动接受编辑（敏感路径仍确认）",
        "取消并退出规划模式",
        "提修改建议（留在规划模式）",
    ]]
    assert resolved == ["cancel"]


@pytest.mark.asyncio
async def test_interrupt_in_flight_tool_prints_tool_trace_before_abort_banner():
    """第 7 项：工具执行中途用户按 Esc/Ctrl+C 中断，TUI 在 `✗ 回合已中断` 前先向 scrollback
    补打已中断工具块（`✗ tool(args)` + `⎿ [用户中断，该调用未执行完成]`），不再凭空消失。"""
    import asyncio
    from io import StringIO
    from unittest.mock import MagicMock
    from rich.console import Console
    from loongcli.core.events import ToolCallStart

    buf = StringIO()
    tui = TUI()
    tui.console = Console(file=buf, width=120, color_system=None, force_terminal=False)

    started = asyncio.Event()
    agent = MagicMock()
    agent.token_usage = {
        "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
        "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 0, "reasoning_tokens": 0,
    }
    agent.cost_tracker = None
    agent.memory_notices = []
    agent.llm = MagicMock(vision=False)
    agent.take_queued_inputs.return_value = []

    async def hanging_run_stream(user_input, images=None):
        yield ToolCallStart(tool_name="shell", arguments={"command": "sleep 30"})
        started.set()
        await asyncio.sleep(60)

    agent.run_stream = hanging_run_stream

    task = asyncio.create_task(tui._handle_agent_response(agent, "跑个长命令"))
    await started.wait()
    await asyncio.sleep(0.02)
    assert tui._turn_interrupt is not None
    tui._turn_interrupt()
    interrupted = await task

    assert interrupted is True
    agent.abort_turn.assert_called_once()
    out = buf.getvalue()
    idx_tool = out.find("✗ shell(sleep 30)")
    idx_placeholder = out.find("⎿ [用户中断，该调用未执行完成]")
    idx_banner = out.find("✗ 回合已中断")
    assert idx_tool != -1 and idx_placeholder != -1 and idx_banner != -1, out
    assert idx_tool < idx_placeholder < idx_banner
    assert tui._active_tool_name is None


@pytest.mark.asyncio
async def test_verbose_mode_marks_failed_tools_with_red_cross():
    """2026-12-28 批次 4 第 14 项：TUI /verbose 模式复用 _is_tool_error_result 区分成功 ✓ 与失败 ✗。"""
    from io import StringIO
    from unittest.mock import MagicMock
    from rich.console import Console
    from loongcli.core.events import AgentDone, ToolCallResult, ToolCallStart

    buf = StringIO()
    tui = TUI()
    tui.verbose = True
    tui.console = Console(file=buf, width=120, color_system=None, force_terminal=False)

    agent = MagicMock()
    agent.token_usage = {
        "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
        "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 0, "reasoning_tokens": 0,
    }
    agent.cost_tracker = None
    agent.memory_notices = []
    agent.llm = MagicMock(vision=False)

    async def fake_run_stream(user_input, images=None):
        yield ToolCallStart(tool_name="read_file", arguments={"path": "ok.py"})
        yield ToolCallResult(tool_name="read_file", result="x = 1")
        yield ToolCallStart(tool_name="shell", arguments={"command": "false"})
        yield ToolCallResult(tool_name="shell", result="[exit code: 1]\nfailed")
        yield AgentDone(content="done", displayed=True)

    agent.run_stream = fake_run_stream
    await tui._run_turn_impl(agent, "verbose check")
    out = buf.getvalue()
    assert "✓ read_file" in out
    assert "✗ shell" in out
