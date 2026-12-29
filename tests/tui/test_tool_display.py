"""tool_display 摘要器单测：参数核心值化、结果统计化、edit 真 diff、错误分支。"""
from pathlib import Path

from loongcli.tui.tool_display import (
    arg_summary, result_lines, relpath, DIFF_MAX_LINES,
)


def _plain(lines) -> list[str]:
    return [t.plain for t in lines]


# ── arg_summary ─────────────────────────────────────────────────────

class TestArgSummary:
    def test_read_file_relative_path(self):
        p = str(Path.cwd() / "loongcli" / "core" / "config.py")
        s = arg_summary("read_file", {"path": p})
        assert s == str(Path("loongcli") / "core" / "config.py")

    def test_read_file_with_range(self):
        s = arg_summary("read_file", {"path": "x.py", "offset": 10, "limit": 20})
        assert s.endswith(":10-29")

    def test_outside_cwd_path_kept(self):
        assert relpath("C:/elsewhere/a.py") == "C:/elsewhere/a.py"

    def test_grep_pattern_and_path(self):
        # relpath 会把尾斜杠归一掉，显示无妨
        assert arg_summary("grep", {"pattern": "load_config", "path": "loongcli/"}) == \
            "load_config, loongcli"

    def test_shell_command_clipped(self):
        s = arg_summary("shell", {"command": "x" * 100})
        assert len(s) <= 61 and s.endswith("…")

    def test_unknown_tool_values_only(self):
        s = arg_summary("searxng__web_search", {"query": "缓存机制", "pageno": 1})
        assert "query=" not in s and "缓存机制" in s and "1" in s

    def test_edit_file_no_string_dump(self):
        s = arg_summary("edit_file", {"path": "a.py", "old_string": "x" * 200, "new_string": "y" * 200})
        assert "xxx" not in s and s == "a.py"


# ── result_lines ────────────────────────────────────────────────────

class TestResultLines:
    def test_read_file_line_count(self):
        ok, lines = result_lines("read_file", {}, "1\ta\n2\tb\n3\tc")
        assert ok and _plain(lines) == ["3 行"]

    def test_read_file_image_placeholder_passthrough(self):
        ok, lines = result_lines("read_file", {}, "[图片已读取（1 张），内容见下一条消息]")
        assert ok and "图片已读取" in _plain(lines)[0]

    def test_glob_file_count(self):
        ok, lines = result_lines("glob", {}, "a.py\nb.py\nc.py")
        assert ok and _plain(lines) == ["3 个文件"]

    def test_grep_counts_hits_and_files_windows_paths(self):
        result = (
            "loongcli/core/config.py:65: def load_config():\n"
            "loongcli/core/config.py:88: cfg = load_config()\n"
            "loongcli/main.py:12: from x import load_config\n"
        )
        ok, lines = result_lines("grep", {}, result)
        assert ok and _plain(lines) == ["3 处匹配 · 2 个文件"]

    def test_grep_not_found_passthrough(self):
        ok, lines = result_lines("grep", {}, "未找到匹配")
        assert ok and _plain(lines) == ["未找到匹配"]

    def test_edit_diff_lines_styled(self):
        args = {"old_string": "a\nb\nc", "new_string": "a\nB\nc"}
        ok, lines = result_lines("edit_file", args, "成功编辑 x.py（添加 1 行，删除 1 行）")
        assert ok
        plain = _plain(lines)
        assert any(l.startswith("-b") for l in plain)
        assert any(l.startswith("+B") for l in plain)
        minus = next(t for t in lines if t.plain.startswith("-"))
        plus = next(t for t in lines if t.plain.startswith("+"))
        # 显式十六进制亮红/亮绿字、无底色（2026-11-20 用户选定）——调色板名经主题映射后亮度不可控（真机两轮发灰）
        assert str(minus.style) == "#ff3333" and " on " not in str(minus.style)
        assert str(plus.style) == "#33ff33" and " on " not in str(plus.style)

    def test_edit_diff_capped(self):
        old = "\n".join(f"l{i}" for i in range(40))
        new = "\n".join(f"L{i}" for i in range(40))
        ok, lines = result_lines("edit_file", {"old_string": old, "new_string": new}, "成功编辑 x.py")
        assert ok
        assert len(lines) == DIFF_MAX_LINES + 1
        assert "还有" in lines[-1].plain

    def test_edit_fuzzy_note(self):
        args = {"old_string": "a", "new_string": "b"}
        ok, lines = result_lines("edit_file", args, "成功编辑 x.py（fuzzy 92%，添加 1 行）")
        assert ok and "fuzzy 92%" in _plain(lines)[0]

    def test_write_file_line_count_from_args(self):
        ok, lines = result_lines("write_file", {"content": "a\nb\nc\nd"}, "成功写入 x.py")
        assert ok and _plain(lines) == ["写入 4 行"]

    def test_shell_picks_test_summary_line(self):
        result = "....\n1297 passed, 3 warnings in 100.91s\n"
        ok, lines = result_lines("shell", {}, result)
        assert ok and "1297 passed" in _plain(lines)[0]

    def test_shell_nonzero_exit_marks_failed(self):
        ok, lines = result_lines("shell", {}, "[exit code: 1]\nboom")
        assert not ok
        assert _plain(lines) == ["boom", "[exit code: 1]"]
        assert str(lines[-1].style) == "red" and str(lines[0].style) == "dim"   # 只有退出码那行标红

    def test_shell_shows_head_lines_not_last_line(self):
        """多段命令显示前几行 + 剩余行数，不再只给最后一行（真机：「⎿ 14」、成功命令配一句 fatal 报错）。"""
        result = "wc -l:\n3 notes.md\nlist items:\n3\nbackticks:\n14\nfatal: not a git repository"
        ok, lines = result_lines("shell", {}, result)
        assert ok and _plain(lines) == ["wc -l:", "3 notes.md", "list items:", "… +4 行"]

    def test_error_result_red_lines(self):
        ok, lines = result_lines("read_file", {}, "错误：文件不存在 'x.py'")
        assert not ok
        assert "文件不存在" in _plain(lines)[0]
        assert str(lines[0].style) == "red"

    def test_default_tool_first_line_clipped(self):
        ok, lines = result_lines("searxng__web_search", {}, "第一行结果\n第二行\n第三行")
        assert ok
        assert _plain(lines)[0].startswith("第一行结果")
        assert _plain(lines)[0].endswith("…")

    def test_empty_result_no_lines(self):
        ok, lines = result_lines("shell", {}, "")
        assert ok and lines == []


class TestReadFileRangeHeader:
    def test_range_header_used_as_summary_no_content_leak(self):
        """带 [第 a-b 行] 头的多行结果：只显示头行，正文绝不漏进折叠块（真机回归）。"""
        result = "[第 1-1 行 / 共 2+ 行]\n\n1\tfrom __future__ import annotations"
        ok, lines = result_lines("read_file", {}, result)
        assert ok
        assert _plain(lines) == ["[第 1-1 行 / 共 2+ 行]"]

    def test_image_placeholder_still_passthrough_single_line(self):
        ok, lines = result_lines("read_file", {}, "[图片已读取（1 张），内容见下一条消息]")
        assert ok and "图片已读取" in _plain(lines)[0]

    def test_plain_content_still_counts_lines(self):
        ok, lines = result_lines("read_file", {}, "1\ta\n2\tb\n3\tc")
        assert ok and _plain(lines) == ["3 行"]


class TestErrorAlignmentAndSwallowedTestExit:
    def test_non_shell_failed_to_and_error_prefixes_marked_failed(self):
        from loongcli.core.agent import _is_tool_error_result

        cases = [
            ("searxng__url_read", "Failed to read URL: connection timeout"),
            ("searxng__web_search", "Error: upstream 502"),
            ("custom_tool", "Error fetching resource"),
            ("skill", "未找到技能 'nonexistent'"),
            ("srv__ping", "MCP tool error (srv__ping): refused"),
        ]
        for tool_name, text in cases:
            assert _is_tool_error_result(tool_name, text, False) is True, (tool_name, text)
            ok, lines = result_lines(tool_name, {}, text)
            assert ok is False, (tool_name, text)
            assert lines and str(lines[0].style) == "red"

        # shell 工具普通 stdout 以 Failed to 开头但退出码为 0 时不误判为非 shell 错误前缀
        assert _is_tool_error_result("shell", "Failed to find optional cache, continuing...", False) is False
        ok_shell, _ = result_lines("shell", {}, "Failed to find optional cache, continuing...")
        assert ok_shell is True

    def test_shell_test_failure_summary_marks_red_even_when_pipe_swallows_exit_code(self):
        """模型误接 | tail 吞掉 [exit code: 1] 时，只要测试统计行含非零 failed / error(s)，依然标红并返回 ok=False。"""
        piped_fail = "FAILED tests/test_a.py::test_x - AssertionError\n====== 2 failed, 18 passed in 0.42s ======"
        ok, lines = result_lines("shell", {"command": "pytest | tail -5"}, piped_fail)
        assert ok is False
        assert "2 failed, 18 passed" in _plain(lines)[0]
        assert str(lines[0].style) == "red"

        piped_err = "ERROR collecting tests/test_b.py\n====== 1 error in 0.11s ======"
        ok2, lines2 = result_lines("shell", {"command": "pytest"}, piped_err)
        assert ok2 is False
        assert "1 error" in _plain(lines2)[0]
        assert str(lines2[0].style) == "red"

    def test_delegate_and_interrupted_results_aligned_with_telemetry_and_web(self):
        """第 7 项：delegate/batch_delegate 失败与超时标红失败，用户中断/异常中断占位标黄失败。"""
        from loongcli.tui.tool_display import is_interrupted_result

        ok_f, lines_f = result_lines("delegate", {"prompt": "test"}, '{"status": "failed", "task_id": "t1", "result": "权限不足"}')
        assert ok_f is False and str(lines_f[0].style) == "red" and "失败" in _plain(lines_f)[0]

        ok_t, lines_t = result_lines("delegate", {"prompt": "test"}, '{"status": "timeout", "task_id": "t1", "message": "任务未在 30s 内完成"}')
        assert ok_t is False and str(lines_t[0].style) == "red" and "已超时" in _plain(lines_t)[0]

        ok_c, lines_c = result_lines("delegate", {"prompt": "test"}, '{"status": "completed", "task_id": "t1", "result": "调研完成"}')
        assert ok_c is True and "调研完成" in _plain(lines_c)[0]

        ok_bf, lines_bf = result_lines("batch_delegate", {}, '{"completed": 0, "timed_out": 0, "failed": 2, "results": []}')
        assert ok_bf is False and str(lines_bf[0].style) == "red" and "0/2 完成" in _plain(lines_bf)[0]

        ok_bt, lines_bt = result_lines("batch_delegate", {}, '{"completed": 0, "timed_out": 2, "failed": 0, "results": []}')
        assert ok_bt is False and str(lines_bt[0].style) == "red" and "0/2 完成" in _plain(lines_bt)[0]

        ok_bp, lines_bp = result_lines("batch_delegate", {}, '{"completed": 1, "timed_out": 0, "failed": 1, "results": []}')
        assert ok_bp is True and "1/2 完成" in _plain(lines_bp)[0]

        for placeholder in ("[用户中断，该调用未执行完成]", "[上次会话异常中断，该工具调用未完成]"):
            assert is_interrupted_result(placeholder) is True
            ok_i, lines_i = result_lines("shell", {"command": "sleep 30"}, placeholder)
            assert ok_i is False and str(lines_i[0].style) == "yellow" and _plain(lines_i) == [placeholder]

    def test_shell_exit_code_only_first_line_and_test_red_gated_by_test_command(self):
        """2026-12-28 批次 4 第 14 项：rg/cat/git diff 正文含 `[exit code: 1]` 或普通命令含 `2 errors` 不误标红叉。"""
        import sys

        # 确认活跃模块未反向 import 休眠模块 verify_loop
        import loongcli.tui.tool_display as td_mod
        assert "verify_loop" not in td_mod.__dict__

        rg_out = 'loongcli/tools/shell.py:482:\n[exit code: 1 — 一般错误]\nmatched 2 lines'
        ok_rg, lines_rg = result_lines("shell", {"command": 'rg "exit code" loongcli/'}, rg_out)
        assert ok_rg is True
        assert all(str(l.style) != "red" for l in lines_rg)

        log_out = "Starting worker...\nProcessed 100 items with 2 errors (retried ok)\nDone."
        ok_log, lines_log = result_lines("shell", {"command": "cat worker.log"}, log_out)
        assert ok_log is True
        assert all(str(l.style) != "red" for l in lines_log)

        # 真正的本地测试命令（cargo test / npm test / vitest / jest）管道吞退出码时仍标红
        for cmd in ("cargo test | tail -5", "npm test", "npx vitest run", "jest --ci"):
            ok_t, lines_t = result_lines("shell", {"command": cmd}, "Test Suites: 1 failed, 3 passed")
            assert ok_t is False, cmd
            assert str(lines_t[0].style) == "red", cmd

    def test_truncated_batch_delegate_task_status_and_wait_tasks_three_end_alignment(self):
        """2026-12-28 批次 4 第 13 & 14 项：超 60K 截断 JSON 回退及 task_status / wait_tasks 错误对齐。"""
        from loongcli.core.agent import _is_tool_error_result

        # 1. batch_delegate 全败但顶层首键为 warning，且尾部在 60K 处被截断为非法 JSON
        trunc_batch_fail = (
            '{\n  "warning": "3/3 子任务失败或卡死——其结论不可依赖。",\n'
            '  "completed": 0,\n  "timed_out": 0,\n  "failed": 3,\n  "results": [\n    {"index": 0, "result": "half...'
        )
        assert _is_tool_error_result("batch_delegate", trunc_batch_fail, False) is True
        ok_bf, _ = result_lines("batch_delegate", {}, trunc_batch_fail)
        assert ok_bf is False

        trunc_batch_to = (
            '{\n  "warning": "2/2 子任务超时",\n  "completed": 0,\n  "timed_out": 2,\n  "failed": 0,\n  "results": [{"x": "'
        )
        assert _is_tool_error_result("batch_delegate", trunc_batch_to, False) is True
        assert result_lines("batch_delegate", {}, trunc_batch_to)[0] is False

        # completed > 0 的截断批次（即使子结果里出现 "status": "failed"）绝不误判为全败
        trunc_batch_partial = (
            '{\n  "warning": "1/2 失败",\n  "completed": 1,\n  "timed_out": 0,\n  "failed": 1,\n'
            '  "results": [{"index": 0, "status": "failed", "result": "half...'
        )
        assert _is_tool_error_result("batch_delegate", trunc_batch_partial, False) is False
        assert result_lines("batch_delegate", {}, trunc_batch_partial)[0] is True

        # 2. task_status（完整 JSON 与截断 JSON，首键为 task_id、第 2 键为 status）
        ts_fail = '{\n  "task_id": "t123",\n  "status": "failed",\n  "prompt": "p",\n  "result": "boom"\n}'
        ts_trunc = '{\n  "task_id": "t123",\n  "status": "timeout",\n  "prompt": "p",\n  "result": "unterminated...'
        ts_ok = '{\n  "task_id": "t123",\n  "status": "completed",\n  "prompt": "p",\n  "result": "ok"\n}'
        assert _is_tool_error_result("task_status", ts_fail, False) is True
        assert result_lines("task_status", {}, ts_fail)[0] is False
        assert _is_tool_error_result("task_status", ts_trunc, False) is True
        assert result_lines("task_status", {}, ts_trunc)[0] is False
        assert _is_tool_error_result("task_status", ts_ok, False) is False
        assert result_lines("task_status", {}, ts_ok)[0] is True

        # 3. wait_tasks：全为 failed / timeout / not_found / running (timeout) 且零 completed 时判错，部分完成不判错
        wt_fail = '{"results": [{"task_id": "a", "status": "failed", "result": "x"}, {"task_id": "b", "status": "not_found", "result": ""}], "timed_out": []}'
        wt_to = '{"results": [{"task_id": "a", "status": "running (timeout)", "result": ""}], "timed_out": ["a"]}'
        wt_partial = '{"results": [{"task_id": "a", "status": "completed", "result": "ok"}, {"task_id": "b", "status": "failed", "result": "err"}], "timed_out": []}'
        assert _is_tool_error_result("wait_tasks", wt_fail, False) is True
        assert result_lines("wait_tasks", {}, wt_fail)[0] is False
        assert _is_tool_error_result("wait_tasks", wt_to, False) is True
        assert result_lines("wait_tasks", {}, wt_to)[0] is False
        assert _is_tool_error_result("wait_tasks", wt_partial, False) is False
        assert result_lines("wait_tasks", {}, wt_partial)[0] is True


class TestAgyCompactAndExploreMerge:
    def test_single_read_and_shell_success_are_single_line_without_sublines(self):
        from loongcli.tui.tool_display import format_compact_tool_block

        ok, hdr, sub = format_compact_tool_block("read_file", {"path": "a.py"}, "1\tx\n2\ty\n3\tz")
        assert ok is True and sub == []
        assert hdr.plain == "● read_file(a.py) · 3 行"

        ok_s, hdr_s, sub_s = format_compact_tool_block(
            "shell", {"command": "python -m pytest -q"}, "...\n=== 18 passed in 0.04s ===\n[exit code: 0]",
        )
        assert ok_s is True and sub_s == []
        assert hdr_s.plain == "● shell(python -m pytest -q) · 18 passed in 0.04s"

        ok_m, hdr_m, sub_m = format_compact_tool_block(
            "shell", {"command": "git log -n 5 --oneline"}, "a\nb\nc\nd\ne",
        )
        assert ok_m is True and sub_m == []
        assert hdr_m.plain == "● shell(git log -n 5 --oneline) · 5 行输出"

    def test_edit_file_and_errors_keep_sublines(self):
        from loongcli.tui.tool_display import format_compact_tool_block

        ok_e, hdr_e, sub_e = format_compact_tool_block(
            "edit_file", {"path": "a.py", "old_string": "x = 1", "new_string": "x = 2"}, "成功编辑 a.py",
        )
        assert ok_e is True and len(sub_e) == 2
        assert hdr_e.plain == "● edit_file(a.py)"

        ok_err, hdr_err, sub_err = format_compact_tool_block(
            "shell", {"command": "false"}, "[exit code: 1]\nboom",
        )
        assert ok_err is False and len(sub_err) == 2
        assert hdr_err.plain.startswith("✗ shell(false)")

    def test_format_explore_group_merges_reads_and_mixed_tools(self):
        from loongcli.tui.tool_display import format_explore_group, is_mergeable_explore

        reads = [
            ("read_file", {"path": f"f{i}.py"}, "1\tx")
            for i in range(1, 6)
        ]
        line = format_explore_group(reads, max_width=100)
        assert line.plain == "● 已读取 5 个文件 (f1.py, f2.py, f3.py, +2)"

        # 同一文件分段读取：文件数去重并标段数
        seg_reads = [
            ("read_file", {"path": "big.py", "offset": 1, "limit": 50}, "[第 1-50 行]\n..."),
            ("read_file", {"path": "big.py", "offset": 51, "limit": 50}, "[第 51-100 行]\n..."),
        ]
        seg_line = format_explore_group(seg_reads, max_width=100)
        assert seg_line.plain == "● 已读取 1 个文件 · 2 段 (big.py)"

        # 混合只读探索：文件 + 搜索 + 记忆
        mixed = [
            ("read_file", {"path": "a.py"}, "x"),
            ("read_file", {"path": "b.py"}, "y"),
            ("grep", {"pattern": "foo"}, "a.py:1: foo"),
            ("recall", {"query": "arch"}, "mem"),
        ]
        mix_line = format_explore_group(mixed, max_width=100)
        assert mix_line.plain == "● 已探索 4 步 (读取 2 个文件 · 搜索 1 次 · 召回记忆 1 次)"

        # 读图多模态占位与报错绝不并入探索组
        assert is_mergeable_explore("read_file", {"path": "a.png"}, "[图片已读取（1 张），内容见下一条消息]", True) is False
        assert is_mergeable_explore("read_file", {"path": "a.py"}, "错误：文件不存在", False) is False
