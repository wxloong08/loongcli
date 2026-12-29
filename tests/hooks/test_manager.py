import pytest
import sys

from loongcli.hooks.manager import (
    HookManager, HookEvent, HookConfig, HookResult,
)


class TestHookConfig:
    def test_wildcard_matches_all(self):
        h = HookConfig(matcher="*", command="echo ok")
        assert h.matches("shell") is True
        assert h.matches("glob") is True
        assert h.matches(None) is True

    def test_empty_matcher_matches_all(self):
        h = HookConfig(matcher="", command="echo ok")
        assert h.matches("shell") is True

    def test_exact_match(self):
        h = HookConfig(matcher="shell", command="echo ok")
        assert h.matches("shell") is True
        assert h.matches("glob") is False

    def test_pipe_separated(self):
        h = HookConfig(matcher="shell|write_file", command="echo ok")
        assert h.matches("shell") is True
        assert h.matches("write_file") is True
        assert h.matches("glob") is False


class TestHookManagerFromConfig:
    def test_empty_config(self):
        m = HookManager.from_config({})
        assert not m.has_hooks(HookEvent.PRE_TOOL_USE)

    def test_valid_config(self):
        m = HookManager.from_config({
            "PreToolUse": [
                {"matcher": "shell", "command": "echo pre"},
            ],
            "PostToolUse": [
                {"matcher": "*", "command": "echo post"},
            ],
        })
        assert m.has_hooks(HookEvent.PRE_TOOL_USE)
        assert m.has_hooks(HookEvent.POST_TOOL_USE)
        assert not m.has_hooks(HookEvent.SESSION_START)

    def test_unknown_event_ignored(self):
        m = HookManager.from_config({
            "UnknownEvent": [{"command": "echo bad"}],
        })
        for event in HookEvent:
            assert not m.has_hooks(event)

    def test_missing_command_ignored(self):
        m = HookManager.from_config({
            "PreToolUse": [{"matcher": "shell"}],
        })
        assert not m.has_hooks(HookEvent.PRE_TOOL_USE)

    def test_custom_timeout(self):
        m = HookManager.from_config({
            "PreToolUse": [
                {"matcher": "*", "command": "echo ok", "timeout": 5},
            ],
        })
        assert m._hooks[HookEvent.PRE_TOOL_USE][0].timeout == 5.0


class TestHookManagerRun:
    @pytest.mark.asyncio
    async def test_no_hooks_returns_empty(self):
        m = HookManager()
        result = await m.run(HookEvent.PRE_TOOL_USE, {}, tool_name="shell")
        assert not result.blocked
        assert result.output == ""

    @pytest.mark.asyncio
    async def test_successful_hook(self):
        m = HookManager()
        m.add(HookEvent.PRE_TOOL_USE, HookConfig(
            matcher="*",
            command=f"{sys.executable} -c \"print('hello from hook')\"",
        ))
        result = await m.run(
            HookEvent.PRE_TOOL_USE,
            {"tool": "shell"},
            tool_name="shell",
        )
        assert not result.blocked
        assert "hello from hook" in result.output

    @pytest.mark.asyncio
    async def test_blocking_hook(self):
        m = HookManager()
        m.add(HookEvent.PRE_TOOL_USE, HookConfig(
            matcher="shell",
            command=f"{sys.executable} -c \"import sys; print('blocked'); sys.exit(2)\"",
        ))
        result = await m.run(
            HookEvent.PRE_TOOL_USE,
            {"tool": "shell"},
            tool_name="shell",
        )
        assert result.blocked
        assert "blocked" in result.reason

    @pytest.mark.asyncio
    async def test_non_matching_hook_skipped(self):
        m = HookManager()
        m.add(HookEvent.PRE_TOOL_USE, HookConfig(
            matcher="shell",
            command=f"{sys.executable} -c \"print('should not run')\"",
        ))
        result = await m.run(
            HookEvent.PRE_TOOL_USE,
            {"tool": "glob"},
            tool_name="glob",
        )
        assert not result.blocked
        assert result.output == ""

    @pytest.mark.asyncio
    async def test_hook_receives_stdin(self):
        m = HookManager()
        m.add(HookEvent.POST_TOOL_USE, HookConfig(
            matcher="*",
            command=f"{sys.executable} -c \"import sys,json; d=json.load(sys.stdin); print(d['tool'])\"",
        ))
        result = await m.run(
            HookEvent.POST_TOOL_USE,
            {"tool": "grep", "result": "found"},
            tool_name="grep",
        )
        assert result.output == "grep"

    @pytest.mark.asyncio
    async def test_hook_timeout(self):
        m = HookManager()
        m.add(HookEvent.PRE_TOOL_USE, HookConfig(
            matcher="*",
            command=f"{sys.executable} -c \"import time; time.sleep(10)\"",
            timeout=0.5,
        ))
        result = await m.run(
            HookEvent.PRE_TOOL_USE,
            {},
            tool_name="shell",
        )
        assert not result.blocked
        assert "timed out" in result.output.lower()

    @pytest.mark.asyncio
    async def test_multiple_hooks_run_in_order(self):
        m = HookManager()
        m.add(HookEvent.POST_TOOL_USE, HookConfig(
            matcher="*",
            command=f"{sys.executable} -c \"print('first')\"",
        ))
        m.add(HookEvent.POST_TOOL_USE, HookConfig(
            matcher="*",
            command=f"{sys.executable} -c \"print('second')\"",
        ))
        result = await m.run(
            HookEvent.POST_TOOL_USE,
            {},
            tool_name="shell",
        )
        assert "first" in result.output
        assert "second" in result.output

    @pytest.mark.asyncio
    async def test_blocking_stops_remaining(self):
        m = HookManager()
        m.add(HookEvent.PRE_TOOL_USE, HookConfig(
            matcher="*",
            command=f"{sys.executable} -c \"import sys; print('block'); sys.exit(2)\"",
        ))
        m.add(HookEvent.PRE_TOOL_USE, HookConfig(
            matcher="*",
            command=f"{sys.executable} -c \"print('should not run')\"",
        ))
        result = await m.run(
            HookEvent.PRE_TOOL_USE,
            {},
            tool_name="shell",
        )
        assert result.blocked
        assert "should not run" not in result.output


class TestHookConsoleIsolation:
    """hook 子进程不得附着在 TUI 的控制台上（见 loongcli/core/subproc.py）。"""

    @pytest.mark.asyncio
    async def test_hook_spawned_with_isolation_kwargs(self, monkeypatch):
        import asyncio
        from loongcli.core.subproc import isolated_console_kwargs

        seen = {}
        real = asyncio.create_subprocess_shell

        async def spy(cmd, **kwargs):
            seen.update(kwargs)
            return await real(cmd, **kwargs)

        monkeypatch.setattr(asyncio, "create_subprocess_shell", spy)
        m = HookManager.from_config({"PreToolUse": [{"matcher": "*", "command": "echo ok"}]})
        result = await m.run(HookEvent.PRE_TOOL_USE, {}, tool_name="shell")

        assert result.exit_code == 0
        assert seen["stdin"] == asyncio.subprocess.PIPE  # 不继承父进程 stdin
        for k, v in isolated_console_kwargs().items():
            assert seen.get(k) == v


class TestHookProcessTreeLifecycle:
    """bb5ba35988f0 回归（第 8 项）：Hook 超时与取消均须整树回收且不因孙进程占管道而挂死。"""

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        import os
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            k32.GetExitCodeProcess.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL
            h = k32.OpenProcess(0x1000, False, pid)
            if not h:
                return False
            code = wintypes.DWORD()
            ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
            k32.CloseHandle(h)
            return bool(ok) and code.value == 259
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False

    @pytest.mark.asyncio
    async def test_hook_timeout_kills_grandchild_holding_pipes_without_hanging(self, tmp_path):
        import asyncio
        import time

        pid_file = tmp_path / "child.pid"
        script = tmp_path / "spawn_timeout.py"
        script.write_text(
            "import pathlib, subprocess, sys, time\n"
            f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid), encoding='utf-8')\n"
            "time.sleep(60)\n",
            encoding="utf-8",
        )

        m = HookManager()
        m.add(HookEvent.PRE_TOOL_USE, HookConfig(
            matcher="*",
            command=f'"{sys.executable}" "{script}"',
            timeout=1.0,
        ))

        t0 = time.monotonic()
        res = await m.run(HookEvent.PRE_TOOL_USE, {}, tool_name="shell")
        elapsed = time.monotonic() - t0

        assert "timed out" in res.output.lower()
        assert elapsed < 6.0, f"Hook 超时后不应因孙进程占管道挂死，耗时 {elapsed:.2f}s"
        assert pid_file.exists()
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())
        for _ in range(20):
            if not self._pid_alive(child_pid):
                break
            await asyncio.sleep(0.1)
        assert not self._pid_alive(child_pid), f"Hook 超时后孙进程 {child_pid} 未被整树回收"

    @pytest.mark.asyncio
    async def test_hook_cancel_kills_grandchild_and_propagates_cancelled_error(self, tmp_path):
        import asyncio
        import time

        pid_file = tmp_path / "cancel_child.pid"
        script = tmp_path / "spawn_cancel.py"
        script.write_text(
            "import pathlib, subprocess, sys, time\n"
            f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid), encoding='utf-8')\n"
            "time.sleep(60)\n",
            encoding="utf-8",
        )

        m = HookManager()
        m.add(HookEvent.PRE_TOOL_USE, HookConfig(
            matcher="*",
            command=f'"{sys.executable}" "{script}"',
            timeout=30.0,
        ))

        task = asyncio.create_task(m.run(HookEvent.PRE_TOOL_USE, {}, tool_name="shell"))
        for _ in range(100):
            if pid_file.exists() and pid_file.read_text(encoding="utf-8").strip().isdigit():
                break
            await asyncio.sleep(0.05)
        assert pid_file.exists(), "测试脚本未写出孙进程 PID"
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())

        t0 = time.monotonic()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert time.monotonic() - t0 < 5.0

        for _ in range(20):
            if not self._pid_alive(child_pid):
                break
            await asyncio.sleep(0.1)
        assert not self._pid_alive(child_pid), f"Hook 取消后孙进程 {child_pid} 仍存活"
