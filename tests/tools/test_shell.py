import asyncio
import pytest
import platform
import loongcli.tools.shell as shell_mod
from loongcli.tools.shell import ShellTool
from loongcli.core.events import ShellOutput


@pytest.fixture
def tool():
    return ShellTool()


@pytest.fixture
def streaming_tool():
    t = ShellTool()
    t._collected = []
    t._progress_callback = lambda evt: t._collected.append(evt)
    return t


@pytest.mark.asyncio
async def test_echo_command(tool):
    result = await tool.execute(command="echo hello")
    assert "hello" in result


@pytest.mark.asyncio
async def test_command_timeout(tool):
    if tool.is_posix:
        cmd = "sleep 10"
    else:
        cmd = "ping -n 10 127.0.0.1"
    result = await tool.execute(command=cmd, timeout=1)
    assert "超时" in result or "timeout" in result.lower()


@pytest.mark.asyncio
async def test_invalid_command(tool):
    result = await tool.execute(command="nonexistent_command_xyz_123")
    assert len(result) > 0


def test_tool_schema(tool):
    assert tool.name == "shell"
    assert "command" in tool.parameters["properties"]


def test_detects_platform(tool):
    if platform.system() == "Windows":
        # git bash when Git is installed, else PowerShell fallback
        if tool.is_posix:
            assert tool._shell_cmd.lower().endswith("bash.exe")
        else:
            assert "powershell" in tool._shell_cmd.lower() or "pwsh" in tool._shell_cmd.lower()
    else:
        assert "bash" in tool._shell_cmd or "sh" in tool._shell_cmd


def test_supports_progress(tool):
    assert tool.supports_progress is True


@pytest.mark.asyncio
async def test_streaming_echo(streaming_tool):
    if streaming_tool.is_posix:
        cmd = "echo line1; echo line2; echo line3"
    else:
        cmd = "Write-Output 'line1'; Write-Output 'line2'; Write-Output 'line3'"
    result = await streaming_tool.execute(command=cmd)
    assert "line1" in result
    assert "line2" in result
    assert "line3" in result
    assert len(streaming_tool._collected) >= 3
    assert all(isinstance(e, ShellOutput) for e in streaming_tool._collected)
    stdout_events = [e for e in streaming_tool._collected if e.stream == "stdout"]
    assert len(stdout_events) >= 3


@pytest.mark.asyncio
async def test_streaming_stderr(streaming_tool):
    if streaming_tool.is_posix:
        cmd = "echo oops >&2"
    else:
        cmd = "Write-Error 'oops' 2>&1"
    result = await streaming_tool.execute(command=cmd)
    assert "oops" in result
    assert len(streaming_tool._collected) >= 1


@pytest.mark.asyncio
async def test_streaming_no_callback(tool):
    result = await tool.execute(command="echo works")
    assert "works" in result


@pytest.mark.asyncio
async def test_streaming_timeout_partial(streaming_tool):
    if streaming_tool.is_posix:
        cmd = "echo before; sleep 10"
    else:
        cmd = "Write-Output 'before'; Start-Sleep -Seconds 10"
    result = await streaming_tool.execute(command=cmd, timeout=2)
    assert "超时" in result
    before_events = [e for e in streaming_tool._collected if "before" in e.line]
    assert len(before_events) >= 1


# ── exit code classification tests ──


@pytest.mark.asyncio
async def test_exit_code_1_shows_general_error(tool):
    result = await tool.execute(
        command="exit 1", timeout=5,
    )
    assert "exit code: 1" in result
    assert "一般错误" in result


@pytest.mark.asyncio
async def test_exit_code_2_shows_usage_error(tool):
    result = await tool.execute(command="exit 2", timeout=5)
    assert "exit code: 2" in result
    assert "用法错误" in result or "参数" in result


@pytest.mark.asyncio
async def test_exit_code_127_shows_not_found(tool):
    result = await tool.execute(command="exit 127", timeout=5)
    assert "exit code: 127" in result
    assert "不存在" in result or "不可执行" in result


@pytest.mark.asyncio
async def test_exit_code_0_no_prefix(tool):
    """Successful command should not show exit code prefix."""
    result = await tool.execute(command="echo success", timeout=10)
    assert "exit code" not in result
    assert "success" in result


@pytest.mark.asyncio
async def test_unknown_exit_code_no_hint(tool):
    """Exit code without a known hint shows just the code."""
    result = await tool.execute(command="exit 99", timeout=5)
    assert "exit code: 99" in result
    assert "—" not in result  # no hint appended


# ── shell resolution tests ──


def test_resolve_shell_prefers_git_bash(monkeypatch):
    """On Windows with Git installed, git bash wins over PowerShell."""
    monkeypatch.setattr(shell_mod.platform, "system", lambda: "Windows")
    monkeypatch.setattr(
        shell_mod, "_find_git_bash", lambda: r"C:\Program Files\Git\bin\bash.exe",
    )
    shell_mod.resolve_shell.cache_clear()
    try:
        spec = shell_mod.resolve_shell()
        assert spec.is_posix is True
        assert spec.label == "git bash"
        assert spec.args == ["-c"]
        assert spec.cmd.lower().endswith("bash.exe")
    finally:
        shell_mod.resolve_shell.cache_clear()


def test_resolve_shell_falls_back_to_powershell(monkeypatch):
    """On Windows without git bash, fall back to PowerShell (never breaks)."""
    monkeypatch.setattr(shell_mod.platform, "system", lambda: "Windows")
    monkeypatch.setattr(shell_mod, "_find_git_bash", lambda: None)
    shell_mod.resolve_shell.cache_clear()
    try:
        spec = shell_mod.resolve_shell()
        assert spec.is_posix is False
        assert spec.label == "PowerShell"
        assert "powershell" in spec.cmd.lower()
    finally:
        shell_mod.resolve_shell.cache_clear()


def test_find_git_bash_ignores_wsl_bash(monkeypatch):
    """_find_git_bash derives from `git`, never picks up System32 WSL bash."""
    # git resolves under an install root; bash.exe sits at <root>\bin\bash.exe
    monkeypatch.setattr(
        shell_mod.shutil, "which",
        lambda name: r"D:\program\Git\cmd\git.exe" if name == "git" else None,
    )
    seen = []

    def fake_isfile(p):
        seen.append(p)
        return p == r"D:\program\Git\bin\bash.exe"

    monkeypatch.setattr(shell_mod.os.path, "isfile", fake_isfile)
    result = shell_mod._find_git_bash()
    assert result == r"D:\program\Git\bin\bash.exe"
    # never probes the WSL launcher
    assert not any("System32" in p for p in seen)


@pytest.mark.asyncio
async def test_timeout_shows_terminated_notice(tool):
    if tool.is_posix:
        cmd = "sleep 10"
    else:
        cmd = "ping -n 10 127.0.0.1"
    result = await tool.execute(command=cmd, timeout=1)
    assert "终止" in result or "timeout" in result.lower()


# ── .venv 环境接地：命令确定性解析到项目虚拟环境 ──

def test_venv_env_prepends_path(tmp_path, monkeypatch):
    import os
    import platform
    from loongcli.tools.shell import _venv_env

    bin_name = "Scripts" if platform.system() == "Windows" else "bin"
    (tmp_path / ".venv" / bin_name).mkdir(parents=True)
    monkeypatch.chdir(tmp_path)

    env = _venv_env()
    assert env is not None
    assert env["PATH"].startswith(str(tmp_path / ".venv" / bin_name) + os.pathsep)
    assert env["VIRTUAL_ENV"] == str(tmp_path / ".venv")


def test_venv_env_none_without_venv(tmp_path, monkeypatch):
    from loongcli.tools.shell import _venv_env

    monkeypatch.chdir(tmp_path)
    assert _venv_env() is None  # 无 .venv → 继承父环境，行为不变


# ── cd /d 归一：cmd 语法惯性（qwen 三次复发）确定性改写 ──

@pytest.mark.asyncio
async def test_cd_slash_d_normalized(tmp_path):
    """`cd /d <路径>` 在 bash 里必错（cd 只吃一个参数）→ 确定性改写为 `cd <路径>`。"""
    from loongcli.tools.shell import ShellTool

    tool = ShellTool()
    if not tool.is_posix:
        pytest.skip("非 POSIX shell 环境")
    posix_path = str(tmp_path).replace("\\", "/")
    result = await tool.execute(f'cd /d {posix_path} && echo NORMALIZED_OK')
    assert "NORMALIZED_OK" in result
    assert "too many arguments" not in result


@pytest.mark.asyncio
async def test_cd_single_arg_untouched():
    """正常的 `cd /d`（单参数，git bash 里=进 D: 根）与普通 cd 不受影响。"""
    from loongcli.tools.shell import ShellTool

    tool = ShellTool()
    if not tool.is_posix:
        pytest.skip("非 POSIX shell 环境")
    result = await tool.execute("cd . && echo PLAIN_OK")
    assert "PLAIN_OK" in result


# ── 取消路径：stop_task 取消协程后子进程必须随之死掉，不留孤儿 ──

@pytest.mark.asyncio
async def test_cancel_kills_subprocess(tool, monkeypatch):
    """回归：取消只在 await 点生效，此前没有 terminate→kill，子进程会孤儿续跑。"""
    captured = {}
    orig_exec = asyncio.create_subprocess_exec
    orig_shell = asyncio.create_subprocess_shell

    async def capture_exec(*args, **kwargs):
        p = await orig_exec(*args, **kwargs)
        captured["p"] = p
        return p

    async def capture_shell(*args, **kwargs):
        p = await orig_shell(*args, **kwargs)
        captured["p"] = p
        return p

    monkeypatch.setattr(shell_mod.asyncio, "create_subprocess_exec", capture_exec)
    monkeypatch.setattr(shell_mod.asyncio, "create_subprocess_shell", capture_shell)

    cmd = "sleep 30" if tool.is_posix else "Start-Sleep -Seconds 30"
    exec_task = asyncio.create_task(tool.execute(command=cmd, timeout=60))

    for _ in range(100):  # 等子进程真正起来
        if "p" in captured:
            break
        await asyncio.sleep(0.05)
    assert "p" in captured, "子进程未启动"

    exec_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await exec_task

    # CancelledError 重新抛出前必须走完 terminate→kill（returncode 已落定）
    assert captured["p"].returncode is not None


@pytest.mark.asyncio
async def test_cancel_kills_process_tree():
    """回归（真机 3.1 抓到）：MSYS2 bash 无法真 exec，只杀直接子进程 bash
    会让孙进程（sleep）孤儿续跑——取消后必须全树死透（taskkill /T）。"""
    tool = ShellTool()
    if platform.system() != "Windows" or not tool.is_posix:
        # POSIX 的复合命令整组终止见 test_timeout_kills_whole_process_group（killpg）。
        pytest.skip("仅 Windows + git bash 环境")

    collected = []
    tool._progress_callback = lambda evt: collected.append(evt)

    # 后台起 sleep 并回报其 Windows PID（MSYS2 /proc/<pid>/winpid）
    cmd = "sleep 30 & echo CHILD_WINPID:$(cat /proc/$!/winpid); wait $!"
    exec_task = asyncio.create_task(tool.execute(command=cmd, timeout=60))

    winpid = None
    for _ in range(200):
        for evt in collected:
            if "CHILD_WINPID:" in evt.line:
                winpid = int(evt.line.split("CHILD_WINPID:")[1].strip())
                break
        if winpid:
            break
        await asyncio.sleep(0.05)
    assert winpid, "未拿到孙进程 Windows PID"

    exec_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await exec_task

    # 孙进程必须随树死掉；给 taskkill 一个短收尾窗
    import subprocess
    from loongcli.core.subproc import isolated_console_kwargs
    alive = True
    for _ in range(20):
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {winpid}"],
            capture_output=True, text=True,
            **isolated_console_kwargs(),
        ).stdout
        alive = f" {winpid} " in out
        if not alive:
            break
        await asyncio.sleep(0.2)
    assert not alive, f"孙进程 {winpid} 仍存活——树杀失效"


# ── 后台进程占着输出管道（Harbor 基线 query-optimize：`cmd &` 让工具挂满 120 秒）──

def _posix_only(tool):
    if platform.system() == "Windows" or not tool.is_posix:
        pytest.skip("仅 POSIX 环境（Windows 由 Job Object 收尾，另有测试）")


def _pid_alive(pid: int) -> bool:
    import os
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:  # 已退出但还没被收尸的僵尸也算死了
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[-1].split()[0] != "Z"
    except OSError:
        return True


@pytest.mark.asyncio
async def test_background_child_does_not_hang(tool):
    """shell 已退出、后台进程还占着管道：工具应在排空窗口后返回，而不是挂到超时。"""
    if not tool.is_posix:
        pytest.skip("非 POSIX shell 环境")
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    result = await tool.execute(command="echo BG_HI; sleep 30 &", timeout=20)
    assert loop.time() - t0 < 6, result
    assert "BG_HI" in result
    assert "超时" not in result
    assert "后台进程" in result


@pytest.mark.asyncio
async def test_background_service_survives_return(tool):
    """后台起服务是正当用法：命令返回后后台进程照常运行，不被杀。"""
    _posix_only(tool)
    import os
    import re as _re
    import signal as _signal
    result = await tool.execute(command="sleep 30 & echo BG_PID:$!", timeout=20)
    pid = int(_re.search(r"BG_PID:(\d+)", result).group(1))
    try:
        assert _pid_alive(pid), "后台进程在命令返回后被杀了"
    finally:
        os.kill(pid, _signal.SIGKILL)


@pytest.mark.asyncio
async def test_timeout_kills_whole_process_group(tool):
    """前台超时时整组终止：此前只 terminate bash，`a & b` 里的后台 a 会残留。"""
    _posix_only(tool)
    import re as _re
    result = await tool.execute(command="sleep 300 & echo BG_PID:$!; sleep 60", timeout=1)
    assert "超时" in result
    pid = int(_re.search(r"BG_PID:(\d+)", result).group(1))
    for _ in range(40):
        if not _pid_alive(pid):
            break
        await asyncio.sleep(0.1)
    assert not _pid_alive(pid), "超时后后台进程仍存活——没有按进程组终止"


@pytest.mark.asyncio
async def test_timeout_clamped_to_max(tool, monkeypatch):
    monkeypatch.setattr(shell_mod, "_MAX_TIMEOUT", 1)
    cmd = "sleep 5" if tool.is_posix else "Start-Sleep -Seconds 5"
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    result = await tool.execute(command=cmd, timeout=920)
    assert loop.time() - t0 < 4.5
    assert "超过上限" in result and "超时" in result


def test_no_event_loop_closed_traceback_on_exit(tool):
    """后台进程占着管道时进程退出，不应打出 transport 回收的「Event loop is closed」。"""
    if not tool.is_posix:
        pytest.skip("非 POSIX shell 环境")
    import subprocess
    import sys
    from loongcli.core.subproc import isolated_console_kwargs
    code = (
        "import asyncio\n"
        "from loongcli.tools.shell import ShellTool\n"
        "async def main():\n"
        "    print(await ShellTool().execute(command='echo X; sleep 5 &', timeout=20))\n"
        "asyncio.run(main())\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30, **isolated_console_kwargs())
    assert r.returncode == 0, r.stderr
    assert "X" in r.stdout
    assert "Event loop is closed" not in r.stderr, r.stderr


# ── 参数边界、前缀契约与分块编码读流（2026-12-20 边界审查） ──


@pytest.mark.asyncio
async def test_empty_and_whitespace_command_rejected_without_spawning(tool, monkeypatch):
    from loongcli.core.agent import _is_tool_error_result
    from loongcli.security.permissions import Decision, PermissionChecker, PermissionMode

    spawned = False

    async def fail_spawn(*a, **kw):
        nonlocal spawned
        spawned = True
        raise AssertionError("空命令不应拉起子进程")

    monkeypatch.setattr(shell_mod.asyncio, "create_subprocess_exec", fail_spawn)
    monkeypatch.setattr(shell_mod.asyncio, "create_subprocess_shell", fail_spawn)

    for cmd in ("", "   ", "\n\t  "):
        res = await tool.execute(command=cmd)
        assert res == "错误：command 不能为空"
        assert _is_tool_error_result("shell", res, False) is True
        assert PermissionChecker(PermissionMode.DEFAULT).check_tool("shell", {"command": cmd})[0] == Decision.ALLOW
    assert not spawned


@pytest.mark.asyncio
async def test_non_positive_timeout_rejected_without_spawning(tool, monkeypatch):
    from loongcli.core.agent import _is_tool_error_result

    spawned = False

    async def fail_spawn(*a, **kw):
        nonlocal spawned
        spawned = True
        raise AssertionError("非正 timeout 不应拉起子进程")

    monkeypatch.setattr(shell_mod.asyncio, "create_subprocess_exec", fail_spawn)
    monkeypatch.setattr(shell_mod.asyncio, "create_subprocess_shell", fail_spawn)

    for bad_timeout in (0, -1, -120):
        res = await tool.execute(command="echo should_not_run", timeout=bad_timeout)
        assert res.startswith("错误：timeout 必须为正整数")
        assert _is_tool_error_result("shell", res, False) is True
    assert not spawned


@pytest.mark.asyncio
async def test_clamped_timeout_preserves_exit_code_and_warning_prefixes(tool, monkeypatch):
    """timeout > _MAX_TIMEOUT 时钳制附注必须置尾，保证首行 [exit code: N] 与 ⚠ 前缀不被冲掉。"""
    from loongcli.core.agent import _is_tool_error_result
    from loongcli.tui.tool_display import result_lines

    out_err = await tool.execute(command="exit 1", timeout=900)
    assert out_err.startswith("[exit code: 1")
    assert "超过上限" in out_err
    assert _is_tool_error_result("shell", out_err, False) is True
    ok_err, _ = result_lines("shell", {"command": "exit 1"}, out_err)
    assert ok_err is False

    monkeypatch.setattr(shell_mod, "_MAX_TIMEOUT", 1)
    cmd = "sleep 5" if tool.is_posix else "Start-Sleep -Seconds 5"
    out_to = await tool.execute(command=cmd, timeout=900)
    assert out_to.startswith("⚠ 命令超时")
    assert "超过上限" in out_to
    assert _is_tool_error_result("shell", out_to, False) is True
    ok_to, _ = result_lines("shell", {"command": cmd}, out_to)
    assert ok_to is False


@pytest.mark.asyncio
async def test_single_line_over_64kb_does_not_crash(tool):
    """单行 > 64 KiB 不能触发 StreamReader.readline 的 LimitOverrunError/ValueError。"""
    import sys
    py = sys.executable.replace("\\", "/")
    result = await tool.execute(command=f'"{py}" -c "print(\'A\' * 70000)"')
    assert not result.startswith("错误："), result[:200]
    assert result == "A" * 70000


@pytest.mark.asyncio
async def test_multibyte_utf8_across_chunk_boundaries_and_gbk_fallback(tool):
    """跨 16 KiB 分块边界的多字节 UTF-8 不产生替换符，且能解码 GBK 字节行。"""
    import sys
    py = sys.executable.replace("\\", "/")
    # 25000 个汉字 = 75000 UTF-8 字节，必然多次跨越 16384 字节的 read 块边界
    res_utf8 = await tool.execute(command=f'"{py}" -c "print(\'龙\' * 25000)"')
    assert "\ufffd" not in res_utf8
    assert res_utf8 == "龙" * 25000

    if platform.system() == "Windows":
        res_gbk = await tool.execute(
            command=f'"{py}" -c "import sys; sys.stdout.buffer.write(\'中文GBK输出\\n\'.encode(\'gbk\'))"'
        )
        assert res_gbk == "中文GBK输出"


def test_trim_incomplete_utf8_tail_unit():
    from loongcli.tools.shell import _trim_incomplete_utf8_tail

    ch = "龙".encode("utf-8")  # 3 字节: e9 be 99
    assert _trim_incomplete_utf8_tail(b"abc" + ch[:1]) == (b"abc", ch[:1])
    assert _trim_incomplete_utf8_tail(b"abc" + ch[:2]) == (b"abc", ch[:2])
    assert _trim_incomplete_utf8_tail(b"abc" + ch) == (b"abc" + ch, b"")
    emoji = "🐉".encode("utf-8")  # 4 字节
    assert _trim_incomplete_utf8_tail(b"x" + emoji[:3]) == (b"x", emoji[:3])
    assert _trim_incomplete_utf8_tail(b"x" + emoji) == (b"x" + emoji, b"")


@pytest.mark.asyncio
async def test_progress_callback_stops_after_stream_cap(tool, monkeypatch):
    """达到 _MAX_STREAM_CHARS 后只排空管道，不再无上限往进度回调队列灌事件。"""
    import sys
    monkeypatch.setattr(shell_mod, "_MAX_STREAM_CHARS", 50)
    events = []
    tool._progress_callback = lambda e: events.append(e)
    py = sys.executable.replace("\\", "/")
    out = await tool.execute(command=f'"{py}" -c "[print(\'line_\', i) for i in range(200)]"')
    assert "输出过多，后续内容已丢弃" in out
    assert len(events) < 20, f"超限后进度事件未封顶: {len(events)}"


def test_timeout_does_not_emit_unretrieved_gathering_future_stderr(tool):
    """超时取消 readers 后不得在 GC / 退出时向 stderr 打印 _GatheringFuture exception was never retrieved。"""
    import subprocess
    import sys
    from loongcli.core.subproc import isolated_console_kwargs
    cmd = "sleep 5" if tool.is_posix else "Start-Sleep -Seconds 5"
    code = (
        "import asyncio, gc\n"
        "from loongcli.tools.shell import ShellTool\n"
        "async def main():\n"
        f"    await ShellTool().execute(command={cmd!r}, timeout=1)\n"
        "    gc.collect()\n"
        "asyncio.run(main())\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=20, **isolated_console_kwargs())
    assert r.returncode == 0, r.stderr
    assert "_GatheringFuture exception was never retrieved" not in r.stderr, r.stderr


@pytest.mark.asyncio
async def test_spawn_oserror_returns_clear_host_attribution(tool, monkeypatch):
    """bb5ba35988f0 回归（第 2 项）：子进程创建抛 OSError（如 WinError 5）明确归因宿主拦截，不混入普通命令错误。"""
    from loongcli.core.agent import _is_tool_error_result
    from loongcli.tui.tool_display import result_lines

    async def fail_spawn(*args, **kwargs):
        err = PermissionError(13, "拒绝访问。")
        err.winerror = 5
        raise err

    monkeypatch.setattr(shell_mod.asyncio, "create_subprocess_exec", fail_spawn)
    monkeypatch.setattr(shell_mod.asyncio, "create_subprocess_shell", fail_spawn)

    res = await tool.execute(command="echo retry1")
    assert res.startswith("错误：无法启动本地 shell 进程（")
    assert tool._shell_cmd in res
    assert "命令尚未进入 shell 执行" in res
    assert "WinError 5" in res
    assert "派发 SubAgent 重试均无效" in res
    assert "立即停手向用户如实报告" in res
    assert _is_tool_error_result("shell", res, False) is True
    ok, _ = result_lines("shell", {"command": "echo retry1"}, res)
    assert ok is False


# ── 2026-12-28 跨层审计批次 3：非分离路径关闭 process._transport & Windows 后台生命周期契约对齐 ──


@pytest.mark.asyncio
async def test_non_detached_paths_close_process_transport(tool, monkeypatch):
    """常规结束、超时与取消的非 detached 路径必须在 finally 中确保 process._transport 已关闭防 Proactor 句柄泄漏。"""
    closed_pids: set[int] = set()
    spawned_procs: list = []
    orig_exec = asyncio.create_subprocess_exec
    orig_shell = asyncio.create_subprocess_shell

    def _wrap_proc(proc):
        spawned_procs.append(proc)
        real_transport = getattr(proc, "_transport", None)
        if real_transport is not None:
            orig_close = real_transport.close

            def tracked_close():
                closed_pids.add(proc.pid)
                return orig_close()

            real_transport.close = tracked_close
        return proc

    async def wrapped_exec(*a, **kw):
        return _wrap_proc(await orig_exec(*a, **kw))

    async def wrapped_shell(*a, **kw):
        return _wrap_proc(await orig_shell(*a, **kw))

    monkeypatch.setattr(shell_mod.asyncio, "create_subprocess_exec", wrapped_exec)
    monkeypatch.setattr(shell_mod.asyncio, "create_subprocess_shell", wrapped_shell)

    out = await tool.execute(command="echo transport_ok")
    assert "transport_ok" in out
    assert spawned_procs[-1].pid in closed_pids
    assert spawned_procs[-1]._transport.is_closing()

    # 后台孙进程占着管道 + 主命令超时（Proactor 不会因 EOF 自动 close，全靠 finally 显式关闭）
    sleep_cmd = "sleep 30 & sleep 10" if tool.is_posix else "Start-Sleep -Seconds 10"
    out_to = await tool.execute(command=sleep_cmd, timeout=1)
    assert "超时" in out_to
    assert spawned_procs[-1].pid in closed_pids
    assert spawned_procs[-1]._transport.is_closing()


def test_windows_background_note_and_schema_reflect_job_reaping_truth(monkeypatch):
    from loongcli.tools.shell import ShellTool, _background_note

    monkeypatch.setattr(shell_mod.platform, "system", lambda: "Windows")
    win_note = _background_note()
    assert "自动回收" in win_note and "不会跨调用常驻" in win_note
    assert "后台进程照常运行" not in win_note

    monkeypatch.setattr(shell_mod.platform, "system", lambda: "Linux")
    posix_note = _background_note()
    assert "后台进程照常运行" in posix_note

    timeout_desc = ShellTool.parameters["properties"]["timeout"]["description"]
    assert "Windows" in timeout_desc and "reaped" in timeout_desc


def test_pure_search_exit_code_1_treated_as_no_matches_not_error():
    """e2b5663e12db 回归：grep/rg/git grep（含纯管道结尾）无匹配返回 exit code 1 且无输出时视为正常无匹配，
    不带 [exit code: 1] 错误头；语法/文件错误（exit 2）或含 &&/; 的复合命令仍保留非零退出码错误头。"""
    from loongcli.core.agent import _is_tool_error_result
    from loongcli.tools.shell import _build_result, _is_pure_search_command
    from loongcli.tui.tool_display import result_lines

    for cmd in (
        "grep -rn 'nonexistent' src/",
        "grep -ril tsubasa /d/skills 2>/dev/null",
        "find '/c/Start Menu' -iname '*.lnk' 2>/dev/null | grep -i -E 'tsubasa|yamabiko'",
        "rg 'missing_symbol' loongcli/",
        "git grep -n 'no_such_key'",
    ):
        assert _is_pure_search_command(cmd) is True, cmd
        out = _build_result([], [], 1, command=cmd)
        assert out == "(no matches)"
        assert _is_tool_error_result("shell", out, False) is False
        ok, _ = result_lines("shell", {"command": cmd}, out)
        assert ok is True

    # 复合链式命令或非搜索命令绝不误判为无匹配
    for non_pure in (
        "exit 1",
        "false && grep foo README.md",
        "echo a; grep foo README.md",
        "grep foo README.md > out.txt",
        "find /d -iname '*tsubasa*' 2>/dev/null",
    ):
        assert _is_pure_search_command(non_pure) is False, non_pure
        err_out = _build_result([], [], 1, command=non_pure)
        assert err_out.startswith("[exit code: 1")
        assert _is_tool_error_result("shell", err_out, False) is True

    # grep 真报错（exit 2 或带 stderr）仍按错误返回
    real_err = _build_result([], ["grep: /no/such/file: No such file or directory"], 2, command="grep a /no/such/file")
    assert real_err.startswith("[exit code: 2")
    assert _is_tool_error_result("shell", real_err, False) is True


def test_decode_line_bytes_strips_nul_and_del_control_bytes():
    """e2b5663e12db 回归：读注册表虚拟文件或二进制残片混入的 NUL(\\x00) 与 DEL(\\x7f) 在解码层剥除，保留 \\t 与中文。"""
    from loongcli.tools.shell import _decode_line_bytes

    raw = "127.0.0.1:10888\x00\t代理\x7f正常".encode("utf-8")
    decoded = _decode_line_bytes(raw)
    assert "\x00" not in decoded and "\x7f" not in decoded
    assert decoded == "127.0.0.1:10888\t代理正常"
