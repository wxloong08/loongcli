from __future__ import annotations
import asyncio
import functools
import locale
import os
import platform
import re
import shlex
import shutil
import signal
from pathlib import Path
from typing import NamedTuple
from loongcli.tools.base import Tool
from loongcli.core.events import ShellOutput
from loongcli.core.subproc import (
    WindowsJob as _WindowsJob,
    isolated_console_kwargs,
    signal_process_group,
    terminate_process_tree,
    wait_process_exit,
)

_GRACEFUL_WAIT = 3  # seconds to wait between terminate and kill
# 单条流的内存上限：超限后仍持续读取（让子进程别因管道满而阻塞），但不再累积进
# lines，防 `yes` 这类无限输出在超时窗口内把内存吃满。
_MAX_STREAM_CHARS = 5_000_000
_READ_CHUNK_BYTES = 16_384
_STREAM_TRUNCATED_MARKER = "... (输出过多，后续内容已丢弃)"
# 单条命令超时上限（与 Claude Code 的 10 分钟同）：Harbor 基线里模型给一条命令传过 920 秒，
# 而整题时限才 900 秒——一条命令吃光全部预算。更长的任务应后台运行并重定向输出。
_MAX_TIMEOUT = 600
# shell 本身退出后，再等多久把管道里剩余输出读完。超过仍不 EOF，说明命令里 `cmd &` 起的后台进程
# 继承了输出管道——不再等它（否则一直挂到超时），照常返回。
_DRAIN_AFTER_EXIT = 1.0
_POLL_INTERVAL = 0.05
_BACKGROUND_NOTE = (
    "[命令已结束；它启动的后台进程仍占用输出管道，之后的输出不再收集（后台进程照常运行）。"
    "需要它的日志请重定向，如 `cmd > /tmp/cmd.log 2>&1 &`]"
)
_WINDOWS_BACKGROUND_NOTE = (
    "[命令已结束；它启动的后台进程仍占用输出管道，之后的输出不再收集。"
    "注意：Windows 下单次 shell 绑定了生命周期 Job Object（KILL_ON_JOB_CLOSE），"
    "命令返回时其直接启动的后台进程（含 `&` 或重定向输出）会随 Job 自动回收、不会跨调用常驻；"
    "长耗时任务请调大 timeout（上限 600 秒）在前台等待完成]"
)


def _background_note() -> str:
    return _WINDOWS_BACKGROUND_NOTE if platform.system() == "Windows" else _BACKGROUND_NOTE
# 后台进程占着管道时，继续把输出读走丢弃（防管道写满让它阻塞）；持有引用防任务被回收
_detached_drains: set[asyncio.Task] = set()


async def _wait_exit(process, timeout: float) -> bool:
    """等 shell 进程本身退出（不等管道）。"""
    return await wait_process_exit(process, timeout)


def _format_spawn_error(shell_cmd: str, err: OSError) -> str:
    """区分宿主无法启动 shell 进程与 shell 内部命令报错，阻断模型变参或派发 SubAgent 盲试。"""
    return (
        f"错误：无法启动本地 shell 进程（{shell_cmd}）：{err}，"
        "命令尚未进入 shell 执行（Windows 下 WinError 5 通常为本机杀毒软件/安全策略临时拦截进程创建）；"
        "修改命令参数或派发 SubAgent 重试均无效，请立即停手向用户如实报告。"
    )


async def _drain_detached(readers: asyncio.Future, process) -> None:
    try:
        await readers
    except BaseException:  # noqa: BLE001 — 包括退出时 asyncio.run 的取消
        pass
    finally:
        # 在事件循环关闭前关掉管道：否则 transport 在循环关闭后被回收，打出
        # 「Event loop is closed」traceback（Harbor 基线 query-optimize 实例）
        transport = getattr(process, "_transport", None)
        if transport is not None:
            transport.close()


async def _cancel_readers(readers: asyncio.Future | None) -> None:
    """取消读流 gather 任务并回收 CancelledError，防止 GC 打印 _GatheringFuture 未检索异常。"""
    if readers is None:
        return
    if not readers.done():
        readers.cancel()
    await asyncio.gather(readers, return_exceptions=True)


def _fallback_encodings() -> tuple[str, ...]:
    """UTF-8 严格解码失败时的候选本地编码（兼容 Windows 原生工具的 GBK/CP936 输出）。"""
    encs: list[str] = []
    pref = (locale.getpreferredencoding(False) or "").lower()
    if pref and pref not in ("utf-8", "utf8", "ascii"):
        encs.append(pref)
    if platform.system() == "Windows" and "gbk" not in encs and "cp936" not in encs:
        encs.append("gbk")
    return tuple(encs)


_FALLBACK_ENCODINGS = _fallback_encodings()
_BINARY_CTRL_TRANS = str.maketrans("", "", "\x00\x7f")
_SEARCH_DEVNULL_RE = re.compile(
    r"\s*(?:\d|&)?>\s*(?:/dev/null|nul)(?=$|[\s;|&)])|\s*\d>&\d",
    re.IGNORECASE,
)
_PURE_SEARCH_PROGS = frozenset({"grep", "egrep", "fgrep", "rg"})


def _is_pure_search_command(command: str) -> bool:
    """判断命令是否为单条或纯管道结尾的 grep/rg/git grep 搜索（不含 ;/&&/||/&/换行/重定向/命令替换）。

    此类命令在 POSIX / ripgrep 规范下 exit code 1 且无 stdout/stderr 的唯一含义是「0 条匹配」，并非执行错误。
    """
    if not command or not command.strip():
        return False
    cleaned = _SEARCH_DEVNULL_RE.sub("", command).strip()
    if not cleaned:
        return False
    segments: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    i, n = 0, len(cleaned)
    while i < n:
        ch = cleaned[i]
        if quote == "'":
            buf.append(ch)
            if ch == "'":
                quote = None
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            buf.append(ch)
            buf.append(cleaned[i + 1])
            i += 2
            continue
        if quote == '"':
            if ch == "`" or cleaned.startswith("$(", i):
                return False
            buf.append(ch)
            if ch == '"':
                quote = None
            i += 1
            continue
        if ch in "'\"":
            quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch in ";\r\n&<>`" or cleaned.startswith(("$(", "<("), i):
            return False
        if ch == "|":
            if i + 1 < n and cleaned[i + 1] == "|":
                return False
            seg = "".join(buf).strip()
            if not seg:
                return False
            segments.append(seg)
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    if quote is not None:
        return False
    tail = "".join(buf).strip()
    if not tail:
        return False
    segments.append(tail)
    try:
        tokens = shlex.split(segments[-1], posix=True)
    except ValueError:
        return False
    if not tokens:
        return False
    prog = re.split(r"[/\\]", tokens[0])[-1].lower()
    if prog.endswith(".exe"):
        prog = prog[:-4]
    if prog in _PURE_SEARCH_PROGS:
        return True
    return prog == "git" and len(tokens) >= 2 and tokens[1].lower() == "grep"


def _decode_line_bytes(raw: bytes) -> str:
    """优先按 UTF-8 严格解码；失败时回退本地编码（如 Windows GBK），最后用 UTF-8 replace 兜底；剥除 NUL/DEL 二进制字节。"""
    if not raw:
        return ""
    try:
        return raw.decode("utf-8").translate(_BINARY_CTRL_TRANS)
    except UnicodeDecodeError:
        pass
    for enc in _FALLBACK_ENCODINGS:
        try:
            return raw.decode(enc).translate(_BINARY_CTRL_TRANS)
        except (UnicodeDecodeError, LookupError):
            continue
    return raw.decode("utf-8", errors="replace").translate(_BINARY_CTRL_TRANS)


def _trim_incomplete_utf8_tail(data: bytes) -> tuple[bytes, bytes]:
    """切分无换行的超长字节块前，剥出末尾不完整的 UTF-8 多字节序列（最多 3 字节）留待下一块拼接。"""
    n = len(data)
    for offset in range(1, min(4, n)):
        idx = n - offset
        b = data[idx]
        if 0x80 <= b < 0xC0:
            continue  # 续字节，继续向前找起始字节
        if b < 0x80:
            return data, b""  # ASCII 单字节已完整
        if 0xC0 <= b < 0xE0:
            need = 2
        elif 0xE0 <= b < 0xF0:
            need = 3
        elif 0xF0 <= b < 0xF8:
            need = 4
        else:
            return data, b""
        if offset < need and all(0x80 <= x < 0xC0 for x in data[idx + 1:]):
            return data[:idx], data[idx:]
        return data, b""
    return data, b""


class ShellSpec(NamedTuple):
    cmd: str            # executable to invoke
    args: list[str]     # args preceding the command string
    label: str          # human-readable name for prompt display
    is_posix: bool      # True for bash-family shells (POSIX syntax)


def _find_git_bash() -> str | None:
    """Locate Git for Windows' bash.exe.

    Deliberately avoids ``shutil.which("bash")``: on machines with WSL that
    resolves to ``System32\\bash.exe`` (the WSL launcher), a completely
    different shell. We derive bash from the ``git`` install instead.
    """
    candidates: list[str] = []
    git = shutil.which("git")
    if git:
        # git.exe 可能位于 <root>\cmd\、<root>\bin\，或——当本进程本身运行在
        # git bash 里时——<root>\mingw64\bin\。固定 parent.parent 只覆盖前两种，
        # 第三种会推导失败静默退化到 PowerShell（真实复现）。沿祖先逐级找。
        for anc in list(Path(git).parents)[:4]:
            candidates.append(str(anc / "bin" / "bash.exe"))
    candidates.append(r"C:\Program Files\Git\bin\bash.exe")
    candidates.append(r"C:\Program Files (x86)\Git\bin\bash.exe")
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


def _venv_env() -> dict | None:
    """cwd 存在 .venv 时，把它的可执行目录前置到子进程 PATH。

    环境接地：不靠模型自觉记得用虚拟环境——真机三次事故都是模型裸调 `pytest`/
    `python` 解析到全局解释器（缺依赖 + 版本不符），先误诊"项目有语法错误"，
    最后一次甚至据此改了无关源码。PATH 前置后命令确定性解析到 .venv，
    与"激活虚拟环境"的语义一致。无 .venv 时返回 None（继承父环境，行为不变）。
    """
    venv = Path.cwd() / ".venv"
    bin_dir = venv / ("Scripts" if platform.system() == "Windows" else "bin")
    if not bin_dir.is_dir():
        return None
    env = os.environ.copy()
    env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    env["VIRTUAL_ENV"] = str(venv)
    return env


def _child_env() -> dict:
    """shell 子进程的环境：.venv 前置（若有）+ 非交互默认值。

    GIT_EDITOR=true（仅当环境里没设时）：agent 的 shell 没有人坐在键盘前，git 一旦拉起
    编辑器（裸 `git commit`、`git rebase --continue`、非 ff 的 `git merge`）就只能等满
    超时才被整树杀掉——控制台隔离后 vim 抢不到 TUI 的键盘了，但它仍会对着自己的隐藏
    控制台干等（实测 25s 超时用满）。`true` 是「什么都不改、立即成功」的编辑器：
    裸 commit 因提交信息为空被 git 立即中止并报错，rebase/merge 接受默认信息继续。
    与 Claude Code 的做法一致。

    用 setdefault 而不是覆盖：用户在自己 shell 里显式设了 GIT_EDITOR 的，尊重；
    命令里内联的 `GIT_EDITOR=x git …` 本来就优先于环境，不受影响。GIT_SEQUENCE_EDITOR
    不单独设——它未设时回落到 GIT_EDITOR，一处管两处。
    """
    env = _venv_env() or os.environ.copy()
    env.setdefault("GIT_EDITOR", "true")
    return env


@functools.lru_cache(maxsize=1)
def resolve_shell() -> ShellSpec:
    """Pick the shell for the current OS (stable for the process lifetime).

    Windows prefers git bash and falls back to PowerShell when it is absent,
    so the tool never breaks on a machine without Git installed.
    """
    if platform.system() == "Windows":
        bash = _find_git_bash()
        if bash:
            return ShellSpec(cmd=bash, args=["-c"], label="git bash", is_posix=True)
        return ShellSpec(
            cmd="powershell",
            args=["-NoProfile", "-NonInteractive", "-Command"],
            label="PowerShell",
            is_posix=False,
        )
    shell = os.environ.get("SHELL", "bash")
    return ShellSpec(cmd="bash", args=["-c"], label=os.path.basename(shell) or "bash", is_posix=True)


class ShellTool(Tool):
    name = "shell"
    description = (
        "Execute a shell command and return its output. Uses git bash on Windows (falls back to PowerShell "
        "if Git is not installed), bash on Linux/Mac. Long output is trimmed automatically to its beginning "
        "and end, and the full text is saved to a file you can read — so do not pipe commands into `head` or "
        "`tail` just to shorten output: a pipe replaces the command's exit code with that of `tail`."
    )
    parameters = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": (
                    "The shell command to execute. POSIX/bash syntax ONLY, even on "
                    "Windows (runs in git bash): use forward slashes and plain `cd <dir>`; "
                    "never use cmd.exe/PowerShell syntax like `cd /d`, `dir`, or backslash paths."
                ),
            },
            "timeout": {
                "type": "integer",
                "minimum": 1,
                "maximum": _MAX_TIMEOUT,
                "description": (
                    f"Timeout in seconds. Default: 120, maximum: {_MAX_TIMEOUT}. On Linux/Mac, longer jobs "
                    "can run in the background with output redirected (`cmd > /tmp/cmd.log 2>&1 &`); "
                    "on Windows, direct background children (`&`) are automatically reaped when the shell call returns."
                ),
            },
        },
        "required": ["command"],
    }
    supports_progress = True

    def __init__(self):
        spec = resolve_shell()
        self._shell_cmd = spec.cmd
        self._shell_args = spec.args
        self.shell_label = spec.label
        self.is_posix = spec.is_posix
        self._progress_callback = None

    async def _read_stream(self, stream, stream_name: str, lines: list[str], state: dict | None = None):
        total = 0
        capped = False
        buf = bytearray()

        def _emit(raw_line: bytes) -> None:
            nonlocal total, capped
            if capped:
                return
            if raw_line.endswith(b"\r"):
                raw_line = raw_line[:-1]
            line = _decode_line_bytes(raw_line)
            remaining = _MAX_STREAM_CHARS - total
            if len(line) > remaining:
                line = line[:remaining]
            lines.append(line)
            total += len(line) + 1
            if self._progress_callback:
                self._progress_callback(ShellOutput(line=line, stream=stream_name))
            if total >= _MAX_STREAM_CHARS:
                lines.append(_STREAM_TRUNCATED_MARKER)
                capped = True

        # 分块 read() 而非 StreamReader.readline()：默认 64 KiB 单行上限会让压缩 JSON/JS 或
        # 无 \n 的 \r 进度条直接抛 LimitOverrunError/ValueError 丢掉整条命令结果。
        while True:
            chunk = await stream.read(_READ_CHUNK_BYTES)
            if not chunk:
                if buf and not capped and not (state is not None and state.get("detached")):
                    _emit(bytes(buf))
                    buf.clear()
                break
            if state is not None and state.get("detached"):
                if buf:
                    buf.clear()
                continue  # 工具已返回：只读走丢弃，不再累积、不再推进度
            if capped:
                continue  # 超限后只排空管道防子进程写阻塞，不再解码或推进度队列
            buf.extend(chunk)
            while not capped:
                nl = buf.find(b"\n")
                if nl != -1:
                    raw_line = bytes(buf[:nl])
                    del buf[:nl + 1]
                    _emit(raw_line)
                    continue
                # 单行无 \n 且缓冲已达剩余字符配额对应的最大字节预算（UTF-8 至多 4 字节/字符）：
                # 先剥离末尾不完整多字节序列再刷出，防无限无换行流撑爆内存。
                flush_bytes = max(64, (_MAX_STREAM_CHARS - total) * 4)
                if len(buf) >= flush_bytes:
                    ready, tail = _trim_incomplete_utf8_tail(bytes(buf))
                    buf.clear()
                    if tail and not capped:
                        buf.extend(tail)
                    _emit(ready)
                    if capped:
                        buf.clear()
                    break
                break

    async def execute(self, command: str, timeout: int = 120) -> str:
        if not command or not command.strip():
            return "错误：command 不能为空"
        if timeout <= 0:
            return f"错误：timeout 必须为正整数（当前 {timeout}）"
        # cmd 语法归一：模型（qwen 三次复发）在 Windows 上惯写 `cd /d D:/x`，
        # bash 的 cd 只吃一个参数，`/d` 会导致 "too many arguments"。bash 里
        # `cd /d <路径>` 两参形式无合法含义，确定性改写零误伤；提示层已拦不住。
        if self.is_posix:
            command = re.sub(r"(?<![\w-])cd\s+/[dD]\s+(?=\S)", "cd ", command)
        clamp_note = ""
        if timeout > _MAX_TIMEOUT:
            clamp_note = (
                f"[timeout {timeout} 秒超过上限，已按 {_MAX_TIMEOUT} 秒执行；"
                "更长的任务请后台运行并重定向输出]"
            )
            timeout = _MAX_TIMEOUT
        process = None
        job = None
        readers = None
        handed_off_to_drain = False
        try:
            env = _child_env()
            if platform.system() == "Windows":
                full_cmd = [self._shell_cmd] + self._shell_args + [command]
                # stdin=DEVNULL + 独立隐藏控制台：子进程树不得附着在 TUI 的控制台上
                # （共享控制台 = 共享输入缓冲与模式，见 core/subproc.py 的事故记录）。
                # 副带效果：要键盘输入的命令（编辑器、密码提示）读到 EOF 立即失败，
                # 而不是抢走 TUI 的按键挂到超时。
                try:
                    process = await asyncio.create_subprocess_exec(
                        *full_cmd,
                        stdin=asyncio.subprocess.DEVNULL,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                        env=env,
                        **isolated_console_kwargs(),
                    )
                except OSError as e:
                    return _format_spawn_error(self._shell_cmd, e)
                # 立刻圈进 Job（后代自动继承成员资格）；失败退化为直接终止
                job = _WindowsJob.create_and_assign(process.pid)
            else:
                try:
                    process = await asyncio.create_subprocess_shell(
                        command,
                        stdin=asyncio.subprocess.DEVNULL,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                        executable=self._shell_cmd,
                        env=env,
                        # 自成进程组：超时/取消时 killpg 整组。只杀 bash 收不掉 `a & b` 里的后台进程
                        start_new_session=True,
                    )
                except OSError as e:
                    return _format_spawn_error(self._shell_cmd, e)

            stdout_lines: list[str] = []
            stderr_lines: list[str] = []
            state = {"detached": False}
            readers = asyncio.ensure_future(asyncio.gather(
                self._read_stream(process.stdout, "stdout", stdout_lines, state),
                self._read_stream(process.stderr, "stderr", stderr_lines, state),
            ))
            loop = asyncio.get_running_loop()
            deadline = loop.time() + timeout

            try:
                # 读输出的同时盯 shell 本身是否退出：只等管道 EOF 的话，后台进程占着管道就挂到超时
                while not readers.done():
                    if process.returncode is not None:
                        try:
                            await asyncio.wait_for(asyncio.shield(readers), timeout=_DRAIN_AFTER_EXIT)
                        except asyncio.TimeoutError:
                            state["detached"] = True
                        break
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        raise asyncio.TimeoutError
                    await asyncio.wait({readers}, timeout=min(_POLL_INTERVAL, remaining))
                if not state["detached"]:
                    readers.result()  # 读流本身出错时抛出，走下面的通用错误分支
                    # 管道都关了但进程还在（命令关掉了自己的 stdout/stderr）：等它退出，仍受总超时约束
                    if not await _wait_exit(process, max(0.0, deadline - loop.time())):
                        raise asyncio.TimeoutError
            except asyncio.TimeoutError:
                await _cancel_readers(readers)
                res = await self._handle_timeout(
                    process, job, timeout, stdout_lines, stderr_lines,
                )
                return f"{res}\n{clamp_note}" if clamp_note else res

            output = _build_result(stdout_lines, stderr_lines, process.returncode, command=command)
            if state["detached"]:
                task = asyncio.ensure_future(_drain_detached(readers, process))
                _detached_drains.add(task)
                task.add_done_callback(_detached_drains.discard)
                handed_off_to_drain = True
                output = f"{output}\n{_background_note()}"
            # 钳制提示置尾（同后台附注）：首行必须保留 [exit code: N] 或 ⚠，
            # 否则 _is_tool_error_result、Web UI toolBadge 与 TUI 错误渲染全部失配。
            return f"{output}\n{clamp_note}" if clamp_note else output

        except asyncio.CancelledError:
            # stop_task 的取消只在 await 点生效，协程死了子进程不会跟着死——
            # 超时路径有 terminate→kill，取消路径此前没有，孤儿进程会一直跑
            await _cancel_readers(readers)
            if process is not None:
                await self._shutdown_process(process, job)
            raise
        except Exception as e:
            await _cancel_readers(readers)
            if process is not None:
                await self._shutdown_process(process, job)
            return f"错误：{e}"
        finally:
            # KILL_ON_JOB_CLOSE：正常结束时顺带收掉命令遗留的后台进程；
            # 超时/取消路径此时树已终止，关句柄只是释放内核对象
            if job is not None:
                job.close()
            if not handed_off_to_drain and process is not None:
                transport = getattr(process, "_transport", None)
                if transport is not None:
                    transport.close()

    async def _shutdown_process(self, process, job: "_WindowsJob | None" = None) -> None:
        """按整树收尾（超时与取消两条路共用）。"""
        await terminate_process_tree(process, job, graceful_wait=_GRACEFUL_WAIT)

    @staticmethod
    def _signal_group(process, sig) -> None:
        signal_process_group(process, sig)

    async def _handle_timeout(
        self, process, job, timeout: int,
        stdout_lines: list[str], stderr_lines: list[str],
    ) -> str:
        await self._shutdown_process(process, job)

        output_lines = stdout_lines + stderr_lines
        if output_lines:
            output = "\n".join(output_lines).strip()
            return f"⚠ 命令超时（{timeout}秒）\n{output}\n\n[... 进程已终止]"
        return f"⚠ 命令超时（{timeout}秒）\n[... 进程已终止]"


def _build_result(
    stdout_lines: list[str],
    stderr_lines: list[str],
    returncode: int,
    command: str = "",
) -> str:
    """Build result string with exit code hint."""
    if returncode == 1 and not stdout_lines and not stderr_lines and _is_pure_search_command(command):
        return "(no matches)"

    parts = []
    if stdout_lines:
        parts.append("\n".join(stdout_lines))
    if stderr_lines:
        parts.append("\n".join(stderr_lines))

    output = "\n".join(parts).strip()

    if returncode != 0:
        hint = _exit_code_hint(returncode, output)
        if hint:
            output = f"[exit code: {returncode} — {hint}]\n{output}"
        else:
            output = f"[exit code: {returncode}]\n{output}"

    # 不在此处自截：全文（≤ _MAX_STREAM_CHARS/流）交给入口 ToolResultManager——超过 60K 时
    # 它把完整结果落盘、上下文留头尾预览 + read_file 指针。入口要落「完整」必须拿到截断前的
    # 真全文，故落盘点必须在入口、shell 不能先截（此前这里先截 10000 再被入口砍成 2000 = 双重截断且尾丢）。
    return output if output else "(no output)"


def _exit_code_hint(code: int, output: str = "") -> str:
    """Return a human-readable hint for common exit codes."""
    if code == 1:
        return "一般错误"
    if code == 2:
        return "命令用法错误（参数可能不正确）"
    if code == 126:
        return "命令不可执行（请检查权限或格式）"
    if code == 127:
        # Windows + MSYS2 Git Bash 下，原生子进程调 abort() / 缺 DLL 也会以 127 退出且无 bash "not found" 报错；
        # 若一口咬定「命令不存在」，模型会反复换 python 路径空转（2026-12-09 gemini dogfood 连花 5 次调用）
        low = output.lower()
        if platform.system() == "Windows" and "not found" not in low and "no such file" not in low:
            return "命令不存在，或 Windows 子进程异常中止（如 abort / DLL 缺失）"
        return "命令不存在或不可执行（请检查是否安装）"
    if code == 139 or (platform.system() == "Windows" and code == 2816):
        # MSYS2 Git Bash 在 Windows 原生子进程触发 0xC0000005 访问冲突时返回 2816（11 << 8，SIGSEGV）
        return "进程崩溃（SIGSEGV / 内存访问越界）"
    if platform.system() != "Windows" and code == 137:
        return "进程被 SIGKILL 终止（可能是 OOM）"
    return ""
