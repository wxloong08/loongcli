"""子进程控制台隔离：harness 派生的任何子进程都不得与 TUI 共用控制台。

Windows 上控制台是「一个宿主进程 + N 个附着的客户端」，输入缓冲、输入/输出模式
都是**整个控制台的全局状态**。子进程默认继承父进程的控制台——即使它的 stdout/stderr
已经重定向到管道，它（和它的全部后代）仍然附着在 TUI 的控制台上，可以：

- 改控制台模式：MSYS2/cygwin 运行时在跑原生子进程期间会改写模式，git 启动编辑器前后
  也会 save/restore。TUI 的渲染线程在同一时刻往同一个控制台写，承受全部后果。
- 读走键盘输入：cygwin 的 cons_master_thread 会把输入记录读出再写回；vim 这类
  交互程序直接抢键盘，TUI 的 Esc/插话收不到。

2026-11-13 真机事故（会话 b379c5b3aaa0）：一条 `git rebase -i`（bash → git.exe → sh
编辑器脚本）期间控制台输出模式被改，Rich Live 恰好写入双宽中文字符，命中 Windows
Terminal 1.24 的宿主死循环（microsoft/terminal#20693）——OpenConsole 单核 100% 空转，
此后所有控制台 API 调用永久阻塞：事件循环卡在 kbhit()、渲染线程卡在 WriteConsoleW，
命令早已跑完但结果永远没人收，Esc/Ctrl+C 全部失效，只能杀进程。

修法是结构性的：CREATE_NO_WINDOW 让子进程树得到**自己的**隐藏控制台，与 TUI 的
控制台物理隔离——不是修某一个触发条件，而是让「第二方动 TUI 的控制台」这件事
不可能发生。POSIX 没有共享控制台模式这回事，那边只需要把 stdin 掐掉。
"""
from __future__ import annotations

import asyncio
import os
import signal
import sys

_CREATE_NO_WINDOW = 0x08000000
_EXIT_POLL_INTERVAL = 0.05
_DEFAULT_GRACEFUL_WAIT = 3.0

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    class _BasicLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IoCounters(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint64) for n in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
        )]

    class _ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _BasicLimits),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    # 独立 WinDLL 实例显式绑定 64 位 HANDLE / BOOL / DWORD 签名：
    # 避免污染全局 ctypes.windll.kernel32，同时防止 64 位 Windows 下句柄值 > 0x7FFFFFFF
    # 被默认 32 位 c_long 截断或触发 ctypes.ArgumentError。
    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    _k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _k32.CreateJobObjectW.restype = wintypes.HANDLE

    _k32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
    ]
    _k32.SetInformationJobObject.restype = wintypes.BOOL

    _k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _k32.OpenProcess.restype = wintypes.HANDLE

    _k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _k32.AssignProcessToJobObject.restype = wintypes.BOOL

    _k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _k32.TerminateJobObject.restype = wintypes.BOOL

    _k32.CloseHandle.argtypes = [wintypes.HANDLE]
    _k32.CloseHandle.restype = wintypes.BOOL
else:
    _k32 = None


def isolated_console_kwargs() -> dict:
    """返回传给 subprocess / asyncio 子进程创建函数的隔离参数。

    Windows：creationflags=CREATE_NO_WINDOW（独立隐藏控制台）。
    其他平台：空 dict（creationflags 在 POSIX 上传非零值会抛 ValueError）。
    stdin 由调用方自己决定（DEVNULL 或 PIPE）——不要继承。
    """
    if sys.platform == "win32":
        return {"creationflags": _CREATE_NO_WINDOW}
    return {}


class WindowsJob:
    """Windows Job Object：把子进程（shell / Hook / LSP 等）及其全部后代圈进一个终止单元。

    MSYS2 bash 的 fork/exec 仿真会打断 Windows 父子链（真机实证：bash -c
    "sleep 120" 里 sleep 的父进程是一个已消亡的中间 stub，不在 bash 链上），
    taskkill /T、psutil 这类按父子链枚举的树杀全部结构性漏杀。Job 成员资格
    由内核在进程创建时继承，与父子链无关，是 Windows 上唯一可靠的整树终止。
    KILL_ON_JOB_CLOSE 兜底：句柄关闭（含 loongcli 崩溃或被强关窗口 X 杀掉）时内核自动收尸——
    命令正常结束后关句柄也会带走它遗留的后台进程，harness 不留隐形残留。

    ⚠ 不能加 JOB_OBJECT_LIMIT_BREAKAWAY_OK（看似是常驻 daemon 的 opt-in 出口）：
    MSYS2/Cygwin runtime 一旦发现所在 job 允许 breakaway，会给它创建的**所有**
    子进程加 CREATE_BREAKAWAY_FROM_JOB——git bash 的全部后代逃逸，整树终止
    彻底失效（2026-07-16 A/B 实测：0x2800 下孙进程 not-in-job 且关句柄后存活）。
    命令需要启动常驻 daemon 时，正解是经 job 外的中介创建进程（如 WMI
    Win32_Process.Create，新进程挂在 WmiPrvSE 下、不继承调用者的 job）——
    见 D:/skills/chrome-cli 的 _start_daemon。
    """

    def __init__(self, handle):
        self._handle = handle

    @classmethod
    def create_and_assign(cls, pid: int) -> "WindowsJob | None":
        """创建 job 并圈入 pid；非 Windows 或任一步失败返回 None（调用方退化为直接终止）。"""
        if sys.platform != "win32" or _k32 is None or not isinstance(pid, int) or pid <= 0:
            return None

        handle = _k32.CreateJobObjectW(None, None)
        if not handle:
            return None
        info = _ExtendedLimits()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE

        ok = _k32.SetInformationJobObject(
            handle, 9,  # JobObjectExtendedLimitInformation
            ctypes.byref(info), ctypes.sizeof(info),
        )
        if not ok:
            _k32.CloseHandle(handle)
            return None
        PROCESS_SET_QUOTA, PROCESS_TERMINATE = 0x0100, 0x0001
        proc = _k32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, pid)
        if not proc:
            _k32.CloseHandle(handle)
            return None
        assigned = _k32.AssignProcessToJobObject(handle, proc)
        _k32.CloseHandle(proc)
        if not assigned:
            _k32.CloseHandle(handle)
            return None
        return cls(handle)

    def terminate(self):
        if self._handle and _k32 is not None:
            _k32.TerminateJobObject(self._handle, 1)

    def close(self):
        if self._handle and _k32 is not None:
            _k32.CloseHandle(self._handle)
            self._handle = None


_WindowsJob = WindowsJob


async def wait_process_exit(process, timeout: float) -> bool:
    """等子进程本身退出（不等管道）。

    不能用 process.wait()：实测 Python 3.12 的 asyncio 要等全部管道关闭才返回，
    后台孙进程占着管道时会一直挂住。returncode 在进程退出时就有值。
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + max(0.0, timeout)
    while process.returncode is None:
        if loop.time() >= deadline:
            return False
        await asyncio.sleep(_EXIT_POLL_INTERVAL)
    return True


def signal_process_group(process, sig) -> None:
    if sys.platform == "win32":  # 无 Job 时的退化路径
        if sig == signal.SIGTERM:
            process.terminate()
        else:
            process.kill()
        return
    try:
        os.killpg(process.pid, sig)  # start_new_session：pgid == 子进程 pid
    except (ProcessLookupError, PermissionError):
        try:
            process.send_signal(sig)
        except ProcessLookupError:
            pass


async def terminate_process_tree(
    process,
    job: "WindowsJob | None" = None,
    graceful_wait: float = _DEFAULT_GRACEFUL_WAIT,
) -> None:
    """按整树收尾（超时与取消两条路共用，shell 与 hook 统一对齐）。"""
    if process is None or process.returncode is not None:
        return
    if job is not None:
        job.terminate()
    else:
        signal_process_group(process, signal.SIGTERM)
    if not await wait_process_exit(process, graceful_wait):
        signal_process_group(process, getattr(signal, "SIGKILL", signal.SIGTERM))
        await wait_process_exit(process, graceful_wait)
