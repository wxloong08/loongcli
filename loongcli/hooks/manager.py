from __future__ import annotations
import asyncio
import json
import logging
import re
import sys
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from loongcli.core.subproc import (
    WindowsJob,
    isolated_console_kwargs,
    terminate_process_tree,
    wait_process_exit,
)

logger = logging.getLogger(__name__)

EXIT_CODE_BLOCK = 2
_HOOK_READ_CHUNK = 16_384
_HOOK_POLL_INTERVAL = 0.05
_HOOK_DRAIN_AFTER_EXIT = 0.5
_HOOK_GRACEFUL_WAIT = 2.0


async def _cancel_task(fut: asyncio.Future | None) -> None:
    if fut is None:
        return
    if not fut.done():
        fut.cancel()
    await asyncio.gather(fut, return_exceptions=True)


class HookEvent(Enum):
    PRE_TOOL_USE = "PreToolUse"
    POST_TOOL_USE = "PostToolUse"
    SESSION_START = "SessionStart"
    SESSION_END = "SessionEnd"


@dataclass
class HookConfig:
    matcher: str
    command: str
    timeout: float = 30.0

    def matches(self, tool_name: str | None) -> bool:
        if not self.matcher or self.matcher == "*":
            return True
        if tool_name is None:
            return self.matcher == "*" or not self.matcher
        for part in self.matcher.split("|"):
            if part.strip() == tool_name:
                return True
        return False


@dataclass
class HookResult:
    blocked: bool = False
    reason: str = ""
    output: str = ""
    exit_code: int = 0


class HookManager:
    def __init__(self):
        self._hooks: dict[HookEvent, list[HookConfig]] = {e: [] for e in HookEvent}

    @classmethod
    def from_config(cls, hooks_dict: dict[str, Any]) -> HookManager:
        manager = cls()
        for event_name, entries in hooks_dict.items():
            try:
                event = HookEvent(event_name)
            except ValueError:
                logger.warning("Unknown hook event: %s", event_name)
                continue
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if not isinstance(entry, dict) or "command" not in entry:
                    continue
                manager.add(event, HookConfig(
                    matcher=entry.get("matcher", "*"),
                    command=entry["command"],
                    timeout=float(entry.get("timeout", 30)),
                ))
        return manager

    def add(self, event: HookEvent, config: HookConfig):
        self._hooks[event].append(config)

    def has_hooks(self, event: HookEvent) -> bool:
        return len(self._hooks[event]) > 0

    async def run(
        self,
        event: HookEvent,
        context: dict[str, Any],
        tool_name: str | None = None,
    ) -> HookResult:
        matching = [h for h in self._hooks[event] if h.matches(tool_name)]
        if not matching:
            return HookResult()

        combined = HookResult()
        context_json = json.dumps(context, ensure_ascii=False)

        for hook in matching:
            result = await self._exec(hook, context_json)
            if result.output:
                combined.output += (result.output + "\n") if combined.output else result.output
            if result.exit_code == EXIT_CODE_BLOCK:
                combined.blocked = True
                combined.reason = result.output.strip() or f"Hook blocked: {hook.command}"
                combined.exit_code = EXIT_CODE_BLOCK
                break
            if result.exit_code != 0:
                combined.exit_code = result.exit_code
                logger.warning(
                    "Hook '%s' exited with code %d: %s",
                    hook.command, result.exit_code, result.output,
                )

        return combined

    async def _exec(self, hook: HookConfig, stdin_data: str) -> HookResult:
        proc = None
        job = None
        readers = None
        stdin_writer = None
        detached_pipes = False
        try:
            # 独立隐藏控制台：hook 是用户写的任意 shell 命令，同样不得附着在 TUI 的
            # 控制台上（见 core/subproc.py）。POSIX 自建进程组以支持整组回收。
            spawn_kwargs = dict(isolated_console_kwargs())
            if sys.platform != "win32":
                spawn_kwargs["start_new_session"] = True
            proc = await asyncio.create_subprocess_shell(
                hook.command,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                **spawn_kwargs,
            )
            if sys.platform == "win32":
                job = WindowsJob.create_and_assign(proc.pid)

            async def _feed_stdin() -> None:
                if proc.stdin is None:
                    return
                try:
                    if stdin_data:
                        proc.stdin.write(stdin_data.encode("utf-8"))
                        await proc.stdin.drain()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    try:
                        proc.stdin.close()
                    except Exception:
                        pass

            stdout_buf = bytearray()
            stderr_buf = bytearray()

            async def _pump(stream, buf: bytearray) -> None:
                if stream is None:
                    return
                while True:
                    chunk = await stream.read(_HOOK_READ_CHUNK)
                    if not chunk:
                        break
                    buf.extend(chunk)

            stdin_writer = asyncio.ensure_future(_feed_stdin())
            readers = asyncio.ensure_future(asyncio.gather(
                _pump(proc.stdout, stdout_buf),
                _pump(proc.stderr, stderr_buf),
            ))
            loop = asyncio.get_running_loop()
            deadline = loop.time() + hook.timeout

            try:
                while not readers.done():
                    if proc.returncode is not None:
                        try:
                            await asyncio.wait_for(
                                asyncio.shield(readers),
                                timeout=_HOOK_DRAIN_AFTER_EXIT,
                            )
                        except asyncio.TimeoutError:
                            detached_pipes = True
                        break
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        raise asyncio.TimeoutError
                    await asyncio.wait({readers}, timeout=min(_HOOK_POLL_INTERVAL, remaining))

                await _cancel_task(stdin_writer)
                if detached_pipes:
                    await _cancel_task(readers)
                else:
                    readers.result()
                    if not await wait_process_exit(proc, max(0.0, deadline - loop.time())):
                        raise asyncio.TimeoutError
            except asyncio.TimeoutError:
                await _cancel_task(stdin_writer)
                await _cancel_task(readers)
                await terminate_process_tree(proc, job, graceful_wait=_HOOK_GRACEFUL_WAIT)
                detached_pipes = True
                logger.warning("Hook '%s' timed out after %.0fs", hook.command, hook.timeout)
                return HookResult(output=f"Hook timed out: {hook.command}", exit_code=1)

            output = stdout_buf.decode("utf-8", errors="replace").strip()
            if not output and stderr_buf:
                output = stderr_buf.decode("utf-8", errors="replace").strip()

            return HookResult(
                blocked=(proc.returncode == EXIT_CODE_BLOCK),
                reason=output if proc.returncode == EXIT_CODE_BLOCK else "",
                output=output,
                exit_code=proc.returncode or 0,
            )
        except asyncio.CancelledError:
            await _cancel_task(stdin_writer)
            await _cancel_task(readers)
            if proc is not None:
                await terminate_process_tree(proc, job, graceful_wait=_HOOK_GRACEFUL_WAIT)
                detached_pipes = True
            raise
        except Exception as e:
            await _cancel_task(stdin_writer)
            await _cancel_task(readers)
            if proc is not None:
                await terminate_process_tree(proc, job, graceful_wait=_HOOK_GRACEFUL_WAIT)
                detached_pipes = True
            logger.warning("Hook '%s' failed: %s", hook.command, e)
            return HookResult(output=f"Hook error: {e}", exit_code=1)
        finally:
            if job is not None:
                job.close()
            if detached_pipes and proc is not None:
                transport = getattr(proc, "_transport", None)
                if transport is not None:
                    transport.close()
