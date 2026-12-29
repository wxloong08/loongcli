from __future__ import annotations
import asyncio
import base64
import binascii
import logging
import os
import re
import sys
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any, TextIO

from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client
from mcp.shared.exceptions import McpError

from loongcli.core.messages import make_image_sentinel, store_image_bytes
from loongcli.tools.base import Tool, ToolRegistry

logger = logging.getLogger(__name__)

_RETRYABLE = (OSError, ConnectionError, TimeoutError, EOFError)
# MCP SDK 底层流断连异常名（不直接 import 传递依赖 anyio，避免与 SDK 内部传输实现绑死）
_DISCONNECT_ERR_NAMES = frozenset({"ClosedResourceError", "BrokenResourceError", "EndOfStream"})


def _is_disconnect_error(e: BaseException) -> bool:
    return (
        isinstance(e, (ConnectionError, EOFError, BrokenPipeError))
        or type(e).__name__ in _DISCONNECT_ERR_NAMES
    )
_MAX_RETRIES = 2
_BACKOFF_BASE = 1.0
# 单次工具调用超时：挂死的 MCP server 工具不会无限阻塞整轮 agent。
_CALL_TIMEOUT = 120
# stdio / HTTP 握手与列工具默认超时：防异常 MCP 服务启动卡死整个 CLI。
_DEFAULT_CONNECT_TIMEOUT = 30
_CONNECTION_CLOSED_CODE = getattr(types, "CONNECTION_CLOSED", -32000)


def _err_detail(e: BaseException) -> str:
    """提取非空错误文本：anyio.ClosedResourceError() 等无参异常 str(e) 为空串，用类名兜底。"""
    msg = str(e).strip()
    return msg if msg else type(e).__name__


def _is_connection_closed_mcp_error(e: McpError) -> bool:
    code = getattr(getattr(e, "error", None), "code", None)
    return code == _CONNECTION_CLOSED_CODE or "connection closed" in str(e).lower()
# 传给 stdio MCP server 的代理变量（todo 35，2026-12-04）。MCP SDK 默认只放行少数系统变量（PATH、TEMP 等），
# 代理不在其中：searxng 的 url_read 读境外页面时每次先等约 20 秒超时再降级（同一 t.me 页面：有代理 3.1 秒、无代理 24.3 秒）。
# 只传代理，不传整个环境——SDK 限制默认环境是为了不把密钥泄给第三方 server。
_PROXY_ENV_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
                   "http_proxy", "https_proxy", "all_proxy", "no_proxy")


def _proxy_env() -> dict[str, str]:
    """当前进程里设了的代理变量。Windows 的环境变量名不分大小写（os.environ 对 http_proxy 和 HTTP_PROXY 返回同一个值），
    两种写法都塞进子进程会在环境块里出现重名项，所以 Windows 只传大写；Linux / WSL 区分大小写，存在哪个传哪个。"""
    names = [n for n in _PROXY_ENV_VARS if n.isupper()] if sys.platform == "win32" else _PROXY_ENV_VARS
    return {n: os.environ[n] for n in names if os.environ.get(n)}


def _stdio_env(cfg_env: dict | None) -> dict | None:
    """stdio server 的额外环境变量：代理变量 + PYTHONUSERBASE（若已设）+ config 里的 env（config 优先）。
    隔离 APPDATA 时靠 PYTHONUSERBASE 保留用户级 site-packages，MCP SDK 默认白名单不带它会导致 Python MCP 服务缺包断连（todo 47.6）。"""
    user_base = {"PYTHONUSERBASE": base} if (base := os.environ.get("PYTHONUSERBASE")) else {}
    env = {**_proxy_env(), **user_base, **(cfg_env or {})}
    return env or None


# 每个 server 的 instructions 进系统提示的上限（字符）：说明是 server 自己写的，不设上限一个啰嗦的 server 就能撑大每轮前缀。
_INSTRUCTIONS_MAX_CHARS = 2000
_MAX_STDIO_ERRLOG_BYTES = 2 * 1024 * 1024


def _open_stdio_errlog(stack: AsyncExitStack, server_name: str) -> TextIO:
    """为 stdio MCP 子进程分配独立 stderr 日志句柄（交由 server 子栈托管关闭），防继承 TUI 控制台 stderr 打花界面。"""
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", server_name)[:64] or "server"
    log_dir = Path.home() / ".loongcli" / "logs"
    log_path = log_dir / f"mcp-{safe}.err.log"
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        mode = "w" if (log_path.exists() and log_path.stat().st_size > _MAX_STDIO_ERRLOG_BYTES) else "a"
        return stack.enter_context(open(log_path, mode, encoding="utf-8"))
    except OSError:
        return stack.enter_context(open(os.devnull, "w", encoding="utf-8"))


class MCPTool(Tool):
    """Adapts a single MCP server tool into the loongcli Tool interface."""

    is_mcp = True

    def __init__(
        self,
        server_name: str,
        tool: types.Tool,
        session: ClientSession,
        reconnect: Callable[[ClientSession], Awaitable[ClientSession | None]] | None = None,
    ):
        self.server_name = server_name
        self.name = f"{server_name}__{tool.name}"
        self.description = tool.description or ""
        self.parameters = tool.inputSchema if isinstance(tool.inputSchema, dict) else {}
        annotations = getattr(tool, "annotations", None)
        if isinstance(annotations, dict):
            destructive = annotations.get("destructiveHint") is True
            not_readonly = annotations.get("readOnlyHint") is False
        else:
            destructive = getattr(annotations, "destructiveHint", None) is True
            not_readonly = getattr(annotations, "readOnlyHint", None) is False
        self.annotations = annotations
        self.is_read_only_incompatible = bool(destructive or not_readonly)
        self._session = session
        self._remote_name = tool.name
        self._reconnect = reconnect

    async def _maybe_reconnect(self, failed_session: ClientSession) -> None:
        if self._reconnect is None:
            return
        try:
            new_session = await self._reconnect(failed_session)
            if new_session is not None:
                self._session = new_session
        except Exception as exc:
            logger.warning("MCP server '%s' 重连失败: %s", self.server_name, _err_detail(exc))

    async def execute(self, **kwargs) -> str:
        last_err: Exception | None = None
        for attempt in range(_MAX_RETRIES + 1):
            cur_session = self._session
            try:
                result = await asyncio.wait_for(
                    cur_session.call_tool(self._remote_name, arguments=kwargs),
                    timeout=_CALL_TIMEOUT,
                )
                parts: list[str] = []
                images: list[tuple[str, str]] = []
                has_valid_non_image = False
                image_errors: list[str] = []
                for block in (result.content or []):
                    if isinstance(block, types.TextContent):
                        parts.append(block.text)
                        has_valid_non_image = True
                    elif isinstance(block, types.ImageContent):
                        # 图片（如 Playwright 截图）存入本地图片库，经 sentinel 走
                        # agent 的 user 消息注入通道进对话（视觉闭环的回路）。
                        # 单图失败降级为错误文本；若整次调用无任何其他有效内容则统一归入 MCP tool error。
                        try:
                            raw = base64.b64decode(block.data)
                            images.append((
                                store_image_bytes(raw),
                                block.mimeType or "image",
                            ))
                        except (ValueError, OSError, binascii.Error) as e:
                            err_txt = f"[图片处理失败: {e}]"
                            parts.append(err_txt)
                            image_errors.append(err_txt)
                    elif isinstance(block, types.EmbeddedResource):
                        parts.append(f"[resource: {block.resource.uri}]")
                        has_valid_non_image = True
                    else:
                        parts.append(str(block))
                        has_valid_non_image = True

                if getattr(result, "isError", False):
                    detail = "\n".join(p for p in parts if p and p.strip()).strip() or "server returned isError=True"
                    return f"MCP tool error ({self.name}): {detail}"

                if images:
                    return make_image_sentinel(images, text="\n".join(parts))
                if image_errors and not has_valid_non_image:
                    return f"MCP tool error ({self.name}): " + "\n".join(image_errors)
                joined = "\n".join(parts)
                return joined if joined.strip() else "(empty result)"
            except asyncio.TimeoutError:
                # 超时不重试（重试只会再等一个完整超时），但前缀必须保持 MCP tool error 以便遥测/UI 识别
                return f"MCP tool error ({self.name}): timeout — 超过 {_CALL_TIMEOUT}s 未返回"
            except McpError as e:
                if _is_connection_closed_mcp_error(e):
                    last_err = e
                    if attempt < _MAX_RETRIES:
                        delay = _BACKOFF_BASE * (2 ** attempt)
                        logger.warning(
                            "MCP tool '%s' 连接已断开 (attempt %d/%d): %s, %.1fs 后重连重试",
                            self.name, attempt + 1, _MAX_RETRIES + 1, _err_detail(e), delay,
                        )
                        await asyncio.sleep(delay)
                        await self._maybe_reconnect(cur_session)
                        continue
                    break
                return f"MCP tool error ({self.name}): {_err_detail(e)}"
            except Exception as e:
                if isinstance(e, _RETRYABLE) or _is_disconnect_error(e):
                    last_err = e
                    if attempt < _MAX_RETRIES:
                        delay = _BACKOFF_BASE * (2 ** attempt)
                        logger.warning(
                            "MCP tool '%s' failed (attempt %d/%d): %s, retrying in %.1fs",
                            self.name, attempt + 1, _MAX_RETRIES + 1, _err_detail(e), delay,
                        )
                        await asyncio.sleep(delay)
                        if _is_disconnect_error(e):
                            await self._maybe_reconnect(cur_session)
                        continue
                    break
                return f"MCP tool error ({self.name}): {_err_detail(e)}"
        detail = _err_detail(last_err) if last_err is not None else "unknown error"
        return f"MCP tool error ({self.name}): {detail} (retried {_MAX_RETRIES} times)"


class _ServerSessionHandle:
    """单个 MCP server 的专职后台 owner Task 控制器。

    WHY：MCP Python SDK 的 transport 与 ClientSession 基于 AnyIO TaskGroup / CancelScope，
    要求 __aenter__ 与 __aexit__ 必须在同一个 asyncio.Task 自身协程栈内进出（连嵌套 asyncio.wait_for
    临时子 Task 都不行）。跨 Task 调用 stack.aclose() 会使 AnyIO 直接向当初进入该 scope 的存活宿主 Task
    （如主循环 Task-Main）注入 cancel() 并抛 RuntimeError 跳过 uncancel()，在下一 await 点炸毁主进程。
    """

    def __init__(self, owner_task: asyncio.Task, stop_event: asyncio.Event):
        self._owner_task = owner_task
        self._stop_event = stop_event

    async def aclose(self) -> None:
        if self._owner_task.done():
            return
        self._stop_event.set()
        try:
            await asyncio.wait_for(asyncio.shield(self._owner_task), timeout=5.0)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            if not self._owner_task.done():
                self._owner_task.cancel()
                await asyncio.gather(self._owner_task, return_exceptions=True)
        except Exception:
            pass


class MCPManager:
    """Manages connections to multiple MCP servers via stdio or streamable HTTP transport."""

    def __init__(self, servers: dict[str, dict[str, Any]] | None = None):
        self._server_configs = servers or {}
        self._exit_stack = AsyncExitStack()
        self._server_stacks: dict[str, _ServerSessionHandle] = {}
        self._reconnect_locks: dict[str, asyncio.Lock] = {}
        self._sessions: dict[str, ClientSession] = {}
        self._tools: list[MCPTool] = []
        # server 在 initialize 时给的使用说明（MCP 规范的 InitializeResult.instructions），按 server 名存
        self._instructions: dict[str, str] = {}

    async def connect_all(self) -> list[MCPTool]:
        if self._sessions or self._tools or self._server_stacks:
            await self.disconnect_all()
        servers = self._server_configs
        if not servers:
            return []

        for name, cfg in servers.items():
            try:
                await self._connect_server(name, cfg)
            except Exception as e:
                logger.warning("Failed to connect MCP server '%s': %s", name, _err_detail(e))

        return list(self._tools)

    async def _open_session(self, name: str, cfg: dict) -> tuple[_ServerSessionHandle, ClientSession, Any] | None:
        """为单个 server 启动独立专职 owner Task 建立并持有 ClientSession；握手失败由同一 owner Task 关闭子栈防资源泄漏。"""
        url = cfg.get("url", "")
        command = cfg.get("command", "")
        if not url and not command:
            logger.warning("MCP server '%s' has no command or url, skipping", name)
            return None

        connect_timeout = cfg.get("timeout", _DEFAULT_CONNECT_TIMEOUT)
        loop = asyncio.get_running_loop()
        ready_fut: asyncio.Future[tuple[ClientSession, Any]] = loop.create_future()
        stop_event = asyncio.Event()

        async def _owner_loop() -> None:
            stack = AsyncExitStack()
            try:
                if url:
                    transport = streamablehttp_client(
                        url=url,
                        headers=cfg.get("headers"),
                        timeout=connect_timeout,
                    )
                else:
                    params = StdioServerParameters(
                        command=command,
                        args=cfg.get("args", []),
                        env=_stdio_env(cfg.get("env")),
                    )
                    errlog = _open_stdio_errlog(stack, name)
                    transport = stdio_client(params, errlog=errlog)

                streams = await stack.enter_async_context(transport)
                # stdio_client yields (read, write); streamablehttp_client yields (read, write, get_session_id)
                read_stream, write_stream = streams[0], streams[1]
                session = await stack.enter_async_context(
                    ClientSession(read_stream, write_stream)
                )
                init_result = await session.initialize()
                if not ready_fut.done():
                    ready_fut.set_result((session, init_result))
                if not stop_event.is_set():
                    await stop_event.wait()
            except BaseException as exc:
                if not ready_fut.done():
                    ready_fut.set_exception(exc)
            finally:
                try:
                    await stack.aclose()
                except BaseException:
                    pass

        owner_task = asyncio.create_task(_owner_loop(), name=f"mcp-owner-{name}")
        handle = _ServerSessionHandle(owner_task, stop_event)
        try:
            session, init_result = await asyncio.wait_for(
                asyncio.shield(ready_fut), timeout=connect_timeout,
            )
            return handle, session, init_result
        except BaseException:
            stop_event.set()
            if not ready_fut.done() and not owner_task.done():
                owner_task.cancel()
            await asyncio.gather(owner_task, return_exceptions=True)
            if ready_fut.done() and not ready_fut.cancelled():
                ready_fut.exception()
            raise

    async def _connect_server(self, name: str, cfg: dict):
        opened = await self._open_session(name, cfg)
        if opened is None:
            return
        stack, session, init_result = opened
        connect_timeout = cfg.get("timeout", _DEFAULT_CONNECT_TIMEOUT)
        try:
            response = await asyncio.wait_for(session.list_tools(), timeout=connect_timeout)
        except BaseException:
            try:
                await stack.aclose()
            except Exception:
                pass
            raise

        self._server_stacks[name] = stack
        self._sessions[name] = session

        kept = self._add_tools(name, cfg, session, response.tools)
        self._record_instructions(name, getattr(init_result, "instructions", None), kept)

        transport_type = "HTTP" if cfg.get("url") else "stdio"
        logger.info(
            "Connected to MCP server '%s' (%s): %d tools (%d disabled)",
            name, transport_type, kept, len(response.tools) - kept,
        )

    async def reconnect_server(self, name: str, dead_session: ClientSession | None = None) -> ClientSession | None:
        """断连后重建指定 server 的传输层与会话，并将新 session 同步给该 server 下的全部 MCPTool。"""
        cfg = self._server_configs.get(name)
        if not isinstance(cfg, dict):
            return None
        lock = self._reconnect_locks.setdefault(name, asyncio.Lock())
        async with lock:
            current = self._sessions.get(name)
            if dead_session is not None and current is not None and current is not dead_session:
                return current
            old_stack = self._server_stacks.pop(name, None)
            self._sessions.pop(name, None)
            if old_stack is not None:
                try:
                    await old_stack.aclose()
                except Exception:
                    pass
            opened = await self._open_session(name, cfg)
            if opened is None:
                return None
            new_stack, new_session, _ = opened
            self._server_stacks[name] = new_stack
            self._sessions[name] = new_session
            for t in self._tools:
                if t.server_name == name:
                    t._session = new_session
            logger.info("Reconnected MCP server '%s'", name)
            return new_session

    def _add_tools(self, name: str, cfg: dict, session, tools) -> int:
        """登记 server 给出的工具，跳过 mcpServers.<name>.disabled_tools 里列的（填原始工具名，不带 server 前缀）。

        server 一次给全套工具，每个都常驻工具定义、每轮都发：searxng 的 6 个工具约 1.5K token，其中 Telegram 两个几乎不用
        （todo 28.2 第 4 项，2026-12-03）。被禁用的工具不注册，也不进系统提示的 MCP 描述。
        写错名字（server 根本没有这个工具）记一条警告，免得以为禁掉了其实没生效。
        """
        disabled = set(cfg.get("disabled_tools") or [])
        unknown = disabled - {t.name for t in tools}
        if unknown:
            logger.warning("MCP server '%s' 的 disabled_tools 里有不存在的工具：%s；该 server 实际提供的工具：%s",
                           name, sorted(unknown), sorted(t.name for t in tools))
        existing_names = {t.name for t in self._tools}
        kept = 0
        for tool in tools:
            if tool.name in disabled:
                continue
            candidate = MCPTool(
                server_name=name,
                tool=tool,
                session=session,
                reconnect=lambda dead, srv=name: self.reconnect_server(srv, dead),
            )
            if candidate.name in existing_names:
                logger.warning("MCP 工具名冲突 '%s'（server '%s'），跳过重复工具防覆盖", candidate.name, name)
                continue
            existing_names.add(candidate.name)
            self._tools.append(candidate)
            kept += 1
        return kept

    def _record_instructions(self, name: str, text, kept: int) -> None:
        """存下 server 的 instructions。工具全被禁用的 server 不存——说明只会引导模型去找不存在的工具。

        2026-06（40f8701）把 searxng 的具体用法从核心提示挪进了 server instructions，本意是随 MCP 流到任何 harness，
        但 loongcli 自己一直丢掉 initialize 的返回值，这份说明从没进过提示词（todo 33.1，2026-12-03）。
        """
        if kept and isinstance(text, str) and text.strip():
            self._instructions[name] = text.strip()

    def get_instructions_section(self) -> str:
        """系统提示里的「MCP 服务说明」一节；没有任何说明时返回空串。

        会话开始时连接一次，之后不变，放进前缀不伤缓存。server 的说明可能提到被 disabled_tools 禁掉的工具，
        改不了它的原文，所以加一句固定声明，防止模型去调不存在的工具。
        """
        if not self._instructions:
            return ""
        parts = ["# MCP 服务说明\n以下是已连接的 MCP server 自带的使用说明（由 server 提供）。"
                 "说明里提到、但不在你工具列表中的工具已被禁用，不要调用。"]
        for name, text in self._instructions.items():
            if len(text) > _INSTRUCTIONS_MAX_CHARS:
                text = text[:_INSTRUCTIONS_MAX_CHARS] + "…（已截断）"
            parts.append(f"## {name}\n{text}")
        return "\n\n".join(parts)

    def register_tools(self, registry: ToolRegistry):
        for tool in self._tools:
            if tool.name in registry._tools:
                logger.warning("MCP 工具 '%s' 与已注册工具重名，跳过覆盖", tool.name)
                continue
            registry.register(tool)

    def get_tool_descriptions(self) -> str:
        if not self._tools:
            return ""
        lines = ["MCP 工具："]
        for t in self._tools:
            lines.append(f"- **{t.name}**: {t.description}")
            props = self._tools_params(t)
            if props:
                lines.append(f"  参数: {'; '.join(props)}")
        return "\n".join(lines)

    @staticmethod
    def _tools_params(tool: MCPTool) -> list[str]:
        if not isinstance(tool.parameters, dict):
            return []
        props = tool.parameters.get("properties")
        if not isinstance(props, dict) or not props:
            return []
        raw_req = tool.parameters.get("required")
        required = set(raw_req) if isinstance(raw_req, list) else set()
        hints = []
        for pname, pdef in props.items():
            marker = "必需" if pname in required else "可选"
            raw_desc = pdef.get("description") if isinstance(pdef, dict) else ""
            desc = (raw_desc if isinstance(raw_desc, str) else "")[:60]
            hints.append(f"`{pname}` ({marker}) {desc}")
        return hints

    @property
    def server_count(self) -> int:
        return len(self._sessions)

    @property
    def tool_count(self) -> int:
        return len(self._tools)

    async def disconnect_all(self):
        for stack in list(self._server_stacks.values()):
            try:
                await stack.aclose()
            except Exception:
                pass
        await self._exit_stack.aclose()
        self._server_stacks.clear()
        self._sessions.clear()
        self._tools.clear()
        self._instructions.clear()
