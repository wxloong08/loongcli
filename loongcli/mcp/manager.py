from __future__ import annotations
import asyncio
import base64
import binascii
import logging
import os
import sys
from contextlib import AsyncExitStack
from typing import Any

from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamablehttp_client
from mcp.shared.exceptions import McpError

from loongcli.core.messages import make_image_sentinel, store_image_bytes
from loongcli.tools.base import Tool, ToolRegistry

logger = logging.getLogger(__name__)

_RETRYABLE = (OSError, ConnectionError, TimeoutError, EOFError)
_MAX_RETRIES = 2
_BACKOFF_BASE = 1.0
# 单次工具调用超时：挂死的 MCP server 工具不会无限阻塞整轮 agent。
_CALL_TIMEOUT = 120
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


class MCPTool(Tool):
    """Adapts a single MCP server tool into the loongcli Tool interface."""

    is_mcp = True

    def __init__(self, server_name: str, tool: types.Tool, session: ClientSession):
        self.name = f"{server_name}__{tool.name}"
        self.description = tool.description or ""
        self.parameters = tool.inputSchema if isinstance(tool.inputSchema, dict) else {}
        self._session = session
        self._remote_name = tool.name

    async def execute(self, **kwargs) -> str:
        last_err: Exception | None = None
        for attempt in range(_MAX_RETRIES + 1):
            try:
                result = await asyncio.wait_for(
                    self._session.call_tool(self._remote_name, arguments=kwargs),
                    timeout=_CALL_TIMEOUT,
                )
                parts: list[str] = []
                images: list[tuple[str, str]] = []
                for block in result.content:
                    if isinstance(block, types.TextContent):
                        parts.append(block.text)
                    elif isinstance(block, types.ImageContent):
                        # 图片（如 Playwright 截图）存入本地图片库，经 sentinel 走
                        # agent 的 user 消息注入通道进对话（视觉闭环的回路）。
                        # 单图失败降级为错误文本，不炸整个工具结果。
                        try:
                            raw = base64.b64decode(block.data)
                            images.append((
                                store_image_bytes(raw),
                                block.mimeType or "image",
                            ))
                        except (ValueError, OSError, binascii.Error) as e:
                            parts.append(f"[图片处理失败: {e}]")
                    elif isinstance(block, types.EmbeddedResource):
                        parts.append(f"[resource: {block.resource.uri}]")
                    else:
                        parts.append(str(block))
                if images:
                    return make_image_sentinel(images, text="\n".join(parts))
                return "\n".join(parts) if parts else "(empty result)"
            except asyncio.TimeoutError:
                # 超时不重试（重试只会再等一个完整超时），直接明确报错
                return f"MCP tool timeout ({self.name}): 超过 {_CALL_TIMEOUT}s 未返回"
            except McpError:
                raise
            except _RETRYABLE as e:
                last_err = e
                if attempt < _MAX_RETRIES:
                    delay = _BACKOFF_BASE * (2 ** attempt)
                    logger.warning(
                        "MCP tool '%s' failed (attempt %d/%d): %s, retrying in %.1fs",
                        self.name, attempt + 1, _MAX_RETRIES + 1, e, delay,
                    )
                    await asyncio.sleep(delay)
            except Exception as e:
                return f"MCP tool error ({self.name}): {e}"
        return f"MCP tool error ({self.name}): {last_err} (retried {_MAX_RETRIES} times)"


class MCPManager:
    """Manages connections to multiple MCP servers via stdio transport."""

    def __init__(self, servers: dict[str, dict[str, Any]] | None = None):
        self._server_configs = servers or {}
        self._exit_stack = AsyncExitStack()
        self._sessions: dict[str, ClientSession] = {}
        self._tools: list[MCPTool] = []
        # server 在 initialize 时给的使用说明（MCP 规范的 InitializeResult.instructions），按 server 名存
        self._instructions: dict[str, str] = {}

    async def connect_all(self) -> list[MCPTool]:
        servers = self._server_configs
        if not servers:
            return []

        for name, cfg in servers.items():
            try:
                await self._connect_server(name, cfg)
            except Exception as e:
                logger.warning("Failed to connect MCP server '%s': %s", name, e)

        return list(self._tools)

    async def _connect_server(self, name: str, cfg: dict):
        url = cfg.get("url", "")
        command = cfg.get("command", "")

        if url:
            transport = streamablehttp_client(
                url=url,
                headers=cfg.get("headers"),
                timeout=cfg.get("timeout", 30),
            )
        elif command:
            params = StdioServerParameters(
                command=command,
                args=cfg.get("args", []),
                env=_stdio_env(cfg.get("env")),
            )
            transport = stdio_client(params)
        else:
            logger.warning("MCP server '%s' has no command or url, skipping", name)
            return

        streams = await self._exit_stack.enter_async_context(transport)
        # stdio_client yields (read, write); streamablehttp_client yields (read, write, get_session_id)
        read_stream, write_stream = streams[0], streams[1]
        session = await self._exit_stack.enter_async_context(
            ClientSession(read_stream, write_stream)
        )
        init_result = await session.initialize()

        self._sessions[name] = session

        response = await session.list_tools()
        kept = self._add_tools(name, cfg, session, response.tools)
        self._record_instructions(name, getattr(init_result, "instructions", None), kept)

        transport_type = "HTTP" if url else "stdio"
        logger.info(
            "Connected to MCP server '%s' (%s): %d tools (%d disabled)",
            name, transport_type, kept, len(response.tools) - kept,
        )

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
        kept = 0
        for tool in tools:
            if tool.name in disabled:
                continue
            self._tools.append(MCPTool(server_name=name, tool=tool, session=session))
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
        props = tool.parameters.get("properties", {})
        if not props:
            return []
        required = set(tool.parameters.get("required", []))
        hints = []
        for pname, pdef in props.items():
            marker = "必需" if pname in required else "可选"
            desc = pdef.get("description", "")[:60]
            hints.append(f"`{pname}` ({marker}) {desc}")
        return hints

    @property
    def server_count(self) -> int:
        return len(self._sessions)

    @property
    def tool_count(self) -> int:
        return len(self._tools)

    async def disconnect_all(self):
        await self._exit_stack.aclose()
        self._sessions.clear()
        self._tools.clear()
