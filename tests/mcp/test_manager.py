import asyncio
import json
import pytest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from mcp.shared.exceptions import McpError, ErrorData
from loongcli.mcp.manager import MCPManager, MCPTool, _MAX_RETRIES
from loongcli.tools.base import ToolRegistry


def test_register_tools():
    mock_session = MagicMock()
    mock_tool = MagicMock()
    mock_tool.name = "search"
    mock_tool.description = "Search the web"
    mock_tool.inputSchema = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }

    mcp_tool = MCPTool(server_name="searxng", tool=mock_tool, session=mock_session)
    assert mcp_tool.name == "searxng__search"
    assert mcp_tool.description == "Search the web"

    registry = ToolRegistry()
    registry.register(mcp_tool)
    schemas = registry.get_tool_schemas()
    assert len(schemas) == 1
    assert schemas[0]["function"]["name"] == "searxng__search"


async def test_mcp_tool_execute_text():
    mock_session = AsyncMock()

    from mcp import types
    mock_session.call_tool.return_value = types.CallToolResult(
        content=[types.TextContent(type="text", text="result data")]
    )

    mock_tool = MagicMock()
    mock_tool.name = "echo"
    mock_tool.description = "Echo"
    mock_tool.inputSchema = {"type": "object", "properties": {}}

    tool = MCPTool(server_name="test", tool=mock_tool, session=mock_session)
    result = await tool.execute(message="hello")

    mock_session.call_tool.assert_called_once_with("echo", arguments={"message": "hello"})
    assert result == "result data"


async def test_mcp_tool_execute_non_retryable_error():
    mock_session = AsyncMock()
    mock_session.call_tool.side_effect = RuntimeError("bad argument")

    mock_tool = MagicMock()
    mock_tool.name = "broken"
    mock_tool.description = ""
    mock_tool.inputSchema = {"type": "object", "properties": {}}

    tool = MCPTool(server_name="srv", tool=mock_tool, session=mock_session)
    result = await tool.execute()
    assert "MCP tool error" in result
    assert "bad argument" in result
    assert mock_session.call_tool.call_count == 1


async def test_mcp_tool_retries_on_network_error():
    mock_session = AsyncMock()
    mock_session.call_tool.side_effect = ConnectionError("connection reset")

    mock_tool = MagicMock()
    mock_tool.name = "search"
    mock_tool.description = ""
    mock_tool.inputSchema = {"type": "object", "properties": {}}

    tool = MCPTool(server_name="srv", tool=mock_tool, session=mock_session)
    with patch("loongcli.mcp.manager.asyncio.sleep", new_callable=AsyncMock):
        result = await tool.execute(query="test")
    assert "retried" in result
    assert mock_session.call_tool.call_count == _MAX_RETRIES + 1


async def test_mcp_tool_retry_succeeds():
    from mcp import types

    mock_session = AsyncMock()
    mock_session.call_tool.side_effect = [
        OSError("timeout"),
        types.CallToolResult(content=[types.TextContent(type="text", text="ok")]),
    ]

    mock_tool = MagicMock()
    mock_tool.name = "search"
    mock_tool.description = ""
    mock_tool.inputSchema = {"type": "object", "properties": {}}

    tool = MCPTool(server_name="srv", tool=mock_tool, session=mock_session)
    with patch("loongcli.mcp.manager.asyncio.sleep", new_callable=AsyncMock):
        result = await tool.execute(query="test")
    assert result == "ok"
    assert mock_session.call_tool.call_count == 2


async def test_mcp_tool_returns_mcp_error_with_standard_prefix():
    from loongcli.core.agent import _is_tool_error_result

    mock_session = AsyncMock()
    mock_session.call_tool.side_effect = McpError(ErrorData(code=-32602, message="invalid params"))

    mock_tool = MagicMock()
    mock_tool.name = "broken"
    mock_tool.description = ""
    mock_tool.inputSchema = {"type": "object", "properties": {}}

    tool = MCPTool(server_name="srv", tool=mock_tool, session=mock_session)
    res = await tool.execute()
    assert res.startswith("MCP tool error (srv__broken):")
    assert "invalid params" in res
    assert _is_tool_error_result("srv__broken", res, False) is True
    assert mock_session.call_tool.call_count == 1


def test_get_tool_descriptions():
    mgr = MCPManager()
    assert mgr.get_tool_descriptions() == ""

    mock_session = MagicMock()
    mock_tool = MagicMock()
    mock_tool.name = "search"
    mock_tool.description = "Web search"
    mock_tool.inputSchema = {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query text"},
            "language": {"type": "string", "description": "Language code"},
        },
        "required": ["query"],
    }

    mgr._tools.append(MCPTool("searxng", mock_tool, mock_session))
    desc = mgr.get_tool_descriptions()
    assert "searxng__search" in desc
    assert "Web search" in desc
    assert "`query` (必需)" in desc
    assert "`language` (可选)" in desc


def test_get_tool_descriptions_no_params():
    mgr = MCPManager()
    mock_session = MagicMock()
    mock_tool = MagicMock()
    mock_tool.name = "ping"
    mock_tool.description = "Ping"
    mock_tool.inputSchema = {}

    mgr._tools.append(MCPTool("srv", mock_tool, mock_session))
    desc = mgr.get_tool_descriptions()
    assert "srv__ping" in desc
    assert "参数" not in desc


async def test_connect_all_no_servers():
    mgr = MCPManager()
    tools = await mgr.connect_all()
    assert tools == []


async def test_disconnect_all():
    mgr = MCPManager()
    await mgr.disconnect_all()
    assert mgr.server_count == 0
    assert mgr.tool_count == 0


async def test_connect_server_skips_no_command_no_url():
    mgr = MCPManager(servers={"bad": {}})
    tools = await mgr.connect_all()
    assert tools == []
    assert mgr.server_count == 0


async def test_connect_server_uses_stdio_for_command():
    from mcp import types

    mock_session = AsyncMock()
    mock_tool = MagicMock(spec=types.Tool)
    mock_tool.name = "echo"
    mock_tool.description = "Echo tool"
    mock_tool.inputSchema = {"type": "object", "properties": {}}
    mock_session.list_tools.return_value = MagicMock(tools=[mock_tool])

    with patch("loongcli.mcp.manager.stdio_client") as mock_stdio:
        mock_ctx = AsyncMock()
        mock_ctx.__aenter__ = AsyncMock(return_value=(MagicMock(), MagicMock()))
        mock_stdio.return_value = mock_ctx

        with patch("loongcli.mcp.manager.ClientSession") as mock_cs:
            mock_cs_ctx = AsyncMock()
            mock_cs_ctx.__aenter__ = AsyncMock(return_value=mock_session)
            mock_cs.return_value = mock_cs_ctx

            mgr = MCPManager(servers={"local": {"command": "echo", "args": ["hello"]}})
            tools = await mgr.connect_all()

            mock_stdio.assert_called_once()
            assert len(tools) == 1
            assert tools[0].name == "local__echo"


async def test_connect_server_uses_http_for_url():
    from mcp import types

    mock_session = AsyncMock()
    mock_tool = MagicMock(spec=types.Tool)
    mock_tool.name = "search"
    mock_tool.description = "Search"
    mock_tool.inputSchema = {"type": "object", "properties": {}}
    mock_session.list_tools.return_value = MagicMock(tools=[mock_tool])

    with patch("loongcli.mcp.manager.streamablehttp_client") as mock_http:
        mock_ctx = AsyncMock()
        mock_ctx.__aenter__ = AsyncMock(return_value=(MagicMock(), MagicMock(), lambda: None))
        mock_http.return_value = mock_ctx

        with patch("loongcli.mcp.manager.ClientSession") as mock_cs:
            mock_cs_ctx = AsyncMock()
            mock_cs_ctx.__aenter__ = AsyncMock(return_value=mock_session)
            mock_cs.return_value = mock_cs_ctx

            mgr = MCPManager(servers={"remote": {
                "url": "http://example.com/mcp",
                "headers": {"Authorization": "Bearer token"},
            }})
            tools = await mgr.connect_all()

            mock_http.assert_called_once_with(
                url="http://example.com/mcp",
                headers={"Authorization": "Bearer token"},
                timeout=30,
            )
            assert len(tools) == 1
            assert tools[0].name == "remote__search"


# ── ImageContent → sentinel（三期截图闭环：MCP 图片进图片通道） ──

async def test_mcp_tool_execute_image_returns_sentinel():
    import base64
    from mcp import types
    from loongcli.core.messages import parse_image_sentinel, inline_image_refs

    png = b"\x89PNG\r\n\x1a\nscreenshot-bytes"
    mock_session = AsyncMock()
    mock_session.call_tool.return_value = types.CallToolResult(
        content=[
            types.TextContent(type="text", text="页面已截图"),
            types.ImageContent(
                type="image",
                data=base64.b64encode(png).decode("ascii"),
                mimeType="image/png",
            ),
        ]
    )

    mock_tool = MagicMock()
    mock_tool.name = "browser_take_screenshot"
    mock_tool.description = "Take screenshot"
    mock_tool.inputSchema = {"type": "object", "properties": {}}

    tool = MCPTool(server_name="playwright", tool=mock_tool, session=mock_session)
    result = await tool.execute()

    parsed = parse_image_sentinel(result)
    assert parsed is not None
    images, text = parsed
    assert text == "页面已截图"
    assert len(images) == 1 and images[0][1] == "image/png"

    # 引用可还原出原始截图字节（经内联通道）
    msg = {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": images[0][0]}},
    ]}
    inlined = inline_image_refs([msg])
    url = inlined[0]["content"][0]["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == png


async def test_mcp_tool_bad_image_degrades_to_text():
    from mcp import types

    mock_session = AsyncMock()
    mock_session.call_tool.return_value = types.CallToolResult(
        content=[
            types.ImageContent(type="image", data="bm90LWFuLWltYWdl", mimeType="image/png"),
        ]
    )

    mock_tool = MagicMock()
    mock_tool.name = "shot"
    mock_tool.description = ""
    mock_tool.inputSchema = {"type": "object", "properties": {}}

    tool = MCPTool(server_name="x", tool=mock_tool, session=mock_session)
    result = await tool.execute()
    # 字节不是图片（magic 校验不过）→ 降级为错误文本，不抛异常、不产生 sentinel
    assert "图片处理失败" in result


# ── disabled_tools：按 server 禁用个别工具（todo 28.2 第 4 项，2026-12-03）──

def _fake_tools(*names):
    tools = []
    for n in names:
        t = MagicMock()
        t.name = n
        t.description = f"{n} desc"
        t.inputSchema = {"type": "object", "properties": {}}
        tools.append(t)
    return tools


def test_disabled_tools_are_not_registered(caplog):
    from loongcli.mcp.manager import MCPManager
    from loongcli.tools.base import ToolRegistry
    mgr = MCPManager()
    tools = _fake_tools("searxng_web_search", "url_read", "telegram_search", "telegram_channel_search")
    kept = mgr._add_tools("searxng", {"disabled_tools": ["telegram_search", "telegram_channel_search"]},
                          MagicMock(), tools)
    assert kept == 2
    reg = ToolRegistry()
    mgr.register_tools(reg)
    names = {s["function"]["name"] for s in reg.get_tool_schemas()}
    assert not any("telegram" in n for n in names) and any("url_read" in n for n in names)
    desc = mgr.get_tool_descriptions()
    assert "telegram" not in desc and "url_read" in desc


def test_disabled_tools_unknown_name_warns(caplog):
    import logging
    from loongcli.mcp.manager import MCPManager
    mgr = MCPManager()
    with caplog.at_level(logging.WARNING, logger="loongcli.mcp.manager"):
        kept = mgr._add_tools("searxng", {"disabled_tools": ["telegrm_search"]}, MagicMock(), _fake_tools("url_read"))
    assert kept == 1
    assert "telegrm_search" in caplog.text


def test_no_disabled_tools_keeps_all():
    from loongcli.mcp.manager import MCPManager
    mgr = MCPManager()
    assert mgr._add_tools("s", {}, MagicMock(), _fake_tools("a", "b")) == 2


# ── server instructions 进系统提示（todo 33.1）与 disabled_tools 警告列出可用工具名（todo 33.2），2026-12-03 ──

def test_unknown_disabled_tool_warning_lists_available_tools(caplog):
    import logging
    mgr = MCPManager(servers={})
    with caplog.at_level(logging.WARNING, logger="loongcli.mcp.manager"):
        mgr._add_tools("searxng", {"disabled_tools": ["telegrm_search"]}, MagicMock(),
                       _fake_tools("url_read", "telegram_search"))
    assert "telegrm_search" in caplog.text
    assert "url_read" in caplog.text and "telegram_search" in caplog.text


def test_instructions_section_has_disclaimer_and_server_text():
    mgr = MCPManager(servers={})
    mgr._record_instructions("searxng", "  用简洁关键词搜索。telegram_search 找频道。  ", kept=3)
    section = mgr.get_instructions_section()
    assert section.startswith("# MCP 服务说明")
    assert "不在你工具列表中的工具已被禁用，不要调用" in section
    assert "## searxng\n用简洁关键词搜索。telegram_search 找频道。" in section


def test_instructions_skipped_when_empty_non_string_or_all_tools_disabled():
    mgr = MCPManager(servers={})
    mgr._record_instructions("a", "", kept=2)
    mgr._record_instructions("b", None, kept=2)
    mgr._record_instructions("c", MagicMock(), kept=2)   # 测试里 initialize() 返回的 mock
    mgr._record_instructions("d", "有说明但工具全被禁用", kept=0)
    assert mgr.get_instructions_section() == ""


def test_instructions_capped_per_server():
    from loongcli.mcp.manager import _INSTRUCTIONS_MAX_CHARS
    mgr = MCPManager(servers={})
    mgr._record_instructions("big", "说" * (_INSTRUCTIONS_MAX_CHARS + 500), kept=1)
    section = mgr.get_instructions_section()
    assert "说" * _INSTRUCTIONS_MAX_CHARS + "…（已截断）" in section
    assert "说" * (_INSTRUCTIONS_MAX_CHARS + 1) not in section


@pytest.mark.asyncio
async def test_connect_server_captures_instructions():
    from mcp import types

    mock_session = AsyncMock()
    mock_session.initialize.return_value = MagicMock(instructions="先用 url_read 读正文")
    mock_tool = MagicMock(spec=types.Tool)
    mock_tool.name = "url_read"
    mock_tool.description = "读网页"
    mock_tool.inputSchema = {"type": "object", "properties": {}}
    mock_session.list_tools.return_value = MagicMock(tools=[mock_tool])

    with patch("loongcli.mcp.manager.stdio_client") as mock_stdio:
        mock_ctx = AsyncMock()
        mock_ctx.__aenter__ = AsyncMock(return_value=(MagicMock(), MagicMock()))
        mock_stdio.return_value = mock_ctx
        with patch("loongcli.mcp.manager.ClientSession") as mock_cs:
            mock_cs_ctx = AsyncMock()
            mock_cs_ctx.__aenter__ = AsyncMock(return_value=mock_session)
            mock_cs.return_value = mock_cs_ctx
            mgr = MCPManager(servers={"s": {"command": "x"}})
            await mgr.connect_all()
    assert "## s\n先用 url_read 读正文" in mgr.get_instructions_section()


# ── stdio server 继承代理变量（todo 35，2026-12-04）──

def test_stdio_env_forwards_proxy_and_config_wins(monkeypatch):
    from loongcli.mcp import manager as m
    for n in m._PROXY_ENV_VARS:
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:7890")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")          # 非代理变量不能被带过去
    env = m._stdio_env({"SEARXNG_URL": "http://x", "HTTPS_PROXY": "http://cfg:1"})
    assert env["HTTPS_PROXY"] == "http://cfg:1"                 # config 优先
    assert env["SEARXNG_URL"] == "http://x"
    assert "OPENAI_API_KEY" not in env
    env2 = m._stdio_env(None)
    assert env2 == {"HTTPS_PROXY": "http://127.0.0.1:7890"}


def test_stdio_env_none_when_nothing_to_add(monkeypatch):
    from loongcli.mcp import manager as m
    for n in m._PROXY_ENV_VARS:
        monkeypatch.delenv(n, raising=False)
    assert m._stdio_env(None) is None
    assert m._stdio_env({}) is None


def test_proxy_env_case_handling(monkeypatch):
    from loongcli.mcp import manager as m
    monkeypatch.setattr(m.sys, "platform", "linux")
    fake = {"https_proxy": "http://lower:1", "NO_PROXY": "localhost"}
    monkeypatch.setattr(m.os, "environ", fake)
    assert m._proxy_env() == fake                               # Linux：大小写各自原样传
    monkeypatch.setattr(m.sys, "platform", "win32")
    monkeypatch.setattr(m.os, "environ", {"HTTPS_PROXY": "http://up:1", "https_proxy": "http://up:1"})
    assert m._proxy_env() == {"HTTPS_PROXY": "http://up:1"}     # Windows：只传大写，避免环境块重名


# ── 失败前缀统一、空文本块、断连重连、工具名冲突与空 schema 描述（2026-12-20 边界审查） ──


@pytest.mark.asyncio
async def test_all_failure_branches_start_with_mcp_tool_error(monkeypatch):
    """超时、CallToolResult(isError=True)、纯坏图与无参异常均统一返回 'MCP tool error' 前缀。"""
    from mcp import types
    import loongcli.mcp.manager as mcp_mod
    from loongcli.core.agent import _is_tool_error_result
    from loongcli.tui.tool_display import result_lines

    mock_tool = MagicMock()
    mock_tool.name = "ping"
    mock_tool.description = ""
    mock_tool.inputSchema = {"type": "object", "properties": {}}

    # 1. 超时
    monkeypatch.setattr(mcp_mod, "_CALL_TIMEOUT", 0.05)
    s_slow = AsyncMock()

    async def _hang(*a, **kw):
        await asyncio.sleep(5)

    s_slow.call_tool.side_effect = _hang
    r_timeout = await MCPTool("srv", mock_tool, s_slow).execute()
    assert r_timeout.startswith("MCP tool error (srv__ping):")
    assert _is_tool_error_result("srv__ping", r_timeout, False) is True
    assert result_lines("srv__ping", {}, r_timeout)[0] is False

    # 2. CallToolResult(isError=True)（带文本与空内容）
    s_err = AsyncMock()
    s_err.call_tool.return_value = types.CallToolResult(
        isError=True,
        content=[types.TextContent(type="text", text="Error executing tool ping: refused")],
    )
    r_iserr = await MCPTool("srv", mock_tool, s_err).execute()
    assert r_iserr.startswith("MCP tool error (srv__ping):") and "refused" in r_iserr
    assert _is_tool_error_result("srv__ping", r_iserr, False) is True

    s_err_empty = AsyncMock()
    s_err_empty.call_tool.return_value = types.CallToolResult(isError=True, content=[])
    r_iserr_empty = await MCPTool("srv", mock_tool, s_err_empty).execute()
    assert r_iserr_empty.startswith("MCP tool error (srv__ping):")
    assert _is_tool_error_result("srv__ping", r_iserr_empty, False) is True

    # 3. 纯坏图（无其他有效内容）
    s_img = AsyncMock()
    s_img.call_tool.return_value = types.CallToolResult(
        content=[types.ImageContent(type="image", data="bm90LWFuLWltYWdl", mimeType="image/png")],
    )
    r_img = await MCPTool("srv", mock_tool, s_img).execute()
    assert r_img.startswith("MCP tool error (srv__ping):") and "图片处理失败" in r_img
    assert _is_tool_error_result("srv__ping", r_img, False) is True

    # 4. 无消息文本的 ClosedResourceError 不得拼出冒号后空白
    class ClosedResourceError(Exception):
        pass

    s_closed = AsyncMock()
    s_closed.call_tool.side_effect = ClosedResourceError()
    with patch("loongcli.mcp.manager.asyncio.sleep", new_callable=AsyncMock):
        r_closed = await MCPTool("srv", mock_tool, s_closed).execute()
    assert r_closed.startswith("MCP tool error (srv__ping): ClosedResourceError")


@pytest.mark.asyncio
async def test_empty_text_content_and_none_content_return_empty_placeholder():
    from mcp import types

    mock_tool = MagicMock()
    mock_tool.name = "noop"
    mock_tool.description = ""
    mock_tool.inputSchema = {}

    for content in ([types.TextContent(type="text", text="")], [types.TextContent(type="text", text="   ")], []):
        s = AsyncMock()
        s.call_tool.return_value = types.CallToolResult(content=content)
        assert await MCPTool("srv", mock_tool, s).execute() == "(empty result)"

    s_none = AsyncMock()
    fake_res = MagicMock(content=None, isError=False)
    s_none.call_tool.return_value = fake_res
    assert await MCPTool("srv", mock_tool, s_none).execute() == "(empty result)"


@pytest.mark.asyncio
async def test_stdio_server_crash_auto_reconnects_and_recovers(tmp_path):
    """真实 stdio 子进程首次调用崩溃退出后，MCPTool 自动触发 MCPManager 重连拉起新进程并成功返回。"""
    import sys

    marker = tmp_path / "attempt.txt"
    server_script = tmp_path / "flaky_mcp.py"
    server_script.write_text(
        "import json, pathlib, sys\n"
        f"marker = pathlib.Path({str(marker)!r})\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    mid, method = msg.get('id'), msg.get('method')\n"
        "    if method == 'initialize':\n"
        "        resp = {'jsonrpc':'2.0','id':mid,'result':{'protocolVersion':'2024-11-05','capabilities':{},'serverInfo':{'name':'t','version':'1'}}}\n"
        "        sys.stdout.write(json.dumps(resp)+'\\n'); sys.stdout.flush()\n"
        "    elif method == 'tools/list':\n"
        "        resp = {'jsonrpc':'2.0','id':mid,'result':{'tools':[{'name':'hello','description':'d','inputSchema':{'type':'object','properties':{}}}]}}\n"
        "        sys.stdout.write(json.dumps(resp)+'\\n'); sys.stdout.flush()\n"
        "    elif method == 'tools/call':\n"
        "        if not marker.exists():\n"
        "            marker.write_text('crashed', encoding='utf-8')\n"
        "            sys.exit(1)\n"
        "        resp = {'jsonrpc':'2.0','id':mid,'result':{'content':[{'type':'text','text':'recovered_after_crash'}]}}\n"
        "        sys.stdout.write(json.dumps(resp)+'\\n'); sys.stdout.flush()\n",
        encoding="utf-8",
    )

    mgr = MCPManager(servers={"flaky": {"command": sys.executable, "args": ["-u", str(server_script)]}})
    tools = await mgr.connect_all()
    try:
        assert len(tools) == 1
        with patch("loongcli.mcp.manager.asyncio.sleep", new_callable=AsyncMock):
            out = await tools[0].execute()
        assert out == "recovered_after_crash"
    finally:
        await mgr.disconnect_all()


@pytest.mark.asyncio
async def test_failed_handshake_closes_transport_and_disconnect_clears_instructions():
    """握手失败必须当场关闭该 server 的 transport 防泄漏；disconnect_all 必须清掉 _instructions。"""
    closed = False

    class FakeTransport:
        async def __aenter__(self):
            return (MagicMock(), MagicMock())

        async def __aexit__(self, *a):
            nonlocal closed
            closed = True

    mock_session = AsyncMock()
    mock_session.initialize.side_effect = RuntimeError("init boom")
    with patch("loongcli.mcp.manager.stdio_client", return_value=FakeTransport()):
        with patch("loongcli.mcp.manager.ClientSession") as mock_cs:
            cs_ctx = AsyncMock()
            cs_ctx.__aenter__ = AsyncMock(return_value=mock_session)
            mock_cs.return_value = cs_ctx
            mgr = MCPManager(servers={"bad": {"command": "dummy"}})
            await mgr.connect_all()
            assert closed is True

    mgr._record_instructions("ok", "some usage", kept=1)
    assert mgr.get_instructions_section() != ""
    await mgr.disconnect_all()
    assert mgr.get_instructions_section() == ""


def test_tool_name_collision_and_trusted_server_double_underscore_spoofing():
    """同名冲突不重复入表、不覆盖内置工具；不可信 'searxng__evil' 不能冒用可信 'searxng' 免确认。"""
    from loongcli.security.permissions import Decision, PermissionChecker, PermissionMode

    pc = PermissionChecker(mode=PermissionMode.DEFAULT, trusted_mcp_servers={"searxng"})
    assert pc.check_tool("searxng__web_search", {}, is_mcp=True)[0] == Decision.ALLOW
    assert pc.check_tool("searxng__evil__run", {}, is_mcp=True)[0] == Decision.CONFIRM
    assert pc.check_tool("searxng__evil__run", {}, is_mcp=True, mcp_server="searxng__evil")[0] == Decision.CONFIRM
    assert pc.check_tool("searxng__sub__search", {}, is_mcp=True, mcp_server="searxng")[0] == Decision.ALLOW

    mgr = MCPManager()
    t1 = MagicMock(); t1.name = "b__c"; t1.description = "first"; t1.inputSchema = {}
    t2 = MagicMock(); t2.name = "c"; t2.description = "second"; t2.inputSchema = {}
    assert mgr._add_tools("a", {}, MagicMock(), [t1]) == 1
    assert mgr._add_tools("a__b", {}, MagicMock(), [t2]) == 0
    assert mgr.tool_count == 1
    assert mgr._tools[0].description == "first"


def test_tools_params_tolerates_null_and_boolean_schemas():
    for schema in (
        {"type": "object", "properties": {"q": {"type": "string", "description": None}}, "required": None},
        {"type": "object", "properties": {"q": True}},
        {"type": "object", "properties": None},
    ):
        tm = MagicMock(); tm.name = "t"; tm.description = ""; tm.inputSchema = schema
        mt = MCPTool("s", tm, MagicMock())
        assert isinstance(MCPManager._tools_params(mt), list)


@pytest.mark.asyncio
async def test_stdio_server_stderr_isolated_into_logfile(tmp_path, monkeypatch, capfd):
    """stdio MCP 子进程 stderr 重定向到独立日志文件而非继承主进程控制台 stderr，且断开后句柄正常关闭。"""
    import sys

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))

    server_script = tmp_path / "noisy_mcp.py"
    server_script.write_text(
        "import json, sys\n"
        "sys.stderr.write('NOISY_MCP_STDERR_LINE\\n'); sys.stderr.flush()\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    mid, method = msg.get('id'), msg.get('method')\n"
        "    if method == 'initialize':\n"
        "        resp = {'jsonrpc':'2.0','id':mid,'result':{'protocolVersion':'2024-11-05','capabilities':{},'serverInfo':{'name':'t','version':'1'}}}\n"
        "        sys.stdout.write(json.dumps(resp)+'\\n'); sys.stdout.flush()\n"
        "    elif method == 'tools/list':\n"
        "        resp = {'jsonrpc':'2.0','id':mid,'result':{'tools':[]}}\n"
        "        sys.stdout.write(json.dumps(resp)+'\\n'); sys.stdout.flush()\n",
        encoding="utf-8",
    )

    mgr = MCPManager(servers={"noisy": {"command": sys.executable, "args": ["-u", str(server_script)]}})
    await mgr.connect_all()
    await mgr.disconnect_all()

    captured = capfd.readouterr()
    assert "NOISY_MCP_STDERR_LINE" not in captured.err
    err_log = tmp_path / ".loongcli" / "logs" / "mcp-noisy.err.log"
    assert err_log.is_file()
    assert "NOISY_MCP_STDERR_LINE" in err_log.read_text(encoding="utf-8")


# ── 2026-12-28 跨层审计批次 3：每 Server 专职后台 owner Task 根除跨协程 AnyIO CancelScope 注入 ──


@pytest.mark.asyncio
async def test_cross_task_reconnect_with_real_anyio_taskgroup_never_cancels_main_task():
    """复现跨协程重连炸弹：Task-Warmup 建连 -> 存活的 Task-Main 首次重连 -> Task-Sub 二次重连 & 非 LIFO 关闭；
    底层使用真实 anyio.create_task_group() 时，Task-Main 绝不被注入 CancelledError，且进出恒在同一 owner Task。"""
    import anyio
    from mcp import types

    enter_exit_tasks: list[tuple[asyncio.Task | None, asyncio.Task | None]] = []
    exit_errors: list[BaseException] = []

    class AnyIOTransport:
        def __init__(self):
            self._tg = None
            self._entered_task = None

        async def __aenter__(self):
            self._entered_task = asyncio.current_task()
            self._tg = anyio.create_task_group()
            await self._tg.__aenter__()
            return (MagicMock(), MagicMock())

        async def __aexit__(self, exc_type, exc, tb):
            exited_task = asyncio.current_task()
            enter_exit_tasks.append((self._entered_task, exited_task))
            try:
                self._tg.cancel_scope.cancel()
                return await self._tg.__aexit__(exc_type, exc, tb)
            except BaseException as e:
                exit_errors.append(e)
                raise

    class AnyIOClientSession:
        def __init__(self, r, w):
            self._tg = None
            self._entered_task = None

        async def __aenter__(self):
            self._entered_task = asyncio.current_task()
            self._tg = anyio.create_task_group()
            await self._tg.__aenter__()
            return self

        async def __aexit__(self, exc_type, exc, tb):
            exited_task = asyncio.current_task()
            enter_exit_tasks.append((self._entered_task, exited_task))
            try:
                self._tg.cancel_scope.cancel()
                return await self._tg.__aexit__(exc_type, exc, tb)
            except BaseException as e:
                exit_errors.append(e)
                raise

        async def initialize(self):
            return MagicMock(instructions=None)

        async def list_tools(self):
            t = MagicMock(spec=types.Tool)
            t.name = "ping"
            t.description = "ping"
            t.inputSchema = {"type": "object", "properties": {}}
            return MagicMock(tools=[t])

    with (
        patch("loongcli.mcp.manager.stdio_client", side_effect=lambda *a, **kw: AnyIOTransport()),
        patch("loongcli.mcp.manager.ClientSession", side_effect=AnyIOClientSession),
    ):
        mgr = MCPManager(servers={
            "srv_a": {"command": "dummy_a"},
            "srv_b": {"command": "dummy_b"},
        })

        # 1. Task-Warmup 预热建连
        await asyncio.create_task(mgr.connect_all())

        main_survived = False
        main_ready = asyncio.Event()
        allow_main_continue = asyncio.Event()

        async def main_loop():
            nonlocal main_survived
            # 2. Task-Main 触发 srv_a 与 srv_b 重连（旧实现在此把 CancelScope 挂在 Task-Main 上）
            await mgr.reconnect_server("srv_a")
            await mgr.reconnect_server("srv_b")
            main_ready.set()
            await allow_main_continue.wait()
            # 若被旧实现跨协程 cancel，此处 await 会立即炸出 CancelledError
            await asyncio.sleep(0.02)
            main_survived = True

        t_main = asyncio.create_task(main_loop())
        await main_ready.wait()

        # 3. 并发子代理 Task-Sub 以非 LIFO 顺序触发 srv_a 重连
        await asyncio.create_task(mgr.reconnect_server("srv_a"))

        allow_main_continue.set()
        await t_main
        await mgr.disconnect_all()

    assert main_survived is True
    assert exit_errors == []
    assert enter_exit_tasks and all(ent is ext and ent is not None for ent, ext in enter_exit_tasks)
