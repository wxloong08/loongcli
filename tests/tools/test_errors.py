import pytest
from loongcli.tools.errors import ToolError


def test_tool_error_is_exception():
    err = ToolError("disk full", retryable=True)
    assert isinstance(err, Exception)


def test_tool_error_attributes():
    err = ToolError("transient IO error", retryable=True, retry_after=1.0)
    assert err.message == "transient IO error"
    assert err.retryable is True
    assert err.retry_after == 1.0


def test_tool_error_non_retryable():
    err = ToolError("permanent failure", retryable=False)
    assert err.retryable is False


def test_tool_error_defaults():
    err = ToolError("something went wrong")
    assert err.retryable is True
    assert err.retry_after == 0.5


def test_tool_error_str():
    err = ToolError("test message")
    assert str(err) == "test message"


@pytest.mark.asyncio
async def test_tool_error_sanitizes_retry_after_and_empty_message():
    """retry_after 为 NaN/inf/负数/非数字时必须安全归一化，不得在 AgentLoop._exec_with_retry 中抛 ValueError 或挂死。"""
    from unittest.mock import MagicMock
    from loongcli.core.agent import AgentLoop
    from loongcli.tools.base import Tool, ToolRegistry

    assert ToolError("x", retry_after=float("nan")).retry_after == 0.5
    assert ToolError("x", retry_after=float("inf")).retry_after == 60.0
    assert ToolError("x", retry_after=9999).retry_after == 60.0
    assert ToolError("x", retry_after=-3.5).retry_after == 0.0
    assert ToolError("x", retry_after=True).retry_after == 0.5  # type: ignore[arg-type]
    assert ToolError("").message == "工具执行异常"

    class NanRetryTool(Tool):
        name = "nan_tool"
        description = "d"
        parameters = {"type": "object", "properties": {}}

        async def execute(self) -> str:
            raise ToolError("", retryable=True, retry_after=float("nan"))

    reg = ToolRegistry()
    reg.register(NanRetryTool())
    agent = AgentLoop(llm=MagicMock(), tool_registry=reg, permission_checker=MagicMock())
    # 将默认 0.5s 睡眠缩短，验证完整走完重试并输出非空错误文本而不抛 ValueError
    from unittest.mock import AsyncMock, patch
    with patch("loongcli.core.agent.asyncio.sleep", new_callable=AsyncMock):
        events = [x async for x in agent._exec_with_retry("nan_tool", {})]
    assert events == [("__error__", "⚠ 工具执行失败: 工具执行异常")]
