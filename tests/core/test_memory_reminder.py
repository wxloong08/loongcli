"""方案 D（todo 30）：每条用户消息末尾附一行「对照记忆」提醒。

实测（bench/memory_adherence_eval.py，约 15 万字真实历史）：记忆就在系统提示里，现状违反率 37%，附这一行降到 11%。
只追加不删改（不破前缀缓存）；只发给模型，给人看的地方（回放、会话预览、web）要去掉。
"""
from unittest.mock import MagicMock

import pytest

from loongcli.core.agent import AgentLoop, AgentServices
from loongcli.core.llm import LLMClient
from loongcli.core.messages import MEMORY_REMINDER, strip_memory_reminder
from loongcli.security.permissions import PermissionChecker
from loongcli.tools.base import ToolRegistry


def _chunk(content=None, finish_reason=None):
    chunk = MagicMock()
    chunk.choices = [MagicMock()]
    delta = MagicMock(spec=[])
    delta.content = content
    delta.tool_calls = None
    chunk.choices[0].delta = delta
    chunk.choices[0].finish_reason = finish_reason
    chunk.usage = None
    return chunk


def _agent(reminder: bool):
    llm = LLMClient(api_key="test")
    sent = []

    async def mock_stream(messages, **kwargs):
        sent.append([dict(m) for m in messages])
        yield _chunk(content="好的")
        yield _chunk(finish_reason="stop")

    llm.chat_stream = mock_stream
    agent = AgentLoop(llm=llm, tool_registry=ToolRegistry(), permission_checker=PermissionChecker(),
                      system_prompt="sys", services=AgentServices(memory_reminder=reminder))
    return agent, sent


@pytest.mark.asyncio
async def test_reminder_appended_to_user_message_sent_to_model():
    agent, sent = _agent(True)
    async for _ in agent.run_stream("深信服又找我了"):
        pass
    user = [m for m in sent[0] if m["role"] == "user"][-1]
    assert user["content"] == "深信服又找我了" + MEMORY_REMINDER


@pytest.mark.asyncio
async def test_reminder_never_rewrites_earlier_messages():
    """第二轮时第一轮的用户消息原样保留（含提醒行）：只追加，前缀不变，缓存不破。"""
    agent, sent = _agent(True)
    async for _ in agent.run_stream("第一句"):
        pass
    async for _ in agent.run_stream("第二句"):
        pass
    users = [m["content"] for m in sent[1] if m["role"] == "user"]
    assert users == ["第一句" + MEMORY_REMINDER, "第二句" + MEMORY_REMINDER]
    assert sent[1][: len(sent[0])] == sent[0]  # 第二次请求以第一次请求为前缀


@pytest.mark.asyncio
async def test_off_by_default_for_agents_without_flag():
    """子代理、测试等默认不附（AgentServices 默认 False）。"""
    agent, sent = _agent(False)
    async for _ in agent.run_stream("你好"):
        pass
    assert [m for m in sent[0] if m["role"] == "user"][-1]["content"] == "你好"


def test_strip_for_display():
    assert strip_memory_reminder("你好" + MEMORY_REMINDER) == "你好"
    assert strip_memory_reminder("你好") == "你好"


def test_bench_uses_same_wording():
    """评测和产品必须是同一句话，否则评测结论不适用。"""
    import importlib.util
    import pathlib
    src = (pathlib.Path(__file__).parents[2] / "bench" / "memory_adherence_eval.py").read_text(encoding="utf-8")
    assert "REMIND_LINE = MEMORY_REMINDER" in src
    assert importlib.util  # 只读源码，不导入（bench 依赖真实配置）
