"""LLMClient.chat 的 temperature：传了就带上；模型拒收时去掉重试并记住（todo 26.4 候选 2，2026-12-06）。"""
from unittest.mock import AsyncMock, MagicMock

import pytest

from loongcli.core.llm import LLMClient


class _HTTPError(Exception):
    def __init__(self, status_code, msg):
        super().__init__(msg)
        self.status_code = status_code


def _resp(text):
    r = MagicMock()
    r.choices = [MagicMock()]
    r.choices[0].message.content = text
    return r


def _client(*effects):
    llm = LLMClient(api_key="k", model="deepseek-flash", retry_delay=0)
    llm.client = MagicMock()
    llm.client.chat.completions.create = AsyncMock(side_effect=list(effects))
    return llm


@pytest.mark.asyncio
async def test_temperature_sent_only_when_given():
    llm = _client(_resp("a"), _resp("b"))
    await llm.chat("q", temperature=0)
    await llm.chat("q")
    calls = llm.client.chat.completions.create.call_args_list
    assert calls[0].kwargs["temperature"] == 0
    assert "temperature" not in calls[1].kwargs


@pytest.mark.asyncio
async def test_rejected_temperature_dropped_retried_and_remembered():
    llm = _client(_HTTPError(400, "Unsupported parameter: 'temperature' is not supported with this model."),
                  _resp("ok"), _resp("ok2"))
    assert await llm.chat("q", temperature=0) == "ok"
    calls = llm.client.chat.completions.create.call_args_list
    assert "temperature" in calls[0].kwargs and "temperature" not in calls[1].kwargs
    assert await llm.chat("q", temperature=0) == "ok2"          # 记住了：第二次直接不带
    assert "temperature" not in calls[2].kwargs
    assert len(calls) == 3                                        # 没有走退避重试


@pytest.mark.asyncio
async def test_other_400_not_mistaken_for_temperature():
    llm = _client(_HTTPError(400, "Insufficient Balance"), _HTTPError(400, "Insufficient Balance"),
                  _HTTPError(400, "Insufficient Balance"))
    with pytest.raises(_HTTPError):
        await llm.chat("q", temperature=0)
    calls = llm.client.chat.completions.create.call_args_list
    assert all(c.kwargs.get("temperature") == 0 for c in calls)    # 一直带着，没被误删
    assert llm._temperature_unsupported is False


@pytest.mark.asyncio
async def test_switch_resets_temperature_memory():
    llm = _client(_HTTPError(400, "temperature not supported"), _resp("ok"))
    await llm.chat("q", temperature=0)
    assert llm._temperature_unsupported is True
    llm.switch("another-model")
    assert llm._temperature_unsupported is False
