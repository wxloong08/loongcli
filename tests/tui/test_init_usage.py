import pytest
from pathlib import Path
from unittest.mock import MagicMock, AsyncMock
from rich.console import Console
from io import StringIO

from loongcli.tui.commands import InitCommand, UsageCommand, CommandContext, create_default_registry


def _make_ctx(tmp_path=None, token_usage=None):
    from loongcli.core.llm import LLMClient

    console = Console(file=StringIO())
    agent = MagicMock()
    agent.llm = LLMClient(api_key="k", model="deepseek-v4-pro")  # 默认 deepseek 端点
    agent.token_usage = token_usage or {
        "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
        "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 0,
        "reasoning_tokens": 0,
    }
    agent.cost_tracker = None
    return CommandContext(console=console, agent=agent)


@pytest.mark.asyncio
async def test_init_creates_loongcli_md(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ctx = _make_ctx()
    cmd = InitCommand()
    await cmd.run([], ctx)
    f = tmp_path / "LOONG.md"
    assert f.exists()
    content = f.read_text(encoding="utf-8")
    assert "项目指引" in content
    assert "代码规范" in content


@pytest.mark.asyncio
async def test_init_refuses_if_exists(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "LOONG.md").write_text("existing", encoding="utf-8")
    ctx = _make_ctx()
    cmd = InitCommand()
    await cmd.run([], ctx)
    assert (tmp_path / "LOONG.md").read_text(encoding="utf-8") == "existing"


@pytest.mark.asyncio
async def test_usage_shows_tokens():
    ctx = _make_ctx(token_usage={
        "prompt_tokens": 1500,
        "completion_tokens": 300,
        "total_tokens": 1800,
        "prompt_cache_hit_tokens": 1000,
        "prompt_cache_miss_tokens": 500,
        "reasoning_tokens": 100,
    })
    cmd = UsageCommand()
    await cmd.run([], ctx)
    output = ctx.console.file.getvalue()
    assert "1,500" in output
    assert "300" in output
    assert "1,800" in output


@pytest.mark.asyncio
async def test_usage_shows_cache_and_thinking():
    ctx = _make_ctx(token_usage={
        "prompt_tokens": 2000,
        "completion_tokens": 500,
        "total_tokens": 2500,
        "prompt_cache_hit_tokens": 1500,
        "prompt_cache_miss_tokens": 500,
        "reasoning_tokens": 200,
    })
    cmd = UsageCommand()
    await cmd.run([], ctx)
    output = ctx.console.file.getvalue()
    assert "1,500" in output
    assert "200" in output




def test_init_and_usage_in_default_registry():
    reg = create_default_registry()
    assert reg.get("init") is not None
    assert reg.get("usage") is not None
    # /fast /pro 已删（写死 DeepSeek 模型名、切换时关掉 vision）；换模型统一用 /model
    assert reg.get("fast") is None and reg.get("pro") is None
    assert reg.get("model") is not None


async def test_usage_labels_upper_bound_when_cache_unreported():
    """拿不到缓存字段（Gemini 兼容端点）时 /usage 标「为上限」；报了缓存的 DeepSeek 不标（todo 34）。"""
    from loongcli.core.cost import CostTracker
    gem = _make_ctx(token_usage={"prompt_tokens": 2451, "completion_tokens": 2, "total_tokens": 2468,
                                 "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 0, "reasoning_tokens": 0})
    gem.agent.cost_tracker = CostTracker()
    gem.agent.cost_tracker.record("main", "gemini-4-neon", {"prompt_tokens": 2451, "completion_tokens": 2})
    await UsageCommand().run([], gem)
    out = gem.console.file.getvalue()
    assert "未计缓存折扣，为上限" in out and "未报告缓存命中" in out

    ds = _make_ctx()
    ds.agent.cost_tracker = CostTracker()
    ds.agent.cost_tracker.record("main", "deepseek-v4-flash", {"prompt_tokens": 1000, "completion_tokens": 10,
                                                               "prompt_cache_hit_tokens": 900, "prompt_cache_miss_tokens": 100})
    await UsageCommand().run([], ds)
    assert "上限" not in ds.console.file.getvalue()
