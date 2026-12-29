from __future__ import annotations

import pytest
from loongcli.core.cost import (
    CostTracker, ModelPricing, PRICING,
    get_pricing, _calc_cost,
)


# ── get_pricing ─────────────────────────────────────────────────────


class TestGetPricing:

    def test_exact_match(self):
        p = get_pricing("deepseek-v4-flash")
        assert p is not None
        assert p.input_per_m == 1.0

    def test_prefix_match(self):
        p = get_pricing("deepseek-v4-flash-0601")
        assert p is not None
        assert p.input_per_m == 1.0

    def test_unknown_model(self):
        assert get_pricing("totally-unknown-model") is None

    def test_override_takes_precedence(self):
        custom = {"my-model": ModelPricing(1.0, 0.5, 2.0)}
        p = get_pricing("my-model", overrides=custom)
        assert p.input_per_m == 1.0

    def test_override_shadows_builtin(self):
        custom = {"deepseek-v4-flash": ModelPricing(99.0, 99.0, 99.0)}
        p = get_pricing("deepseek-v4-flash", overrides=custom)
        assert p.input_per_m == 99.0


# ── _calc_cost ──────────────────────────────────────────────────────


class TestCalcCost:

    def test_basic_no_cache(self):
        pricing = ModelPricing(input_per_m=2.0, cached_per_m=0.5, output_per_m=8.0)
        usage = {"prompt_tokens": 1_000_000, "completion_tokens": 500_000}
        cost = _calc_cost(pricing, usage)
        assert cost == pytest.approx(2.0 + 4.0)

    def test_with_cache_breakdown(self):
        pricing = ModelPricing(input_per_m=2.0, cached_per_m=0.5, output_per_m=8.0)
        usage = {
            "prompt_tokens": 1_000_000,
            "prompt_cache_hit_tokens": 800_000,
            "prompt_cache_miss_tokens": 200_000,
            "completion_tokens": 100_000,
        }
        cost = _calc_cost(pricing, usage)
        expected = (200_000 * 2.0 + 800_000 * 0.5 + 100_000 * 8.0) / 1_000_000
        assert cost == pytest.approx(expected)

    def test_zero_tokens(self):
        pricing = ModelPricing(1.0, 0.5, 2.0)
        cost = _calc_cost(pricing, {})
        assert cost == 0.0

    def test_deepseek_flash_realistic(self):
        pricing = PRICING["deepseek-v4-flash"]
        usage = {
            "prompt_tokens": 50_000,
            "prompt_cache_hit_tokens": 40_000,
            "prompt_cache_miss_tokens": 10_000,
            "completion_tokens": 2_000,
        }
        cost = _calc_cost(pricing, usage)
        expected = (10_000 * 1.0 + 40_000 * 0.02 + 2_000 * 2.0) / 1_000_000
        assert cost == pytest.approx(expected)


# ── CostTracker ─────────────────────────────────────────────────────


class TestCostTracker:

    def test_single_record(self):
        ct = CostTracker()
        usage = {"prompt_tokens": 1000, "completion_tokens": 500}
        delta = ct.record("main", "deepseek-v4-flash", usage)
        assert delta > 0
        assert ct.total_cost == pytest.approx(delta)

    def test_multiple_records_accumulate(self):
        ct = CostTracker()
        usage = {"prompt_tokens": 1000, "completion_tokens": 500}
        d1 = ct.record("main", "deepseek-v4-flash", usage)
        d2 = ct.record("main", "deepseek-v4-flash", usage)
        assert ct.total_cost == pytest.approx(d1 + d2)
        assert ct.roles["main"].calls == 2

    def test_multi_role(self):
        ct = CostTracker()
        ct.record("main", "deepseek-v4-flash", {"prompt_tokens": 1000, "completion_tokens": 500})
        ct.record("utility", "deepseek-v4-flash", {"prompt_tokens": 200, "completion_tokens": 50})
        assert "main" in ct.roles
        assert "utility" in ct.roles
        assert ct.roles["main"].calls == 1
        assert ct.roles["utility"].calls == 1
        assert ct.total_cost > 0

    def test_unknown_model_zero_cost(self):
        ct = CostTracker()
        delta = ct.record("main", "unknown-local-model", {"prompt_tokens": 9999, "completion_tokens": 9999})
        assert delta == 0.0
        assert ct.total_cost == 0.0
        assert ct.roles["main"].prompt_tokens == 9999

    def test_token_accumulation(self):
        ct = CostTracker()
        ct.record("main", "deepseek-v4-flash", {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "prompt_cache_hit_tokens": 80,
            "prompt_cache_miss_tokens": 20,
            "reasoning_tokens": 10,
        })
        rc = ct.roles["main"]
        assert rc.prompt_tokens == 100
        assert rc.completion_tokens == 50
        assert rc.cache_hit_tokens == 80
        assert rc.cache_miss_tokens == 20
        assert rc.reasoning_tokens == 10

    def test_pricing_override(self):
        custom = {"my-llm": ModelPricing(10.0, 5.0, 20.0)}
        ct = CostTracker(pricing_overrides=custom)
        delta = ct.record("main", "my-llm", {"prompt_tokens": 1_000_000, "completion_tokens": 0})
        assert delta == pytest.approx(10.0)


# ── format_cost ─────────────────────────────────────────────────────


class TestFormatCost:

    def test_tiny_cost(self):
        ct = CostTracker()
        assert ct.format_cost(0.00023) == "$0.0002"

    def test_small_cost(self):
        ct = CostTracker()
        assert ct.format_cost(0.0456) == "$0.046"

    def test_large_cost(self):
        ct = CostTracker()
        assert ct.format_cost(3.1415) == "$3.14"

    def test_total_cost_default_deepseek(self):
        ct = CostTracker()
        ct.record("main", "deepseek-v4-flash", {"prompt_tokens": 1000, "completion_tokens": 500})
        formatted = ct.format_cost()
        assert formatted.startswith("¥")

    def test_total_cost_default_openai(self):
        ct = CostTracker()
        ct.record("main", "gpt-4o", {"prompt_tokens": 1000, "completion_tokens": 500})
        formatted = ct.format_cost()
        assert formatted.startswith("$")

    def test_currency_override(self):
        ct = CostTracker()
        assert ct.format_cost(0.05, "¥") == "¥0.050"
        assert ct.format_cost(0.05, "$") == "$0.050"


# ── summary_dict ────────────────────────────────────────────────────


class TestSummaryDict:

    def test_structure(self):
        ct = CostTracker()
        ct.record("main", "deepseek-v4-flash", {"prompt_tokens": 1000, "completion_tokens": 500})
        d = ct.summary_dict()
        assert "total_cost" in d
        assert "currency" in d
        assert "roles" in d
        assert "main" in d["roles"]
        role = d["roles"]["main"]
        assert role["model"] == "deepseek-v4-flash"
        assert role["prompt_tokens"] == 1000
        assert role["completion_tokens"] == 500
        assert role["calls"] == 1
        assert role["cost"] > 0
        assert role["currency"] == "¥"

    def test_empty_tracker(self):
        ct = CostTracker()
        d = ct.summary_dict()
        assert d["total_cost"] == 0
        assert d["roles"] == {}


# ── PRICING table sanity ────────────────────────────────────────────


class TestPricingTable:

    def test_all_prices_positive(self):
        for model, p in PRICING.items():
            assert p.input_per_m >= 0, f"{model} input price negative"
            assert p.cached_per_m >= 0, f"{model} cached price negative"
            assert p.output_per_m >= 0, f"{model} output price negative"

    def test_cached_cheaper_than_input(self):
        for model, p in PRICING.items():
            assert p.cached_per_m <= p.input_per_m, f"{model} cached > input"

    def test_key_models_present(self):
        assert "deepseek-v4-flash" in PRICING
        assert "deepseek-v4-pro" in PRICING
        assert "gpt-4o" in PRICING
        assert "claude-opus-4-6" in PRICING

    def test_deepseek_currency_is_rmb(self):
        assert PRICING["deepseek-v4-flash"].currency == "¥"
        assert PRICING["deepseek-v4-pro"].currency == "¥"

    def test_openai_anthropic_currency_is_usd(self):
        assert PRICING["gpt-4o"].currency == "$"
        assert PRICING["claude-opus-4-6"].currency == "$"


# ── 拿不到缓存字段时标「上限」（todo 34，2026-12-04）────────────────


class TestUpperBound:

    def test_deepseek_reports_cache_so_not_upper_bound(self):
        ct = CostTracker()
        ct.record("main", "deepseek-v4-flash", {"prompt_tokens": 1000, "completion_tokens": 10,
                                                "prompt_cache_hit_tokens": 900, "prompt_cache_miss_tokens": 100})
        assert not ct.is_upper_bound
        assert ct.summary_dict()["cost_is_upper_bound"] is False

    def test_cache_miss_only_still_counts_as_reported(self):
        ct = CostTracker()
        ct.record("main", "deepseek-v4-flash", {"prompt_tokens": 100, "completion_tokens": 10,
                                                "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 100})
        assert not ct.is_upper_bound

    def test_gemini_usage_without_cache_fields_is_upper_bound(self):
        ct = CostTracker()
        ct.record("main", "gemini-4-neon", {"prompt_tokens": 2451, "completion_tokens": 2})   # 12-04 探针实测的 usage 形状
        assert ct.is_upper_bound
        assert ct.roles["main"].cache_unreported_calls == 1
        d = ct.summary_dict()
        assert d["cost_is_upper_bound"] is True and d["roles"]["main"]["cache_unreported_calls"] == 1

    def test_unpriced_model_or_zero_prompt_not_flagged(self):
        ct = CostTracker()
        ct.record("main", "some-unknown-model", {"prompt_tokens": 100, "completion_tokens": 1})
        ct.record("sub", "gemini-4-neon", {"prompt_tokens": 0, "completion_tokens": 0})
        assert not ct.is_upper_bound


# ── 2026-12-28 跨层审计批次 4 第 15 项：子代理、协调者、压缩器与非流式侧路全链路 CostTracker 记账 ──


@pytest.mark.asyncio
async def test_end_to_end_cost_tracker_covers_subagent_coordinator_compactor_and_utility_chat():
    """验证共享 CostTracker 同时覆盖：子代理 (AgentTool/BatchDelegateTool)、协调者、Compactor 及 utility LLMClient.chat。"""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock
    from loongcli.core.compact import Compactor
    from loongcli.core.provider import ModelRouter, ProviderConfig, RoleBinding
    from loongcli.core.task import TaskManager
    from loongcli.security.auto_review import AutoReviewer
    from loongcli.security.permissions import PermissionChecker, PermissionMode
    from loongcli.tools.agent_tool import AgentTool
    from loongcli.tools.base import ToolRegistry
    from loongcli.tools.batch_delegate import BatchDelegateTool
    from tests.core.test_token_tracking import _make_text_chunks

    ct = CostTracker()
    router = ModelRouter(
        providers={"ds": ProviderConfig(name="ds", api_key="k", base_url="https://api.deepseek.com")},
        roles={
            "main": RoleBinding(provider="ds", model="deepseek-flash", thinking=True),
            "sub": RoleBinding(provider="ds", model="deepseek-flash", thinking=False),
            "utility": RoleBinding(provider="ds", model="deepseek-flash", thinking=False),
        },
    )
    router.bind_cost_tracker(ct)

    # 1. 非流式 utility 侧路调用（AutoReviewer -> LLMClient.chat）
    util_llm = router.client("utility")
    fake_chat_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(
            content='{"verdict": "allow", "category": "普通开发", "reason": "ok"}',
        ))],
        usage=SimpleNamespace(
            prompt_tokens=400, completion_tokens=30, total_tokens=430,
            prompt_cache_hit_tokens=300, prompt_cache_miss_tokens=100,
            completion_tokens_details=None,
        ),
    )
    util_llm.client = AsyncMock()
    util_llm.client.chat.completions.create = AsyncMock(return_value=fake_chat_resp)
    rev_res = await AutoReviewer(util_llm).review("shell", {"command": "pytest"})
    assert rev_res.allowed is True
    assert ct.roles["utility"].calls == 1 and ct.roles["utility"].prompt_tokens == 400

    # 2. Compactor 压缩摘要流记账
    sub_llm = router.client("sub")

    async def fake_sub_stream(**kwargs):
        text = "<summary>" + ("压缩摘要测试文本足够超过五十个字符的最低安全长度门限以确保压缩正常完成。" * 2) + "</summary>"
        for c in _make_text_chunks([text], prompt_tokens=1200, completion_tokens=150):
            yield c

    sub_llm.chat_stream = fake_sub_stream
    compactor = Compactor(llm=sub_llm, threshold=100, cost_tracker=ct)
    msgs = [{"role": "system", "content": "sys"}] + [
        m for i in range(15) for m in ({"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"})
    ]
    await compactor.compact(msgs)
    assert ct.roles["compact"].calls == 1 and ct.roles["compact"].prompt_tokens == 1200

    # 3. AgentTool（含 coordinator 与 subagent）+ BatchDelegateTool 共享计费
    tm = TaskManager()
    reg = ToolRegistry()
    checker = PermissionChecker(PermissionMode.SKIP)
    agent_tool = AgentTool(
        task_manager=tm, llm=sub_llm, parent_registry=reg,
        security=checker, sub_llm=sub_llm, cost_tracker=ct,
    )
    reg.register(agent_tool)
    batch_tool = BatchDelegateTool(
        task_manager=tm, llm=sub_llm, parent_registry=reg,
        security=checker, sub_llm=sub_llm, cost_tracker=ct,
    )
    reg.register(batch_tool)

    await agent_tool.execute(prompt="单路子任务", mode="sync")
    await agent_tool.execute(prompt="协调任务", mode="sync", coordinator=True)
    await batch_tool.execute(tasks=[{"prompt": "批子任务 1"}, {"prompt": "批子任务 2"}])

    assert ct.roles["subagent"].calls == 3
    assert ct.roles["coordinator"].calls == 1
    assert ct.total_cost > 0
