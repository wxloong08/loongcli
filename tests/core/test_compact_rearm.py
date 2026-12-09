"""todo 44：压缩后仍超线时每次调用都再压——回差水位与恢复附件按压缩线封顶。"""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from loongcli.core.attachments import POST_COMPACT_CHAR_BUDGET, build_attachments
from loongcli.core.compact import REARM_MARGIN_MIN, Compactor, _estimate_tokens
from tests.core.test_compact import _long_single_turn, _mock_llm


def _units(n=12):
    """足够多的段，让「保留区之外还有可压的」这一条恒成立，只看 token 判断。"""
    return _long_single_turn(n)


def test_no_rearm_when_post_compact_size_is_under_threshold():
    c = Compactor(llm=MagicMock(), threshold=10_000)
    c.note_post_compact(4_000)
    assert c.should_compact(10_500, _units())


def test_rearm_blocks_recompaction_until_size_grows_past_margin():
    c = Compactor(llm=MagicMock(), threshold=10_000)
    c.note_post_compact(13_000)                     # 压完还比压缩线大
    margin = max(REARM_MARGIN_MIN, int(10_000 * 0.15))
    assert not c.should_compact(13_000, _units())
    assert not c.should_compact(13_000 + margin, _units())
    assert c.should_compact(13_000 + margin + 1, _units())


def test_rearm_clears_once_size_falls_under_threshold():
    """例如 /clear 之后：回落到线下就解除回差，下次照常按压缩线判断。"""
    c = Compactor(llm=MagicMock(), threshold=10_000)
    c.note_post_compact(13_000)
    assert not c.should_compact(9_000, _units())
    assert c.should_compact(10_100, _units())


def test_attachment_budget_scales_with_threshold_and_keeps_the_old_cap():
    assert Compactor(llm=MagicMock(), threshold=17_000).attachment_budget == 8_500
    assert Compactor(llm=MagicMock(), threshold=1_000_000).attachment_budget == POST_COMPACT_CHAR_BUDGET


def test_restored_files_respect_the_budget(tmp_path):
    files = []
    for i in range(5):
        f = tmp_path / f"f{i}.py"
        f.write_text("x = 1\n" * 700, encoding="utf-8")     # 每个约 4200 字
        files.append(f)
    msgs = [{"role": "assistant", "content": None, "tool_calls": [
        {"id": f"c{i}", "type": "function", "function": {"name": "read_file", "arguments": f'{{"path": "{str(f).replace(chr(92), "/")}"}}'}}
    ]} for i, f in enumerate(files)]
    small = build_attachments(msgs, file_budget=9_000)
    big = build_attachments(msgs)
    assert len(small[0]["content"]) < 9_000 + 500           # 只装得下两个文件（加标题和代码围栏）
    assert len(big[0]["content"]) > 20_000                  # 不给预算时还是原来的 5 万字上限


@pytest.mark.asyncio
async def test_compact_sets_rearm_from_its_own_result():
    """小压缩线下压完仍超线：compact 自己按结果估算先设水位，紧接着的检查不会再压一次。"""
    c = Compactor(llm=_mock_llm(), threshold=200)
    result = await c.compact(_long_single_turn(60))
    post = _estimate_tokens(result)
    assert post > 200
    assert not c.should_compact(post, result)               # 原先：这里立刻又是 True，之后每次调用都压


@pytest.mark.asyncio
async def test_agent_calibrates_rearm_with_real_size_after_compaction():
    """压缩后下一次请求回报真实体积（含工具定义，通常比估算大）：AgentLoop 用它重设水位。"""
    from tests.core.test_agent import _make_text_chunks
    from tests.core.test_dogfood_fixes import _agent, _scripted_llm

    chunks = _make_text_chunks(["好"])
    chunks[-1].usage = MagicMock(prompt_tokens=50_000, completion_tokens=3, total_tokens=50_003,
                                 prompt_cache_hit_tokens=0, prompt_cache_miss_tokens=50_000)
    agent = _agent(_scripted_llm([chunks]))
    agent.compactor = MagicMock()
    agent.compactor.should_compact.return_value = False
    agent._calibrate_after_compact = True
    [e async for e in agent.run_stream("继续")]
    agent.compactor.note_post_compact.assert_called_once_with(50_000)
    assert agent._calibrate_after_compact is False
