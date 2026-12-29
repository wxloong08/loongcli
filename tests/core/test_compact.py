import pytest
from unittest.mock import MagicMock
from loongcli.core.compact import (
    Compactor, KEEP_RECENT_TURNS, SUMMARY_MARKER, SUMMARY_ACK,
    COMPACT_INSTRUCTION, TOOL_RESULT_PLACEHOLDER, BOUNDARY_TEMPLATE,
    SNIP_AGE_THRESHOLD,
    _extract_summary, _segment_turns, _replace_tool_results, _fix_role_alternation,
    snip,
)


def _make_messages(n: int, with_system: bool = True) -> list[dict]:
    msgs: list[dict] = []
    if with_system:
        msgs.append({"role": "system", "content": "you are helpful"})
    for i in range(n):
        msgs.append({"role": "user", "content": f"question {i}"})
        msgs.append({"role": "assistant", "content": f"answer {i}"})
    return msgs


def _make_turn_messages(with_system: bool = True) -> list[dict]:
    """Create messages with realistic turn structure including tool calls."""
    msgs: list[dict] = []
    if with_system:
        msgs.append({"role": "system", "content": "you are helpful"})
    # Turn 1: user + assistant with tool calls + tool results
    msgs.append({"role": "user", "content": "搜索 Python 教程"})
    msgs.append({"role": "assistant", "content": None, "tool_calls": [
        {"id": "tc1", "function": {"name": "search", "arguments": "{}"}}
    ]})
    msgs.append({"role": "tool", "tool_call_id": "tc1", "content": "x" * 2000})
    msgs.append({"role": "assistant", "content": "找到了以下教程..."})
    # Turn 2: user + assistant
    msgs.append({"role": "user", "content": "读取第一个链接"})
    msgs.append({"role": "assistant", "content": None, "tool_calls": [
        {"id": "tc2", "function": {"name": "url_read", "arguments": "{}"}}
    ]})
    msgs.append({"role": "tool", "tool_call_id": "tc2", "content": "y" * 3000})
    msgs.append({"role": "assistant", "content": "这篇文章讲的是..."})
    # Turn 3: user + assistant
    msgs.append({"role": "user", "content": "总结一下"})
    msgs.append({"role": "assistant", "content": "总结如下..."})
    # Turn 4: user + assistant
    msgs.append({"role": "user", "content": "谢谢"})
    msgs.append({"role": "assistant", "content": "不客气"})
    return msgs


def _make_messages_with_tools(n_turns: int) -> list[dict]:
    """>20 轮 + 多个工具结果——snip 在这种数据上会真的删旧轮。"""
    msgs: list[dict] = [{"role": "system", "content": "you are helpful"}]
    for i in range(n_turns):
        msgs.append({"role": "user", "content": f"question {i}"})
        if i < 8:  # 前 8 轮带工具结果
            msgs.append({"role": "assistant", "content": None,
                         "tool_calls": [{"id": f"tc{i}", "function": {"name": "read_file", "arguments": "{}"}}]})
            msgs.append({"role": "tool", "tool_call_id": f"tc{i}", "content": "x" * 500})
        msgs.append({"role": "assistant", "content": f"answer {i}"})
    return msgs


def _mock_llm(summary_text: str = "<summary>本轮对话完成了压缩测试所需的全部准备工作，包括消息构造、角色交替修复、附件重建与边界标记，所有细节均已核对无误。</summary>") -> MagicMock:
    llm = MagicMock()
    chunk = MagicMock()
    chunk.choices = [MagicMock()]
    chunk.choices[0].delta.content = summary_text
    chunk.choices[0].delta.tool_calls = None
    chunk.choices[0].finish_reason = "stop"
    chunk.usage = None

    async def mock_stream(**kwargs):
        yield chunk

    llm.chat_stream = mock_stream
    return llm


# --- _segment_turns ---

class TestSegmentTurns:
    def test_basic_turns(self):
        msgs = [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "a2"},
        ]
        turns = _segment_turns(msgs, 0)
        assert len(turns) == 2
        assert turns[0][0]["content"] == "q1"
        assert turns[1][0]["content"] == "q2"

    def test_turn_includes_tool_messages(self):
        msgs = [
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "t1"}]},
            {"role": "tool", "tool_call_id": "t1", "content": "result"},
            {"role": "assistant", "content": "done"},
            {"role": "user", "content": "q2"},
            {"role": "assistant", "content": "a2"},
        ]
        turns = _segment_turns(msgs, 0)
        assert len(turns) == 2
        assert len(turns[0]) == 4
        assert len(turns[1]) == 2

    def test_start_offset(self):
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "q1"},
            {"role": "assistant", "content": "a1"},
        ]
        turns = _segment_turns(msgs, 1)
        assert len(turns) == 1
        assert turns[0][0]["role"] == "user"

    def test_empty(self):
        assert _segment_turns([], 0) == []

    def test_single_turn(self):
        msgs = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
        ]
        turns = _segment_turns(msgs, 0)
        assert len(turns) == 1


# --- _replace_tool_results ---

class TestReplaceToolResults:
    def test_tool_result_replaced(self):
        msgs = [{"role": "tool", "tool_call_id": "t1", "content": "x" * 5000}]
        result = _replace_tool_results(msgs)
        assert result[0]["content"] == TOOL_RESULT_PLACEHOLDER

    def test_short_tool_result_also_replaced(self):
        msgs = [{"role": "tool", "tool_call_id": "t1", "content": "short"}]
        result = _replace_tool_results(msgs)
        assert result[0]["content"] == TOOL_RESULT_PLACEHOLDER

    def test_non_tool_messages_unchanged(self):
        msgs = [
            {"role": "user", "content": "x" * 2000},
            {"role": "assistant", "content": "y" * 2000},
        ]
        result = _replace_tool_results(msgs)
        assert result[0]["content"] == msgs[0]["content"]
        assert result[1]["content"] == msgs[1]["content"]

    def test_preserves_other_fields(self):
        msgs = [{"role": "tool", "tool_call_id": "t1", "content": "x" * 1000}]
        result = _replace_tool_results(msgs)
        assert result[0]["tool_call_id"] == "t1"
        assert result[0]["role"] == "tool"


# --- _fix_role_alternation ---

class TestFixRoleAlternation:
    def test_no_conflict(self):
        prefix = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "summary"},
            {"role": "assistant", "content": "ack"},
        ]
        kept = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a"},
        ]
        result = _fix_role_alternation(prefix, kept)
        assert len(result) == 5

    def test_merges_consecutive_assistants(self):
        prefix = [
            {"role": "user", "content": "summary"},
            {"role": "assistant", "content": "ack"},
        ]
        kept = [
            {"role": "assistant", "content": "continued"},
            {"role": "user", "content": "next"},
        ]
        result = _fix_role_alternation(prefix, kept)
        assert result[1]["role"] == "assistant"
        assert "ack" in result[1]["content"]
        assert "continued" in result[1]["content"]
        assert result[2]["role"] == "user"

    def test_merges_consecutive_users(self):
        prefix = [
            {"role": "assistant", "content": "ack"},
        ]
        kept = [
            {"role": "user", "content": "part1"},
            {"role": "user", "content": "part2"},
        ]
        result = _fix_role_alternation(prefix, kept)
        assert result[1]["role"] == "user"
        assert "part1" in result[1]["content"]
        assert "part2" in result[1]["content"]

    def test_tool_messages_pass_through(self):
        prefix = [
            {"role": "user", "content": "summary"},
            {"role": "assistant", "content": "ack"},
        ]
        kept = [
            {"role": "assistant", "content": None, "tool_calls": [{"id": "t1"}]},
            {"role": "tool", "tool_call_id": "t1", "content": "result"},
            {"role": "assistant", "content": "done"},
        ]
        result = _fix_role_alternation(prefix, kept)
        merged_assistant = result[1]
        assert merged_assistant["role"] == "assistant"
        assert merged_assistant.get("tool_calls") == [{"id": "t1"}]
        assert result[2]["role"] == "tool"

    def test_preserves_tool_calls_on_merge(self):
        prefix = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "first"},
        ]
        kept = [
            {"role": "assistant", "content": None, "tool_calls": [{"id": "tc"}]},
        ]
        result = _fix_role_alternation(prefix, kept)
        assert len(result) == 2
        assert result[1]["tool_calls"] == [{"id": "tc"}]


# --- Compactor.should_compact ---

class TestShouldCompact:
    def test_under_threshold(self):
        c = Compactor(llm=MagicMock(), threshold=800000)
        msgs = _make_messages(3)
        assert c.should_compact(10000, msgs) is False

    def test_over_threshold_enough_turns(self):
        c = Compactor(llm=MagicMock(), threshold=800000)
        msgs = _make_messages(20)
        assert c.should_compact(900000, msgs) is True

    def test_over_threshold_too_few_turns(self):
        c = Compactor(llm=MagicMock(), threshold=100)
        msgs = _make_messages(1)
        assert c.should_compact(50000, msgs) is False

    def test_zero_tokens(self):
        c = Compactor(llm=MagicMock(), threshold=100)
        msgs = _make_messages(20)
        assert c.should_compact(0, msgs) is False


# --- Compactor.compact ---

class TestCompact:
    async def test_preserves_system_msg(self):
        c = Compactor(llm=_mock_llm(), threshold=100)
        msgs = _make_messages(15)
        result = await c.compact(msgs)
        assert result[0]["role"] == "system"
        assert result[0]["content"] == "you are helpful"

    async def test_has_summary_and_ack(self):
        c = Compactor(llm=_mock_llm(), threshold=100)
        msgs = _make_messages(15)
        result = await c.compact(msgs)
        assert SUMMARY_MARKER in result[1]["content"]
        assert result[2]["content"] == SUMMARY_ACK

    async def test_keeps_recent_turns(self):
        c = Compactor(llm=_mock_llm(), threshold=100)
        msgs = _make_messages(15)
        result = await c.compact(msgs)
        # Last KEEP_RECENT_TURNS turns should be preserved
        # Each turn = user + assistant = 2 messages
        last_user_content = result[-2]["content"]
        assert "question 14" in last_user_content

    async def test_short_messages_unchanged(self):
        c = Compactor(llm=MagicMock(), threshold=100)
        msgs = _make_messages(1)
        result = await c.compact(msgs)
        assert result == msgs

    async def test_replaces_tool_results_in_kept_turns(self):
        c = Compactor(llm=_mock_llm(), threshold=100)
        msgs = _make_turn_messages()
        result = await c.compact(msgs)
        for m in result:
            if m["role"] == "tool":
                assert m["content"] == TOOL_RESULT_PLACEHOLDER

    async def test_active_skill_in_instruction(self):
        calls: list[dict] = []

        async def capture_stream(**kwargs):
            calls.append(kwargs)
            chunk = MagicMock()
            chunk.choices = [MagicMock()]
            chunk.choices[0].delta.content = "<summary>本轮对话完成了压缩测试所需的全部准备工作，包括消息构造、角色交替修复、附件重建与边界标记，所有细节均已核对无误。</summary>"
            chunk.choices[0].delta.tool_calls = None
            chunk.choices[0].finish_reason = "stop"
            chunk.usage = None
            yield chunk

        llm = MagicMock()
        llm.chat_stream = capture_stream
        c = Compactor(llm=llm, threshold=100)

        msgs = _make_messages(15)
        await c.compact(msgs, active_skill="jobhunter")

        sent = calls[0]["messages"]
        assert "jobhunter" in sent[-1]["content"]

    async def test_no_consecutive_roles_in_result(self):
        c = Compactor(llm=_mock_llm(), threshold=100)
        msgs = _make_messages(15)
        result = await c.compact(msgs)
        for i in range(1, len(result)):
            if result[i]["role"] == "tool":
                continue
            if result[i - 1]["role"] == "tool":
                continue
            assert result[i]["role"] != result[i - 1]["role"], (
                f"Consecutive {result[i]['role']} at index {i - 1} and {i}"
            )

    async def test_sends_full_messages_for_cache(self):
        calls: list[dict] = []

        async def capture_stream(**kwargs):
            calls.append(kwargs)
            chunk = MagicMock()
            chunk.choices = [MagicMock()]
            chunk.choices[0].delta.content = "<summary>本轮对话完成了压缩测试所需的全部准备工作，包括消息构造、角色交替修复、附件重建与边界标记，所有细节均已核对无误。</summary>"
            chunk.choices[0].delta.tool_calls = None
            chunk.choices[0].finish_reason = "stop"
            chunk.usage = None
            yield chunk

        llm = MagicMock()
        llm.chat_stream = capture_stream
        c = Compactor(llm=llm, threshold=100)

        msgs = _make_messages(15)
        await c.compact(msgs)

        sent = calls[0]["messages"]
        assert sent[-1]["role"] == "user"
        assert sent[-1]["content"].startswith(COMPACT_INSTRUCTION)
        assert len(sent) == len(msgs) + 1

    async def test_full_history_when_within_window(self):
        """pre_tokens 在窗口内 → 摘要喂完整历史（命中缓存），即使有大量可删内容也不删减。"""
        calls: list[dict] = []

        async def capture(**kwargs):
            calls.append(kwargs)
            chunk = MagicMock()
            chunk.choices = [MagicMock()]
            chunk.choices[0].delta.content = "<summary>本轮对话完成了压缩测试所需的全部准备工作，包括消息构造、角色交替修复、附件重建与边界标记，所有细节均已核对无误。</summary>"
            chunk.choices[0].delta.tool_calls = None
            chunk.choices[0].finish_reason = "stop"
            chunk.usage = None
            yield chunk

        llm = MagicMock()
        llm.model = "deepseek-v4-pro"
        llm.chat_stream = capture
        c = Compactor(llm=llm, threshold=100)

        msgs = _make_messages_with_tools(25)  # >20 轮 + 8 个工具结果：snip 本会删旧轮
        await c.compact(msgs, pre_tokens=500)  # 远在窗口内

        sent = calls[0]["messages"]
        assert len(sent) == len(msgs) + 1, "窗口内应喂完整历史（吃缓存），不做任何删减"

    async def test_degrades_to_snip_when_over_window(self):
        """pre_tokens 超窗口 → snip 扔最老的消息兜底（牺牲缓存换请求不溢出）。"""
        calls: list[dict] = []

        async def capture(**kwargs):
            calls.append(kwargs)
            chunk = MagicMock()
            chunk.choices = [MagicMock()]
            chunk.choices[0].delta.content = "<summary>本轮对话完成了压缩测试所需的全部准备工作，包括消息构造、角色交替修复、附件重建与边界标记，所有细节均已核对无误。</summary>"
            chunk.choices[0].delta.tool_calls = None
            chunk.choices[0].finish_reason = "stop"
            chunk.usage = None
            yield chunk

        llm = MagicMock()
        llm.model = "deepseek-v4-pro"
        llm.chat_stream = capture
        c = Compactor(llm=llm, threshold=100)

        msgs = _make_messages_with_tools(25)
        await c.compact(msgs, pre_tokens=10_000_000)  # 远超窗口

        sent = calls[0]["messages"]
        assert len(sent) < len(msgs) + 1, "超窗口应 snip 扔旧轮，摘要请求不能超窗"
        # provider 无关：统一逻辑下不存在"非 cache-aware 走金字塔"的第二条路径
        # （金字塔已删 2026-07-19，理由见 compact.py 注释）


# --- _extract_summary ---

class TestExtractSummary:
    def test_with_tags(self):
        raw = "<analysis>some analysis</analysis>\n<summary>the summary</summary>"
        assert _extract_summary(raw) == "the summary"

    def test_without_tags(self):
        raw = "just a plain summary"
        assert _extract_summary(raw) == "just a plain summary"

    def test_strips_analysis(self):
        raw = "<analysis>thinking...</analysis>\nthe actual summary"
        assert _extract_summary(raw) == "the actual summary"

    def test_unclosed_summary_and_orphan_closing_analysis_cleaned(self):
        """5374aa428535 真机回归：推理模型在 reasoning_content 里写 <analysis>、正文以 `。\\n</analysis>\\n<summary>` 起头且漏闭合 `</summary>` 时，不残留孤立标签。"""
        raw = "。\n</analysis>\n\n<summary>\n1. **主要意图**\n真实摘要正文"
        assert _extract_summary(raw) == "1. **主要意图**\n真实摘要正文"
        raw_no_summary_tag = "前半截思考残片\n</analysis>\n纯文本摘要"
        assert _extract_summary(raw_no_summary_tag) == "纯文本摘要"


# --- Heavy tool result scenario ---

class TestHeavyToolResults:
    async def test_heavy_tool_results_replaced_with_placeholder(self):
        """Simulate the SearXNG scenario: user request + huge tool results."""
        c = Compactor(llm=_mock_llm(), threshold=100)
        msgs = [{"role": "system", "content": "sys"}]
        for i in range(6):
            msgs.append({"role": "user", "content": f"搜索 query {i}"})
            msgs.append({"role": "assistant", "content": None, "tool_calls": [
                {"id": f"tc{i}", "function": {"name": "search", "arguments": "{}"}}
            ]})
            msgs.append({"role": "tool", "tool_call_id": f"tc{i}", "content": "huge " * 2000})
            msgs.append({"role": "assistant", "content": f"结果分析 {i}"})

        result = await c.compact(msgs)
        for m in result:
            if m["role"] == "tool":
                assert m["content"] == TOOL_RESULT_PLACEHOLDER


# --- Snip ---

class TestSnip:
    def test_below_threshold_unchanged(self):
        msgs = _make_messages(5)
        result, count = snip(msgs, threshold=10)
        assert result == msgs
        assert count == 0

    def test_above_threshold_drops_ancient(self):
        msgs = _make_messages(25)
        result, count = snip(msgs, threshold=10)
        assert count > 0
        # System msg preserved
        assert result[0]["role"] == "system"
        # Snip marker present
        assert "snip" in result[1]["content"].lower() or "删除" in result[1]["content"]
        # Recent turns preserved
        user_contents = [m["content"] for m in result if m["role"] == "user" and "question" in m.get("content", "")]
        assert "question 24" in user_contents

    def test_preserves_system_msg(self):
        msgs = _make_messages(25)
        result, _ = snip(msgs, threshold=10)
        assert result[0]["role"] == "system"
        assert result[0]["content"] == "you are helpful"

    def test_empty_messages(self):
        result, count = snip([])
        assert result == []
        assert count == 0

    def test_exact_threshold_unchanged(self):
        msgs = _make_messages(10)  # 10 turns
        result, count = snip(msgs, threshold=10)
        assert count == 0

    def test_one_over_threshold(self):
        msgs = _make_messages(11)
        result, count = snip(msgs, threshold=10)
        assert count > 0
        # Should have dropped the first turn (2 messages)
        assert count == 2

    def test_no_system_msg(self):
        msgs = _make_messages(15, with_system=False)
        result, count = snip(msgs, threshold=10)
        assert count > 0
        assert result[0]["role"] == "user"


# --- Suppress Follow-Up Questions ---

class TestSuppressFollowUp:
    async def test_auto_mode_adds_suppress(self):
        calls: list[dict] = []

        async def capture_stream(**kwargs):
            calls.append(kwargs)
            chunk = MagicMock()
            chunk.choices = [MagicMock()]
            chunk.choices[0].delta.content = "<summary>本轮对话完成了压缩测试所需的全部准备工作，包括消息构造、角色交替修复、附件重建与边界标记，所有细节均已核对无误。</summary>"
            chunk.choices[0].delta.tool_calls = None
            chunk.choices[0].finish_reason = "stop"
            chunk.usage = None
            yield chunk

        llm = MagicMock()
        llm.chat_stream = capture_stream
        c = Compactor(llm=llm, threshold=100)
        await c.compact(_make_messages(15), mode="auto")
        prompt_text = calls[0]["messages"][-1]["content"]
        assert "不要" in prompt_text and "提问" in prompt_text

    async def test_manual_mode_no_suppress(self):
        calls: list[dict] = []

        async def capture_stream(**kwargs):
            calls.append(kwargs)
            chunk = MagicMock()
            chunk.choices = [MagicMock()]
            chunk.choices[0].delta.content = "<summary>本轮对话完成了压缩测试所需的全部准备工作，包括消息构造、角色交替修复、附件重建与边界标记，所有细节均已核对无误。</summary>"
            chunk.choices[0].delta.tool_calls = None
            chunk.choices[0].finish_reason = "stop"
            chunk.usage = None
            yield chunk

        llm = MagicMock()
        llm.chat_stream = capture_stream
        c = Compactor(llm=llm, threshold=100)
        await c.compact(_make_messages(15), mode="manual")
        prompt_text = calls[0]["messages"][-1]["content"]
        assert "后续提问" not in prompt_text

    async def test_exit_mode_no_suppress(self):
        calls: list[dict] = []

        async def capture_stream(**kwargs):
            calls.append(kwargs)
            chunk = MagicMock()
            chunk.choices = [MagicMock()]
            chunk.choices[0].delta.content = "<summary>本轮对话完成了压缩测试所需的全部准备工作，包括消息构造、角色交替修复、附件重建与边界标记，所有细节均已核对无误。</summary>"
            chunk.choices[0].delta.tool_calls = None
            chunk.choices[0].finish_reason = "stop"
            chunk.usage = None
            yield chunk

        llm = MagicMock()
        llm.chat_stream = capture_stream
        c = Compactor(llm=llm, threshold=100)
        await c.compact(_make_messages(15), mode="exit")
        prompt_text = calls[0]["messages"][-1]["content"]
        assert "后续提问" not in prompt_text


# --- Compact Instruction ---

class TestCompactInstruction:
    def test_contains_no_tool_warning_twice(self):
        assert COMPACT_INSTRUCTION.count("不要调用") >= 2

    def test_contains_all_9_sections(self):
        for section in ["主要意图", "关键技术概念", "文件与代码", "错误与修复",
                        "问题解决", "所有用户消息", "待办任务", "当前工作", "下一步"]:
            assert section in COMPACT_INSTRUCTION

    def test_starts_with_no_tool_warning(self):
        assert COMPACT_INSTRUCTION.startswith("严禁")

    def test_ends_with_no_tool_warning(self):
        assert "不要调用任何工具" in COMPACT_INSTRUCTION.split("\n")[-1]

    def test_explicitly_excludes_internal_instruction_from_user_messages(self):
        assert "不属于用户的请求" in COMPACT_INSTRUCTION
        assert "不要收录本条系统总结指令" in COMPACT_INSTRUCTION


# --- Compact Boundary ---

class TestCompactBoundary:
    async def test_boundary_marker_present(self):
        c = Compactor(llm=_mock_llm(), threshold=100)
        msgs = _make_messages(15)
        result = await c.compact(msgs, mode="auto", pre_tokens=150000)
        assert "compact-boundary" in result[1]["content"]
        assert "auto" in result[1]["content"]
        assert "150000" in result[1]["content"]

    async def test_boundary_before_summary(self):
        c = Compactor(llm=_mock_llm(), threshold=100)
        msgs = _make_messages(15)
        result = await c.compact(msgs, mode="manual", pre_tokens=0)
        summary_msg = result[1]
        assert "compact-boundary" in summary_msg["content"]
        assert SUMMARY_MARKER in summary_msg["content"]
        idx_boundary = summary_msg["content"].index("compact-boundary")
        idx_summary = summary_msg["content"].index(SUMMARY_MARKER)
        assert idx_boundary < idx_summary

    async def test_boundary_contains_message_count(self):
        c = Compactor(llm=_mock_llm(), threshold=100)
        msgs = _make_messages(15)
        result = await c.compact(msgs, mode="auto", pre_tokens=100000)
        assert f"pre_messages={len(msgs)}" in result[1]["content"]

    async def test_boundary_contains_timestamp(self):
        c = Compactor(llm=_mock_llm(), threshold=100)
        msgs = _make_messages(15)
        result = await c.compact(msgs, mode="auto")
        assert "timestamp=" in result[1]["content"]

    async def test_exit_mode(self):
        c = Compactor(llm=_mock_llm(), threshold=100)
        msgs = _make_messages(15)
        result = await c.compact(msgs, mode="exit")
        assert "mode=exit" in result[1]["content"]


# ── 含图历史的 token 兜底估算 ────────────────────────────────────────

def test_estimate_tokens_counts_images():
    """兜底估算：文本按字符 // 2，每张图片加固定估值（message_text 只计 [图片] 会严重低估）。"""
    from loongcli.core.compact import _estimate_tokens, IMAGE_TOKEN_ESTIMATE
    from loongcli.core.messages import message_text

    msgs = [
        {"role": "user", "content": [
            {"type": "text", "text": "看这两张图"},
            {"type": "image_url", "image_url": {"url": "loongimg://a.png"}},
            {"type": "image_url", "image_url": {"url": "loongimg://b.png"}},
        ]},
        {"role": "assistant", "content": "好的"},
    ]
    text_est = sum(len(message_text(m)) for m in msgs) // 2
    assert _estimate_tokens(msgs) == text_est + 2 * IMAGE_TOKEN_ESTIMATE


# ── 空摘要守卫：prompt 禁令赌不得，空摘要绝不能替换全史 ──

@pytest.mark.asyncio
async def test_empty_summary_aborts_compact():
    """摘要为空/过短（模型硬发 tool_calls、截断）→ 放弃压缩抛异常，原历史由调用方保留。"""
    llm = _mock_llm(summary_text="<summary></summary>")
    compactor = Compactor(llm=llm, threshold=1)
    msgs = _make_messages(6)
    with pytest.raises(ValueError, match="过短"):
        await compactor.compact(msgs, mode="auto")


# --- 单个长回合：2026-11-19 p4-1 上下文 236K、57 次超阈值、0 次压缩 ---

def _long_single_turn(n_calls=50, result_size=2000, end_with_tool=True):
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "实施 P4：协调器与离线失败路径"}]
    for i in range(n_calls):
        msgs.append({"role": "assistant", "content": f"第 {i} 步", "tool_calls": [
            {"id": f"tc{i}", "type": "function", "function": {"name": "shell", "arguments": "{}"}}]})
        msgs.append({"role": "tool", "tool_call_id": f"tc{i}", "content": f"result-{i} " + "x" * result_size})
    if not end_with_tool:
        msgs.append({"role": "assistant", "content": "阶段总结"})
    return msgs


def _assert_valid_order(msgs):
    """API 合法性：每条 tool 都有前面的 assistant 发起；每个 tool_call 都有结果；没有连续同角色的 user/assistant。"""
    pending = set()
    prev_role = None
    for m in msgs:
        if m["role"] == "tool":
            assert m["tool_call_id"] in pending, f"孤儿 tool 消息 {m['tool_call_id']}"
            pending.discard(m["tool_call_id"])
        else:
            assert not pending, f"tool_call 没有结果：{pending}"
            if m["role"] in ("user", "assistant"):
                assert m["role"] != prev_role, f"连续两条 {m['role']}"
            pending = {tc["id"] for tc in m.get("tool_calls") or []}
        prev_role = m["role"]
    assert not pending


class TestLongSingleTurn:
    def test_should_compact_in_single_long_turn(self):
        c = Compactor(llm=_mock_llm(), threshold=100)
        assert c.should_compact(150000, _long_single_turn())

    async def test_compacts_mid_turn_with_valid_order(self):
        c = Compactor(llm=_mock_llm(), threshold=100)
        msgs = _long_single_turn()
        result = await c.compact(msgs)
        assert len(result) < len(msgs) // 4
        _assert_valid_order(result)

    async def test_pending_tool_results_kept_verbatim(self):
        """消息停在工具结果上（回合中途）：模型还没回应的那批原样保留，更早的换占位。"""
        result = await Compactor(llm=_mock_llm(), threshold=100).compact(_long_single_turn())
        tools = [m for m in result if m["role"] == "tool"]
        assert tools[-1]["content"].startswith("result-49 ")
        assert all(t["content"] == TOOL_RESULT_PLACEHOLDER for t in tools[:-1])

    async def test_responded_tool_results_all_placeholdered(self):
        """消息停在模型回复上：保留区的工具结果都已被回应过，全部换占位（与多轮对话行为一致）。"""
        result = await Compactor(llm=_mock_llm(), threshold=100).compact(_long_single_turn(end_with_tool=False))
        assert all(m["content"] == TOOL_RESULT_PLACEHOLDER for m in result if m["role"] == "tool")

    async def test_user_task_pinned_verbatim(self):
        result = await Compactor(llm=_mock_llm(), threshold=100).compact(_long_single_turn())
        assert any(m["role"] == "user" and m["content"] == "实施 P4：协调器与离线失败路径" for m in result)

    async def test_pin_skips_previous_compaction_artifacts(self):
        """第二次压缩时，钉住的是真正的任务消息，而不是上一次的摘要。"""
        c = Compactor(llm=_mock_llm(), threshold=100)
        once = await c.compact(_long_single_turn())
        more = once + _long_single_turn(30)[2:]          # 同一回合继续跑 30 次工具调用
        twice = await c.compact(more)
        _assert_valid_order(twice)
        pinned = [m for m in twice if m["role"] == "user" and m["content"] == "实施 P4：协调器与离线失败路径"]
        assert len(pinned) == 1

    async def test_kept_units_capped(self):
        from loongcli.core.compact import KEEP_RECENT_UNITS
        result = await Compactor(llm=_mock_llm(), threshold=100).compact(_long_single_turn())
        assert len([m for m in result if m.get("tool_calls")]) <= KEEP_RECENT_UNITS

    async def test_multi_turn_chat_still_keeps_last_three_turns(self):
        """多轮对话（每轮很小）：仍保留最近 3 个用户轮次，行为与原来一致。"""
        msgs = _make_messages(10)
        result = await Compactor(llm=_mock_llm(), threshold=100).compact(msgs)
        users = [m["content"] for m in result if m["role"] == "user" and "question" in str(m["content"])]
        assert users[-3:] == ["question 7", "question 8", "question 9"]
        assert "question 6" not in users


class TestThresholdFollowsModel:
    """压缩线按当前模型实时算：会话中换模型后跟着变（真机：换了模型压缩线还是原模型的）。"""

    def test_window_for_tracks_model_switch(self):
        from loongcli.core.compact import Compactor, SUMMARY_TOKEN_RESERVE
        llm = MagicMock()
        llm.model = "big"
        c = Compactor(llm=llm, window_for=lambda m: {"big": 1_000_000, "small": 128_000}[m])
        assert c.threshold == 1_000_000 - SUMMARY_TOKEN_RESERVE
        llm.model = "small"
        assert c.threshold == 128_000 - SUMMARY_TOKEN_RESERVE

    def test_fixed_threshold_when_configured(self):
        from loongcli.core.compact import Compactor
        c = Compactor(llm=MagicMock(), threshold=150_000)
        assert c.threshold == 150_000
        c.threshold = 90_000
        assert c.threshold == 90_000 and c.window_for is None

    def test_role_window_override_only_for_bound_model(self):
        from loongcli.core.provider import ModelRouter, RoleBinding, context_window
        router = ModelRouter(providers={}, roles={"main": RoleBinding(provider="p", model="mine", context_window=64_000)})
        assert router.context_window_for_model("mine") == 64_000
        assert router.context_window_for_model("deepseek-v4-pro") == context_window("deepseek-v4-pro")


@pytest.mark.asyncio
async def test_compact_recycles_excess_images_in_kept_region():
    """压缩重写历史时，顺手将保留区超 KEEP_RECENT_IMAGES（5 张）的旧图回收到低水位。"""
    from loongcli.core.messages import IMAGE_REF_PREFIX, KEEP_RECENT_IMAGES, count_images

    msgs = _make_messages(6)  # 6 轮，最后 3 轮进保留区
    # 在最后 3 轮的倒数第 3 轮放 4 张图、倒数第 2 轮放 3 张图、最后一轮放 1 张图（保留区共 8 张 > 5）
    img_idx = 0
    for m in msgs[-6:]:
        if m["role"] == "user":
            n = 4 if img_idx == 0 else (3 if img_idx == 1 else 1)
            m["content"] = [
                {"type": "text", "text": m["content"]},
                *({"type": "image_url", "image_url": {"url": f"{IMAGE_REF_PREFIX}{img_idx * 10 + k:016x}.png"}}
                  for k in range(n)),
            ]
            img_idx += 1

    result = await Compactor(llm=_mock_llm(), threshold=100).compact(msgs)
    assert count_images(result) == KEEP_RECENT_IMAGES


@pytest.mark.asyncio
async def test_compact_strips_plan_and_memory_reminders_from_pinned_user_and_summary_input():
    """规划期发起、获批后长回合中途压缩：回钉任务原文与传给 _summarize 的副本均剥离 <system-reminder> 与记忆尾注，
    防止压缩后状态穿越回只读规划模式，且不原地修改原始 messages。"""
    from loongcli.core.messages import MEMORY_REMINDER, PLAN_MODE_REMINDER, is_real_user

    captured_summary_inputs: list[list[dict]] = []

    async def capture_stream(**kwargs):
        captured_summary_inputs.append(kwargs["messages"])
        chunk = MagicMock()
        chunk.choices = [MagicMock()]
        chunk.choices[0].delta.content = (
            "<summary>用户要求重构认证模块并补齐单测；规划阶段已完成代码调研、方案确认并获批退出规划模式，"
            "当前正在执行第 3 步代码修改与回归验证，尚未出现任何错误或阻塞项。</summary>"
        )
        chunk.choices[0].delta.tool_calls = None
        chunk.choices[0].finish_reason = "stop"
        chunk.usage = None
        yield chunk

    llm = MagicMock()
    llm.model = "deepseek-flash"
    llm.chat_stream = capture_stream

    raw_task = "帮我重构 auth 模块并补齐单测"
    first_user_with_reminders = raw_task + MEMORY_REMINDER + PLAN_MODE_REMINDER
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": first_user_with_reminders}]
    for i in range(15):
        msgs.append({
            "role": "assistant",
            "content": f"步骤 {i}",
            "tool_calls": [{"id": f"tc{i}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
        })
        msgs.append({"role": "tool", "tool_call_id": f"tc{i}", "content": f"res-{i}"})

    result = await Compactor(llm=llm, threshold=100).compact(msgs)
    _assert_valid_order(result)

    # 1. 原 messages[1] 未被原地篡改（归档保真）
    assert PLAN_MODE_REMINDER in msgs[1]["content"]

    # 2. 压缩后顶部回钉的真实用户消息已彻底剥离规划只读提醒与记忆尾注
    pinned_users = [m for m in result if is_real_user(m)]
    assert len(pinned_users) == 1
    assert pinned_users[0]["content"] == raw_task
    assert "<system-reminder>" not in pinned_users[0]["content"]

    # 3. 喂给摘要模型的历史副本中，真实用户消息同样不带瞬态提醒
    assert captured_summary_inputs
    sent_user = next(m for m in captured_summary_inputs[0] if m.get("role") == "user" and raw_task in str(m.get("content")))
    assert sent_user["content"] == raw_task
    assert "<system-reminder>" not in sent_user["content"]


def test_fix_role_alternation_preserves_and_merges_reasoning():
    """第 4 项：相邻 assistant 合并时保留/拼接 _reasoning，且真实回复合并 ACK 后不继承 _origin。"""
    from loongcli.core.compact import _fix_role_alternation
    from loongcli.core.messages import injected

    prefix = [
        {"role": "system", "content": "sys"},
        injected("assistant", "好的，已了解。", "compact"),
    ]
    kept = [
        {"role": "assistant", "content": "正文一", "_reasoning": "思考一"},
        {"role": "assistant", "content": "正文二", "_reasoning": "思考二"},
    ]
    merged = _fix_role_alternation(prefix, kept)
    asst = merged[-1]
    assert asst["role"] == "assistant"
    assert asst["_reasoning"] == "思考一\n\n思考二"
    assert "_origin" not in asst


# ── 2026-12-28 跨层审计批次 2：_estimate_tokens 计入 tool_calls 参数 & <=20 轮重度工具会话按 token 预算裁剪 ──


def test_estimate_tokens_counts_large_tool_call_arguments():
    from loongcli.core.compact import _estimate_tokens

    big_arg = '{"path": "out.py", "content": "' + ("a" * 200_000) + '"}'
    msgs = [
        {"role": "user", "content": "写大文件"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "tc1", "type": "function", "function": {"name": "write_file", "arguments": big_arg}}],
        },
    ]
    est = _estimate_tokens(msgs)
    assert est >= 100_000, f"200KB tool_calls 参数不应被估为 0 token，实际 {est}"


@pytest.mark.asyncio
async def test_summarize_snips_by_token_budget_for_single_long_turn_under_20_turns():
    """<= 20 轮（甚至单轮多步重度工具调用）超出模型窗口预算时，_summarize 必须按段裁剪至 budget 以下，而非 0 裁剪超窗 400。"""
    from loongcli.core.compact import _estimate_tokens, model_context_window, SUMMARY_TOKEN_RESERVE

    captured: list[list[dict]] = []

    async def capture_stream(**kwargs):
        captured.append(kwargs["messages"])
        chunk = MagicMock()
        chunk.choices = [MagicMock()]
        chunk.choices[0].delta.content = (
            "<summary>单轮重度工具调用会话已按 token 预算裁剪远古工具段并成功生成完整摘要，避免摘要请求超窗触发 400 熔断。</summary>"
        )
        chunk.choices[0].delta.tool_calls = None
        chunk.choices[0].finish_reason = "stop"
        chunk.usage = None
        yield chunk

    llm = MagicMock()
    llm.model = "gpt-4o"  # 128K context window -> budget = 115,000 tokens
    llm.chat_stream = capture_stream
    compactor = Compactor(llm=llm, threshold=50_000)

    # 仅 2 个用户轮次（远小于旧硬阈值 20 轮），但包含 12 段各 40KB 的 write_file tool_calls（合计 ~240K tokens > 115K budget）
    msgs: list[dict] = [{"role": "system", "content": "sys"}, {"role": "user", "content": "批量生成模块"}]
    for i in range(12):
        big_args = '{"path": "m.py", "content": "' + ("x" * 40_000) + '"}'
        msgs.append({
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": f"tc_{i}", "type": "function", "function": {"name": "write_file", "arguments": big_args}}],
        })
        msgs.append({"role": "tool", "tool_call_id": f"tc_{i}", "content": "成功写入 m.py"})
    msgs.append({"role": "user", "content": "继续收尾"})
    msgs.append({"role": "assistant", "content": "好的"})

    budget = model_context_window("gpt-4o") - SUMMARY_TOKEN_RESERVE
    assert _estimate_tokens(msgs) > budget

    await compactor.compact(msgs, pre_tokens=0)
    assert captured
    sent_to_summary = captured[0]
    assert len(sent_to_summary) < len(msgs) + 1
    assert _estimate_tokens(sent_to_summary) <= budget + 500
    assert any("[snip]" in str(m.get("content", "")) for m in sent_to_summary)


def test_extract_summary_anchors_outer_envelope_when_body_mentions_tags():
    """狗粮自举对话讨论 <summary> / </summary> 标签时，必须锚定最外层首尾标签，不得被正文或 <analysis> 内的示例提前截断。"""
    raw = (
        "<analysis>梳理本轮修复：刚才在 compact.py 里讨论过 <summary>草稿示例</summary> 的边界。</analysis>\n"
        "<summary>1. 主要意图：修复 _extract_summary 在正文引用 </summary> 标签时提前截断的缺陷。\n"
        "2. 当前工作：已完成回归测试。</summary>"
    )
    extracted = _extract_summary(raw)
    assert "正文引用 </summary> 标签时提前截断" in extracted
    assert "2. 当前工作：已完成回归测试。" in extracted
    assert "草稿示例" not in extracted


@pytest.mark.asyncio
async def test_summarize_appends_truncation_notice_when_finish_reason_is_length():
    """当压缩摘要因 finish_reason='length' 被截断但已超 50 字符阈值时，末尾显式追加截断核对提醒。"""
    from loongcli.core.compact import SUMMARY_TRUNCATED_NOTICE

    llm = MagicMock()
    llm.model = "deepseek-flash"
    chunk = MagicMock()
    chunk.choices = [MagicMock()]
    chunk.choices[0].delta.content = (
        "<summary>1. 主要意图：重构显示宽度模块并补充命令行选项，目前已完成前三步文件抽离与部分测试验证，后续步骤未写完"
    )
    chunk.choices[0].delta.tool_calls = None
    chunk.choices[0].finish_reason = "length"
    chunk.usage = None

    async def mock_stream(**kwargs):
        yield chunk

    llm.chat_stream = mock_stream
    compactor = Compactor(llm=llm, threshold=100)
    result = await compactor.compact(_make_messages(15))
    assert SUMMARY_TRUNCATED_NOTICE in result[1]["content"]
