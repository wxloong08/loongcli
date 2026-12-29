"""运行时注入的消息与计数 / 护栏分离（todo 46）：来源标记、发请求前剥离、真实用户判断、各处计数与修掉的 bug。"""
from __future__ import annotations

import json
from datetime import date, datetime, timezone
from unittest.mock import AsyncMock

import pytest

from loongcli.core.attachments import ATTACHMENT_ACK, ATTACHMENT_MARKER
from loongcli.core.compact import BOUNDARY_TEMPLATE, SNIP_MARKER, SUMMARY_ACK, SUMMARY_MARKER, snip
from loongcli.core.llm import LLMClient
from loongcli.core.messages import (
    MEMORY_REMINDER, ORIGIN_KEY, injected, is_injected, is_real_user, strip_internal_keys,
)
from loongcli.core.resume_gap import (
    DATE_ROLLOVER_ACK, DATE_ROLLOVER_MARKER, RESUME_GAP_ACK, RESUME_GAP_MARKER,
    date_rollover_messages, resume_gap_messages,
)
from loongcli.core.task import TaskManager
from loongcli.core.verify_loop import build_verify_prompt
from loongcli.memory.conversation import ConversationStore
from tests.core.test_agent import _make_text_chunks, _make_tool_call_chunks
from tests.core.test_dogfood_fixes import _agent, _scripted_llm


def _u(text, **kw):
    return {"role": "user", "content": text, **kw}


def _a(text, **kw):
    return {"role": "assistant", "content": text, **kw}


# ── 共享判断 ───────────────────────────────────────────────

def test_tagged_message_is_injected_whatever_its_text():
    assert is_injected(_u("随便什么话", _origin="plan"))
    assert not is_real_user(_u("随便什么话", _origin="plan"))
    assert is_real_user(_u("帮我修个 bug"))


def test_injected_helper_builds_tagged_message():
    assert injected("user", "x", "verify") == {"role": "user", "content": "x", ORIGIN_KEY: "verify"}


@pytest.mark.parametrize("msg", [
    # 旧会话没有标记：前缀 / 固定应答兜底。这些字面量必须和产生它们的常量一致——改了常量这里就会失败
    _u(BOUNDARY_TEMPLATE.format(mode="auto", pre_tokens=1, pre_messages=1, timestamp="t") + "\n" + SUMMARY_MARKER),
    _u(f"{SUMMARY_MARKER}\n摘要"),
    _u(f"{ATTACHMENT_MARKER}\n\n附件"),
    _u(SNIP_MARKER.format(count=3, kept=20)),
    _u(f"{RESUME_GAP_MARKER} 上次活动 …"),
    _u(f"{DATE_ROLLOVER_MARKER} 现在是 …"),
    _u("[用户中断了本回合]"),
    _u(TaskManager.format_notification(None, {"task_id": "t1", "result": "ok"})),
    _u(build_verify_prompt(["a.py"], "pytest")),
    _u([{"type": "text", "text": "[工具 read_file 返回的图片：a.png]"}, {"type": "image_url", "image_url": {"url": "x"}}]),
    _a(SUMMARY_ACK), _a(ATTACHMENT_ACK), _a("好的，已了解。"), _a("好的，已停止。"), _a(RESUME_GAP_ACK), _a(DATE_ROLLOVER_ACK),
])
def test_legacy_fallback_matches_real_constants(msg):
    assert is_injected(msg)
    assert not is_real_user(msg)


@pytest.mark.parametrize("msg", [_u("给 loongcli 加一个 /status 命令"), _a("好的，我来看看。"),
                                 {"role": "tool", "tool_call_id": "1", "content": "x"}, _u(None)])
def test_ordinary_messages_are_not_injected(msg):
    assert not is_injected(msg)


def test_every_marker_producer_tags_its_messages():
    for m in resume_gap_messages("2020-01-01T00:00:00+00:00"):
        assert m[ORIGIN_KEY] == "time"
    for m in date_rollover_messages(date(2020, 1, 1), datetime(2020, 1, 2, 9, 0)):
        assert m[ORIGIN_KEY] == "time"
    msgs = [_u("t0")] + [m for i in range(25) for m in (_u(f"q{i}"), _a(f"a{i}"))]
    snipped, _ = snip(msgs, threshold=20)
    assert snipped[0][ORIGIN_KEY] == "compact" and snipped[1][ORIGIN_KEY] == "compact"


# ── 发请求前剥离 ─────────────────────────────────────────────

def test_strip_internal_keys_copies_instead_of_mutating():
    original = [_u("hi"), _u("提醒", _origin="verify", _other="x")]
    out = strip_internal_keys(original)
    assert out[1] == {"role": "user", "content": "提醒"}
    assert original[1][ORIGIN_KEY] == "verify" and original[1]["_other"] == "x"   # 原消息不动
    assert out[0] is original[0]                                                    # 没有内部键的不复制


@pytest.mark.asyncio
@pytest.mark.parametrize("base_url", [
    "https://api.deepseek.com",                                   # DeepSeek
    "https://generativelanguage.googleapis.com/v1beta/openai/",   # Gemini
    "https://api.openai.com/v1",                                  # OpenAI
    "https://api.anthropic.com/v1",                               # Anthropic（OpenAI 兼容）
])
async def test_wire_payload_never_carries_internal_keys(base_url):
    client = LLMClient(api_key="k", base_url=base_url, thinking=True, reasoning_effort="high")

    async def empty():
        return
        yield

    client.client = AsyncMock()
    client.client.chat.completions.create = AsyncMock(return_value=empty())
    messages = [{"role": "system", "content": "sys"}, _u("问题"), _a("好的", _origin="compact"),
                _u("提醒", _origin="verify"), {"role": "tool", "tool_call_id": "c", "content": "x", "_origin": "abort"}]
    [c async for c in client.chat_stream(messages=messages)]

    sent = client.client.chat.completions.create.call_args[1]["messages"]
    assert not [k for m in sent for k in m if k.startswith("_")]
    assert json.loads(json.dumps(sent))                                 # 能原样序列化
    assert messages[2][ORIGIN_KEY] == "compact"                         # 会话里存的那份还带着标记


# ── 计数与标题 ─────────────────────────────────────────────

def test_turn_count_and_title_use_real_user_messages(tmp_path):
    store = ConversationStore(base_dir=tmp_path)
    store.save([
        {"role": "system", "content": "sys"},
        _u(f"{RESUME_GAP_MARKER} 上次活动 …", _origin="time"), _a(RESUME_GAP_ACK, _origin="time"),
        _u("修一下解析器" + MEMORY_REMINDER), _a("好"),
        _u(build_verify_prompt(["a.py"], None), _origin="verify"), _a("跑过了"),
        _u("子代理的消息", _origin="notify"),
    ])
    assert store.meta["turn_count"] == 1
    assert store.meta["title"] == "修一下解析器"


# ── agent：来源标记、记忆提醒、最后一次迭代的验证提醒 ───────────────

@pytest.mark.asyncio
async def test_harness_input_is_tagged_and_gets_no_memory_reminder():
    agent = _agent(_scripted_llm([_make_text_chunks(["好"])]))
    agent.memory_reminder = True
    [e async for e in agent.run_stream("继续执行。", origin="plan")]
    msg = next(m for m in agent.messages if m["role"] == "user")
    assert msg[ORIGIN_KEY] == "plan" and msg["content"] == "继续执行。"


@pytest.mark.asyncio
async def test_real_user_input_keeps_memory_reminder_and_no_tag():
    agent = _agent(_scripted_llm([_make_text_chunks(["好"])]))
    agent.memory_reminder = True
    [e async for e in agent.run_stream("帮我看看")]
    msg = next(m for m in agent.messages if m["role"] == "user")
    assert ORIGIN_KEY not in msg and msg["content"].endswith(MEMORY_REMINDER)


@pytest.mark.asyncio
async def test_verify_nudge_on_last_iteration_does_not_fake_an_iteration_limit():
    """验证提醒恰好落在最后一次迭代：原先提醒后 continue 跳出循环，正常答完的回合被报成「已达到迭代上限」。"""
    from tests.core.test_dogfood_fixes import Tool

    holder = {}

    class EditTool(Tool):
        name = "fake_edit"
        description = "pretend to edit"
        parameters = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}

        async def execute(self, path: str) -> str:
            holder["agent"]._files_modified_this_turn.append(path)
            return "edited"

    script = [_make_tool_call_chunks("c1", "fake_edit", {"path": "a.py"}), _make_text_chunks(["改完了"])]
    agent = _agent(_scripted_llm(script), [EditTool()], max_iterations=2)
    agent.verify_loop = True
    holder["agent"] = agent
    events = [e async for e in agent.run_stream("改一下")]
    done = [e for e in events if type(e).__name__ == "AgentDone"][-1]
    assert done.content == "改完了"
    assert agent.run_hit_limit is False
    assert not any(is_injected(m) and m.get(ORIGIN_KEY) == "verify" for m in agent.messages)


@pytest.mark.asyncio
async def test_verify_nudge_still_fires_when_iterations_remain():
    from tests.core.test_dogfood_fixes import Tool

    holder = {}

    class EditTool(Tool):
        name = "fake_edit"
        description = "pretend to edit"
        parameters = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}

        async def execute(self, path: str) -> str:
            holder["agent"]._files_modified_this_turn.append(path)
            return "edited"

    script = [_make_tool_call_chunks("c1", "fake_edit", {"path": "a.py"}),
              _make_text_chunks(["改完了"]), _make_text_chunks(["验证过了"])]
    agent = _agent(_scripted_llm(script), [EditTool()], max_iterations=5)
    agent.verify_loop = True
    holder["agent"] = agent
    [e async for e in agent.run_stream("改一下")]
    nudges = [m for m in agent.messages if m.get(ORIGIN_KEY) == "verify"]
    assert len(nudges) == 1 and nudges[0]["content"].startswith("## 验证")


def test_review_goal_skips_injected_messages():
    agent = _agent(_scripted_llm([_make_text_chunks(["x"])]))
    agent.messages = [
        {"role": "system", "content": "sys"},
        _u("[compact-boundary] mode=auto\n[对话历史摘要]\n摘要正文", _origin="compact"),
        _a(SUMMARY_ACK, _origin="compact"),
        _u("把宽度计算抽出去" + MEMORY_REMINDER),
    ]
    goal, _ = agent._review_context()
    assert goal == "把宽度计算抽出去"


# ── 压缩：钉任务原文的两个洞、「最近 3 轮」名额 ────────────────────

def _call(i):
    return [{"role": "assistant", "content": None,
             "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": f"c{i}", "content": f"result-{i}"}]


def _turn_with_tool_image(calls_after_image: int) -> list[dict]:
    """一个回合：任务 → 读图（注入的图片 user 消息）→ 再连续若干次工具调用（agy 评审里的反例）。"""
    msgs = [{"role": "system", "content": "sys"}, _u("重构 X 模块并补测试")] + _call(0)
    msgs.append(injected("user", [{"type": "text", "text": "[工具 read_file 返回的图片：ui.png]"},
                                  {"type": "image_url", "image_url": {"url": "loongimg://x"}}], "image"))
    for i in range(1, calls_after_image + 1):
        msgs += _call(i)
    return msgs


@pytest.mark.asyncio
@pytest.mark.parametrize("calls_after_image", [
    8,    # 洞 1：保留区正好从图片消息开始，原先「保留区以 user 开头」就不钉
    9,    # 洞 2：保留区从模型回复开始，原先回退查找先碰到图片消息、把它当成任务钉上
])
async def test_compaction_pins_the_real_task_not_an_injected_message(calls_after_image):
    from loongcli.core.compact import Compactor
    from tests.core.test_compact import _assert_valid_order, _mock_llm
    result = await Compactor(llm=_mock_llm(), threshold=100).compact(_turn_with_tool_image(calls_after_image))
    _assert_valid_order(result)
    from loongcli.core.messages import message_text
    real = [message_text(m) for m in result if is_real_user(m)]
    # 任务原文原样在最前。洞 1 里钉回去的任务紧挨着那条图片消息，两条相邻 user 会被合并成一条（API 要求角色交替），
    # 合并后按真实用户算——任务原文仍是开头，图片也没丢
    assert len(real) == 1 and real[0].startswith("重构 X 模块并补测试")
    assert not any(is_injected(m) and message_text(m).startswith("重构 X") for m in result)


@pytest.mark.asyncio
async def test_injected_messages_do_not_take_recent_turn_slots():
    """每轮都带一条验证提醒：原先提醒也算「用户轮次」，最近 3 轮实际只保住 1–2 个真实问题。"""
    from loongcli.core.compact import Compactor
    from tests.core.test_compact import _mock_llm
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(8):
        msgs += [_u(f"question {i}"), _a(f"answer {i}"),
                 injected("user", build_verify_prompt(["a.py"], None), "verify"), _a(f"verified {i}")]
    result = await Compactor(llm=_mock_llm(), threshold=100).compact(msgs)
    kept = [m["content"] for m in result if is_real_user(m)]
    assert kept[-3:] == ["question 5", "question 6", "question 7"]


def test_merging_with_a_real_user_message_drops_the_tag():
    from loongcli.core.compact import _fix_role_alternation
    out = _fix_role_alternation([], [_u("提醒", _origin="verify"), _u("我补充一句")])
    assert len(out) == 1 and ORIGIN_KEY not in out[0] and is_real_user(out[0])


# ── TUI：会话预览、输入历史回填 ──────────────────────────────────

def test_session_picker_preview_lists_real_user_text_only():
    from unittest.mock import MagicMock
    from loongcli.tui.session_picker import SessionPicker
    conv = MagicMock()
    conv.load.return_value = {"messages": [
        _u(f"{RESUME_GAP_MARKER} 上次活动 …", _origin="time"),
        _u([{"type": "text", "text": "看看这张图"}, {"type": "image_url", "image_url": {"url": "x"}}]),
        _u("第二个问题" + MEMORY_REMINDER),
    ]}
    lines = SessionPicker(MagicMock(), conv)._load_preview("s1")
    assert lines[0].startswith("● 看看这张图") and "image_url" not in lines[0]   # 原先打印出列表原文
    assert lines[1] == "● 第二个问题"
    assert len(lines) == 2


def test_input_history_backfill_skips_injected_and_strips_reminder(tmp_path, monkeypatch):
    from pathlib import Path
    from loongcli.memory.conversation import input_history_path
    from loongcli.tui.app import TUI
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    proj = tmp_path / "proj"
    proj.mkdir()
    monkeypatch.chdir(proj)
    store = ConversationStore()
    store.save([_u("真实的问题" + MEMORY_REMINDER), _a("好"),
                _u("子代理来信", _origin="notify"), _u(f"{DATE_ROLLOVER_MARKER} 现在是 …", _origin="time")])
    TUI()._backfill_input_history(store)
    text = input_history_path().read_text(encoding="utf-8")
    assert "真实的问题" in text
    assert "对照系统提示里的记忆索引" not in text and "子代理来信" not in text and "日期变更" not in text


# ── /plan：批准后工具调用计数重新开始；中断标记带来源 ──────────────────

@pytest.mark.asyncio
async def test_plan_approval_resets_tool_call_budget():
    from loongcli.core.events import PlanApproval
    from loongcli.tools.base import Tool, ToolRegistry
    from loongcli.core.agent import AgentLoop
    from loongcli.security.permissions import PermissionChecker
    from tests.core.test_agent import EchoTool

    class FakeExitPlan(Tool):
        name = "exit_plan_mode"
        description = "submit plan"
        parameters = {"type": "object", "properties": {}}

        async def execute(self) -> str:
            return '{"__plan_approval__": true, "plan_id": "p1", "plan_summary": "步骤1"}'

    script = [_make_tool_call_chunks("c1", "exit_plan_mode", {}),
              _make_tool_call_chunks("c2", "echo", {"text": "执行第一步"}),
              _make_text_chunks(["做完了"])]
    registry = ToolRegistry()
    registry.register(FakeExitPlan())
    registry.register(EchoTool())
    agent = AgentLoop(llm=_scripted_llm(script), tool_registry=registry, permission_checker=PermissionChecker())
    agent.enter_plan_mode()
    async for e in agent.run_stream("做个计划"):
        if isinstance(e, PlanApproval):
            e.future.set_result("approve")
    assert agent.turn_tool_calls == 1        # 批准之后只算执行阶段的那一次；原先连 exit_plan_mode 一起算是 2


def test_abort_turn_tags_its_markers():
    agent = _agent(_scripted_llm([_make_text_chunks(["x"])]))
    agent.messages = [{"role": "system", "content": "sys"}, _u("跑个命令"),
                      {"role": "assistant", "content": None,
                       "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "shell", "arguments": "{}"}}]}]
    agent.abort_turn()
    assert agent.messages[-3]["role"] == "tool" and agent.messages[-3][ORIGIN_KEY] == "abort"
    assert agent.messages[-2] == {"role": "user", "content": "[用户中断了本回合]", ORIGIN_KEY: "abort"}
    assert agent.messages[-1] == {"role": "assistant", "content": "好的，已停止。", ORIGIN_KEY: "abort"}
