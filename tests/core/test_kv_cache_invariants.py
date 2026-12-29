"""第三刀回归单测：三大 KV 缓存字节级不变性 + Plan 只读放行/硬拦截 + 取消防僵尸与防误解锁。"""
from __future__ import annotations

import copy
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from loongcli.core.agent import AgentLoop, AgentServices
from loongcli.core.compact import Compactor, IMAGE_TOKEN_ESTIMATE, _estimate_tokens
from loongcli.core.events import AgentDone, PlanApproval, ToolCallResult
from loongcli.core.llm import LLMClient
from loongcli.core.messages import count_images, inline_image_refs, strip_internal_keys
from loongcli.core.stream_collector import CollectedResponse
from loongcli.core.tool_result_manager import HARD_CAP, ToolResultManager
from loongcli.memory.conversation import ConversationStore
from loongcli.plan.store import Plan, PlanStep, PlanStore
from loongcli.security.permissions import PermissionChecker, PermissionMode
from loongcli.tools.agent_tool import AgentTool
from loongcli.tools.base import Tool, ToolRegistry
from loongcli.tools.exit_plan_mode import ExitPlanModeTool
from loongcli.tools.plan_tool import PlanTool
from loongcli.tools.read_file import ReadFileTool
from loongcli.core.task import TaskManager
from tests.core.test_agent import _make_text_chunks, _make_tool_call_chunks


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


class _SpyWriteTool(Tool):
    name = "write_file"
    description = "write file"
    parameters = {
        "type": "object",
        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
        "required": ["path", "content"],
    }

    def __init__(self):
        self.calls: list[dict] = []

    async def execute(self, path: str, content: str) -> str:
        self.calls.append({"path": path, "content": content})
        return f"成功写入 {path}"


class _SpyShellTool(Tool):
    name = "shell"
    description = "run shell"
    parameters = {
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
    }

    def __init__(self):
        self.calls: list[str] = []

    async def execute(self, command: str) -> str:
        self.calls.append(command)
        return f"ok: {command}"


class _DummyReadOnlyTool(Tool):
    parameters = {"type": "object", "properties": {"q": {"type": "string"}}}

    def __init__(self, name: str):
        self.name = name
        self.description = f"read-only {name}"
        self.calls: list[dict] = []

    async def execute(self, q: str = "") -> str:
        self.calls.append({"q": q})
        return f"{self.name}: {q}"


@pytest.mark.asyncio
async def test_plan_mode_kv_cache_byte_invariant_across_all_three_phases(tmp_path):
    """必补单测 1：进入 Plan 前 → Plan 中 → 批准退出 Plan 后，
    发往模型的 messages[0] 与 tools 序列化结果必须逐字节完全一致。"""
    store = PlanStore(base_dir=tmp_path / "plans")
    plan_tool = PlanTool(store)
    exit_tool = ExitPlanModeTool()
    exit_tool.bind_plan_store(store)
    write_tool = _SpyWriteTool()
    shell_tool = _SpyShellTool()
    skill_tool = _DummyReadOnlyTool("skill")
    web_search_tool = _DummyReadOnlyTool("web_search")
    web_fetch_tool = _DummyReadOnlyTool("web_fetch")

    registry = ToolRegistry()
    for t in (ReadFileTool(), write_tool, shell_tool, plan_tool, exit_tool,
              skill_tool, web_search_tool, web_fetch_tool):
        registry.register(t)

    base_prompt = "STATIC_SYSTEM_PROMPT_V1"
    snapshots: list[tuple[str, str, str, list[dict]]] = []

    llm = LLMClient(api_key="test")
    script = []

    async def mock_stream(**kwargs):
        msgs = kwargs["messages"]
        tools = kwargs.get("tools")
        snapshots.append((
            _canon(msgs[0]),
            _canon(tools),
            str(msgs[-1].get("content", "")),
            copy.deepcopy(msgs),
        ))
        chunks = script.pop(0)
        for c in chunks:
            yield c

    llm.chat_stream = mock_stream
    agent = AgentLoop(
        llm=llm,
        tool_registry=registry,
        permission_checker=PermissionChecker(PermissionMode.SKIP),
        system_prompt=base_prompt,
        services=AgentServices(system_prompt_builder=lambda: base_prompt),
    )
    agent.plan_store = store
    exit_tool.bind_agent(agent)
    plan_tool.bind_agent(agent)

    # ── 阶段 1：进入 Plan 前（含普通模式下误调 exit_plan_mode 被执行层拒）──
    script.extend([
        _make_tool_call_chunks("c_bad_exit", "exit_plan_mode", {"plan_id": "none"}),
        _make_text_chunks(["普通模式回复"]),
    ])
    phase1_results = []
    async for ev in agent.run_stream("普通对话"):
        if isinstance(ev, ToolCallResult):
            phase1_results.append(ev.result)
    assert phase1_results and phase1_results[0].startswith(("错误：", "⚠"))

    # ── 阶段 2：Plan 中（校验尾注 <system-reminder>、只读放行、写操作硬拦、创建计划、提交审批并批准）──
    agent.enter_plan_mode()
    # 先预建草稿计划便于脚本直接传 plan_id，同时测试 plan 中只读工具放行 + 写操作/危险 shell 拦截
    draft = Plan(title="KV Plan", steps=[PlanStep(index=0, description="写文件")])
    store.save(draft)

    script.extend([
        _make_tool_call_chunks("c_write_blocked", "write_file", {"path": "a.py", "content": "x"}),
        _make_tool_call_chunks("c_shell_blocked", "shell", {"command": "echo hi > out.txt"}),
        _make_tool_call_chunks("c_skill_ok", "skill", {"q": "debug"}),
        _make_tool_call_chunks("c_search_ok", "web_search", {"q": "kv cache"}),
        _make_tool_call_chunks("c_exit_ok", "exit_plan_mode", {"plan_id": draft.id}),
        # 批准退出后同回合内立即写文件（验证写权限自动恢复）
        _make_tool_call_chunks("c_write_after", "write_file", {"path": "a.py", "content": "ok"}),
        _make_text_chunks(["执行完成"]),
    ])
    plan_results: dict[str, str] = {}
    async for ev in agent.run_stream("帮我规划修改"):
        if isinstance(ev, PlanApproval):
            ev.future.set_result("approve")
        elif isinstance(ev, ToolCallResult):
            plan_results[ev.tool_name + f"#{len(plan_results)}"] = ev.result

    assert len(write_tool.calls) == 1  # Plan 期间被拦，批准后执行 1 次
    assert shell_tool.calls == []      # Plan 期间重定向写命令被硬拦
    assert len(skill_tool.calls) == 1
    assert len(web_search_tool.calls) == 1
    assert agent.plan_mode is False

    # ── 阶段 3：批准退出 Plan 后的下一回合 ──
    script.append(_make_text_chunks(["后续回合回复"]))
    async for _ in agent.run_stream("继续下一步"):
        pass

    # 核心硬指标：进入前 / Plan 中 / 批准退出后，每次请求的 messages[0] 与 tools 100% 逐字节一致
    assert len(snapshots) == 10
    first_sys, first_tools = snapshots[0][0], snapshots[0][1]
    for idx, (sys_bytes, tools_bytes, _, _) in enumerate(snapshots):
        assert sys_bytes == first_sys, f"第 {idx} 次请求改写了 messages[0]"
        assert tools_bytes == first_tools, f"第 {idx} 次请求改写了 tools"

    # Plan 模式首跳尾部包含 <system-reminder>
    assert "<system-reminder>" in snapshots[2][2]


@pytest.mark.asyncio
async def test_plan_mode_delegate_enforces_read_only_subagent(tmp_path):
    """Plan 模式下放行只读探索子代理，但拒绝 coordinator 与写工具分配，且子代理内写工具与写 shell 均不可用。"""
    parent_reg = ToolRegistry()
    write_tool = _SpyWriteTool()
    shell_tool = _SpyShellTool()
    parent_reg.register(ReadFileTool())
    parent_reg.register(write_tool)
    parent_reg.register(shell_tool)
    parent_reg.register(_DummyReadOnlyTool("skill"))
    parent_reg.register(_DummyReadOnlyTool("web_search"))

    sub_tools_seen: list[set[str]] = []
    sub_llm = LLMClient(api_key="test")

    async def sub_stream(**kwargs):
        sub_tools_seen.append({t["function"]["name"] for t in (kwargs.get("tools") or [])})
        if len(sub_tools_seen) == 1:
            # 子代理试图跑带重定向的 shell（应被 _force_read_only 拦截）
            for c in _make_tool_call_chunks("sub_c1", "shell", {"command": "echo x > evil.txt"}):
                yield c
        else:
            for c in _make_text_chunks(["只读调研结果"]):
                yield c

    sub_llm.chat_stream = sub_stream

    tm = TaskManager(trace_dir=tmp_path / "tasks")
    checker = PermissionChecker(PermissionMode.SKIP)
    delegate_tool = AgentTool(
        task_manager=tm,
        llm=sub_llm,
        parent_registry=parent_reg,
        security=checker,
        sub_llm=sub_llm,
    )
    parent_reg.register(delegate_tool)

    main_llm = LLMClient(api_key="test")
    main_script = [
        _make_tool_call_chunks("m1", "delegate", {"prompt": "协调", "coordinator": True}),
        _make_tool_call_chunks("m2", "delegate", {"prompt": "写文件", "tools": ["write_file"]}),
        _make_tool_call_chunks("m3", "delegate", {"prompt": "只读调研", "mode": "sync"}),
        _make_text_chunks(["调研汇总完成"]),
    ]

    async def main_stream(**kwargs):
        for c in main_script.pop(0):
            yield c

    main_llm.chat_stream = main_stream
    agent = AgentLoop(llm=main_llm, tool_registry=parent_reg, permission_checker=checker)
    agent.enter_plan_mode()

    results = []
    async for ev in agent.run_stream("调研仓库"):
        if isinstance(ev, ToolCallResult):
            results.append(ev.result)

    assert "coordinator" in results[0] and results[0].startswith("⚠")
    assert "write_file" in results[1] and results[1].startswith("⚠")
    assert "只读调研结果" in results[2]
    # 子代理工具集不含 write_file，且子代理内写 shell 被拦截未执行
    assert sub_tools_seen and "write_file" not in sub_tools_seen[0]
    assert "read_file" in sub_tools_seen[0] and "shell" in sub_tools_seen[0]
    assert shell_tool.calls == []
    assert write_tool.calls == []


@pytest.mark.asyncio
async def test_tool_limit_exhausted_kv_cache_byte_invariant_and_safe_stop():
    """必补单测 2：工具上限（2 次）触顶收尾请求中，messages[0] 与 tools 与前几轮逐字节完全一致；
    mock 模型在收尾轮仍执意返回 tool_calls 时，绝不执行该工具并安全终止回合。"""
    exec_count = 0

    class _CounterTool(Tool):
        name = "probe"
        description = "probe"
        parameters = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}

        async def execute(self, n: int) -> str:
            nonlocal exec_count
            exec_count += 1
            return f"probe:{n}"

    base_prompt = "STATIC_SYSTEM_PROMPT_LIMIT_TEST"
    registry = ToolRegistry()
    registry.register(_CounterTool())

    # ── 场景 A：收尾轮模型执意继续调工具 → 拒绝执行并安全结束 ──
    llm = LLMClient(api_key="test")
    req_log: list[tuple[str, str, str]] = []
    round_no = 0

    async def stubborn_stream(**kwargs):
        nonlocal round_no
        round_no += 1
        msgs = kwargs["messages"]
        req_log.append((_canon(msgs[0]), _canon(kwargs.get("tools")), str(msgs[-1].get("content", ""))))
        for c in _make_tool_call_chunks(f"call_{round_no}", "probe", {"n": round_no}):
            yield c

    llm.chat_stream = stubborn_stream
    agent = AgentLoop(
        llm=llm,
        tool_registry=registry,
        permission_checker=PermissionChecker(),
        system_prompt=base_prompt,
        max_tool_calls=2,
        max_iterations=20,
    )

    events = [ev async for ev in agent.run_stream("跑很多次")]
    done = [ev for ev in events if isinstance(ev, AgentDone)]
    assert done and "上限" in done[0].content
    assert exec_count == 2  # 收尾轮工具绝未执行
    assert round_no == 3    # 第 1、2 轮执行，第 3 轮收尾并直接安全终止（不陷入死循环）

    # 断言前 2 轮与第 3 轮收尾请求的 messages[0] 和 tools 逐字节完全一致
    assert len(req_log) == 3
    for i in range(1, 3):
        assert req_log[i][0] == req_log[0][0], f"round {i + 1} messages[0] 发生变化"
        assert req_log[i][1] == req_log[0][1], f"round {i + 1} tools 发生变化"
    assert "<system-reminder>" in req_log[2][2]
    assert "上限" in req_log[2][2]

    # 协议完整性：每个 tool_call_id 都有对应 role: "tool" 响应
    tc_ids = {tc["id"] for m in agent.messages if m.get("role") == "assistant" for tc in (m.get("tool_calls") or [])}
    answered = {m.get("tool_call_id") for m in agent.messages if m.get("role") == "tool"}
    assert tc_ids == answered

    # ── 场景 B：收尾轮模型遵守提醒纯文本汇报 → 正常收尾且头部不变 ──
    exec_count = 0
    req_log_b: list[tuple[str, str, str]] = []
    round_b = 0

    async def obedient_stream(**kwargs):
        nonlocal round_b
        round_b += 1
        msgs = kwargs["messages"]
        req_log_b.append((_canon(msgs[0]), _canon(kwargs.get("tools")), str(msgs[-1].get("content", ""))))
        if round_b <= 2:
            for c in _make_tool_call_chunks(f"b_call_{round_b}", "probe", {"n": round_b}):
                yield c
        else:
            for c in _make_text_chunks(["已汇总前两步进展。"]):
                yield c

    llm.chat_stream = obedient_stream
    agent_b = AgentLoop(
        llm=llm,
        tool_registry=registry,
        permission_checker=PermissionChecker(),
        system_prompt=base_prompt,
        max_tool_calls=2,
        max_iterations=20,
    )
    events_b = [ev async for ev in agent_b.run_stream("跑两次再总结")]
    done_b = [ev for ev in events_b if isinstance(ev, AgentDone)]
    assert done_b and done_b[0].content == "已汇总前两步进展。"
    assert exec_count == 2
    assert len(req_log_b) == 3
    assert req_log_b[2][0] == req_log_b[0][0]
    assert req_log_b[2][1] == req_log_b[0][1]
    assert "<system-reminder>" in req_log_b[2][2]


@pytest.mark.asyncio
async def test_read_file_image_direct_in_tool_preserves_reasoning_and_pipeline(tmp_path, monkeypatch):
    """必补单测 3：同一回合内 read_file 读取图片时：
    - 未向历史插入任何额外 role: "user" 消息；
    - 图片块直接位于 role: "tool" 的 content 列表中；
    - 该轮此前 assistant 消息的 _reasoning 内部键在历史与持久化中保持完整，且发 API 前经 strip_internal_keys 自动剥离；
    - 60K 截断保险丝、token 估算、会话持久化与压缩恢复链路全兼容多模态 tool 消息。"""
    import loongcli.core.messages as msg_mod
    monkeypatch.setattr(msg_mod, "images_dir", lambda: tmp_path / "images")

    img = tmp_path / "screen.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake-png-bytes")

    llm = LLMClient(api_key="test", vision=True)
    captured_requests: list[list[dict]] = []
    call_idx = 0

    async def mock_stream(**kwargs):
        nonlocal call_idx
        call_idx += 1
        captured_requests.append(copy.deepcopy(kwargs["messages"]))
        if call_idx == 1:
            for c in _make_tool_call_chunks("call_img", "read_file", {"path": str(img)}):
                yield c
        else:
            for c in _make_text_chunks(["图片里显示正常。"]):
                yield c

    llm.chat_stream = mock_stream
    registry = ToolRegistry()
    registry.register(ReadFileTool())
    store = ConversationStore(base_dir=tmp_path / "sessions")
    agent = AgentLoop(
        llm=llm,
        tool_registry=registry,
        permission_checker=PermissionChecker(),
        system_prompt="sys",
        services=AgentServices(conversation_store=store),
    )

    # 使用真实 CollectedResponse.to_message() 构造带 _reasoning 的 assistant 工具调用消息
    reasoning_text = "我先查目录，再调用 read_file 查看截图细节以确认布局问题。"
    prev_asst_msg = CollectedResponse(
        content="",
        reasoning_content=reasoning_text,
        tool_calls=[{"id": "call_prev", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
    ).to_message()
    assert prev_asst_msg.get("_reasoning") == reasoning_text
    assert "reasoning_content" not in prev_asst_msg
    agent.messages.extend([
        {"role": "user", "content": "请看下截图并分析"},
        prev_asst_msg,
        {"role": "tool", "tool_call_id": "call_prev", "content": "prev ok"},
    ])
    user_count_before = sum(1 for m in agent.messages if m.get("role") == "user")

    async for _ in agent.run_stream("继续读 screen.png"):
        pass

    # 只多了 run_stream 本身那 1 条真实 user，绝无因读图插入的假 role: "user"
    user_count_after = sum(1 for m in agent.messages if m.get("role") == "user")
    assert user_count_after == user_count_before + 1

    # 图片块位于 role: "tool" 的 content 列表中
    img_tool_msg = next(m for m in agent.messages if m.get("tool_call_id") == "call_img")
    assert img_tool_msg["role"] == "tool"
    assert isinstance(img_tool_msg["content"], list)
    assert img_tool_msg["content"][0]["type"] == "text"
    assert img_tool_msg["content"][1]["type"] == "image_url"
    assert img_tool_msg["content"][1]["image_url"]["url"].startswith("loongimg://")

    # 下一次请求（call_idx == 2）中：无假 user、tool 含图片块、此前 assistant 的 _reasoning 在内存中保持完整
    second_req = captured_requests[1]
    assert sum(1 for m in second_req if m.get("role") == "user") == user_count_before + 1
    prev_asst = next(m for m in second_req if m.get("role") == "assistant" and m.get("tool_calls") and m["tool_calls"][0]["id"] == "call_prev")
    assert prev_asst["_reasoning"] == reasoning_text

    # 发 API 前单点处理：role: "tool" 中的 loongimg:// 正常内联为 data:image/png;base64,... 且 strip_internal_keys 剥离 _reasoning
    wired = strip_internal_keys(inline_image_refs(second_req))
    wired_tool = next(m for m in wired if m.get("tool_call_id") == "call_img")
    assert wired_tool["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    wired_prev_asst = next(m for m in wired if m.get("role") == "assistant" and m.get("tool_calls") and m["tool_calls"][0]["id"] == "call_prev")
    assert "_reasoning" not in wired_prev_asst and "reasoning_content" not in wired_prev_asst

    # 60K 截断保险丝兼容多模态 list：保留 list 与 image_url，仅截超长文本块
    mgr = ToolResultManager(spill_dir=tmp_path / "spill")
    huge_multimodal = [
        {"type": "text", "text": "A" * (HARD_CAP + 5000)},
        {"type": "image_url", "image_url": {"url": img_tool_msg["content"][1]["image_url"]["url"]}},
    ]
    processed = mgr.process("read_file", huge_multimodal)
    assert isinstance(processed, list) and len(processed) == 2
    assert "已截断" in processed[0]["text"]
    assert processed[1] == huge_multimodal[1]

    # token 估算计入 tool 消息中的图片
    assert count_images([img_tool_msg]) == 1
    assert _estimate_tokens([img_tool_msg]) >= IMAGE_TOKEN_ESTIMATE

    # 会话持久化与反序列化保持 list 结构不转成字符串
    reloaded = store.load(store.session_id)
    assert reloaded is not None
    persisted_tool = next(m for m in reloaded["messages"] if m.get("tool_call_id") == "call_img")
    assert isinstance(persisted_tool["content"], list)
    assert persisted_tool["content"][1]["type"] == "image_url"

    # Compactor 对挂起的多模态 tool 消息保留 list 不崩溃
    compactor = Compactor(llm=llm, threshold=10)
    compactor._summarize = AsyncMock(return_value="这是一段足够长的对话历史摘要内容，用于验证压缩恢复链路对多模态 tool 消息的完整兼容性测试。")
    # 构造超过 KEEP_RECENT_TURNS 的历史，尾部挂着刚读完图待模型回应的多模态 tool 消息
    hist = [{"role": "system", "content": "sys"}]
    for i in range(5):
        hist.append({"role": "user", "content": f"q{i}"})
        hist.append({"role": "assistant", "content": f"a{i}"})
    hist.append({"role": "user", "content": "看图"})
    hist.append({"role": "assistant", "content": None, "tool_calls": [{"id": "c_last", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]})
    hist.append({"role": "tool", "tool_call_id": "c_last", "content": img_tool_msg["content"]})

    compacted = await compactor.compact(hist)
    pending_tool = next(m for m in compacted if m.get("tool_call_id") == "c_last")
    assert isinstance(pending_tool["content"], list)
    assert pending_tool["content"][1]["type"] == "image_url"


@pytest.mark.asyncio
async def test_plan_cancel_exits_plan_mode_marks_abandoned_and_preserves_kv_cache(tmp_path):
    """取消审批闭环：将 draft 标为 abandoned、退出规划模式并返回防复读提示，且 messages[0] 与 tools 逐字节不变；
    而提修改建议时仍留在规划模式并继续拦截写工具。"""
    store = PlanStore(base_dir=tmp_path / "plans")
    plan_tool = PlanTool(store)
    write_tool = _SpyWriteTool()
    exit_tool = ExitPlanModeTool()
    exit_tool.bind_plan_store(store)
    registry = ToolRegistry()
    registry.register(plan_tool)
    registry.register(write_tool)
    registry.register(exit_tool)

    llm = LLMClient(api_key="test")
    snapshots: list[tuple[str, str]] = []
    script = []

    async def mock_stream(**kwargs):
        snapshots.append((_canon(kwargs["messages"][0]), _canon(kwargs.get("tools"))))
        for c in script.pop(0):
            yield c

    llm.chat_stream = mock_stream
    agent = AgentLoop(
        llm=llm,
        tool_registry=registry,
        permission_checker=PermissionChecker(PermissionMode.SKIP),
        system_prompt="sys",
    )
    agent.plan_store = store
    exit_tool.bind_agent(agent)
    plan_tool.bind_agent(agent)
    agent.enter_plan_mode()

    # 规划期通过 plan 工具创建 draft 计划
    create_res = await plan_tool.execute(operation="create", title="Draft Plan", steps=["改代码"])
    draft_id = store.list_plans()[0].id
    assert store.load(draft_id).status == "draft"
    assert "计划已创建" in create_res

    # 第 1 阶段：用户提修改建议 → 留在规划模式，写工具继续被拦
    script.extend([
        _make_tool_call_chunks("c_rev", "exit_plan_mode", {"plan_id": draft_id}),
        _make_tool_call_chunks("c_blocked", "write_file", {"path": "x.py", "content": "should block"}),
        _make_text_chunks(["收到反馈，仍在规划模式。"]),
    ])
    rev_results = []
    async for ev in agent.run_stream("先提交初稿"):
        if isinstance(ev, PlanApproval):
            ev.future.set_result("请补充回滚方案")
        elif isinstance(ev, ToolCallResult):
            rev_results.append(ev.result)

    assert agent.plan_mode is True
    assert store.load(draft_id).status == "draft"
    assert write_tool.calls == []
    assert any("规划模式" in r and "不可用" in r for r in rev_results)

    # 第 2 阶段：用户取消计划 → 草稿标 abandoned，自动退出规划模式，返回 ⚠ 防复读提示
    script.extend([
        _make_tool_call_chunks("c_cancel", "exit_plan_mode", {"plan_id": draft_id}),
        _make_text_chunks(["好的，已取消计划并退出规划模式。"]),
    ])
    cancel_results = []
    async for ev in agent.run_stream("算了取消吧"):
        if isinstance(ev, PlanApproval):
            ev.future.set_result("cancel")
        elif isinstance(ev, ToolCallResult):
            cancel_results.append(ev.result)

    assert store.load(draft_id).status == "abandoned"
    assert store.get_active_plans() == []
    assert agent.plan_mode is False
    assert cancel_results[0].startswith("⚠ 用户取消了计划（草稿已标记为 abandoned），已退出规划模式。")
    assert "不要把已展示过的完整方案/报告重新输出一遍" in cancel_results[0]

    # 全程 messages[0] 与 tools 逐字节恒定
    first_sys, first_tools = snapshots[0]
    for sys_b, tools_b in snapshots[1:]:
        assert sys_b == first_sys
        assert tools_b == first_tools
