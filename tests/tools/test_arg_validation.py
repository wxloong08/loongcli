"""工具分发层 schema 参数类型校验、最小归一化及进入 _call 前的权限层防呆单测。"""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from loongcli.core.agent import AgentLoop, AgentServices, _is_tool_error_result
from loongcli.core.events import AgentDone, ConfirmRequest, ToolCallResult
from loongcli.core.llm import LLMClient
from loongcli.core.task import TaskManager
from loongcli.core.telemetry import EventLogger
from loongcli.memory.markdown_store import MarkdownMemoryStore
from loongcli.plan.store import PlanStore
from loongcli.security.permissions import Decision, PermissionChecker, PermissionMode
from loongcli.tools.base import Tool, ToolRegistry
from loongcli.tools.batch_delegate import BatchDelegateTool
from loongcli.tools.memorize import MemorizeTool
from loongcli.tools.plan_tool import PlanTool
from loongcli.tools.read_file import ReadFileTool
from loongcli.tools.shell import ShellTool
from loongcli.tools.wait_tasks import WaitTasksTool
from loongcli.tools.write_file import WriteFileTool


class _SchemaProbeTool(Tool):
    """覆盖全部 JSON Schema 基础类型、范围声明与联合类型的探针工具。"""

    name = "probe"
    description = "schema validation probe"
    parameters = {
        "type": "object",
        "properties": {
            "req_str": {"type": "string"},
            "opt_int": {"type": "integer", "minimum": 1, "maximum": 20},
            "opt_num": {"type": "number"},
            "opt_bool": {"type": "boolean"},
            "opt_enum": {"type": "string", "enum": ["fast", "deep"]},
            "int_enum": {"enum": [1, 2]},
            "opt_arr": {"type": "array", "items": {"type": "integer"}},
        },
        "required": ["req_str"],
    }

    def __init__(self):
        self.received: list[dict] = []

    async def execute(
        self,
        req_str: str,
        opt_int: int = 7,
        opt_num: float = 3.5,
        opt_bool: bool = False,
        opt_enum: str = "fast",
        int_enum: int = 1,
        opt_arr: list[int] | None = None,
    ) -> str:
        payload = {
            "req_str": req_str,
            "opt_int": opt_int,
            "opt_int_type": type(opt_int).__name__,
            "opt_num": opt_num,
            "opt_num_type": type(opt_num).__name__,
            "opt_bool": opt_bool,
            "opt_bool_type": type(opt_bool).__name__,
            "opt_enum": opt_enum,
            "int_enum": int_enum,
            "opt_arr": opt_arr,
        }
        self.received.append(payload)
        return json.dumps(payload, ensure_ascii=False)


class _McpNullableTool(Tool):
    """模拟 FastMCP / Pydantic 生成的 anyOf nullable 与多类型联合 schema。"""

    name = "mcp__fetch"
    description = ""
    is_mcp = True
    parameters = {
        "type": "object",
        "properties": {
            "url": {"type": "string"},
            "max_chars": {"anyOf": [{"type": "integer"}, {"type": "null"}], "default": None},
            "nullable_req": {"type": ["string", "null"]},
            "union_id": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
        },
        "required": ["url", "nullable_req"],
    }

    async def execute(self, **kwargs) -> str:
        return json.dumps(kwargs, ensure_ascii=False, sort_keys=True)


@pytest.fixture
def probe_reg():
    reg = ToolRegistry()
    probe = _SchemaProbeTool()
    reg.register(probe)
    reg.register(_McpNullableTool())
    return reg, probe


def _assert_err(tool_name: str, out: str, *substrings: str) -> None:
    assert out.startswith("错误："), f"期望以 '错误：' 开头，实际: {out!r}"
    assert _is_tool_error_result(tool_name, out, False) is True
    for s in substrings:
        assert s in out, f"期望包含 {s!r}，实际: {out!r}"


# ── 1. 显式 null：可选删键走默认值，必填报错，且不污染调用方原 dict ──


@pytest.mark.asyncio
async def test_optional_null_deleted_and_caller_dict_unmodified(probe_reg):
    reg, _ = probe_reg
    caller_args = {
        "req_str": "hi",
        "opt_int": None,
        "opt_num": None,
        "opt_bool": None,
        "opt_enum": None,
        "opt_arr": None,
    }
    snapshot = dict(caller_args)
    out = json.loads(await reg.execute_by_name("probe", caller_args))
    assert out["opt_int"] == 7
    assert out["opt_num"] == 3.5
    assert out["opt_bool"] is False
    assert out["opt_enum"] == "fast"
    assert out["opt_arr"] is None
    assert caller_args == snapshot


@pytest.mark.asyncio
async def test_required_null_rejected(probe_reg, tmp_path):
    reg, _ = probe_reg
    out = await reg.execute_by_name("probe", {"req_str": None})
    _assert_err("probe", out, "req_str", "null")

    # 必填 enum 为 null 时同步给出可选值提示
    plan_reg = ToolRegistry()
    plan_reg.register(PlanTool(PlanStore(base_dir=tmp_path / "plans")))
    out2 = await plan_reg.execute_by_name("plan", {"operation": None})
    _assert_err("plan", out2, "operation", "null", "update_step")


@pytest.mark.asyncio
async def test_non_dict_top_level_args_rejected(probe_reg):
    reg, _ = probe_reg
    out = await reg.execute_by_name("probe", ["not", "an", "object"])  # type: ignore[arg-type]
    _assert_err("probe", out, "JSON 对象")


# ── 2. integer / number：数字串转换、拒 bool、拒非法串与 nan/inf、不钳制 min/max ──


@pytest.mark.asyncio
async def test_integer_and_number_string_coercion_and_no_minmax_clamp(probe_reg):
    reg, _ = probe_reg
    # opt_int 声明了 minimum=1, maximum=20，_call 层不做钳制（0 与 999 原样传入）
    out = json.loads(await reg.execute_by_name("probe", {
        "req_str": "x",
        "opt_int": " 999 ",
        "opt_num": "-12.5",
        "opt_arr": ["1", 2.0, "-3"],
    }))
    assert out["opt_int"] == 999 and out["opt_int_type"] == "int"
    assert out["opt_num"] == -12.5 and out["opt_num_type"] == "float"
    assert out["opt_arr"] == [1, 2, -3]

    out_zero = json.loads(await reg.execute_by_name("probe", {"req_str": "x", "opt_int": 0}))
    assert out_zero["opt_int"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_int", [True, False, "10.5", 10.5, "abc", "", "1_0", float("inf"), float("nan"), [1]])
async def test_integer_rejects_bool_float_and_bad_strings(probe_reg, bad_int):
    reg, _ = probe_reg
    out = await reg.execute_by_name("probe", {"req_str": "x", "opt_int": bad_int})
    _assert_err("probe", out, "opt_int")


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_num", [True, False, "abc", "", "1_000", "nan", "inf", "-Infinity", float("nan"), float("inf")])
async def test_number_rejects_bool_nonfinite_and_bad_strings(probe_reg, bad_num):
    reg, _ = probe_reg
    out = await reg.execute_by_name("probe", {"req_str": "x", "opt_num": bad_num})
    _assert_err("probe", out, "opt_num")


# ── 3. boolean：默认转换 "true"/"false"（不拒绝），拒绝 1/0/"yes" 等 ──


@pytest.mark.asyncio
@pytest.mark.parametrize("raw,expected", [
    (True, True),
    (False, False),
    ("true", True),
    ("false", False),
    (" TRUE ", True),
    ("False", False),
])
async def test_boolean_accepts_bool_and_converts_true_false_strings(probe_reg, raw, expected):
    reg, _ = probe_reg
    out = json.loads(await reg.execute_by_name("probe", {"req_str": "x", "opt_bool": raw}))
    assert out["opt_bool"] is expected
    assert out["opt_bool_type"] == "bool"


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_bool", [1, 0, "1", "0", "yes", "no", "", []])
async def test_boolean_rejects_ints_and_arbitrary_strings(probe_reg, bad_bool):
    reg, _ = probe_reg
    out = await reg.execute_by_name("probe", {"req_str": "x", "opt_bool": bad_bool})
    _assert_err("probe", out, "opt_bool")


# ── 4. enum：非法值报错并列可选值，且防 True == 1 混过 ──


@pytest.mark.asyncio
async def test_invalid_enum_lists_allowed_values_and_blocks_bool_eq_int(probe_reg):
    reg, _ = probe_reg
    out = await reg.execute_by_name("probe", {"req_str": "x", "opt_enum": "medium"})
    _assert_err("probe", out, "opt_enum", "fast", "deep")

    # Python 中 True == 1，但布尔 True 绝不能匹配整数枚举 [1, 2]
    out_bool = await reg.execute_by_name("probe", {"req_str": "x", "int_enum": True})
    _assert_err("probe", out_bool, "int_enum")


# ── 5. MCP nullable / union schema 兼容 ──


@pytest.mark.asyncio
async def test_mcp_anyof_nullable_and_multi_union(probe_reg):
    reg, _ = probe_reg
    # max_chars 为可选 anyOf nullable → 传 None 被删键；nullable_req 为必填且显式允许 null → 保留 None
    out = json.loads(await reg.execute_by_name("mcp__fetch", {
        "url": "https://example.com",
        "max_chars": None,
        "nullable_req": None,
        "union_id": 42,
    }))
    assert out == {"nullable_req": None, "union_id": 42, "url": "https://example.com"}

    # 单非空分支 nullable 仍正常做数字串转换与 bool 拦截
    out2 = json.loads(await reg.execute_by_name("mcp__fetch", {
        "url": "https://example.com",
        "max_chars": "4000",
        "nullable_req": "ok",
        "union_id": "abc",
    }))
    assert out2["max_chars"] == 4000

    err = await reg.execute_by_name("mcp__fetch", {
        "url": "https://example.com",
        "max_chars": True,
        "nullable_req": "ok",
    })
    _assert_err("mcp__fetch", err, "max_chars")

    # 多非空分支 anyOf 拒绝不在任何分支内的布尔/数组等类型，且字符串数字优先走 string 分支不误转 int
    out_str_digits = json.loads(await reg.execute_by_name("mcp__fetch", {
        "url": "https://example.com",
        "nullable_req": "ok",
        "union_id": "007",
    }))
    assert out_str_digits["union_id"] == "007"
    err_union = await reg.execute_by_name("mcp__fetch", {
        "url": "https://example.com",
        "nullable_req": "ok",
        "union_id": True,
    })
    _assert_err("mcp__fetch", err_union, "union_id", "string / integer", "boolean")


# ── 6. 真实内建工具端到端回归（背景点名的全部真实事故场景） ──


@pytest.mark.asyncio
async def test_real_read_file_null_offset_and_string_limit(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text("line1\nline2\nline3\n", encoding="utf-8")
    reg = ToolRegistry()
    reg.register(ReadFileTool())

    # {"offset": null} → 删键走默认 1，不再抛 "'>' not supported between NoneType and int"
    r_null = await reg.execute_by_name("read_file", {"path": str(f), "offset": None, "limit": None})
    assert "1\tline1" in r_null and "3\tline3" in r_null

    # {"offset": "2", "limit": "1"} → 字符串转 int，精确读第 2 行
    r_str = await reg.execute_by_name("read_file", {"path": str(f), "offset": "2", "limit": "1"})
    assert "2\tline2" in r_str and "line1" not in r_str and "line3" not in r_str

    # {"offset": true} → 拒绝
    r_bool = await reg.execute_by_name("read_file", {"path": str(f), "offset": True})
    _assert_err("read_file", r_bool, "offset")


@pytest.mark.asyncio
@patch("loongcli.tools.batch_delegate.Compactor")
async def test_real_batch_delegate_null_timeout_does_not_crash(_mock_compactor):
    class _QuickAgent:
        def __init__(self, **kwargs):
            self.task = None

        async def run_stream(self, prompt):
            yield AgentDone(content=f"done:{prompt}")

    tm = TaskManager()
    parent_reg = ToolRegistry()
    tool = BatchDelegateTool(
        task_manager=tm, llm=MagicMock(), parent_registry=parent_reg, security=PermissionChecker(),
    )
    reg = ToolRegistry()
    reg.register(tool)

    with patch("loongcli.tools.batch_delegate.AgentLoop", _QuickAgent):
        # timeout=None 与嵌套 tools=None：不再在子代理跑完后 float(None) 崩溃丢结果
        raw = await reg.execute_by_name("batch_delegate", {
            "tasks": [{"prompt": "sub1", "tools": None}],
            "timeout": None,
        })
    data = json.loads(raw)
    assert data["completed"] == 1
    assert data["results"][0]["result"] == "done:sub1"

    # 嵌套 tasks 元素缺 prompt 或非 dict 在派发前直接拦截
    err_item = await reg.execute_by_name("batch_delegate", {"tasks": ["纯字符串任务"]})
    _assert_err("batch_delegate", err_item, "tasks[0]")
    err_missing = await reg.execute_by_name("batch_delegate", {"tasks": [{}]})
    _assert_err("batch_delegate", err_missing, "tasks[0].prompt")


@pytest.mark.asyncio
async def test_real_memorize_rejects_invalid_type_and_operation(tmp_path):
    store = MarkdownMemoryStore(base_dir=tmp_path / "mem")
    reg = ToolRegistry()
    reg.register(MemorizeTool(store))

    # {"type": "general"} → 拦截并列可选值，不落盘、不假回显 "[general]"
    out = await reg.execute_by_name("memorize", {
        "operation": "save",
        "name": "bad-type",
        "description": "d",
        "type": "general",
        "content": "body",
    })
    _assert_err("memorize", out, "type", "user", "feedback", "project", "reference")
    assert store.load("bad-type") is None

    # 非法 operation 同样返回以「错误：」开头的标准错误
    out_op = await reg.execute_by_name("memorize", {"operation": "upsert", "name": "x"})
    _assert_err("memorize", out_op, "operation", "save", "delete")


@pytest.mark.asyncio
async def test_real_wait_tasks_and_plan_reject_string_as_array_and_bad_step_status(tmp_path):
    # wait_tasks: task_ids 传字符串绝不能被逐字符拆成 8 个单字符 task_id
    wt_reg = ToolRegistry()
    wt_reg.register(WaitTasksTool(TaskManager()))
    wt_err = await wt_reg.execute_by_name("wait_tasks", {"task_ids": "a1b2c3d4"})
    _assert_err("wait_tasks", wt_err, "task_ids", "array")

    # plan: steps[].criteria 传 4 字字符串绝不能被逐字符拆成 4 条单字判据建出计划
    store = PlanStore(base_dir=tmp_path / "plans")
    p_reg = ToolRegistry()
    p_reg.register(PlanTool(store))

    crit_err = await p_reg.execute_by_name("plan", {
        "operation": "create",
        "title": "T",
        "approach": "背景与决定",
        "steps": [{"description": "修改 base.py", "criteria": "单测通过"}],
    })
    _assert_err("plan", crit_err, "steps[0].criteria", "array")
    assert store.list_plans() == []

    # 多分支 anyOf[string, object]：真实 ToolRegistry 链路同时支持纯字符串步骤与对象步骤，并拒绝非法元素类型
    bad_step_item = await p_reg.execute_by_name("plan", {
        "operation": "create",
        "title": "T",
        "steps": [123],
    })
    _assert_err("plan", bad_step_item, "steps[0]", "string / object", "integer")
    assert store.list_plans() == []

    str_plan_ok = await p_reg.execute_by_name("plan", {
        "operation": "create",
        "title": "轻量字符串步骤",
        "steps": ["第一步纯文本", {"description": "第二步带判据", "criteria": ["单测全绿"]}],
    })
    assert "计划已创建" in str_plan_ok
    str_pid = store.list_plans()[0].id
    assert [s.description for s in store.load(str_pid).steps] == ["第一步纯文本", "第二步带判据"]
    store.delete(str_pid)

    # 正常创建计划后，校验 step=True、非法 step_status、evidence 传 dict、evidence[].criterion=True 均被拦且不污染落盘
    await p_reg.execute_by_name("plan", {
        "operation": "create",
        "title": "T",
        "approach": "背景与决定",
        "steps": [{"description": "修改 base.py", "criteria": ["单测通过", "回归全绿"]}],
    })
    pid = store.list_plans()[0].id

    step_bool_err = await p_reg.execute_by_name("plan", {
        "operation": "update_step", "plan_id": pid, "step": True, "step_status": "in_progress",
    })
    _assert_err("plan", step_bool_err, "step")

    status_err = await p_reg.execute_by_name("plan", {
        "operation": "update_step", "plan_id": pid, "step": 1, "step_status": "done",
    })
    _assert_err("plan", status_err, "step_status", "pending", "in_progress", "completed", "skipped")
    assert store.load(pid).steps[0].status == "pending"

    ev_dict_err = await p_reg.execute_by_name("plan", {
        "operation": "update_step", "plan_id": pid, "step": 1,
        "evidence": {"criterion": 1, "text": "漏了外层数组"},
    })
    _assert_err("plan", ev_dict_err, "evidence", "array")

    ev_bool_err = await p_reg.execute_by_name("plan", {
        "operation": "update_step", "plan_id": pid, "step": 1,
        "evidence": [{"criterion": True, "text": "布尔冒充编号"}],
    })
    _assert_err("plan", ev_bool_err, "evidence[0].criterion")
    assert store.load(pid).steps[0].evidence == ["", ""]

    # 字符串数字 step="1" 与 criterion="2" 则应正常归一化落盘
    ok = await p_reg.execute_by_name("plan", {
        "operation": "update_step", "plan_id": pid, "step": "1",
        "step_status": "in_progress",
        "evidence": [{"criterion": "2", "text": "pytest 2 passed"}],
    })
    assert "已更新" in ok
    reloaded = store.load(pid).steps[0]
    assert reloaded.status == "in_progress"
    assert reloaded.evidence == ["", "pytest 2 passed"]


# ── 7. 进入 _call 前的权限层与 AgentLoop 防呆（null / 非字符串 / 非对象 JSON） ──


def test_permission_checker_handles_null_and_non_string_args_without_crash():
    pc = PermissionChecker(PermissionMode.DEFAULT)
    assert pc.is_read_only_command(None) is False  # type: ignore[arg-type]
    assert pc.is_read_only_command(123) is False  # type: ignore[arg-type]

    for tool_name, bad_args in [
        ("shell", {"command": None}),
        ("shell", {"command": ["ls"]}),
        ("write_file", {"path": None}),
        ("edit_file", {"path": 123}),
        ("read_file", {"path": None}),
        ("read_file", {"path": {"nested": "x"}}),
        ("web_fetch", {"url": None}),
        ("web_fetch", {"url": 404}),
    ]:
        decision, _ = pc.check_tool(tool_name, bad_args)
        assert isinstance(decision, Decision)
        pc.record_approval(tool_name, bad_args)


@pytest.mark.asyncio
async def test_agent_loop_bad_args_fail_cleanly_before_permission_prompt(tmp_path):
    """shell({'command': null}) / write_file({'path': null}) / 非对象 JSON 在 AgentLoop 中不崩、不弹确认框，且记 error=True。"""

    def _raw_tc_chunks(call_id: str, name: str, raw_json: str):
        tc = MagicMock()
        tc.index = 0
        tc.id = call_id
        tc.type = "function"
        tc.function = MagicMock()
        tc.function.name = name
        tc.function.arguments = raw_json

        c1 = MagicMock()
        c1.choices = [MagicMock()]
        c1.choices[0].delta.content = None
        c1.choices[0].delta.tool_calls = [tc]
        c1.choices[0].finish_reason = None
        c1.usage = None

        c2 = MagicMock()
        c2.choices = [MagicMock()]
        c2.choices[0].delta.content = None
        c2.choices[0].delta.tool_calls = None
        c2.choices[0].finish_reason = "tool_calls"
        c2.usage = None
        return [c1, c2]

    done_chunk = MagicMock()
    done_chunk.choices = [MagicMock()]
    done_chunk.choices[0].delta.content = "已收到报错"
    done_chunk.choices[0].delta.tool_calls = None
    done_chunk.choices[0].finish_reason = "stop"
    done_chunk.usage = None

    seq = [
        _raw_tc_chunks("c_non_obj", "shell", '["ls"]'),
        _raw_tc_chunks("c_null_cmd", "shell", '{"command": null}'),
        _raw_tc_chunks("c_int_cmd", "shell", '{"command": 123}'),
        _raw_tc_chunks("c_null_write", "write_file", '{"path": null, "content": "hi"}'),
        [done_chunk],
    ]
    idx = 0

    async def mock_stream(**kwargs):
        nonlocal idx
        cur = seq[idx]
        idx += 1
        for c in cur:
            yield c

    llm = LLMClient(api_key="test")
    llm.chat_stream = mock_stream

    reg = ToolRegistry()
    reg.register(ShellTool())
    reg.register(WriteFileTool())

    events_path = tmp_path / "events.jsonl"
    agent = AgentLoop(
        llm=llm,
        tool_registry=reg,
        permission_checker=PermissionChecker(PermissionMode.DEFAULT),
        services=AgentServices(telemetry=EventLogger(events_path)),
    )

    events = []
    async for ev in agent.run_stream("测试坏参数"):
        assert not isinstance(ev, ConfirmRequest), f"坏参数不应弹出确认框: {ev}"
        events.append(ev)

    results = [e.result for e in events if isinstance(e, ToolCallResult)]
    assert len(results) == 4
    for r in results:
        assert r.startswith("错误："), f"期望标准错误前缀，实际: {r!r}"

    logged = [
        json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()
        if json.loads(line)["type"] == "tool_exec"
    ]
    assert {e["tool_call_id"] for e in logged} == {"c_non_obj", "c_null_cmd", "c_int_cmd", "c_null_write"}
    assert all(e["error"] is True for e in logged)
