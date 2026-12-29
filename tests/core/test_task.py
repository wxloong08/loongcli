import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock

from loongcli.core.task import Task, TaskManager, TaskStatus
from loongcli.core.events import AgentDone


def test_task_drain_mailbox():
    task = Task(prompt="test")
    task.mailbox.append("msg1")
    task.mailbox.append("msg2")
    msgs = task.drain_mailbox()
    assert msgs == ["msg1", "msg2"]
    assert task.mailbox == []


def test_task_manager_register_and_get():
    tm = TaskManager()
    task = Task(prompt="test")
    tm.register(task)
    assert tm.get(task.id) is task
    assert tm.get("nonexistent") is None


def test_send_message_to_running_task():
    tm = TaskManager()
    task = Task(prompt="test")
    tm.register(task)
    result = tm.send_message(task.id, "hello")
    assert "已送达" in result
    assert task.mailbox == ["hello"]


def test_send_message_nonexistent():
    tm = TaskManager()
    result = tm.send_message("bad-id", "hello")
    assert "错误" in result


def test_send_message_to_failed_task_reports_failure():
    """发给 FAILED 任务不塞死信箱假成功，明确报无法接收且带标准错误前缀。"""
    tm = TaskManager()
    task = Task(prompt="test", status=TaskStatus.FAILED)
    tm.register(task)
    result = tm.send_message(task.id, "hello")
    assert result.startswith("错误：")
    assert "无法接收" in result
    assert task.mailbox == []  # 不塞死信箱


def test_get_status():
    tm = TaskManager()
    task = Task(prompt="do stuff")
    tm.register(task)
    info = tm.get_status(task.id)
    assert info["status"] == "running"
    assert info["prompt"] == "do stuff"


def test_get_status_nonexistent():
    tm = TaskManager()
    info = tm.get_status("bad-id")
    assert "error" in info


def test_notifications():
    tm = TaskManager()
    task = Task(prompt="test")
    task.status = TaskStatus.COMPLETED
    task.result = "done"
    tm.push_notification(task)

    notifs = tm.drain_notifications()
    assert len(notifs) == 1
    assert notifs[0]["task_id"] == task.id
    assert notifs[0]["result"] == "done"
    assert tm.drain_notifications() == []


def test_format_notification():
    tm = TaskManager()
    notif = {"task_id": "abc123", "status": "completed", "result": "All good"}
    text = tm.format_notification(notif)
    assert "abc123" in text
    assert "已完成" in text
    assert "All good" in text

    # 失败/超时状态不再写死「已完成」（#16）
    failed_text = tm.format_notification({"task_id": "f1", "status": "failed", "result": "boom"})
    assert "失败" in failed_text and "已完成" not in failed_text
    timeout_text = tm.format_notification({"task_id": "t1", "status": "timeout", "result": "slow"})
    assert "已超时" in timeout_text and "已完成" not in timeout_text
    # 兼容未携带 status 字段的旧格式
    legacy_text = tm.format_notification({"task_id": "l1", "result": "ok"})
    assert "已完成" in legacy_text


@pytest.mark.asyncio
async def test_create_and_run():
    tm = TaskManager()

    mock_agent = MagicMock()

    async def fake_stream(prompt):
        yield AgentDone(content="task result here")

    mock_agent.run_stream = fake_stream

    task = await tm.create_and_run(prompt="do something", agent_loop=mock_agent, depth=1)
    assert task.status == TaskStatus.RUNNING

    await asyncio.sleep(0.1)

    assert task.status == TaskStatus.COMPLETED
    assert task.result == "task result here"

    notifs = tm.drain_notifications()
    assert len(notifs) == 1
    assert notifs[0]["task_id"] == task.id


def _hanging_agent(started: asyncio.Event) -> MagicMock:
    """run_stream 挂起不返回的假 agent，用于取消路径测试。"""
    mock_agent = MagicMock()

    async def hang_stream(prompt):
        started.set()
        await asyncio.sleep(60)
        yield AgentDone(content="never")

    mock_agent.run_stream = hang_stream
    return mock_agent


@pytest.mark.asyncio
async def test_stop_preserves_reason_and_pushes_no_duplicate_notification():
    # 回归 1（#16）：stop 已同步返回结果给调用方，不再推重复通知；取消分支幂等闸确保后续也不补推、reason 不被覆盖
    # 回归 2（真机 3.1）：落定必须就地完成，stop 返回后立即可观测，
    # 不等取消送达（同一轮工具调用间没有让出点）
    tm = TaskManager()
    started = asyncio.Event()
    task = await tm.create_and_run(prompt="long job", agent_loop=_hanging_agent(started))
    await started.wait()

    msg = tm.stop(task.id, "跑偏了")
    assert task.id in msg

    # 立即断言，不 sleep——时滞本身就是 bug
    assert task.status == TaskStatus.FAILED
    assert "跑偏了" in task.result
    assert tm.drain_notifications() == []

    # 取消送达后：幂等闸挡住二次落定，仍无通知、reason 不被覆盖
    await asyncio.sleep(0.05)
    assert "跑偏了" in task.result
    assert tm.drain_notifications() == []


@pytest.mark.asyncio
async def test_direct_cancel_without_stop_reason():
    # 非 stop_task 的裸取消（如事件循环收尾）：结果落"任务被取消"，通知一条
    tm = TaskManager()
    started = asyncio.Event()
    task = await tm.create_and_run(prompt="long job", agent_loop=_hanging_agent(started))
    await started.wait()

    task._async_task.cancel()
    await asyncio.sleep(0.05)

    assert task.status == TaskStatus.FAILED
    assert task.result == "任务被取消"
    assert len(tm.drain_notifications()) == 1


@pytest.mark.asyncio
async def test_stop_task_queued_behind_semaphore():
    # 回归：取消打在信号量 acquire 上时 _run_agent 未进场——
    # 就地落定且不推重复通知，后续取消送达同样被幂等闸挡住
    tm = TaskManager()
    tm._semaphore = asyncio.Semaphore(1)

    started = asyncio.Event()
    occupier = await tm.create_and_run(prompt="occupy", agent_loop=_hanging_agent(started))
    await started.wait()

    queued = await tm.create_and_run(prompt="queued job", agent_loop=_hanging_agent(asyncio.Event()))
    await asyncio.sleep(0.05)  # 让它挂到 acquire 上
    assert queued.status == TaskStatus.RUNNING
    assert queued.started is False

    tm.stop(queued.id, "排队时停止")

    assert queued.status == TaskStatus.FAILED
    assert "排队时停止" in queued.result
    assert tm.drain_notifications() == []

    # 取消打在 acquire 上：_run_agent_with_limit 兜底的幂等闸挡住二次推送
    await asyncio.sleep(0.05)
    assert tm.drain_notifications() == []

    tm.stop(occupier.id, "收尾")
    await asyncio.sleep(0.05)


def test_stop_task_without_async_task_finalizes_inline():
    # 防御路径：手工注册、无执行协程的任务，stop 就地落定且不推重复通知
    tm = TaskManager()
    task = Task(prompt="manual")
    tm.register(task)

    msg = tm.stop(task.id, "手工停止")
    assert "已停止" in msg
    assert task.status == TaskStatus.FAILED
    assert "手工停止" in task.result
    assert tm.drain_notifications() == []


# ---- delegate 类结果自管截断（cap_task_result / trace_path_of）----

from loongcli.core.task import cap_task_result, trace_path_of  # noqa: E402


def test_cap_task_result_short_text_unchanged():
    assert cap_task_result("短结果", 1000, None) == "短结果"


def test_cap_task_result_cuts_at_newline_with_trace_pointer():
    text = "\n".join(f"line-{i:04d}" for i in range(1000))  # ~10K
    capped = cap_task_result(text, 3000, "/tmp/tasks/abc123.json")
    assert len(capped) < len(text)
    # 换行边界截断：保留部分是原文前缀、且以完整行结尾
    import re
    body = capped.split("\n\n[结果已截断")[0]
    assert body == text[: len(body)]
    assert re.fullmatch(r"line-\d{4}", body.splitlines()[-1])
    assert "/tmp/tasks/abc123.json" in capped
    assert "read_file" in capped
    assert "不要重跑" in capped
    # 绝不出现误导性恢复建议——delegate 结果不可重放
    assert "重新调用工具" not in capped


def test_cap_task_result_without_trace_says_unrecoverable():
    capped = cap_task_result("x" * 5000, 2000, None)
    assert "trace 未启用" in capped
    assert "重新调用工具" not in capped


def test_trace_path_of_reads_conversation_store():
    task = Task(prompt="t")
    loop = MagicMock()
    loop.conversation_store = MagicMock(base_dir="/tmp/tasks", session_id="abc123def456")
    task._agent_loop = loop
    path = trace_path_of(task)
    assert path is not None and path.endswith("abc123def456.json")


def test_trace_path_of_none_when_no_store():
    task = Task(prompt="t")
    task._agent_loop = MagicMock(conversation_store=None)
    assert trace_path_of(task) is None
    assert trace_path_of(None) is None


# ---- 回归：通知统一清理、级联停止、长 prompt 截断、send_message 唤醒与去重 ----


def test_consume_result_clears_notification_and_preserves_task_result():
    """#2/#10 统一入口：consume_result 摘除待注入通知，同时保留 task.result 供多次查询。"""
    tm = TaskManager()
    t1 = Task(prompt="p1", status=TaskStatus.COMPLETED, result="full payload")
    t2 = Task(prompt="p2", status=TaskStatus.COMPLETED, result="other payload")
    t_empty = Task(prompt="p3", status=TaskStatus.COMPLETED, result="")
    t_run = Task(prompt="p4", status=TaskStatus.RUNNING)
    for t in (t1, t2, t_empty, t_run):
        tm.register(t)
    tm.push_notification(t1)
    tm.push_notification(t2)
    tm.push_notification(t_empty)

    first = tm.consume_result(t1.id, 1000)
    second = tm.consume_result(t1.id, 1000)
    assert first == "full payload"
    assert second == "full payload"  # 保留 task.result 原文，可重复读取
    assert t1.result == "full payload"

    # 空结果终态任务同样摘除通知
    assert tm.consume_result(t_empty.id, 1000) == ""
    # RUNNING 任务不摘除且返回 (running)
    assert tm.consume_result(t_run.id, 1000) == "(running)"

    remaining = tm.drain_notifications()
    assert [n["task_id"] for n in remaining] == [t2.id]


def test_get_status_truncates_long_prompt():
    """#12：task_status / get_status 截断超长 prompt 到 200 字符+省略号。"""
    tm = TaskManager()
    task = Task(prompt="长提示词" * 200)
    tm.register(task)
    info = tm.get_status(task.id)
    assert len(info["prompt"]) == 201
    assert info["prompt"].endswith("…")


@pytest.mark.asyncio
async def test_stop_cascades_to_descendants_and_clears_notifications():
    """#17：停止协调者时级联停止所有后代 worker（含多层），且主对话零噪音通知。"""
    tm = TaskManager()
    s1, s2, s3 = asyncio.Event(), asyncio.Event(), asyncio.Event()
    coord = await tm.create_and_run("coord", _hanging_agent(s1), depth=1, parent_id=None)
    await s1.wait()
    sub_coord = await tm.create_and_run("sub_coord", _hanging_agent(s2), depth=2, parent_id=coord.id)
    await s2.wait()
    worker = await tm.create_and_run("worker", _hanging_agent(s3), depth=3, parent_id=sub_coord.id)
    await s3.wait()

    # 已完成的子任务保持原状态不动
    done_child = Task(prompt="done", status=TaskStatus.COMPLETED, result="finished", parent_id=coord.id)
    tm.register(done_child)

    msg = tm.stop(coord.id, "取消整棵树")
    assert "级联停止 2 个子任务" in msg
    assert coord.status == TaskStatus.FAILED
    assert sub_coord.status == TaskStatus.FAILED
    assert worker.status == TaskStatus.FAILED
    assert f"父任务 {coord.id} 被停止" in worker.result
    assert done_child.status == TaskStatus.COMPLETED
    assert done_child.result == "finished"

    await asyncio.sleep(0.05)
    assert tm.drain_notifications() == []


def test_stop_not_found_has_error_prefix():
    """#18：stop 未找到任务须带「错误：」前缀。"""
    tm = TaskManager()
    assert tm.stop("ghost", "r").startswith("错误：")


@pytest.mark.asyncio
async def test_send_message_wakes_completed_without_mailbox_duplicate_or_residue():
    """#13：唤醒 COMPLETED 任务时只走 resume_message，不重复塞信箱，无二次投递或残留。"""
    tm = TaskManager()
    seen: list[str] = []

    class FakeWakeAgent:
        def __init__(self):
            self.task = None

        async def run_stream(self, prompt):
            seen.append(prompt)
            # 模拟带工具调用循环后 drain_mailbox：信箱必须为空
            assert self.task.drain_mailbox() == []
            yield AgentDone(content="woken reply")

    agent = FakeWakeAgent()
    task = Task(prompt="init", status=TaskStatus.COMPLETED)
    task._agent_loop = agent
    agent.task = task
    tm.register(task)

    ret = tm.send_message(task.id, "续命指令")
    assert "已唤醒" in ret
    assert task.mailbox == []  # 未塞入信箱
    await task._async_task
    assert seen == ["续命指令"]
    assert task.mailbox == []
    assert task.status == TaskStatus.COMPLETED


@pytest.mark.asyncio
async def test_send_message_rejects_empty_and_run_agent_never_falls_back_on_empty_resume():
    """#14：空/纯空白消息拒绝发送不重跑初始 prompt；_run_agent 遇 resume_message='' 不回退 task.prompt。"""
    tm = TaskManager()
    seen: list[str] = []

    class Recorder:
        async def run_stream(self, prompt):
            seen.append(prompt)
            yield AgentDone(content="ok")

    task = Task(prompt="INITIAL_PROMPT", status=TaskStatus.COMPLETED)
    task._agent_loop = Recorder()
    tm.register(task)

    for bad in ("", "   \n\t"):
        err = tm.send_message(task.id, bad)
        assert err.startswith("错误：")
    assert seen == []
    assert task.status == TaskStatus.COMPLETED

    # 纵深防御：直调 _run_agent 传 resume_message="" 也不回退到 task.prompt
    await tm._run_agent(task, resume_message="")
    assert seen == [""]


@pytest.mark.asyncio
async def test_wait_deduplicates_ids_and_handles_none_timeout():
    """#11：TaskManager.wait 对 task_ids 保序去重，且 timeout=None 回退默认超时不崩溃。"""
    tm = TaskManager()
    t1 = Task(prompt="p1", status=TaskStatus.COMPLETED, result="r1")
    t2 = Task(prompt="p2", status=TaskStatus.COMPLETED, result="r2")
    tm.register(t1)
    tm.register(t2)

    data = await tm.wait([t1.id, t2.id, t1.id, "nf", "nf"], timeout=None)
    assert [r["task_id"] for r in data["results"]] == [t1.id, t2.id, "nf"]


# ── 2026-12-28 跨层审计批次 3：_run_agent 识别 AgentDone(failed=True) 与 run_hit_limit 部分成果打捞 ──


@pytest.mark.asyncio
async def test_run_agent_marks_failed_when_agent_done_failed_true(tmp_path):
    tm = TaskManager(trace_dir=tmp_path / "tasks")

    class FailedDoneAgent:
        run_hit_limit = False
        messages = []

        async def run_stream(self, prompt):
            yield AgentDone(content="⚠ LLM 调用失败: 502 Bad Gateway", failed=True)

    task = await tm.create_and_run(prompt="分析模块", agent_loop=FailedDoneAgent())
    await task._async_task
    assert task.status == TaskStatus.FAILED
    assert "502 Bad Gateway" in task.result
    notifs = tm.drain_notifications()
    assert len(notifs) == 1 and notifs[0]["status"] == "failed"


@pytest.mark.asyncio
async def test_run_agent_marks_timeout_and_salvages_partial_when_run_hit_limit(tmp_path):
    tm = TaskManager(trace_dir=tmp_path / "tasks")

    class HitLimitAgent:
        max_iterations = 30
        run_hit_limit = True
        _iteration_limit_hit = True

        def __init__(self):
            self.conversation_store = None
            self.messages = [
                {"role": "user", "content": "调研全仓"},
                {
                    "role": "assistant",
                    "content": "已发现关键入口在 core/agent.py",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"core/agent.py"}'}},
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "content"},
                {
                    "role": "assistant",
                    "content": "⚠ 已达到迭代上限（30轮），自动停止。任务可能尚未完成——输入「继续」可接着做。",
                },
            ]

        async def run_stream(self, prompt):
            yield AgentDone(content=self.messages[-1]["content"], failed=False)

    task = await tm.create_and_run(prompt="调研全仓", agent_loop=HitLimitAgent())
    await task._async_task
    assert task.status == TaskStatus.TIMEOUT
    assert "read_file" in task.result
    assert "已发现关键入口在 core/agent.py" in task.result
    assert "输入「继续」可接着做" not in task.result
    assert str(tmp_path / "tasks") in task.result
