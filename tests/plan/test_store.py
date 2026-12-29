import pytest
from loongcli.plan.store import PlanStore, Plan, PlanStep


@pytest.fixture
def store(tmp_path):
    return PlanStore(base_dir=tmp_path / "plans")


def test_create_and_load(store):
    plan = Plan(title="Refactor auth", steps=[
        PlanStep(index=0, description="Analyze current code"),
        PlanStep(index=1, description="Write tests"),
        PlanStep(index=2, description="Refactor"),
    ])
    store.save(plan)
    loaded = store.load(plan.id)
    assert loaded is not None
    assert loaded.title == "Refactor auth"
    assert len(loaded.steps) == 3
    assert loaded.steps[0].description == "Analyze current code"


def test_load_nonexistent(store):
    assert store.load("nope") is None


def test_delete(store):
    plan = Plan(title="Test")
    store.save(plan)
    assert store.delete(plan.id) is True
    assert store.load(plan.id) is None


def test_delete_nonexistent(store):
    assert store.delete("nope") is False


def test_list_plans(store):
    p1 = Plan(title="Plan A")
    p2 = Plan(title="Plan B", status="completed")
    store.save(p1)
    store.save(p2)
    all_plans = store.list_plans()
    assert len(all_plans) == 2
    active = store.list_plans(status="active")
    assert len(active) == 1
    assert active[0].title == "Plan A"


def test_get_active_plans(store):
    p1 = Plan(title="Active", status="active")
    p2 = Plan(title="Done", status="completed")
    store.save(p1)
    store.save(p2)
    active = store.get_active_plans()
    assert len(active) == 1
    assert active[0].title == "Active"


def test_progress(store):
    plan = Plan(title="Test", steps=[
        PlanStep(index=0, description="A", status="completed"),
        PlanStep(index=1, description="B", status="in_progress"),
        PlanStep(index=2, description="C", status="pending"),
        PlanStep(index=3, description="D", status="skipped"),
    ])
    done, total = plan.progress()
    assert done == 2
    assert total == 4


def test_format_summary():
    plan = Plan(title="Auth refactor", steps=[
        PlanStep(index=0, description="Analyze", status="completed", output="found 3 files"),
        PlanStep(index=1, description="Test", status="in_progress"),
        PlanStep(index=2, description="Refactor", status="pending"),
    ])
    summary = plan.format_summary()
    assert "Auth refactor" in summary
    assert "1/3" in summary
    assert "✓" in summary
    assert "◉" in summary
    assert "○" in summary
    assert "found 3 files" in summary


def test_format_for_prompt_empty(store):
    assert store.format_for_prompt() == ""


def test_format_for_prompt_with_active(store):
    plan = Plan(title="Test plan", steps=[
        PlanStep(index=0, description="Step A"),
    ])
    store.save(plan)
    text = store.format_for_prompt()
    assert "Test plan" in text
    assert "Step A" in text


def test_format_for_prompt_truncation(store):
    for i in range(20):
        p = Plan(title=f"Plan {i}", steps=[
            PlanStep(index=j, description=f"Step {j} " + "x" * 50)
            for j in range(10)
        ])
        store.save(p)
    text = store.format_for_prompt(max_chars=500)
    assert "还有" in text
    assert len(text) < 700


def test_persistence(tmp_path):
    base = tmp_path / "plans"
    s1 = PlanStore(base_dir=base)
    plan = Plan(title="Persist test", steps=[
        PlanStep(index=0, description="Do it"),
    ])
    s1.save(plan)

    s2 = PlanStore(base_dir=base)
    loaded = s2.load(plan.id)
    assert loaded is not None
    assert loaded.title == "Persist test"


def test_step_status_update(store):
    plan = Plan(title="Update test", steps=[
        PlanStep(index=0, description="First"),
        PlanStep(index=1, description="Second"),
    ])
    store.save(plan)

    loaded = store.load(plan.id)
    loaded.steps[0].status = "completed"
    loaded.steps[0].output = "done"
    store.save(loaded)

    reloaded = store.load(plan.id)
    assert reloaded.steps[0].status == "completed"
    assert reloaded.steps[0].output == "done"
    assert reloaded.steps[1].status == "pending"


def test_format_summary_is_markdown_list():
    """步骤必须是 markdown 列表项——单换行会被 Markdown 渲染折叠成一段（真机：审批面板糊成一行）。"""
    plan = Plan(title="T", steps=[
        PlanStep(index=0, description="改 a.py 的 f()，判据：pytest tests/a 全绿"),
        PlanStep(index=1, description="改 b.py", status="completed", output="+3 行"),
    ])
    lines = plan.format_summary().splitlines()
    assert lines[1] == ""                      # 标题后空行（markdown 段落分隔）
    assert lines[2].startswith("- ○ ")         # 列表项
    assert lines[3].startswith("- ✓ ")
    assert any("产出：+3 行" in l for l in lines)


def test_format_summary_marks_criteria_evidence():
    plan = Plan(title="T", steps=[
        PlanStep(index=0, description="录音", criteria=["WAV 头一致", "界面不写盘"], evidence=["test_wav ok", ""]),
    ])
    s = plan.format_summary()
    assert "判据 1 [✓] WAV 头一致" in s            # 对外编号从 1 起
    assert "判据 2 [○] 界面不写盘" in s
    assert "test_wav ok" not in s                    # 默认不回显证据原文
    assert "证据：test_wav ok" in plan.format_summary(show_evidence=True)


def test_evidence_normalized_to_criteria_length():
    """手改过的文件证据条数和判据不一致：补齐/截断，按下标取不越界。"""
    assert PlanStep(index=0, description="d", criteria=["a", "b"]).evidence == ["", ""]
    assert PlanStep(index=0, description="d", criteria=["a"], evidence=["x", "y"]).evidence == ["x"]


def _exec4_scale_plan() -> Plan:
    """exec-4 规模：8 步、每步 5 条长判据，完整摘要约 6500 字符。"""
    steps = [
        PlanStep(index=i, description=f"第 {i} 步：" + "实现并验证某个模块的具体改动内容" * 4,
                 status="completed" if i < 3 else "pending",
                 criteria=[f"判据{i}-{j}：" + "运行某条命令并看到某个具体输出" * 3 for j in range(5)],
                 evidence=[f"证据{i}-{j}" for j in range(5)] if i < 3 else [])
        for i in range(8)
    ]
    return Plan(title="Windows 语音输入 v1：P1+P2", steps=steps)


def test_format_for_prompt_never_drops_large_plan(store):
    """回归：判据让计划摘要超出 2000 字符预算后，曾被整份丢弃、只剩「... (还有 1 个活跃计划)」。"""
    plan = _exec4_scale_plan()
    assert len(plan.format_summary()) > 2000      # 完整版确实超预算
    store.save(plan)
    text = store.format_for_prompt(max_chars=2000)
    assert "Windows 语音输入 v1" in text
    assert "当前步骤 4 的判据" in text            # 当前步骤的判据在
    assert "判据3-0" in text
    assert "还有 1 个活跃计划" not in text
    assert len(text) <= 2000 + 40


def test_format_compact_only_expands_current_step():
    plan = _exec4_scale_plan()
    compact = plan.format_compact()
    assert "判据3-0" in compact
    assert "判据4-0" not in compact               # 后面步骤的判据不展开
    assert "判据0-0" not in compact               # 已完成步骤的判据不展开
    assert f"id {plan.id}" in compact


def test_format_for_prompt_truncates_oversized_first_plan(store):
    plan = Plan(title="超长", steps=[PlanStep(index=0, description="x" * 90, criteria=["y" * 3000])])
    store.save(plan)
    text = store.format_for_prompt(max_chars=500)
    assert "超长" in text
    assert "已截断" in text


def test_closure_problems():
    plan = Plan(title="T", steps=[
        PlanStep(index=0, description="a", status="completed", criteria=["c"], evidence=["e"]),
        PlanStep(index=1, description="b", status="completed", criteria=["c0", "c1"], evidence=["e", ""]),
        PlanStep(index=2, description="c", status="skipped"),
        PlanStep(index=3, description="d", status="in_progress"),
    ])
    problems = plan.closure_problems()
    assert len(problems) == 2
    assert "步骤 3 标了跳过但没写理由" in problems[0]    # 轻量化后不再因缺 evidence 拦已标 completed 的步骤
    assert "步骤 4 未完成" in problems[1]


# ── 活跃计划注入的清理（todo 28.2 第 1 项，2026-12-03）──
# 实测 loongcli 项目每个会话都注入 4 个 7 月的过时计划：2 个步骤全完成却一直是 active，2 个是同一任务重复创建


def _save_with_age(store, plan, days_ago: float):
    """save() 会把 updated_at 刷成现在，这里写完再改回去，模拟很久没动过的计划。"""
    from datetime import datetime, timedelta, timezone
    import json
    store.save(plan)
    path = store._path(plan.id)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["updated_at"] = (datetime.now(timezone.utc) - timedelta(days=days_ago)).isoformat()
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _two_steps(title, statuses=("pending", "pending")):
    return Plan(title=title, steps=[PlanStep(index=i, description=f"{title} 第 {i + 1} 步", status=st)
                                    for i, st in enumerate(statuses)])


def test_finished_active_plan_is_auto_completed(store):
    done = _two_steps("统计行数", ("completed", "skipped"))
    store.save(done)
    assert store.get_active_plans() == []
    assert store.load(done.id).status == "completed"  # 落盘了，不只是这次不显示
    assert store.format_for_prompt() == ""


def test_empty_plan_is_not_auto_completed(store):
    """没有步骤的计划不算「全部完成」。"""
    empty = Plan(title="空计划")
    store.save(empty)
    assert [p.id for p in store.get_active_plans()] == [empty.id]


def test_stale_plan_not_injected_but_still_active(store):
    old = _two_steps("五个月前的计划")
    _save_with_age(store, old, days_ago=150)
    fresh = _two_steps("今天的计划")
    store.save(fresh)
    text = store.format_for_prompt()
    assert "今天的计划" in text and "五个月前的计划" not in text
    # 不改状态：plan get 仍能查到，不丢东西
    assert {p.id for p in store.get_active_plans()} == {old.id, fresh.id}


def test_duplicate_active_plans_injected_once(store):
    a = _two_steps("统计 loongcli 行数")
    _save_with_age(store, a, days_ago=1)
    b = _two_steps("统计 loongcli 行数")
    store.save(b)
    text = store.format_for_prompt()
    assert text.count("完成，id ") == 1  # 每个计划的标题行带一次「完成，id」
    assert b.id in text  # 留最新那个


def test_duplicate_kept_by_updated_at_not_file_mtime(store):
    """「留最新」按计划的 updated_at，不按文件 mtime（Windows 上 mtime 可能并列）。"""
    import os
    a = _two_steps("同一个计划")
    store.save(a)
    b = _two_steps("同一个计划")
    _save_with_age(store, b, days_ago=1)        # b 的内容更旧
    os.utime(store._path(b.id), (2e9, 2e9))      # 但 b 的文件 mtime 更新
    text = store.format_for_prompt()
    assert a.id in text and b.id not in text


def test_draft_plan_never_leaks_into_active_or_prompt_nor_auto_completes(store):
    """规划期落盘后强关窗口遗留的 draft 草稿，绝不注入新会话系统提示，也不会被自动改写为 completed。"""
    from loongcli.plan.store import PLAN_STATUSES

    assert "draft" in PLAN_STATUSES
    draft = Plan(
        title="未批准草稿",
        status="draft",
        steps=[PlanStep(index=0, description="步骤1", status="completed")],
    )
    store.save(draft)

    assert store.get_active_plans() == []
    assert store.format_for_prompt() == ""
    assert store.load(draft.id).status == "draft"


def test_stale_orphan_draft_auto_abandoned_after_24h(store):
    """超过 24 小时的孤儿 draft 在读时自动标为 abandoned 落盘；未超 24 小时的 draft 保持不变。"""
    stale_draft = Plan(title="昨日崩溃遗留草稿", status="draft", steps=[PlanStep(index=0, description="A")])
    fresh_draft = Plan(title="刚建的草稿", status="draft", steps=[PlanStep(index=0, description="B")])
    _save_with_age(store, stale_draft, days_ago=1.1)  # ~26.4 小时
    _save_with_age(store, fresh_draft, days_ago=0.2)  # ~4.8 小时

    assert store.get_active_plans() == []
    assert store.load(stale_draft.id).status == "abandoned"
    assert store.load(fresh_draft.id).status == "draft"


def test_atomic_save_and_corrupt_load_returns_none(store):
    """save 原子替换不留 .tmp；半截/非对象/坏结构 JSON 在 load 与 list_plans 中安全容错。"""
    plan = Plan(title="原子写测试", steps=[PlanStep(index=0, description="step")])
    store.save(plan)
    assert not [p for p in store.base_dir.iterdir() if p.name.endswith(".tmp")]

    (store.base_dir / "truncated.json").write_text('{"id": "truncated", "title": ', encoding="utf-8")
    (store.base_dir / "not_dict.json").write_text("[1, 2, 3]", encoding="utf-8")
    (store.base_dir / "bad_steps.json").write_text('{"id": "bad_steps", "steps": "oops"}', encoding="utf-8")

    assert store.load("truncated") is None
    assert store.load("not_dict") is None
    assert store.load("bad_steps") is None
    assert [p.id for p in store.list_plans()] == [plan.id]
