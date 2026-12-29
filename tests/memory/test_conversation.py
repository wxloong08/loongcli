from loongcli.memory.conversation import (
    ConversationStore,
    _project_sessions_dir,
    _path_to_slug,
    project_tasks_dir,
    project_tool_results_dir,
)


def test_path_to_slug(tmp_path):
    proj = tmp_path / "myproject"
    proj.mkdir()
    slug = _path_to_slug(proj)
    assert "myproject" in slug
    assert ":" not in slug
    assert "\\" not in slug


def test_project_tool_results_dir(tmp_path):
    """工具落盘目录：cwd 派生、与 sessions/tasks 平级隔离，只算路径不建目录。"""
    proj = tmp_path / "proj"
    proj.mkdir()
    d = project_tool_results_dir(proj)
    assert d.name == "tool_results"
    # 与 tasks 同一 project slug 目录下、互不覆盖
    assert d.parent == project_tasks_dir(proj).parent
    assert d != project_tasks_dir(proj)
    # 只算路径，不产生副作用（不建目录）
    assert not d.exists()


def test_project_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))

    dir_a = tmp_path / "project_a"
    dir_b = tmp_path / "project_b"
    dir_a.mkdir()
    dir_b.mkdir()

    path_a = _project_sessions_dir(dir_a)
    path_b = _project_sessions_dir(dir_b)
    assert path_a != path_b
    assert "projects" in str(path_a)

    cs_a = ConversationStore(project_dir=dir_a)
    cs_a.save([{"role": "user", "content": "in project A"}])

    cs_b = ConversationStore(project_dir=dir_b)
    cs_b.save([{"role": "user", "content": "in project B"}])

    assert len(cs_a.list_sessions()) == 1
    assert len(cs_b.list_sessions()) == 1
    assert cs_a.list_sessions()[0]["title"] == "in project A"
    assert cs_b.list_sessions()[0]["title"] == "in project B"


def test_save_and_load(tmp_path):
    cs = ConversationStore(base_dir=tmp_path)
    messages = [
        {"role": "system", "content": "you are helpful"},
        {"role": "user", "content": "hello world"},
        {"role": "assistant", "content": "hi there"},
    ]
    cs.save(messages)

    data = cs.load(cs.session_id)
    assert data is not None
    assert data["messages"] == messages
    assert data["meta"]["title"] == "hello world"
    assert data["meta"]["turn_count"] == 1


def test_list_sessions(tmp_path):
    cs1 = ConversationStore(base_dir=tmp_path)
    cs1.save([{"role": "user", "content": "first"}])
    cs2 = ConversationStore(base_dir=tmp_path)
    cs2.save([{"role": "user", "content": "second"}])

    sessions = cs2.list_sessions()
    assert len(sessions) == 2


def test_load_nonexistent(tmp_path):
    cs = ConversationStore(base_dir=tmp_path)
    assert cs.load("nonexistent") is None


def test_save_image_session_json_has_no_base64(tmp_path):
    """带图消息落盘：session JSON 只含 loongimg:// 引用，不含 base64（防膨胀）。"""
    from loongcli.core import messages as messages_mod
    from loongcli.core.messages import store_image

    p = tmp_path / "shot.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"x" * 1024)
    ref = store_image(str(p))

    store = ConversationStore(base_dir=tmp_path / "sessions")
    store.save([{"role": "user", "content": [
        {"type": "text", "text": "看图"},
        {"type": "image_url", "image_url": {"url": ref}},
    ]}])

    raw = store.session_path.read_text(encoding="utf-8")
    assert "data:image" not in raw
    assert "loongimg://" in raw
    # 往返一致：引用原样恢复
    loaded = store.load(store.session_id)
    assert loaded["messages"][0]["content"][1]["image_url"]["url"] == ref


def test_load_corrupt_file_returns_none(tmp_path):
    """损坏的会话 JSON 不应让 load/resume 抛异常，优雅降级为 None。"""
    store = ConversationStore(base_dir=tmp_path / "sessions")
    store.save([{"role": "user", "content": "hi"}])
    # 模拟非原子写崩溃残留：文件被截断成半个 JSON
    store.session_path.write_text('{"meta": {"session_id": "x"', encoding="utf-8")
    assert store.load(store.session_id) is None
    assert store.resume(store.session_id) is None
    assert store.resume_structured(store.session_id) is None


def test_save_is_atomic_no_tmp_left(tmp_path):
    """save 走 os.replace 原子落盘，成功后目录里不残留 .tmp。"""
    sessions = tmp_path / "sessions"
    store = ConversationStore(base_dir=sessions)
    store.save([{"role": "user", "content": "hi"}])
    store.save([{"role": "user", "content": "hi again"}])
    assert store.session_path.exists()
    leftover = [p.name for p in sessions.iterdir() if p.name.endswith(".tmp")]
    assert leftover == []
    # 内容仍可正常读回
    assert store.load(store.session_id)["messages"][-1]["content"] == "hi again"


# ── slug 跨平台：Linux/macOS 路径的 `/` 也要替换 ──

from loongcli.memory.conversation import _slug_from_str  # noqa: E402


def test_slug_posix_path_is_single_segment():
    # 曾经 "/app" 原样成了 slug，projects_root / "/app" 直接变成 /app，会话写进用户项目目录
    assert _slug_from_str("/app") == "app"
    assert _slug_from_str("/home/u/my-proj") == "home-u-my-proj"
    assert "/" not in _slug_from_str("/a/b/c")


def test_slug_windows_path_unchanged():
    # Windows 上已有的会话目录名不能变（否则历史会话全部「找不到」）
    assert _slug_from_str(r"D:\HKUDS\loongcli") == "D-HKUDS-loongcli"
    assert _slug_from_str(r"D:\dogfood\voice-input\runs\p4-2") == "D-dogfood-voice-input-runs-p4-2"


def test_posix_sessions_dir_stays_under_projects_root(monkeypatch, tmp_path):
    from loongcli.memory import conversation as c
    monkeypatch.setattr(c, "_projects_root", lambda: tmp_path / "projects")
    monkeypatch.setattr(c, "_path_to_slug", lambda p: c._slug_from_str("/app"))
    d = c._project_sessions_dir()
    assert d == tmp_path / "projects" / "app" / "sessions"


def test_resume_ignores_legacy_goal_meta(tmp_path):
    """旧会话文件里遗留的 meta.goal 字段读取时应平滑忽略、不崩溃。"""
    import json
    from loongcli.memory.conversation import ConversationStore
    store = ConversationStore(base_dir=tmp_path)
    store.save([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}])
    data = json.loads(store.session_path.read_text(encoding="utf-8"))
    data["meta"]["goal"] = {"plan_id": "p1", "description": "legacy", "status": "paused"}
    store.session_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    other = ConversationStore(base_dir=tmp_path)
    msgs = other.resume(store.session_id)
    assert len(msgs) == 2 and msgs[0]["content"] == "hi"


def test_title_has_no_memory_reminder(tmp_path):
    """会话标题不带记忆提醒行：新会话在 save 时去掉；磁盘上的旧标题在列出会话时去掉（2026-12-06 web 页面发现）。"""
    import json
    from loongcli.core.messages import MEMORY_REMINDER
    from loongcli.memory.conversation import ConversationStore, list_project_sessions
    store = ConversationStore(base_dir=tmp_path / "proj" / "sessions")
    store.save([{"role": "user", "content": "1+1 等于几？只回答数字。" + MEMORY_REMINDER}])
    assert store.meta["title"] == "1+1 等于几？只回答数字。"
    # 旧会话：标题里已经存着截断过的提醒残片
    old = json.loads(store.session_path.read_text(encoding="utf-8"))
    old["meta"]["title"] = ("1+1 等于几？只回答数字。" + MEMORY_REMINDER).replace("\n", " ").strip()[:60]
    store.session_path.write_text(json.dumps(old, ensure_ascii=False), encoding="utf-8")
    assert [s["title"] for s in store.list_sessions()] == ["1+1 等于几？只回答数字。"]          # TUI 会话选择器
    assert [s["title"] for s in list_project_sessions("proj", projects_root=tmp_path)] == ["1+1 等于几？只回答数字。"]  # web
    from loongcli.memory.conversation import load_session
    assert load_session("proj", store.session_id, projects_root=tmp_path)["meta"]["title"] == "1+1 等于几？只回答数字。"  # web 详情


def test_repair_dangling_tool_calls_and_resume_self_heals(tmp_path):
    """强关窗口导致未闭合 tool_calls 或孤儿 tool 消息落盘时，resume() 读时自愈补齐占位并剔除孤儿，防止 HTTP 400。"""
    import json
    from loongcli.memory.conversation import ConversationStore, repair_dangling_tool_calls

    broken = [
        {"role": "system", "content": "sys"},
        {"role": "tool", "tool_call_id": "orphan_head", "content": "bad"},
        {"role": "user", "content": "跑两个工具"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "tc_ok", "type": "function", "function": {"name": "read_file", "arguments": "{}"}},
                {"id": "tc_missing", "type": "function", "function": {"name": "shell", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "tc_ok", "content": "file ok"},
        {"role": "tool", "tool_call_id": "orphan_mid", "content": "stray"},
        {"role": "user", "content": "下一句"},
        {"role": "tool", "tool_call_id": "orphan_tail", "content": "stray2"},
    ]

    fixed = repair_dangling_tool_calls(broken)
    roles_and_ids = [(m["role"], m.get("tool_call_id"), m.get("_origin")) for m in fixed]
    assert roles_and_ids == [
        ("system", None, None),
        ("user", None, None),
        ("assistant", None, None),
        ("tool", "tc_ok", None),
        ("tool", "tc_missing", "abort"),
        ("user", None, None),
    ]
    patched = next(m for m in fixed if m.get("tool_call_id") == "tc_missing")
    assert patched["content"] == "[上次会话异常中断，该工具调用未完成]"

    # 验证 resume() 在 raw messages 与未过期 compact_messages 两条路径均过一遍自愈
    store = ConversationStore(base_dir=tmp_path / "sessions")
    store.save(broken)
    resumed_raw = ConversationStore(base_dir=tmp_path / "sessions").resume(store.session_id)
    assert [m.get("tool_call_id") for m in resumed_raw if m["role"] == "tool"] == ["tc_ok", "tc_missing"]

    store.save_compact(broken)
    resumed_compact = ConversationStore(base_dir=tmp_path / "sessions").resume(store.session_id)
    assert [m.get("tool_call_id") for m in resumed_compact if m["role"] == "tool"] == ["tc_ok", "tc_missing"]
    assert json.loads(json.dumps(resumed_compact))


def test_repair_strips_idless_tool_calls_and_tolerates_half_utf8_and_stale_running(tmp_path):
    """畸形无 id tool_calls 清洗、半截多字节 UTF-8 读取容错、save_compact 损坏容错与恢复附件 RUNNING 降级。"""
    from loongcli.core.attachments import ATTACHMENT_MARKER
    from loongcli.memory.conversation import ConversationStore, repair_dangling_tool_calls

    malformed = [
        {"role": "user", "content": f"{ATTACHMENT_MARKER}\n\n## 子任务状态\n- [运行中] sub999: 后台跑着时被强杀"},
        # 空壳无 id tool_calls 且无正文 → 整条剔除
        {"role": "assistant", "content": None, "tool_calls": [{"type": "function", "function": {"name": "x"}}]},
        # 既有无 id 畸形项、又有合法未闭合项 → 剔除无 id 项并为合法项补占位
        {"role": "assistant", "content": "说明", "tool_calls": [
            {"id": "", "type": "function", "function": {"name": "bad", "arguments": "{}"}},
            {"id": "tc_good", "type": "function", "function": {"name": "shell", "arguments": "{}"}},
        ]},
    ]
    healed = repair_dangling_tool_calls(malformed)
    assistant_msgs = [m for m in healed if m["role"] == "assistant"]
    assert len(assistant_msgs) == 1
    assert [tc["id"] for tc in assistant_msgs[0]["tool_calls"]] == ["tc_good"]
    assert [m["tool_call_id"] for m in healed if m["role"] == "tool"] == ["tc_good"]

    sessions_dir = tmp_path / "sessions"
    store = ConversationStore(base_dir=sessions_dir)
    store.save(malformed)
    resumed = ConversationStore(base_dir=sessions_dir).resume(store.session_id)
    assert "[已中断（上次会话已结束）] sub999:" in resumed[0]["content"]
    assert "[运行中]" not in resumed[0]["content"]

    # 模拟强杀留下半截多字节 UTF-8（非法尾部字节 \xe4\xb8）：load / list_sessions / save_compact 均不得抛 UnicodeDecodeError
    corrupt_path = sessions_dir / "badutf812345.json"
    corrupt_path.write_bytes(b'{"meta": {"session_id": "badutf812345", "title": "\xe4\xb8')
    bad_store = ConversationStore(base_dir=sessions_dir, session_id="badutf812345")
    assert bad_store.load("badutf812345") is None
    bad_store.save_compact([{"role": "user", "content": "x"}])  # 优雅空退不抛异常
    listed_ids = [s["session_id"] for s in store.list_sessions()]
    assert store.session_id in listed_ids and "badutf812345" not in listed_ids


def test_repair_dangling_tool_calls_merges_consecutive_users_after_dropping_empty_assistant():
    """删掉无有效 tool_calls 且无正文的空壳 assistant 后，原本前后的两条 user 必须合并，杜绝 resume 后连续 user 400。"""
    from loongcli.core.messages import is_real_user
    from loongcli.memory.conversation import repair_dangling_tool_calls

    broken = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "第一句真实提问"},
        {"role": "assistant", "content": None, "tool_calls": [{"type": "function", "function": {"name": "bad"}}]},
        {"role": "user", "content": "[上次通知]", "_origin": "notify"},
        {"role": "assistant", "content": "正常回复"},
    ]
    healed = repair_dangling_tool_calls(broken)
    assert [m["role"] for m in healed] == ["system", "user", "assistant"]
    assert "第一句真实提问" in healed[1]["content"] and "[上次通知]" in healed[1]["content"]
    assert is_real_user(healed[1]) is True
