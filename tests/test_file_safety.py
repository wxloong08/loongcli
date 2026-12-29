"""文件安全四件套的单测：写前语法校验、读后写硬闸、checkpoint 会话级留存。

背景见 tasks/todo.md（2026-07-16 批）：事故根因是「凭记忆重写整文件 +
写前无备份」，防御必须是确定性代码闸门，不靠 LLM 自觉。
"""
import pytest
from pathlib import Path

from loongcli.tools.syntax_check import check_syntax
from loongcli.tools.write_file import WriteFileTool
from loongcli.tools.edit_file import EditFileTool
from loongcli.tools.base import ToolRegistry
from loongcli.core.agent import AgentLoop
import loongcli.core.checkpoint as checkpoint_mod
from loongcli.core.checkpoint import CheckpointManager


# ---------- 写前语法校验 ----------

class TestCheckSyntax:
    def test_valid_json(self):
        assert check_syntax("a.json", '{"k": 1}') is None

    def test_invalid_json(self):
        err = check_syntax("a.json", '{"k": 1,}')
        assert err and "JSON" in err

    def test_jsonc_conventions_skipped(self):
        # 带注释的 JSONC 是合法用法，严格解析会误杀
        assert check_syntax("tsconfig.json", '// c\n{"k": 1,}') is None
        assert check_syntax(r"proj\.vscode\settings.json", '// c\n{}') is None
        assert check_syntax("a.jsonc", '// c\n{}') is None

    def test_python(self):
        assert check_syntax("a.py", "x = 1\n") is None
        err = check_syntax("a.py", "def f(:\n")
        assert err and "Python" in err

    def test_toml_and_yaml(self):
        assert check_syntax("a.toml", 'k = "v"') is None
        assert check_syntax("a.toml", "k = = 1") is not None
        assert check_syntax("a.yaml", "k: v\n") is None
        assert check_syntax("a.yaml", "k: [1, 2\n") is not None
        # 多文档 YAML（--- 分隔）合法
        assert check_syntax("a.yml", "---\na: 1\n---\nb: 2\n") is None

    def test_unknown_extensions_pass(self):
        assert check_syntax("a.md", "{broken json —无所谓") is None
        assert check_syntax("a.txt", "def f(:") is None

    def test_yaml_custom_tags_allowed_and_real_syntax_errors_caught(self):
        # 缺陷 14：CloudFormation !Ref、GitLab CI !reference、Home Assistant !secret 等自定义 tag 合法
        assert check_syntax("cfn.yaml", "VpcId: !Ref MyVPC\n") is None
        assert check_syntax(".gitlab-ci.yml", "script:\n  - !reference [.setup, script]\n") is None
        assert check_syntax("configuration.yaml", "api_key: !secret my_key\n") is None
        # 真正的语法错误与未定义别名依然被拦截并带行列信息
        err_syntax = check_syntax("bad.yaml", "a: [1, 2\n")
        assert err_syntax and "第 2 行" in err_syntax
        err_alias = check_syntax("alias.yaml", "a: *missing_anchor\n")
        assert err_alias and "missing_anchor" in err_alias

    def test_python_nul_byte_and_deep_recursion(self):
        # 缺陷 15：含 NUL 字节时不输出「第 None 行」；超深表达式链捕获 RecursionError 返回语法错误
        err_nul = check_syntax("a.py", "x = 1\x00\n")
        assert err_nul and "Python 语法错误" in err_nul and "None" not in err_nul

        deep_expr = "x = " + "+".join(["1"] * 5000)
        err_rec = check_syntax("a.py", deep_expr)
        assert err_rec and "Python 语法错误" in err_rec


class TestWriteFileValidation:
    async def test_invalid_json_rejected_not_created(self, tmp_path):
        target = tmp_path / "cfg.json"
        result = await WriteFileTool().execute(path=str(target), content='{"k": 1,}')
        assert "拒绝写入" in result
        assert not target.exists()

    async def test_invalid_overwrite_rejected_unchanged(self, tmp_path):
        target = tmp_path / "cfg.json"
        target.write_text('{"ok": true}', encoding="utf-8")
        result = await WriteFileTool().execute(path=str(target), content="{bad")
        assert "拒绝写入" in result
        assert target.read_text(encoding="utf-8") == '{"ok": true}'

    async def test_valid_json_written(self, tmp_path):
        target = tmp_path / "cfg.json"
        result = await WriteFileTool().execute(path=str(target), content='{"k": 1}')
        assert "成功" in result
        assert target.exists()


class TestEditFileValidation:
    async def test_breaking_valid_py_rejected(self, tmp_path):
        target = tmp_path / "m.py"
        target.write_text("x = 1\n", encoding="utf-8")
        result = await EditFileTool().execute(
            path=str(target), old_string="x = 1", new_string="x = (",
        )
        assert "拒绝写入" in result
        assert target.read_text(encoding="utf-8") == "x = 1\n"

    async def test_repairing_broken_json_allowed(self, tmp_path):
        # 原内容本就非法 → 放行任意编辑，避免锁死修复路径
        target = tmp_path / "b.json"
        target.write_text('{"k": 1,}', encoding="utf-8")
        result = await EditFileTool().execute(
            path=str(target), old_string='1,}', new_string='1}',
        )
        assert "成功" in result
        assert target.read_text(encoding="utf-8") == '{"k": 1}'

    async def test_valid_to_valid_edit_passes(self, tmp_path):
        target = tmp_path / "m.py"
        target.write_text("x = 1\n", encoding="utf-8")
        result = await EditFileTool().execute(
            path=str(target), old_string="x = 1", new_string="x = 2",
        )
        assert "成功" in result
        assert target.read_text(encoding="utf-8") == "x = 2\n"


# ---------- 读后写硬闸（agent 层） ----------

def _make_agent() -> AgentLoop:
    # __init__ 只存引用不调用，哑对象即可
    return AgentLoop(llm=object(), tool_registry=ToolRegistry(), permission_checker=object())


class TestReadBeforeWriteGate:
    def test_blind_write_existing_blocked(self, tmp_path):
        f = tmp_path / "a.txt"
        f.write_text("原内容", encoding="utf-8")
        agent = _make_agent()
        err = agent._check_write_gate("write_file", {"path": str(f)})
        assert err and "未读取过" in err

    def test_write_after_read_allowed(self, tmp_path):
        f = tmp_path / "a.txt"
        f.write_text("原内容", encoding="utf-8")
        agent = _make_agent()
        agent._record_file_state(str(f))
        assert agent._check_write_gate("write_file", {"path": str(f)}) is None
        assert agent._check_write_gate("edit_file", {"path": str(f)}) is None

    def test_external_modification_blocked(self, tmp_path):
        f = tmp_path / "a.txt"
        f.write_text("原内容", encoding="utf-8")
        agent = _make_agent()
        agent._record_file_state(str(f))
        f.write_text("外部改动后的内容——更长以保证 size 变化", encoding="utf-8")
        err = agent._check_write_gate("write_file", {"path": str(f)})
        assert err and "外部修改" in err

    def test_new_file_allowed(self, tmp_path):
        agent = _make_agent()
        assert agent._check_write_gate("write_file", {"path": str(tmp_path / "new.txt")}) is None

    def test_non_modify_tools_pass(self, tmp_path):
        f = tmp_path / "a.txt"
        f.write_text("x", encoding="utf-8")
        agent = _make_agent()
        assert agent._check_write_gate("read_file", {"path": str(f)}) is None
        assert agent._check_write_gate("shell", {"command": "ls"}) is None

    def test_case_insensitive_key(self, tmp_path):
        # Windows 路径大小写不敏感：读时小写、写时大写应视为同一文件
        f = tmp_path / "a.txt"
        f.write_text("x", encoding="utf-8")
        agent = _make_agent()
        agent._record_file_state(str(f).lower())
        assert agent._check_write_gate("write_file", {"path": str(f).upper()}) is None


# ---------- checkpoint 会话级留存 + restore(keep=True) ----------

@pytest.fixture
def ckpt_mgr(tmp_path, monkeypatch):
    """备份目录重定向到临时目录，防止测试触碰真实 ~/.loongcli/checkpoints/。"""
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    return CheckpointManager(cwd=tmp_path)


class TestCheckpointRetention:
    def test_list_returns_metadata_newest_first(self, tmp_path, ckpt_mgr):
        f = tmp_path / "a.txt"
        f.write_text("v1", encoding="utf-8")
        id1 = ckpt_mgr.save([str(f)], label="第一次")
        f.write_text("v2", encoding="utf-8")
        id2 = ckpt_mgr.save([str(f)])
        snaps = ckpt_mgr.list_checkpoints()
        assert [s["id"] for s in snaps] == [id2, id1]
        assert snaps[1]["label"] == "第一次"
        assert snaps[0]["files"] == [str(f)]
        assert snaps[0]["created_at"] is not None

    def test_restore_keep_preserves_snapshot(self, tmp_path, ckpt_mgr):
        f = tmp_path / "a.txt"
        f.write_text("v1", encoding="utf-8")
        ckpt_id = ckpt_mgr.save([str(f)])
        f.write_text("v2", encoding="utf-8")

        assert ckpt_mgr.restore(ckpt_id, keep=True)
        assert f.read_text(encoding="utf-8") == "v1"
        # 快照仍在，可重复回滚
        assert any(s["id"] == ckpt_id for s in ckpt_mgr.list_checkpoints())
        f.write_text("v3", encoding="utf-8")
        assert ckpt_mgr.restore(ckpt_id, keep=True)
        assert f.read_text(encoding="utf-8") == "v1"

    def test_restore_default_removes_snapshot(self, tmp_path, ckpt_mgr):
        f = tmp_path / "a.txt"
        f.write_text("v1", encoding="utf-8")
        ckpt_id = ckpt_mgr.save([str(f)])
        f.write_text("v2", encoding="utf-8")
        assert ckpt_mgr.restore(ckpt_id)
        assert f.read_text(encoding="utf-8") == "v1"
        assert not any(s["id"] == ckpt_id for s in ckpt_mgr.list_checkpoints())

    def test_max_checkpoints_evicts_oldest(self, tmp_path, ckpt_mgr, monkeypatch):
        monkeypatch.setattr(checkpoint_mod, "MAX_CHECKPOINTS", 3)
        f = tmp_path / "a.txt"
        ids = []
        for i in range(4):
            f.write_text(f"v{i}", encoding="utf-8")
            ids.append(ckpt_mgr.save([str(f)]))
        remaining = [s["id"] for s in ckpt_mgr.list_checkpoints()]
        assert ids[0] not in remaining
        assert set(ids[1:]) == set(remaining)


# ---------- 2026-12-28 跨层审计批次 3：Windows 原子写 os.replace 瞬时锁短退避重试 ----------


def test_atomic_writes_retry_transient_permission_error_across_all_four_stores(tmp_path, monkeypatch):
    """模拟并发读或 Defender 扫描导致前 2 次 os.replace 抛 PermissionError，四处原子写均退避成功且零 .tmp 残留；
    持续失败超重试次数时清理 .tmp 并原样抛出 PermissionError。"""
    import os as _os
    import loongcli.core.fs as fs_mod
    from loongcli.core.config import atomic_write_config
    from loongcli.memory.conversation import ConversationStore
    from loongcli.memory.markdown_store import MarkdownMemoryStore
    from loongcli.plan.store import Plan, PlanStep, PlanStore

    monkeypatch.setattr(fs_mod.time, "sleep", lambda _: None)
    real_replace = _os.replace

    def _run_with_flaky_failures(fail_times: int, fn):
        calls = {"n": 0}

        def flaky_replace(src, dst):
            calls["n"] += 1
            if calls["n"] <= fail_times:
                raise PermissionError(13, "另一个程序正在使用此文件")
            return real_replace(src, dst)

        monkeypatch.setattr(fs_mod.os, "replace", flaky_replace)
        fn()
        return calls["n"]

    # 1. ConversationStore
    conv = ConversationStore(base_dir=tmp_path / "sessions")
    assert _run_with_flaky_failures(2, lambda: conv.save([{"role": "user", "content": "hi"}])) == 3
    assert conv.load(conv.session_id)["messages"][0]["content"] == "hi"

    # 2. PlanStore
    ps = PlanStore(base_dir=tmp_path / "plans")
    plan = Plan(title="p", steps=[PlanStep(index=0, description="s")])
    assert _run_with_flaky_failures(2, lambda: ps.save(plan)) == 3
    assert ps.load(plan.id).title == "p"

    # 3. MarkdownMemoryStore（含记忆文件 + MEMORY.md 索引两次原子写）
    ms = MarkdownMemoryStore(base_dir=tmp_path / "mem")
    assert _run_with_flaky_failures(2, lambda: ms.save("k1", "desc", "project", "body")) >= 3
    assert ms.load("k1")["content"] == "body"

    # 4. atomic_write_config
    cfg_path = tmp_path / "cfg" / "config.json"
    assert _run_with_flaky_failures(3, lambda: atomic_write_config(cfg_path, '{"ok": true}\n')) == 4
    assert cfg_path.read_text(encoding="utf-8") == '{"ok": true}\n'

    # 持续失败（超 3 次重试）：抛出异常且不残留 .tmp
    monkeypatch.setattr(fs_mod.os, "replace", lambda s, d: (_ for _ in ()).throw(PermissionError("locked")))
    with pytest.raises(PermissionError):
        atomic_write_config(cfg_path, '{"ok": false}\n')
    assert list(cfg_path.parent.glob("*.tmp")) == []


def test_atomic_write_text_enforces_lf_newlines_on_all_platforms(tmp_path):
    """Windows 下 atomic_write_text 必须以 LF (\\n) 落盘，防止 MEMORY.md 等文件被转写为 CRLF (\\r\\n)。"""
    from loongcli.core.fs import atomic_write_text

    target = tmp_path / "index.md"
    atomic_write_text(target, "line1\nline2\n")
    raw = target.read_bytes()
    assert b"\r\n" not in raw
    assert raw == b"line1\nline2\n"
