from __future__ import annotations

import pytest
from pathlib import Path
from loongcli.memory.markdown_store import MarkdownMemoryStore


@pytest.fixture
def store(tmp_path: Path) -> MarkdownMemoryStore:
    return MarkdownMemoryStore(base_dir=tmp_path)


# ---- 1. save creates file ----

def test_save_creates_md_file(store: MarkdownMemoryStore, tmp_path: Path):
    store.save("my-note", "A test note", "project", "Hello world")
    assert (tmp_path / "my-note.md").exists()


# ---- 2. save writes frontmatter ----

def test_save_writes_frontmatter(store: MarkdownMemoryStore, tmp_path: Path):
    store.save("my-note", "A test note", "project", "Hello world")
    content = (tmp_path / "my-note.md").read_text(encoding="utf-8")
    assert content.startswith("---\n")
    assert "name: my-note" in content
    assert "description: A test note" in content
    assert "type: project" in content
    assert "created_at:" in content
    assert "updated_at:" in content
    assert "Hello world" in content


# ---- 3. load round-trip ----

def test_load_returns_memory(store: MarkdownMemoryStore):
    store.save("roundtrip", "desc here", "user", "Body text")
    mem = store.load("roundtrip")
    assert mem is not None
    assert mem["name"] == "roundtrip"
    assert mem["description"] == "desc here"
    assert mem["type"] == "user"
    assert mem["content"] == "Body text"
    assert "created_at" in mem
    assert "updated_at" in mem


# ---- 4. load nonexistent ----

def test_load_nonexistent(store: MarkdownMemoryStore):
    assert store.load("does-not-exist") is None


# ---- 5. update overwrites content, preserves created_at ----

def test_update_overwrites_content(store: MarkdownMemoryStore):
    store.save("updatable", "first version", "project", "Content v1")
    mem1 = store.load("updatable")
    created = mem1["created_at"]

    store.save("updatable", "second version", "project", "Content v2")
    mem2 = store.load("updatable")
    assert mem2["content"] == "Content v2"
    assert mem2["description"] == "second version"
    assert mem2["created_at"] == created
    assert mem2["updated_at"] >= created


# ---- 6. delete ----

def test_delete(store: MarkdownMemoryStore, tmp_path: Path):
    store.save("to-delete", "will be deleted", "project", "Bye")
    assert store.delete("to-delete") is True
    assert not (tmp_path / "to-delete.md").exists()
    assert store.load("to-delete") is None


def test_delete_nonexistent(store: MarkdownMemoryStore):
    assert store.delete("ghost") is False


# ---- 7. list_all ----

def test_list_all(store: MarkdownMemoryStore):
    store.save("note-a", "desc a", "user", "aaa")
    store.save("note-b", "desc b", "project", "bbb")
    store.save("note-c", "desc c", "feedback", "ccc")
    items = store.list_all()
    names = {item["name"] for item in items}
    assert names == {"note-a", "note-b", "note-c"}
    assert len(items) == 3


# ---- 8. list by type ----

def test_list_by_type(store: MarkdownMemoryStore):
    store.save("note-a", "desc a", "user", "aaa")
    store.save("note-b", "desc b", "project", "bbb")
    store.save("note-c", "desc c", "user", "ccc")
    users = store.list_all(type_filter="user")
    assert len(users) == 2
    assert all(item["type"] == "user" for item in users)


# ---- 9. invalid type defaults to project ----

def test_invalid_type_defaults_to_project(store: MarkdownMemoryStore):
    store.save("bad-type", "desc", "banana", "content")
    mem = store.load("bad-type")
    assert mem["type"] == "project"


# ---- 10. name sanitization ----

def test_name_sanitization(store: MarkdownMemoryStore, tmp_path: Path):
    returned = store.save("hello world!@#$%", "desc", "project", "body")
    assert returned == "hello-world"
    assert (tmp_path / "hello-world.md").exists()
    mem = store.load("hello-world")
    assert mem is not None
    assert mem["content"] == "body"


def test_name_sanitization_unicode(store: MarkdownMemoryStore, tmp_path: Path):
    returned = store.save("my/file\\name:test", "desc", "project", "body")
    # slashes, backslashes, colons replaced with dashes
    assert "/" not in returned
    assert "\\" not in returned
    assert ":" not in returned
    assert (tmp_path / f"{returned}.md").exists()


# ---- 11. index rebuilt on save ----

def test_index_rebuilt_on_save(store: MarkdownMemoryStore, tmp_path: Path):
    store.save("indexed", "my description", "project", "content")
    index_path = tmp_path / "MEMORY.md"
    assert index_path.exists()
    index_text = index_path.read_text(encoding="utf-8")
    assert "indexed" in index_text
    assert "my description" in index_text


def test_index_rebuilt_on_delete(store: MarkdownMemoryStore, tmp_path: Path):
    store.save("keep", "keeper", "project", "content")
    store.save("remove", "remover", "project", "content")
    store.delete("remove")
    index_text = (tmp_path / "MEMORY.md").read_text(encoding="utf-8")
    assert "keep" in index_text
    assert "remove" not in index_text


def test_index_line_capped_to_150(store: MarkdownMemoryStore, tmp_path: Path):
    store.save("my-memory", "x" * 5000, "project", "body")
    index_text = (tmp_path / "MEMORY.md").read_text(encoding="utf-8")
    lines = index_text.strip().split("\n")
    for line in lines:
        assert len(line) <= 150


# ---- 12. get_index empty ----

def test_get_index_empty(store: MarkdownMemoryStore):
    assert store.get_index() == ""


# ---- 13. get_index truncation ----

def test_get_index_truncation(store: MarkdownMemoryStore):
    for i in range(100):
        store.save(f"note-{i:03d}", f"description for note {i} " + "x" * 50, "project", "body")
    index = store.get_index(max_bytes=500)
    raw_bytes = index.encode("utf-8")
    assert len(raw_bytes) <= 500 + 300
    assert "索引已截断" in index


# ---- Extra edge cases ----

def test_save_returns_sanitized_name(store: MarkdownMemoryStore):
    result = store.save("Simple-Name_123", "desc", "project", "body")
    assert result == "Simple-Name_123"


def test_content_with_frontmatter_delimiters(store: MarkdownMemoryStore):
    """Content containing --- should not break parsing."""
    store.save("tricky", "desc", "project", "Line 1\n---\nLine 2\n---\nLine 3")
    mem = store.load("tricky")
    assert mem is not None
    assert "Line 1" in mem["content"]
    assert "Line 3" in mem["content"]


def test_description_with_colon(store: MarkdownMemoryStore):
    """Descriptions containing colons should survive round-trip."""
    store.save("colon-test", "key: value style desc", "project", "body")
    mem = store.load("colon-test")
    assert mem["description"] == "key: value style desc"


def test_list_all_excludes_memory_index(store: MarkdownMemoryStore, tmp_path: Path):
    """MEMORY.md should never appear in list_all results."""
    store.save("real-note", "desc", "project", "body")
    items = store.list_all()
    names = {item["name"] for item in items}
    assert "MEMORY" not in names
    assert "real-note" in names


# ---- Dedup tests ----

def test_dedup_merges_identical_description(store: MarkdownMemoryStore):
    store.save("git-rule", "dev master branch strategy for GitHub", "feedback", "use dev for dev")
    store.save("git-workflow", "dev master branch strategy for GitHub", "feedback", "use dev for dev, master for push")
    items = store.list_all()
    assert len(items) == 1
    mem = store.load("git-rule")
    assert "master for push" in mem["content"]


def test_dedup_preserves_different_descriptions(store: MarkdownMemoryStore):
    store.save("mem-a", "Python is my main language", "user", "a")
    store.save("mem-b", "I prefer Rust for systems programming", "user", "b")
    assert len(store.list_all()) == 2


def test_dedup_no_match_below_threshold(store: MarkdownMemoryStore):
    store.save("mem-a", "the cat sat on the mat", "project", "a")
    store.save("mem-b", "dogs are great companions", "project", "b")
    assert len(store.list_all()) == 2


def test_dedup_does_not_merge_across_types(store: MarkdownMemoryStore):
    """Identical descriptions but different types must not clobber each other.

    Guards the data-loss path: without the same-type guard in save(), the second
    write would redirect onto the first and overwrite its content.
    """
    store.save("a-user", "branch strategy notes", "user", "user content")
    store.save("a-project", "branch strategy notes", "project", "project content")
    assert len(store.list_all()) == 2
    assert store.load("a-user")["content"] == "user content"
    assert store.load("a-project")["content"] == "project content"


def test_persistence_across_instances(tmp_path: Path):
    """Data written by one instance is readable by another."""
    s1 = MarkdownMemoryStore(base_dir=tmp_path)
    s1.save("persist", "persistent note", "feedback", "important content")

    s2 = MarkdownMemoryStore(base_dir=tmp_path)
    mem = s2.load("persist")
    assert mem is not None
    assert mem["content"] == "important content"
    assert mem["type"] == "feedback"


# ---- Aging trim tests ----

def _write_memory_file(path: Path, name: str, description: str, mem_type: str, updated_at: str):
    """Write a memory file directly with a specific updated_at date."""
    content = f"""---
name: {name}
description: {description}
type: {mem_type}
created_at: {updated_at}
updated_at: {updated_at}
---

body content
"""
    path.write_text(content, encoding="utf-8")


def test_index_includes_old_project(tmp_path: Path):
    """旧的 project 记忆也进索引（2026-12-02 todo 27.3b：自动召回默认关，被裁掉的记忆就再也浮不出来）。"""
    from datetime import datetime, timezone, timedelta
    store = MarkdownMemoryStore(base_dir=tmp_path)
    _write_memory_file(
        tmp_path / "old-proj.md", "old-proj", "old project", "project",
        "2020-01-01T00:00:00+00:00",
    )
    recent = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    _write_memory_file(
        tmp_path / "fresh.md", "fresh", "fresh ref", "reference", recent,
    )
    store._rebuild_index()
    index = (tmp_path / "MEMORY.md").read_text(encoding="utf-8")
    assert "old-proj" in index
    assert "fresh" in index


def test_index_includes_recent_project(tmp_path: Path):
    from datetime import datetime, timezone, timedelta
    store = MarkdownMemoryStore(base_dir=tmp_path)
    recent = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    _write_memory_file(
        tmp_path / "recent-proj.md", "recent-proj", "recent", "project", recent,
    )
    store._rebuild_index()
    index = (tmp_path / "MEMORY.md").read_text(encoding="utf-8")
    assert "recent-proj" in index


def test_index_keeps_old_user_memory(tmp_path: Path):
    store = MarkdownMemoryStore(base_dir=tmp_path)
    _write_memory_file(
        tmp_path / "old-user.md", "old-user", "old user pref", "user",
        "2020-01-01T00:00:00+00:00",
    )
    store._rebuild_index()
    index = (tmp_path / "MEMORY.md").read_text(encoding="utf-8")
    assert "old-user" in index


def test_index_keeps_old_feedback_memory(tmp_path: Path):
    store = MarkdownMemoryStore(base_dir=tmp_path)
    _write_memory_file(
        tmp_path / "old-fb.md", "old-fb", "old feedback", "feedback",
        "2020-01-01T00:00:00+00:00",
    )
    store._rebuild_index()
    index = (tmp_path / "MEMORY.md").read_text(encoding="utf-8")
    assert "old-fb" in index


def test_stale_entries_still_in_list_all(tmp_path: Path):
    store = MarkdownMemoryStore(base_dir=tmp_path)
    _write_memory_file(
        tmp_path / "stale-proj.md", "stale-proj", "stale", "project",
        "2020-01-01T00:00:00+00:00",
    )
    items = store.list_all()
    names = {item["name"] for item in items}
    assert "stale-proj" in names


def test_index_kept_when_all_entries_old(tmp_path: Path):
    """全是旧记忆时索引照样生成（此前会整份删掉，等于这些记忆对模型不可见）。"""
    store = MarkdownMemoryStore(base_dir=tmp_path)
    _write_memory_file(
        tmp_path / "stale.md", "stale", "only stale", "reference",
        "2020-01-01T00:00:00+00:00",
    )
    store._rebuild_index()
    assert "stale" in (tmp_path / "MEMORY.md").read_text(encoding="utf-8")


# ---- index_is_complete (auto-recall gating) tests ----

def test_index_complete_when_empty(tmp_path: Path):
    store = MarkdownMemoryStore(base_dir=tmp_path)
    assert store.index_is_complete() is True


def test_index_complete_when_all_fresh(tmp_path: Path):
    store = MarkdownMemoryStore(base_dir=tmp_path)
    store.save("a", "first decision", "project", "x")
    store.save("b", "user is a dev", "user", "y")
    assert store.index_is_complete() is True


def test_index_complete_with_old_entries(tmp_path: Path):
    """旧记忆不再被裁，索引仍是完整的。"""
    from datetime import datetime, timezone, timedelta
    store = MarkdownMemoryStore(base_dir=tmp_path)
    recent = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
    _write_memory_file(tmp_path / "fresh.md", "fresh", "fresh ref", "reference", recent)
    _write_memory_file(
        tmp_path / "old-proj.md", "old-proj", "old project", "project",
        "2020-01-01T00:00:00+00:00",
    )
    store._rebuild_index()
    assert store.index_is_complete() is True


def test_missing_updated_at_not_stale(tmp_path: Path):
    """Entries without updated_at should not be considered stale."""
    store = MarkdownMemoryStore(base_dir=tmp_path)
    (tmp_path / "no-date.md").write_text("""---
name: no-date
description: missing date
type: project
---

body
""", encoding="utf-8")
    store._rebuild_index()
    index = (tmp_path / "MEMORY.md").read_text(encoding="utf-8")
    assert "no-date" in index


def test_frontmatter_quotes_and_backslashes_are_valid_yaml(tmp_path: Path):
    """含嵌套双引号、冒号、Windows 反斜杠的 description 落盘后必须是合法 YAML 且往返无损。"""
    import yaml

    store = MarkdownMemoryStore(base_dir=tmp_path)
    tricky = '"看/查看历史会话"指本地.jsonl：备份放 Documents\\claude-backups\\，非 Boss 线程'
    store.save("tricky-quote", tricky, "feedback", "正文内容")

    raw = (tmp_path / "tricky-quote.md").read_text(encoding="utf-8")
    fm_block = raw.split("---", 2)[1]
    parsed_yaml = yaml.safe_load(fm_block)
    assert parsed_yaml["description"] == tricky
    assert parsed_yaml["type"] == "feedback"

    loaded = store.load("tricky-quote")
    assert loaded["description"] == tricky
    assert loaded["type"] == "feedback"


# ---- 安全防护：保留名 MEMORY（大小写无关）、路径穿越、sanitize 一致性 ----

def test_save_rejects_reserved_memory_name_case_insensitive(store: MarkdownMemoryStore):
    for bad in ("MEMORY", "memory", "Memory", "---memory---"):
        with pytest.raises(ValueError, match="reserved"):
            store.save(bad, "desc", "project", "body")


def test_delete_and_load_match_sanitized_name(store: MarkdownMemoryStore):
    saved = store.save("User Role", "role desc", "user", "Senior dev")
    assert saved == "User-Role"
    loaded = store.load(" User Role ")
    assert loaded is not None and loaded["content"] == "Senior dev"
    assert store.delete("User Role") is True
    assert store.load("User-Role") is None


def test_delete_and_load_protect_memory_index_case_insensitive(store: MarkdownMemoryStore, tmp_path: Path):
    store.save("real-note", "desc", "project", "body")
    index_before = (tmp_path / "MEMORY.md").read_text(encoding="utf-8")
    for bad in ("MEMORY", "memory", " Memory "):
        assert store.load(bad) is None
        assert store.delete(bad) is False
    assert (tmp_path / "MEMORY.md").read_text(encoding="utf-8") == index_before


def test_delete_and_load_block_path_traversal_without_touching_outside_or_same_name(tmp_path: Path):
    mem_dir = tmp_path / "a" / "b" / "mem"
    mem_dir.mkdir(parents=True)
    outside = tmp_path / "README.md"
    outside.write_text("OUTSIDE SECRET", encoding="utf-8")
    store = MarkdownMemoryStore(base_dir=mem_dir)
    # 故意在库内也放一条同名 README 记忆：路径穿越绝不能 sanitize 后误伤库内同名记忆
    store.save("README", "internal readme note", "project", "INTERNAL BODY")

    for bad in ("../../../README", "..\\..\\..\\README", "../README", "a/b"):
        assert store.load(bad) is None
        assert store.delete(bad) is False

    assert outside.exists() and outside.read_text(encoding="utf-8") == "OUTSIDE SECRET"
    internal = store.load("README")
    assert internal is not None and internal["content"] == "INTERNAL BODY"


def test_atomic_writes_and_truncated_utf8_resilience(tmp_path: Path):
    """原子写入不留 .tmp；极端断电留下的半截 UTF-8 字节在 get_index / load / list_all / save 更新中均不抛 UnicodeDecodeError。"""
    store = MarkdownMemoryStore(base_dir=tmp_path)
    store.save("atomic-note", "测试原子写", "project", "完整正文")
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]

    # 注入末尾被截断的半截中文 UTF-8 字节（0xE4 0xB8 缺第 3 字节）
    half_utf8 = ("---\nname: broken-utf8\ndescription: 半截记忆\ntype: project\n---\n\n正文开头").encode("utf-8") + b"\xe4\xb8"
    (tmp_path / "broken-utf8.md").write_bytes(half_utf8)
    (tmp_path / "MEMORY.md").write_bytes(b"# Memory Index\n\n- [broken](broken.md) \xe4\xb8")

    assert "Memory Index" in store.get_index()
    assert "Memory Index" in store.get_index(max_bytes=20)
    loaded = store.load("broken-utf8")
    assert loaded is not None and "正文开头" in loaded["content"]
    names = {item["name"] for item in store.list_all()}
    assert "broken-utf8" in names

    # 覆盖更新已损坏文件也正常落盘恢复
    store.save("broken-utf8", "修复后描述", "project", "修复后正文")
    assert store.load("broken-utf8")["content"] == "修复后正文"


def test_get_index_normalizes_external_crlf_without_leaking_cr_into_system_prompt(tmp_path: Path):
    """外部同步脚本在 Windows 下写出的 CRLF MEMORY.md 经 get_index()（含截断分支）进入系统提示词时必须零 \\r。"""
    from loongcli.core.git_context import GitContext
    from loongcli.core.prompts import get_system_prompt

    store = MarkdownMemoryStore(base_dir=tmp_path)
    crlf_index = b"# Memory Index\r\n\r\n- [a](a.md) - item one\r\n- [b](b.md) - item two\r\n"
    (tmp_path / "MEMORY.md").write_bytes(crlf_index)

    idx_full = store.get_index()
    assert "\r" not in idx_full and "- [a](a.md)" in idx_full

    idx_trunc = store.get_index(max_bytes=45)
    assert "\r" not in idx_trunc and "索引已截断" in idx_trunc

    prompt = get_system_prompt(model="deepseek-flash", memory=store, git_ctx=GitContext(is_repo=False))
    # 剥离可能带本地文件的项目指引段后，核心提示与记忆索引段必须零 \r
    before_proj = prompt.split("# 项目指引\n", 1)[0]
    assert "\r" not in before_proj
