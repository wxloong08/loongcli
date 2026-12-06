"""/web 项目下拉：slug → 真实路径、唯一标签、分组排序（2026-12-06，115 个项目里 102 个是评测批跑）。"""
from __future__ import annotations

import json

import pytest

from loongcli.memory import project_index as pi
from loongcli.memory.conversation import ConversationStore, _slug_from_str


@pytest.fixture(autouse=True)
def _clear_cache():
    pi._resolve_cache.clear()
    yield
    pi._resolve_cache.clear()


def _project(root, path, sessions, write_file=True):
    """在 projects_root 下造一个项目：slug 目录 + sessions/*.json，可选写 project.json。"""
    slug = _slug_from_str(str(path))
    d = root / slug
    (d / "sessions").mkdir(parents=True)
    for i in range(sessions):
        (d / "sessions" / f"{i:012x}.json").write_text("{}", encoding="utf-8")
    if write_file:
        pi.write_project_file(d, path)
    return {"slug": slug, "session_count": sessions, "last_active": "2026-12-06T00:00:00+00:00"}


# ── slug 规则与 conversation 一致 ─────────────────────────

def test_slug_rule_matches_conversation(tmp_path):
    p = str(tmp_path / "vps-picker")
    assert pi.slug_of(p) == _slug_from_str(p)


# ── 路径还原 ───────────────────────────────────────────

def test_walk_resolves_hyphenated_dir(tmp_path):
    """旧项目没有 project.json：沿磁盘找回带连字符的目录名（旧逻辑按 - 切会把 vps-picker 显示成 picker）。"""
    real = tmp_path / "skills" / "vps-picker"
    real.mkdir(parents=True)
    slug = pi.slug_of(str(real))
    assert pi.resolve_project_path(slug, tmp_path / "nowhere") == str(real)


def test_walk_returns_none_for_deleted_dir(tmp_path):
    slug = pi.slug_of(str(tmp_path / "gone" / "q17"))
    assert pi.resolve_project_path(slug, tmp_path / "nowhere") is None


def test_project_file_wins_over_walk(tmp_path):
    d = tmp_path / "proj"
    d.mkdir()
    pi.write_project_file(d, tmp_path / "recorded")
    assert pi.resolve_project_path("whatever", d) == str(tmp_path / "recorded")


def test_walk_result_is_cached(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(pi, "_walk_resolve", lambda s: calls.append(s) or None)
    pi.resolve_project_path("X-a", tmp_path)
    pi.resolve_project_path("X-a", tmp_path)
    assert calls == ["X-a"]


def test_conversation_store_records_project_path(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    proj = tmp_path / "my-repo"
    proj.mkdir()
    store = ConversationStore(project_dir=proj)
    data = json.loads((store.base_dir.parent / pi.PROJECT_FILE).read_text(encoding="utf-8"))
    assert data == {"path": str(proj.resolve())}


def test_conversation_store_with_base_dir_writes_no_project_file(tmp_path):
    """子任务 trace / 迁移传 base_dir：不知道对应哪个项目，不写。"""
    store = ConversationStore(base_dir=tmp_path / "traces")
    assert not (store.base_dir.parent / pi.PROJECT_FILE).exists()


# ── 唯一标签 ───────────────────────────────────────────

def test_unique_labels_disambiguate_same_basename():
    labels = pi.unique_labels({
        "a": r"D:\dogfood\search-eval\runs\q17",
        "b": r"D:\dogfood\search-eval\runs\a2\q17",
        "c": r"D:\skills\vps-picker",
        "d": None,
    })
    assert labels == {"a": "runs/q17", "b": "a2/q17", "c": "vps-picker", "d": "d"}


# ── 分组与排序 ─────────────────────────────────────────

def test_describe_groups_and_orders(tmp_path):
    root = tmp_path / "projects"
    work = tmp_path / "work"
    runs = tmp_path / "eval" / "runs"
    for d in ("loongcli", "jobhunter"):
        (work / d).mkdir(parents=True)
    for i in range(4):
        (runs / f"q{i:02d}").mkdir(parents=True)
    temp = tmp_path / "tmp"
    (temp / "smoke").mkdir(parents=True)

    projects = [   # list_all_projects 的顺序：最近活动在前，评测批跑最新
        *[_project(root, runs / f"q{i:02d}", 1) for i in range(4)],
        _project(root, temp / "smoke", 3),
        _project(root, tmp_path / "deleted", 5),
        _project(root, work / "jobhunter", 50),
        _project(root, work / "loongcli", 60),
    ]
    current = pi.slug_of(str(work / "loongcli"))
    out = pi.describe_projects(projects, root, current, temp_dir=str(temp))
    by = {p["label"]: p for p in out}

    assert [p["label"] for p in out[:2]] == ["loongcli", "jobhunter"]      # 当前项目置顶，其次主组
    assert {p["label"] for p in out if p["group"] == "main"} == {"loongcli", "jobhunter"}
    assert by["q00"]["reason"] == "batch"
    assert by["smoke"]["reason"] == "temp"
    assert by["deleted"]["reason"] == "missing" and by["deleted"]["exists"] is False
    assert by["jobhunter"]["path"] == str(work / "jobhunter")


def test_busy_workspace_parent_is_not_batch(tmp_path):
    """用户要求的保护：真实工作区的父目录长到很多仓库时，常用项目不能被当成批跑降级。"""
    root = tmp_path / "projects"
    skills = tmp_path / "skills"
    counts = {"jobhunter": 50, "vps-picker": 23, "a": 1, "b": 1, "c": 2, "d": 9}
    for name in counts:
        (skills / name).mkdir(parents=True)
    projects = [_project(root, skills / n, c) for n, c in counts.items()]
    out = pi.describe_projects(projects, root, "none", temp_dir=str(tmp_path / "tmp"))
    # 6 个兄弟，但会话数中位数 > 2：没有一个被判成批跑，连只有 1 个会话的也保留在主组
    assert all(p["group"] == "main" for p in out)


def test_low_session_project_in_busy_cluster_needs_both_conditions(tmp_path):
    """兄弟足够多、中位数也低，但本项目会话多：仍留在主组。"""
    root = tmp_path / "projects"
    runs = tmp_path / "runs"
    names = {"q0": 1, "q1": 1, "q2": 1, "keep": 7}
    for n in names:
        (runs / n).mkdir(parents=True)
    projects = [_project(root, runs / n, c) for n, c in names.items()]
    out = {p["label"]: p for p in pi.describe_projects(projects, root, "none", temp_dir=str(tmp_path / "tmp"))}
    assert out["keep"]["group"] == "main"
    assert out["q0"]["reason"] == "batch"


def test_current_project_never_demoted(tmp_path):
    root = tmp_path / "projects"
    proj = _project(root, tmp_path / "deleted-but-current", 1)
    out = pi.describe_projects([proj], root, proj["slug"], temp_dir=str(tmp_path / "tmp"))
    assert out[0]["group"] == "main"
