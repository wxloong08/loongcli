import pytest
from pathlib import Path

from loongcli.core.project_context import find_project_context_files, load_project_context


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    """Point Path.home() at an empty temp dir so these tests don't pick up the
    real user-level ~/.loongcli/LOONG.md (which find_project_context_files loads
    unconditionally). Without this, exact-equality assertions fail on any machine
    that actually has a user-level LOONG.md."""
    fake_home = tmp_path / "_home"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", lambda *a, **k: fake_home)


def test_find_no_files(tmp_path):
    result = find_project_context_files(start=tmp_path)
    assert result == []


def test_find_in_current_dir(tmp_path):
    f = tmp_path / "LOONG.md"
    f.write_text("# Project Rules", encoding="utf-8")
    result = find_project_context_files(start=tmp_path)
    assert len(result) == 1
    assert result[0] == f


def test_find_walks_up_to_git_root(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".git").mkdir()
    (root / "LOONG.md").write_text("root rules", encoding="utf-8")

    sub = root / "src" / "app"
    sub.mkdir(parents=True)
    (sub / "LOONG.md").write_text("app rules", encoding="utf-8")

    result = find_project_context_files(start=sub)
    assert len(result) == 2
    assert result[0] == root / "LOONG.md"
    assert result[1] == sub / "LOONG.md"


def test_find_stops_at_git_root(tmp_path):
    outer = tmp_path / "outer"
    outer.mkdir()
    (outer / "LOONG.md").write_text("outer", encoding="utf-8")

    repo = outer / "repo"
    repo.mkdir()
    (repo / ".git").mkdir()
    (repo / "LOONG.md").write_text("repo", encoding="utf-8")

    result = find_project_context_files(start=repo)
    paths = [p.name for p in result]
    assert all(p == "LOONG.md" for p in paths)
    contents = [p.read_text(encoding="utf-8") for p in result]
    assert "outer" not in contents


def test_load_empty(tmp_path):
    result = load_project_context(start=tmp_path)
    assert result == ""


def test_load_single_file(tmp_path):
    (tmp_path / "LOONG.md").write_text("use pytest for tests", encoding="utf-8")
    result = load_project_context(start=tmp_path)
    assert "use pytest for tests" in result


def test_load_multiple_files(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".git").mkdir()
    (root / "LOONG.md").write_text("global rule", encoding="utf-8")

    sub = root / "pkg"
    sub.mkdir()
    (sub / "LOONG.md").write_text("pkg rule", encoding="utf-8")

    result = load_project_context(start=sub)
    assert "global rule" in result
    assert "pkg rule" in result
    assert result.index("global rule") < result.index("pkg rule")


def test_load_skips_empty_file(tmp_path):
    (tmp_path / "LOONG.md").write_text("", encoding="utf-8")
    result = load_project_context(start=tmp_path)
    assert result == ""


def test_load_utf8_chinese(tmp_path):
    (tmp_path / "LOONG.md").write_text("# 项目规则\n使用中文注释", encoding="utf-8")
    result = load_project_context(start=tmp_path)
    assert "使用中文注释" in result


def test_agents_md_loaded_when_alone(tmp_path):
    f = tmp_path / "AGENTS.md"
    f.write_text("# Agent Rules", encoding="utf-8")
    assert find_project_context_files(start=tmp_path) == [f]
    loaded = load_project_context(start=tmp_path)
    assert "# Agent Rules" in loaded


def test_agents_md_takes_priority_over_loong_md_in_same_dir(tmp_path):
    """同一目录同时存在 AGENTS.md 与 LOONG.md 时，只加载 AGENTS.md，不重复加载两份。"""
    agents = tmp_path / "AGENTS.md"
    loong = tmp_path / "LOONG.md"
    agents.write_text("from AGENTS.md", encoding="utf-8")
    loong.write_text("from LOONG.md", encoding="utf-8")

    files = find_project_context_files(start=tmp_path)
    assert files == [agents]
    loaded = load_project_context(start=tmp_path)
    assert "from AGENTS.md" in loaded
    assert "from LOONG.md" not in loaded


def test_mixed_hierarchy_agents_and_loong_across_dirs(tmp_path):
    """父子目录分别使用 AGENTS.md 与 LOONG.md 时按外→内依次加载，同目录仍只取一份。"""
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".git").mkdir()
    (root / "AGENTS.md").write_text("root agents", encoding="utf-8")
    (root / "LOONG.md").write_text("root duplicate loong", encoding="utf-8")

    sub = root / "pkg"
    sub.mkdir()
    (sub / "LOONG.md").write_text("sub fallback loong", encoding="utf-8")

    files = find_project_context_files(start=sub)
    assert files == [root / "AGENTS.md", sub / "LOONG.md"]
    loaded = load_project_context(start=sub)
    assert "root agents" in loaded
    assert "sub fallback loong" in loaded
    assert "root duplicate loong" not in loaded
    assert loaded.index("root agents") < loaded.index("sub fallback loong")


def test_user_global_loong_md_compatible_and_agents_md_preferred(tmp_path):
    """~/.loongcli/ 保持兼容读取 LOONG.md；若同目录同时存在 AGENTS.md 则优先 AGENTS.md。"""
    user_dir = Path.home() / ".loongcli"
    user_dir.mkdir()
    user_loong = user_dir / "LOONG.md"
    user_loong.write_text("global loong rule", encoding="utf-8")

    proj = tmp_path / "proj"
    proj.mkdir()
    (proj / ".git").mkdir()
    (proj / "AGENTS.md").write_text("project agents rule", encoding="utf-8")

    assert find_project_context_files(start=proj) == [user_loong, proj / "AGENTS.md"]
    loaded = load_project_context(start=proj)
    assert "<!-- ~/.loongcli/LOONG.md -->" in loaded
    assert loaded.index("global loong rule") < loaded.index("project agents rule")

    user_agents = user_dir / "AGENTS.md"
    user_agents.write_text("global agents rule", encoding="utf-8")
    assert find_project_context_files(start=proj) == [user_agents, proj / "AGENTS.md"]
    loaded2 = load_project_context(start=proj)
    assert "global agents rule" in loaded2
    assert "global loong rule" not in loaded2
