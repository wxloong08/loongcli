"""项目目录名（slug）→ 真实路径、分组、下拉标签（/web 会话页用）。

slug 是把绝对路径的 `:` `\\` `/` 全换成 `-` 得到的单段目录名，不可逆：`D:\\skills\\vps-picker` 和
`D:\\skills\\vps\\picker` 的 slug 一样。所以：
- 新会话在项目目录旁写 `project.json` 记下真实路径（ConversationStore 负责写）；
- 旧项目没有这个文件，就沿真实文件系统往下找 slug 完全一致的目录，结果在进程内缓存；
- 都找不到（目录已删）就没有路径，标签退回 slug 原样。
"""
from __future__ import annotations

import json
import os
import re
import statistics
import tempfile
from pathlib import Path

PROJECT_FILE = "project.json"

# 批跑判定：同一个父目录下至少这么多个项目，且这些项目会话数的中位数、本项目会话数都不超过 LOW_SESSIONS。
# 两个会话数条件防的是真实工作区的父目录（如 D:\skills）长到很多仓库时，把常用项目误降级；
# 有了这层保护，兄弟数门槛可以放低到 3——实测 plan-eval 一批 8 个删掉了 4 个，只剩 4 个兄弟，门槛 5 会漏。
BATCH_MIN_SIBLINGS = 3
BATCH_LOW_SESSIONS = 2

_resolve_cache: dict[str, str | None] = {}


def slug_of(path: str) -> str:
    """与 conversation._slug_from_str 同一规则（这里不 import，避免循环依赖）。"""
    raw = re.sub(r"[:\\/]", "-", path)
    return re.sub(r"-+", "-", raw).strip("-")


def write_project_file(project_root: Path, project_dir: Path) -> None:
    """在 ~/.loongcli/projects/<slug>/ 下记下真实路径；内容没变就不写。写失败不影响会话。"""
    target = project_root / PROJECT_FILE
    text = json.dumps({"path": str(project_dir)}, ensure_ascii=False)
    try:
        if target.exists() and target.read_text(encoding="utf-8") == text:
            return
        target.write_text(text, encoding="utf-8")
    except OSError:
        pass


def _read_project_file(project_root: Path) -> str | None:
    try:
        data = json.loads((project_root / PROJECT_FILE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    path = data.get("path") if isinstance(data, dict) else None
    return path if isinstance(path, str) and path else None


def _walk_resolve(slug: str) -> str | None:
    """沿文件系统往下找：每层只进入 slug 是目标前缀的子目录，所以只走一条窄路径，不扫整盘。"""
    m = re.match(r"([A-Za-z])-", slug)
    if os.name == "nt":
        if not m:
            return None
        start = Path(f"{m.group(1)}:\\")
    else:
        start = Path("/")
    stack = [start]
    while stack:
        p = stack.pop()
        s = slug_of(str(p))
        if s == slug:
            return str(p)
        if s and not slug.startswith(s + "-"):
            continue
        try:
            for child in p.iterdir():
                cs = slug_of(str(child))
                if (cs == slug or slug.startswith(cs + "-")) and child.is_dir():
                    stack.append(child)
        except OSError:
            continue
    return None


def resolve_project_path(slug: str, project_root: Path) -> str | None:
    """真实路径：先读 project.json，再按 slug 沿磁盘找（进程内缓存，找不到也缓存）。"""
    recorded = _read_project_file(project_root)
    if recorded:
        return recorded
    if slug not in _resolve_cache:
        _resolve_cache[slug] = _walk_resolve(slug)
    return _resolve_cache[slug]


def _norm(path: str) -> str:
    return os.path.normcase(os.path.normpath(path))


def _parts(path: str) -> list[str]:
    """路径拆成段，盘符段去掉结尾的分隔符（`D:\\` → `D:`）。"""
    parts = list(Path(path).parts)
    if parts:
        parts[0] = parts[0].rstrip("\\/") or parts[0]
    return parts


def unique_labels(paths: dict[str, str | None]) -> dict[str, str]:
    """slug → 最短的唯一尾部路径（`q17` 撞名时变成 `a2/q17`）。没有路径的用 slug 本身。"""
    split = {s: _parts(p) for s, p in paths.items() if p}
    labels = {s: s for s, p in paths.items() if not p}
    for slug, parts in split.items():
        for k in range(1, len(parts) + 1):
            tail = parts[-k:]
            if not any(o != slug and op[-k:] == tail for o, op in split.items()):
                break
        labels[slug] = "/".join(tail)
    return labels


def describe_projects(projects: list[dict], projects_root: Path, current_slug: str,
                      temp_dir: str | None = None) -> list[dict]:
    """给 list_all_projects 的结果补上 path / exists / label / group / reason，并排好序：
    当前项目 → 其余主组（按最近活动）→ 「评测 / 临时 / 已删除」组（按最近活动）。"""
    temp = _norm(str(Path(temp_dir or tempfile.gettempdir()).resolve()))
    out = []
    for p in projects:
        path = resolve_project_path(p["slug"], projects_root / p["slug"])
        out.append({**p, "path": path, "exists": bool(path) and Path(path).is_dir()})

    # 父目录 → 该目录下各项目的会话数，用来判批跑
    siblings: dict[str, list[int]] = {}
    for p in out:
        if p["path"]:
            siblings.setdefault(_norm(str(Path(p["path"]).parent)), []).append(p["session_count"])

    for p in out:
        reason = None
        if p["slug"] != current_slug:
            if not p["exists"]:
                reason = "missing"
            elif _norm(p["path"]) == temp or _norm(p["path"]).startswith(temp + os.sep):
                reason = "temp"
            else:
                counts = siblings.get(_norm(str(Path(p["path"]).parent)), [])
                if (len(counts) >= BATCH_MIN_SIBLINGS
                        and p["session_count"] <= BATCH_LOW_SESSIONS
                        and statistics.median(counts) <= BATCH_LOW_SESSIONS):
                    reason = "batch"
        p["group"] = "other" if reason else "main"
        p["reason"] = reason

    labels = unique_labels({p["slug"]: p["path"] for p in out})
    for p in out:
        p["label"] = labels[p["slug"]]

    # list_all_projects 已按 last_active 倒序；sorted 是稳定排序，组内保持这个顺序
    return sorted(out, key=lambda p: (p["slug"] != current_slug, p["group"] != "main"))
