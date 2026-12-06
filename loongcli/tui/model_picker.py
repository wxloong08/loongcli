"""/model 选择器（todo 37，2026-12-06）：可选模型清单、切换、选择器状态机。

状态机（ModelPicker）是纯逻辑：按键 → 状态 → 渲染出几行 ANSI 文字，不依赖 prompt_toolkit，可以直接单测；
InputBar 只负责把按键转给它、把它渲染的行画在输入框的位置（和 choose 对话框同一套）。

清单只列 config 里配置的模型（用户自己挑的「最强几个」，代码里不写死排名）：
roles.main 的主模型一项 + models 段的每个 profile（和主模型同供应商同模型的 profile 去重）。
"""
from __future__ import annotations

from dataclasses import dataclass

from loongcli.core.model_caps import (
    LEVEL_NOTES, ThinkingCaps, apply_level, override_for, resolve_caps, snap_llm,
)
from loongcli.core.llm import _infer_provider

MAIN_KEY = "main"
FOOTER = "想用这家的其他模型：先看供应商文档，把它加到 config.json 的 models 里，再回来切换"


@dataclass(frozen=True)
class PickerEntry:
    key: str            # profile 名；roles.main 那项是 MAIN_KEY
    label: str          # 列表里显示的名字
    model: str
    provider: str       # config 里的 provider 名
    base_url: str
    caps: ThinkingCaps

    def matches(self, query: str) -> bool:
        q = query.strip().lower()
        return not q or any(q in s.lower() for s in (self.label, self.model, self.provider))


def build_entries(config) -> list[PickerEntry]:
    entries: list[PickerEntry] = []
    providers = getattr(config, "providers", None) or {}
    seen: set[tuple[str, str]] = set()

    def add(key, label, model, provider):
        prov = providers.get(provider)
        base_url = getattr(prov, "base_url", "") if prov else ""
        caps = resolve_caps(model, _infer_provider(base_url), override_for(config, model))
        entries.append(PickerEntry(key, label, model, provider, base_url, caps))
        seen.add((provider, model))

    main = (getattr(config, "role_bindings", None) or {}).get(MAIN_KEY)
    if main:
        add(MAIN_KEY, "默认（roles.main）", main.model, main.provider)
    for name, p in (getattr(config, "model_profiles", None) or {}).items():
        if (p.provider, p.model) not in seen:
            add(name, name, p.model, p.provider)
    return entries


def current_index(entries: list[PickerEntry], llm) -> int:
    for i, e in enumerate(entries):
        if e.model == llm.model and (not e.base_url or e.base_url == getattr(llm, "base_url", "")):
            return i
    return 0


def match_entries(entries: list[PickerEntry], word: str) -> list[PickerEntry]:
    """/model <词> 的匹配：先看模型 id 或供应商名完全相同的，没有再看名字/模型/供应商里包含这个词的。"""
    w = word.strip().lower()
    exact = [e for e in entries if w in (e.model.lower(), e.provider.lower(), e.key.lower())]
    return exact or [e for e in entries if e.matches(w)]


def switch_to(entry: PickerEntry, config, llm, level: str | None = None) -> str:
    """切到某一项。level 给了就用它（选择器里选的档），没给就把原档位吸附到新模型支持的档。
    返回要提示用户的一句话（档位被调整时），没有就返回空串。失败抛 ValueError（带可读原因）。"""
    if entry.key == MAIN_KEY:
        prov = (getattr(config, "providers", None) or {}).get(entry.provider)
        if prov is None:
            raise ValueError(f"roles.main 引用的 provider「{entry.provider}」不存在")
        main = config.role_bindings[MAIN_KEY]
        llm.switch(entry.model, api_key=prov.api_key, base_url=prov.base_url, vision=main.vision)
    else:
        from loongcli.core.config import ProfileError, resolve_profile
        try:
            p = resolve_profile(config, entry.key)
        except ProfileError as e:
            raise ValueError(str(e)) from e
        llm.switch(p.model, api_key=p.api_key, base_url=p.base_url, vision=p.vision)
    if level is not None:
        apply_level(llm, entry.caps.snap(level))
        return ""
    return snap_llm(config, llm)


class ModelPicker:
    """选择器状态：搜索词、选中项、思考档位。"""

    def __init__(self, entries: list[PickerEntry], *, current: int = 0, level: str = "high", query: str = ""):
        self.entries = entries
        self.current_key = entries[current].key if entries else ""
        self.query = query
        self._wanted = level          # 用户最近一次明确选的档：在模型间移动时据此就近吸附，来回切不会越吸越偏
        self.selected = 0
        filtered = self.filtered()
        if not query and entries:
            self.selected = filtered.index(entries[current]) if entries[current] in filtered else 0
        self.level = self._snap()

    # ── 状态 ──
    def filtered(self) -> list[PickerEntry]:
        return [e for e in self.entries if e.matches(self.query)]

    def entry(self) -> PickerEntry | None:
        f = self.filtered()
        return f[self.selected] if f else None

    def _snap(self) -> str:
        e = self.entry()
        return e.caps.snap(self._wanted) if e else self._wanted

    # ── 按键 ──
    def type(self, ch: str) -> None:
        self.query += ch
        self.selected = 0
        self.level = self._snap()

    def backspace(self) -> None:
        self.query = self.query[:-1]
        self.selected = 0
        self.level = self._snap()

    def move(self, delta: int) -> None:
        f = self.filtered()
        if f:
            self.selected = (self.selected + delta) % len(f)
            self.level = self._snap()

    def shift_level(self, delta: int) -> None:
        e = self.entry()
        if not e:
            return
        levels = e.caps.levels
        i = levels.index(self.level) if self.level in levels else levels.index(e.caps.snap(self.level))
        self.level = levels[max(0, min(len(levels) - 1, i + delta))]
        self._wanted = self.level

    def result(self) -> tuple[PickerEntry, str] | None:
        e = self.entry()
        return (e, self.level) if e else None

    # ── 渲染 ──
    def render(self) -> list[str]:
        lines = ["  \x1b[1m切换模型\x1b[0m", f"  搜索：{self.query}\x1b[7m \x1b[0m", ""]
        f = self.filtered()
        if not f:
            lines.append("    \x1b[2m没有匹配的模型\x1b[0m")
        width = max((len(e.label) for e in f), default=0)
        for i, e in enumerate(f):
            tag = "  \x1b[2m(current)\x1b[0m" if e.key == self.current_key else ""
            body = f"{e.label.ljust(width)}  \x1b[2m{e.model} · {e.provider}\x1b[0m{tag}"
            lines.append(f"  \x1b[1;36m❯ {body}\x1b[0m" if i == self.selected else f"    {body}")
        e = self.entry()
        if e:
            parts = []
            for lv in e.caps.levels:
                parts.append(f"\x1b[1;35m[{lv}]\x1b[0m" if lv == self.level else f"\x1b[2m {lv} \x1b[0m")
            unverified = "   \x1b[2;33m档位未核实（供应商默认，可在 config 里用 thinking_levels 覆盖）\x1b[0m" \
                if not e.caps.verified else ""
            lines += ["", "  思考  ◂ " + " ".join(parts) + " ▸" + unverified,
                      f"        \x1b[2;3m{LEVEL_NOTES.get(self.level, '')}\x1b[0m"]
        lines += ["", f"  \x1b[2m{FOOTER}\x1b[0m"]
        return lines

    HINT = "↑↓ 选模型 · ←→ 思考档位 · 打字搜索 · 回车切换 · Esc 返回"
