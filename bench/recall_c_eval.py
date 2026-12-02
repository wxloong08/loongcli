"""方案 C 的对照评测（todo 27.3a）：关掉每轮自动召回、索引全量常驻，主模型会不会自己去查该查的记忆。

用法：python bench/recall_c_eval.py <标注.json> [--trials 3] [--rounds 3] [--effort high]
  标注格式同 bench/recall_precision_eval.py（must / acceptable / reason）。

组装方式照 main.py：
- 系统提示词由 get_system_prompt 生成，记忆索引换成全量版：评测时临时关掉「旧的 project/reference 记忆不进索引」；
- 工具为核心注册表：read/write/edit_file、shell、recall、memorize、search_history、plan、skill。
  MCP 和子代理工具没有挂（schema 规模略小于真实情况）；
- 主模型和思考档按用户配置，可用 --effort 覆盖。

只真实执行两类调用：recall，以及 read_file 读记忆目录下的文件。其余工具一律回「评测环境未执行」，
不写任何东西；跑前跑后各算一次记忆库哈希，确认没有被写。
「取回」指模型主动调 recall(name=X)，或用 read_file 读了 X.md。
无参 recall()（列清单）单独计数，不算取回某一条。
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path
from unittest import mock

from loongcli.core.config import Config
from loongcli.core.prompts import get_system_prompt
from loongcli.core.provider import ModelRouter
from loongcli.core.stream_collector import StreamCollector
from loongcli.memory.markdown_store import MarkdownMemoryStore
from loongcli.memory.memory_router import MemoryRouter
from loongcli.plan.store import PlanStore
from loongcli.skills.registry import SkillRegistry
from loongcli.tools.base import ToolRegistry
from loongcli.tools.edit_file import EditFileTool
from loongcli.tools.memorize import MemorizeTool
from loongcli.tools.plan_tool import PlanTool
from loongcli.tools.read_file import ReadFileTool
from loongcli.tools.recall import RecallTool
from loongcli.tools.search_history import SearchHistoryTool
from loongcli.tools.shell import ShellTool
from loongcli.tools.skill import SkillTool
from loongcli.tools.write_file import WriteFileTool

HOME = Path.home() / ".loongcli"
# 项目目录名 → 真实工作目录（LOONG.md、技能、计划都按 cwd 取）
PROJECT_CWD = {
    "D-HKUDS-loongcli": "D:/HKUDS/loongcli",
    "D-skills-jobhunter": "D:/skills/jobhunter",
    "D-skills-vps-picker": "D:/skills/vps-picker",
}
STUB = "[评测环境：该工具调用未执行。请基于已有信息直接回答用户。]"


def _store_hash() -> str:
    h = hashlib.sha256()
    for d in [HOME / "memory"] + [HOME / "projects" / p / "memory" for p in PROJECT_CWD]:
        for f in sorted(d.glob("*.md")):
            h.update(f.name.encode())
            h.update(f.read_bytes())
    return h.hexdigest()[:16]


def _full_index(self, max_bytes: int = 25_000) -> str:
    """方案 C 下的索引：不裁旧记忆，其余照 _rebuild_index 渲染、照 get_index 截断——只在内存里，不写 MEMORY.md。

    不能只 patch _is_stale_for_index：get_index 读的是磁盘上已生成的 MEMORY.md，裁剪早在上次保存时做完了
    （第一轮评测 jobhunter 因此只显示了 44/65 条，2026-12-02）。
    """
    from loongcli.memory import markdown_store as ms
    entries = self.list_all()
    if not entries:
        return ""
    lines = ["# Memory Index", ""]
    for e in entries[:ms._INDEX_MAX_LINES - 2]:
        prefix = f"- [{e['name']}]({e['name']}.md) — "
        desc, room = e["description"], ms._MAX_INDEX_LINE_LENGTH - len(prefix)
        if room > 3 and len(desc) > room:
            desc = desc[:room - 3] + "..."
        lines.append(prefix + desc)
    raw = ("\n".join(lines) + "\n").encode("utf-8")
    # 评测的是「C 本身」：项目段不按 MemoryRouter 的项目份额（9.6KB）截断——jobhunter 全量会超份额，
    # 而全局份额（11.5KB）几乎空着。真切换 C 时要让项目段能借用全局段空余（见 todo 27.3b）
    max_bytes = max(max_bytes, 25_000)
    if len(raw) <= max_bytes:
        return raw.decode("utf-8")
    # 超预算时复用真实的截断逻辑：临时写到内存外不可行，直接按同样规则切
    cut = max_bytes
    while cut > 0 and (raw[cut - 1] & 0xC0) == 0x80:
        cut -= 1
    text = raw[:cut][: raw[:cut].rfind(b"\n")].decode("utf-8")
    return text + f"\n\n> ⚠ 索引已截断（{len(raw)} 字节中只加载了前 {cut} 字节），部分记忆未显示。使用 recall 工具检索遗漏的条目。\n"


def _build(project: str, cfg: Config):
    """在项目目录下按 main.py 的方式拼系统提示词和工具 schema（全量索引）。"""
    cwd = os.getcwd()
    os.chdir(PROJECT_CWD[project])
    try:
        router = MemoryRouter(HOME / "memory", HOME / "projects" / project / "memory")
        with mock.patch.object(MarkdownMemoryStore, "get_index", _full_index):
            index = router.get_index(max_bytes=25_000)
        reg = ToolRegistry()
        for t in (ReadFileTool(), WriteFileTool(), EditFileTool(), ShellTool(), RecallTool(router),
                  MemorizeTool(router, session_provider=lambda: "eval"), SearchHistoryTool(None)):
            reg.register(t)
        plan_store = PlanStore(project_dir=Path.cwd())
        reg.register(PlanTool(plan_store))
        skills = SkillRegistry(project_dir=Path.cwd(), extra_dirs=cfg.skill_dirs)
        reg.register(SkillTool(skills))
        system = get_system_prompt(model="", memory=router, plan_store=plan_store, skills=skills,
                                   plan_text=plan_store.format_for_prompt(), memory_index=index)
        n_index = sum(1 for line in index.splitlines() if line.startswith("- ["))
        return {"router": router, "system": system, "tools": reg.get_tool_schemas(), "recall": RecallTool(router),
                "mem_dirs": [str((HOME / "memory").resolve()).lower(),
                             str((HOME / "projects" / project / "memory").resolve()).lower()],
                "n_index": n_index, "n_mem": len(router.list_all())}
    finally:
        os.chdir(cwd)


async def _run_case(llm, env, message: str, rounds: int):
    msgs = [{"role": "system", "content": env["system"]}, {"role": "user", "content": message}]
    fetched, listed, other_tools = [], 0, Counter()
    prompt_tokens = 0
    for _ in range(rounds):
        sc = StreamCollector()
        async for _ev in sc.collect(llm.chat_stream(messages=msgs, tools=env["tools"])):
            pass
        r = sc.response
        prompt_tokens += r.prompt_tokens
        if not r.tool_calls:
            break
        msgs.append(r.to_message())
        for tc in r.tool_calls:
            name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}
            if name == "recall":
                if args.get("name"):
                    fetched.append(args["name"])
                else:
                    listed += 1
                out = await env["recall"].execute(**{k: v for k, v in args.items() if k in ("name", "type")})
            elif name == "read_file" and any(str(Path(args.get("path", "")).resolve()).lower().startswith(d)
                                             for d in env["mem_dirs"]):
                fetched.append(Path(args["path"]).stem)
                out = await ReadFileTool().execute(**args)
            else:
                other_tools[name] += 1
                out = STUB
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": out})
    return fetched, listed, other_tools, prompt_tokens


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--effort", default="")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条（冒烟用）")
    ap.add_argument("--concurrency", type=int, default=4, help="DeepSeek 余额低时并发上限是 5")
    args = ap.parse_args()

    cases = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    if args.limit:
        cases = cases[:args.limit]
    cfg = Config.load()
    llm = ModelRouter.from_config(cfg).client("main")
    if args.effort:
        llm.reasoning_effort = args.effort
    envs = {p: _build(p, cfg) for p in {c["project"] for c in cases}}
    for p, e in envs.items():
        print(f"{p}: 全量索引 {e['n_index']} 条 / 记忆共 {e['n_mem']} 条，系统提示词 {len(e['system'])} 字，工具 {len(e['tools'])} 个")
    print(f"主模型 {llm.model}，thinking={llm.thinking}，effort={llm.reasoning_effort}")
    before = _store_hash()

    sem = asyncio.Semaphore(args.concurrency)

    async def one(c, t):
        async with sem:
            t0 = time.monotonic()
            try:
                res = await _run_case(llm, envs[c["project"]], c["message"], args.rounds)
            except Exception as e:  # noqa: BLE001 —— 单条失败不拖垮整轮，计入报告
                return c["id"], t, None, str(e)[:200], time.monotonic() - t0
            return c["id"], t, res, "", time.monotonic() - t0

    results = await asyncio.gather(*(one(c, t) for c in cases for t in range(args.trials)))
    after = _store_hash()
    by_id = {c["id"]: c for c in cases}

    picked = ok = strict = must_tot = must_hit = empty_tot = empty_clean = none_checked = listed_tot = 0
    errors, fp, tool_use, rows, toks = [], Counter(), Counter(), [], []
    for cid, t, res, err, dur in results:
        if res is None:
            errors.append((cid, err))
            continue
        fetched, listed, other, ptok = res
        c = by_id[cid]
        names = list(dict.fromkeys(fetched))
        good = set(c["must"]) | set(c["acceptable"])
        bad = [n for n in names if n not in good]
        picked += len(names)
        ok += sum(n in good for n in names)
        strict += sum(n in c["must"] for n in names)
        none_checked += not names and not listed
        listed_tot += listed
        if c["must"]:
            must_tot += len(c["must"])
            must_hit += sum(n in names for n in c["must"])
        else:
            empty_tot += 1
            empty_clean += not bad
        for n in bad:
            fp[(cid, n)] += 1
        tool_use.update(other)
        toks.append(ptok)
        rows.append({"id": cid, "trial": t, "fetched": names, "listed": listed, "other_tools": dict(other),
                     "false_positive": bad, "prompt_tokens": ptok, "sec": round(dur, 1)})

    n = len(rows)
    print(f"\n{n} 次有效（失败 {len(errors)}）；取回 {picked} 条（每次平均 {picked / max(n, 1):.2f}）；无参 recall 列清单 {listed_tot} 次")
    print(f"精度 {ok / max(picked, 1):.0%}（严格只认 must：{strict / max(picked, 1):.0%}）")
    print(f"召回率 {must_hit / max(must_tot, 1):.0%}")
    print(f"空答准确率 {empty_clean / max(empty_tot, 1):.0%}")
    print(f"一条记忆都没查的比例 {none_checked / max(n, 1):.0%}")
    print(f"其他工具调用（未执行）：{dict(tool_use.most_common(6))}")
    print(f"每次输入 token 中位 {sorted(toks)[n // 2] if toks else 0}")
    print(f"记忆库哈希 跑前 {before} / 跑后 {after}：{'一致' if before == after else '!! 不一致'}")
    if fp:
        print("\n误取回（消息 · 记忆 · 次数）：")
        for (cid, name), k in sorted(fp.items(), key=lambda x: (-x[1], x[0])):
            print(f"  {cid} · {name} · {k}/{args.trials}")
    misses = [(c["id"], m, sum(m in r["fetched"] for r in rows if r["id"] == c["id"]))
              for c in cases for m in c["must"]]
    print("\nmust 取回情况：")
    for cid, m, k in misses:
        print(f"  {cid} · {m} · {k}/{args.trials}")
    for cid, err in errors[:5]:
        print(f"  失败 {cid}: {err}")
    out = Path(args.labels).with_name(f"recall_c_results-{time.strftime('%Y%m%d-%H%M%S')}.json")
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n逐次结果：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
