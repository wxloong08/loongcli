"""recall 精度评测（todo 27.2）：自动召回会不会把无关记忆（噪音）塞进上下文。

用法：python bench/recall_precision_eval.py <标注.json> [--trials 3]
  标注每条：{"id", "project"(项目目录名), "message", "must": [...], "acceptable": [...], "reason"}
  - must：不召回它回答会变差；acceptable：召回了不算错；其余被召回的都算误召回。

与真实运行一致：同一个 utility 模型（main.py 里 RecallEngine 用的那个）、同一份记忆库
（MemoryRouter：全局 user 库 + 该项目库）；直接调 recall()，绕过 auto_recall 的门控。

指标：
  精度      = 召回中落在 must∪acceptable 的比例（严格精度只认 must）
  召回率    = must 被召回的比例（只算 must 非空的消息）
  空答准确率 = must 为空的消息里，一条误召回都没有的比例
  噪音字数  = 误召回记忆的正文字数（注入上下文的实际代价）
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import Counter
from pathlib import Path

from loongcli.core.config import Config
from loongcli.core.provider import ModelRouter
from loongcli.memory.memory_router import MemoryRouter
from loongcli.memory.recall_engine import RecallEngine

HOME = Path.home() / ".loongcli"


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--role", default="utility", help="用哪个角色的模型判定（诊断用：main 是带思考的主模型）")
    ap.add_argument("--effort", default="", help="覆盖思考档（如 high）")
    args = ap.parse_args()

    cases = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    llm = ModelRouter.from_config(Config.load()).client(args.role)
    if args.effort:
        llm.reasoning_effort = args.effort
    print(f"判定模型：{args.role} = {llm.model}，thinking={llm.thinking}，effort={llm.reasoning_effort}")
    routers = {p: MemoryRouter(HOME / "memory", HOME / "projects" / p / "memory") for p in {c["project"] for c in cases}}

    # 标注里的记忆名必须真实存在，防止拼错导致「永远召不回」
    for c in cases:
        names = {e["name"] for e in routers[c["project"]].list_all()}
        bad = [n for n in c["must"] + c["acceptable"] if n not in names]
        assert not bad, f"{c['id']} 标注了不存在的记忆：{bad}"

    sem = asyncio.Semaphore(6)

    async def one(c, t):
        async with sem:
            eng = RecallEngine(routers[c["project"]], llm)
            t0 = time.monotonic()
            got = await eng.recall(c["message"])
            return c["id"], t, [m["name"] for m in got], {m["name"]: len(m.get("content", "")) for m in got}, time.monotonic() - t0

    results = await asyncio.gather(*(one(c, t) for c in cases for t in range(args.trials)))
    by_id = {c["id"]: c for c in cases}

    picked = ok = strict = must_tot = must_hit = 0
    empty_tot = empty_clean = noise_chars = 0
    fp = Counter()
    rows = []
    for cid, t, names, sizes, dur in results:
        c = by_id[cid]
        good = set(c["must"]) | set(c["acceptable"])
        bad = [n for n in names if n not in good]
        picked += len(names)
        ok += sum(n in good for n in names)
        strict += sum(n in c["must"] for n in names)
        if c["must"]:
            must_tot += len(c["must"])
            must_hit += sum(n in names for n in c["must"])
        else:
            empty_tot += 1
            empty_clean += not bad
        for n in bad:
            fp[(cid, n)] += 1
            noise_chars += sizes.get(n, 0)
        rows.append({"id": cid, "trial": t, "picked": names, "false_positive": bad, "sec": round(dur, 2)})

    n_runs = len(results)
    print(f"{len(cases)} 条消息 × {args.trials} 次 = {n_runs} 次召回；共召回 {picked} 条（每次平均 {picked / n_runs:.2f}）")
    print(f"精度 {ok / max(picked, 1):.0%}（严格，只认 must：{strict / max(picked, 1):.0%}）")
    print(f"召回率 {must_hit / max(must_tot, 1):.0%}（must 共 {must_tot // args.trials if args.trials else 0} 条 × {args.trials} 次）")
    print(f"空答准确率 {empty_clean / max(empty_tot, 1):.0%}（must 为空的 {empty_tot // args.trials} 条消息）")
    print(f"误召回注入的正文：共 {noise_chars} 字，平均每次召回 {noise_chars / n_runs:.0f} 字")
    print(f"单次召回耗时中位 {sorted(r['sec'] for r in rows)[n_runs // 2]:.1f} 秒")
    if fp:
        print("\n误召回明细（消息 · 被误召回的记忆 · 次数/试验数 · 消息原文）：")
        for (cid, n), k in sorted(fp.items(), key=lambda x: (-x[1], x[0])):
            print(f"  {cid} · {n} · {k}/{args.trials} · {by_id[cid]['message'][:50]!r}")
    misses = [(c["id"], n) for c in cases for n in c["must"]
              if sum(n in r["picked"] for r in rows if r["id"] == c["id"]) < args.trials]
    if misses:
        print("\n漏召回（must 未在每次都召回）：")
        for cid, n in misses:
            k = sum(n in r["picked"] for r in rows if r["id"] == cid)
            print(f"  {cid} · {n} · 召回 {k}/{args.trials}")
    out = Path(args.labels).with_name(f"recall_results-{time.strftime('%Y%m%d-%H%M%S')}.json")
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n逐次结果：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
