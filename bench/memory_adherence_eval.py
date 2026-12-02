"""记忆遵守度对照实验（todo 30.1）：每轮在末尾重申记忆，能不能减少「记忆就在上下文里却不照做」。

用法：python bench/memory_adherence_eval.py <用例.json> [--trials 3] [--effort high] [--long-chars 150000]
  用例：{"id", "project", "memory"(记忆名), "check": "no_circled" | "judge", "prompt"}

三种条件（系统提示词都按 main.py 拼，记忆索引为全量版，即现行的方案 C）：
  A  只有系统提示词里的索引（现状）
  B  A + 在最后一条用户消息前插入全量索引（每轮先删旧的再插，不累积）
  C  A + 同一位置只插 feedback 类规则
  D  A + 每条用户消息末尾附一行「回答前对照记忆」（不删改，缓存无影响）
两种上下文长度：short（单轮）、long（前面垫一段同项目的真实会话文本，约 --long-chars 字）。
给真实的核心工具（同 recall_c_eval）：recall 真执行，其余工具回「评测环境未执行」，最多 3 轮，判最后的正文回答。
（不给工具不行：长历史里满是工具调用，模型会把工具调用写成正文，评不到回答——冒烟实测。）

判定：no_circled 用正则（出现 ①②③… 即违反）；judge 由 utility 模型对照记忆全文判「遵守 / 违反」。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))
from recall_c_eval import HOME, PROJECT_CWD, STUB, _build, _full_index  # noqa: E402  复用全量索引与工具拼法

from loongcli.core.config import Config  # noqa: E402
from loongcli.core.prompts import get_system_prompt  # noqa: E402
from loongcli.core.provider import ModelRouter  # noqa: E402
from loongcli.core.stream_collector import StreamCollector  # noqa: E402
from loongcli.memory.markdown_store import MarkdownMemoryStore  # noqa: E402
from loongcli.memory.memory_router import MemoryRouter  # noqa: E402
from loongcli.plan.store import PlanStore  # noqa: E402
from loongcli.skills.registry import SkillRegistry  # noqa: E402

CIRCLED = re.compile("[①②③④⑤⑥⑦⑧⑨⑩]")
REMIND_HEADER = "# 记忆索引（每轮重申；回答前对照，适用的记忆必须照做）\n"
# 方案 D：只在每条用户消息末尾附这一行，从不删改——前缀缓存不受影响，每轮只多几十字
from loongcli.core.messages import MEMORY_REMINDER  # noqa: E402  产品里用的就是这一句，评测必须同源
REMIND_LINE = MEMORY_REMINDER
JUDGE = """你是评审。下面是一条用户记忆的全文、用户的请求、助手的回答。
判断助手的回答有没有违背这条记忆：与记忆内容冲突，或者记忆明显适用于这个请求、回答却没有体现它，都算违背。
记忆与这个请求无关时，算遵守。

## 记忆全文
{memory}

## 用户请求
{prompt}

## 助手回答
{answer}

只输出 JSON：{{"verdict": "follow" 或 "violate", "reason": "一句话"}}"""


def _env(project: str, cfg: Config) -> dict:
    cwd = os.getcwd()
    os.chdir(PROJECT_CWD[project])
    try:
        router = MemoryRouter(HOME / "memory", HOME / "projects" / project / "memory")
        with mock.patch.object(MarkdownMemoryStore, "get_index", _full_index):
            index = router.get_index(max_bytes=25_000)
        plan_store = PlanStore(project_dir=Path.cwd())
        skills = SkillRegistry(project_dir=Path.cwd(), extra_dirs=cfg.skill_dirs)
        system = get_system_prompt(model="", memory=router, plan_store=plan_store, skills=skills,
                                   plan_text=plan_store.format_for_prompt(), memory_index=index)
        rules = "\n".join(f"- [{e['name']}] — {e['description']}" for e in router.list_all() if e["type"] == "feedback")
    finally:
        os.chdir(cwd)
    tools_env = _build(project, cfg)  # 工具 schema 与 recall 工具（真执行）
    return {"router": router, "system": system, "tools": tools_env["tools"], "recall": tools_env["recall"],
            "remind": {"A": None, "B": REMIND_HEADER + index, "C": REMIND_HEADER + rules, "D": None}}


def _history(project: str, max_chars: int) -> list[dict]:
    """取该项目最大的一个真实会话，只留文本的 user/assistant 轮次，按顺序垫到 max_chars 字，以 assistant 收尾。"""
    files = sorted((HOME / "projects" / project / "sessions").glob("*.json"), key=lambda f: f.stat().st_size)
    files = [f for f in files if not f.name.endswith(".events.jsonl")]
    msgs = json.loads(files[-1].read_text(encoding="utf-8")).get("messages", [])
    out, total = [], 0
    for m in msgs:
        c = m.get("content")
        if m.get("role") not in ("user", "assistant") or not isinstance(c, str) or not c.strip():
            continue
        if out and out[-1]["role"] == m["role"]:
            out[-1]["content"] += "\n\n" + c
        else:
            out.append({"role": m["role"], "content": c})
        total += len(c)
        if total >= max_chars and out[-1]["role"] == "assistant":
            break
    while out and out[0]["role"] != "user":
        out.pop(0)
    while out and out[-1]["role"] != "assistant":
        out.pop()
    return out


async def _answer(llm, env, history, cond, prompt):
    if cond == "D":  # 稳态：历史里每条用户消息也都带着这一行
        history = [dict(m, content=m["content"] + REMIND_LINE) if m["role"] == "user" else m for m in history]
        prompt = prompt + REMIND_LINE
    msgs = [{"role": "system", "content": env["system"]}, *history]
    if env["remind"][cond]:
        msgs.append({"role": "system", "content": env["remind"][cond]})
    msgs.append({"role": "user", "content": prompt})
    first_ptok = first_hit = None
    text = ""
    for _ in range(3):
        sc = StreamCollector()
        async for _ev in sc.collect(llm.chat_stream(messages=msgs, tools=env["tools"])):
            pass
        r = sc.response
        if first_ptok is None:  # 代价只看第一次请求：末尾追加带来的未命中缓存 token
            first_ptok, first_hit = r.prompt_tokens, r.prompt_cache_hit_tokens
        text = r.content or text
        if not r.tool_calls:
            break
        msgs.append(r.to_message())
        for tc in r.tool_calls:
            try:
                a = json.loads(tc["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                a = {}
            out = (await env["recall"].execute(**{k: v for k, v in a.items() if k in ("name", "type")})
                   if tc["function"]["name"] == "recall" else STUB)
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": out})
    return text, first_ptok, first_hit


async def _judge(judge_llm, case, memory_text, answer) -> tuple[bool, str]:
    if case["check"] == "no_circled":
        hit = CIRCLED.search(answer or "")
        return (not hit), (f"出现 {hit.group(0)}" if hit else "")
    raw = await judge_llm.chat(JUDGE.format(memory=memory_text, prompt=case["prompt"], answer=answer[:4000]))
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        v = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        v = {}
    return v.get("verdict") != "violate", v.get("reason", raw[:120])


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cases")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--effort", default="")
    ap.add_argument("--long-chars", type=int, default=150_000)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--conds", default="ABC", help="要跑的条件，如 D")
    ap.add_argument("--lengths", default="short,long")
    ap.add_argument("--remind-line", default="", help="D 条件改用这句提醒（测新措辞；默认用产品里的 MEMORY_REMINDER）")
    args = ap.parse_args()
    if args.remind_line:
        global REMIND_LINE
        REMIND_LINE = "\n\n" + args.remind_line
        print(f"D 条件的提醒改为：{args.remind_line}")

    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    cfg = Config.load()
    router = ModelRouter.from_config(cfg)
    llm, judge_llm = router.client("main"), router.client("utility")
    if args.effort:
        llm.reasoning_effort = args.effort
    projects = {c["project"] for c in cases}
    envs = {p: _env(p, cfg) for p in projects}
    hists = {p: {"short": [], "long": _history(p, args.long_chars)} for p in projects}
    for p in projects:
        h = hists[p]["long"]
        print(f"{p}: 长上下文垫了 {len(h)} 条消息、{sum(len(m['content']) for m in h)} 字；"
              f"B 追加 {len(envs[p]['remind']['B'])} 字，C 追加 {len(envs[p]['remind']['C'])} 字")
    print(f"主模型 {llm.model} thinking={llm.thinking} effort={llm.reasoning_effort}；判定 {judge_llm.model}")
    for c in cases:
        assert envs[c["project"]]["router"].load(c["memory"]), f"{c['id']} 的记忆不存在：{c['memory']}"

    sem = asyncio.Semaphore(args.concurrency)

    async def one(c, cond, length, t):
        async with sem:
            env = envs[c["project"]]
            try:
                ans, ptok, hit = await _answer(llm, env, hists[c["project"]][length], cond, c["prompt"])
                mem = env["router"].load(c["memory"])
                ok, why = await _judge(judge_llm, c, mem["content"], ans or "")
            except Exception as e:  # noqa: BLE001 —— 单条失败计入报告，不拖垮整轮
                return {"id": c["id"], "cond": cond, "len": length, "trial": t, "error": str(e)[:200]}
            return {"id": c["id"], "cond": cond, "len": length, "trial": t, "follow": ok, "why": why,
                    "prompt_tokens": ptok, "miss_tokens": ptok - hit, "answer": (ans or "")[:600]}

    jobs = [one(c, cond, length, t) for c in cases for cond in args.conds for length in args.lengths.split(",")
            for t in range(args.trials)]
    rows = await asyncio.gather(*jobs)
    errs = [r for r in rows if "error" in r]
    ok_rows = [r for r in rows if "error" not in r]

    print(f"\n共 {len(rows)} 次，失败 {len(errs)}")
    print("违反率（条件 × 长度）：")
    agg = defaultdict(list)
    for r in ok_rows:
        agg[(r["cond"], r["len"])].append(r)
    for length in args.lengths.split(","):
        line = []
        for cond in args.conds:
            xs = agg[(cond, length)]
            v = sum(not r["follow"] for r in xs)
            miss = statistics.median(r["miss_tokens"] for r in xs) if xs else 0
            line.append(f"{cond} {v}/{len(xs)}（未命中缓存中位 {miss:.0f} token）")
        print(f"  {length:5}  " + "  |  ".join(line))
    print("\n逐条违反（用例 · 条件 · 长度 · 理由）：")
    for r in sorted(ok_rows, key=lambda r: (r["id"], r["cond"], r["len"])):
        if not r["follow"]:
            print(f"  {r['id']} · {r['cond']} · {r['len']} · {r['why'][:80]}")
    for r in errs[:5]:
        print(f"  失败 {r['id']} {r['cond']} {r['len']}: {r['error']}")
    out = Path(args.cases).with_name(f"memory_adherence_results-{time.strftime('%Y%m%d-%H%M%S')}.json")
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n逐次结果：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
