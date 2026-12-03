"""系统提示词与工具定义的逐块 token 表（todo 28.1）：看清每轮固定前缀里谁占了多少。

用法：python bench/prompt_breakdown.py [--cwd D:/HKUDS/loongcli] [--out 报告.md]

做法：
1. 抓真实请求——在进程内跑一次 loongcli 非交互模式，拦下第一次模型调用，拿到真正发出去的系统提示词与工具定义
   （不手拼，保证与实际一致：含当时连上的 MCP 工具、LOONG.md、技能清单、记忆索引）。
2. 用真实分词器计数——对主角色的供应商发 max_tokens=1 的请求，读 usage.prompt_tokens：
   - 基线 B0：只有一条用户消息「a」；
   - 系统提示词按顶层「# 」标题切块，每块单独作为 system 消息：块的 token = P(块) − B0；
     LOONG.md 那一块再按「## 」细分；
   - 工具：全部工具 T_all = P(全部工具) − B0；单个工具用留一法：T_all − P(去掉它)，
     剩下的差额是工具列表的固定包装开销（单独发一个工具会把包装重复算 N 次）。
   - 校验：各块之和 + 工具合计 vs 完整请求的 prompt_tokens，误差应在 5% 以内。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from unittest import mock

from openai import AsyncOpenAI

from loongcli.core.config import Config
from loongcli.core.provider import ModelRouter

CODE_SECTIONS = ("身份", "系统", "执行任务", "谨慎操作", "验证", "使用工具", "计划", "技能", "MCP", "交流风格")


class _Captured(Exception):
    pass


def capture_request(cwd: str) -> tuple[str, list[dict]]:
    """进程内跑一次 loongcli，拦下第一次 chat_stream，返回 (系统提示词, 工具定义)。"""
    import loongcli.main as lmain
    from loongcli.core.llm import LLMClient
    box: dict = {}

    async def fake_stream(self, messages, tools=None):
        box["messages"], box["tools"] = messages, tools or []
        raise _Captured()
        yield  # noqa: unreachable —— 让它成为异步生成器

    old_cwd, old_argv = os.getcwd(), sys.argv
    os.chdir(cwd)
    sys.argv = ["loongcli", "--output-format", "json", "a"]
    try:
        with mock.patch.object(LLMClient, "chat_stream", fake_stream), \
             mock.patch("sys.stdin", open(os.devnull, encoding="utf-8")):
            try:
                lmain.main()
            except SystemExit:
                pass
    finally:
        os.chdir(old_cwd)
        sys.argv = old_argv
    if "messages" not in box:
        raise RuntimeError("没有拦到模型请求")
    system = next(m["content"] for m in box["messages"] if m["role"] == "system")
    return system, box["tools"]


def split_sections(system: str) -> list[tuple[str, str, str]]:
    """按顶层「# 」标题切块，返回 (标题, 来源, 文本)。LOONG.md 那块再按「## 」细分。"""
    # 「MCP 工具：」列表没有 # 标题，单独切开，免得被算进前一块（曾把约 1.4K 字的 MCP 描述算进了 LOONG.md）
    blocks = re.split(r"\n(?=# |MCP 工具：)", system)
    out = []
    in_loong = False  # LOONG.md 自带「# 」顶层标题，会被切成几块：从「项目指引」起、到下一个代码段之前都算 LOONG.md
    for b in blocks:
        title = b.splitlines()[0].lstrip("# ").strip()[:40] if b.strip() else "(空)"
        if title.startswith("项目指引"):
            in_loong = True
        elif title.startswith(("可用技能", "记忆", "环境", "活跃计划", "外部工具")) or "MCP" in title:
            in_loong = False
        if in_loong and not title.startswith("项目指引"):
            out.append(("LOONG.md · " + title, "用户 LOONG.md", b))
            continue
        if title.startswith("记忆"):  # 记忆段 = 使用说明（代码）+ 索引（自动生成），分开计
            subs = re.split(r"\n(?=## )", b)
            for i, sb in enumerate(subs):
                st = sb.splitlines()[0].lstrip("# ").strip()[:40]
                out.append(((title + " · " + st) if i else title + "（使用说明）",
                            "自动生成（记忆索引）" if "索引" in st else "代码内置", sb))
            continue
        if title.startswith("项目指引"):
            subs = re.split(r"\n(?=## )", b)
            for i, sb in enumerate(subs):
                st = sb.splitlines()[0].lstrip("# ").strip()[:40]
                out.append((("LOONG.md · " + st) if i else "LOONG.md 开头", "用户 LOONG.md", sb))
            continue
        if title.startswith("可用技能"):
            src = "自动生成（技能清单）"
        elif "记忆" in title:
            src = "自动生成（记忆索引）"
        elif title.startswith("环境"):
            src = "代码模板 + 环境快照"
        elif "计划" in title and "活跃" in title:
            src = "自动生成（活跃计划）"
        elif title.startswith("MCP") or "MCP" in title:
            src = "代码 / MCP 描述"
        else:
            src = "代码内置"
        out.append((title, src, b))
    return out


async def count(args, system: str, tools: list[dict]) -> int:
    cfg = Config.load()
    main_llm = ModelRouter.from_config(cfg).client("main")
    client = AsyncOpenAI(api_key=main_llm._api_key, base_url=main_llm.base_url)
    sem = asyncio.Semaphore(args.concurrency)

    async def prompt_tokens(messages, tool_list=None) -> int:
        kw = {"model": main_llm.model, "messages": messages, "max_tokens": 1}
        if tool_list:
            kw["tools"] = tool_list
        if main_llm._provider_type == "deepseek":
            kw["extra_body"] = {"thinking": {"type": "disabled"}}
        async with sem:
            r = await client.chat.completions.create(**kw)
        return r.usage.prompt_tokens

    user = {"role": "user", "content": "a"}
    sections = split_sections(system)
    names = [t["function"]["name"] for t in tools]

    b0, full, t_all = await asyncio.gather(
        prompt_tokens([user]),
        prompt_tokens([{"role": "system", "content": system}, user], tools),
        prompt_tokens([user], tools),
    )
    sec_tok = await asyncio.gather(*(prompt_tokens([{"role": "system", "content": txt}, user]) for _, _, txt in sections))
    loo = await asyncio.gather(*(prompt_tokens([user], [t for t in tools if t is not tool]) for tool in tools))

    sec_rows = [(n, src, len(txt), p - b0) for (n, src, txt), p in zip(sections, sec_tok)]
    tools_total = t_all - b0
    tool_rows = [(name, len(json.dumps(tool, ensure_ascii=False)), t_all - p) for name, tool, p in zip(names, tools, loo)]
    wrapper = tools_total - sum(r[2] for r in tool_rows)
    sys_sum = sum(r[3] for r in sec_rows)
    est = b0 + sys_sum + tools_total
    err = (est - full) / full

    lines = [f"# 系统提示词 + 工具定义 token 表（{time.strftime('%Y-%m-%d %H:%M')}，cwd={args.cwd}，模型 {main_llm.model}）", "",
             f"完整请求（系统提示词 + 全部工具 + 一条用户消息「a」）：**{full} token**；"
             f"各块之和估算 {est}（误差 {err:+.1%}）。基线（只有用户消息）{b0}。", "",
             f"- 系统提示词合计 ≈ {sys_sum} token（{len(system)} 字）",
             f"- 工具定义合计 ≈ {tools_total} token（{len(tools)} 个工具，其中列表包装开销约 {wrapper}）", "",
             "## 系统提示词（按块）", "", "| 块 | 来源 | 字数 | token | 占完整请求 |", "|---|---|---|---|---|"]
    for n, src, chars, tok in sorted(sec_rows, key=lambda r: -r[3]):
        lines.append(f"| {n} | {src} | {chars} | {tok} | {tok / full:.1%} |")
    lines += ["", "## 工具定义（留一法，按 token 降序）", "", "| 工具 | schema 字数 | token | 占完整请求 |", "|---|---|---|---|"]
    for name, chars, tok in sorted(tool_rows, key=lambda r: -r[2]):
        lines.append(f"| {name} | {chars} | {tok} | {tok / full:.1%} |")
    lines.append(f"| （工具列表包装开销） | — | {wrapper} | {wrapper / full:.1%} |")
    report = "\n".join(lines) + "\n"
    print(report)
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"已写入 {args.out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cwd", default=os.getcwd())
    ap.add_argument("--out", default="")
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()
    # 抓请求要在事件循环外做：loongcli.main() 自己会 asyncio.run
    system, tools = capture_request(args.cwd)
    return asyncio.run(count(args, system, tools))


if __name__ == "__main__":
    raise SystemExit(main())
