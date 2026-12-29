from __future__ import annotations
from datetime import datetime, timezone
import logging
import re

from loongcli.core.llm import LLMClient
from loongcli.core.stream_collector import StreamCollector
from loongcli.core.attachments import POST_COMPACT_CHAR_BUDGET, build_attachments
from loongcli.core.messages import (
    message_text, to_content_parts, count_images, recycle_old_images,
    ORIGIN_KEY, REASONING_KEY, injected, is_injected, is_real_user,
    merge_user_content as _merge_user_content,
    strip_reminder_from_content,
)

logger = logging.getLogger(__name__)

SUMMARY_TOKEN_RESERVE = 13000

# 压缩后的回差（todo 44）：压缩后的体积仍高于压缩线时，要再涨出这么一截才再压——否则之后每次调模型都会再压一次
#（实测压缩线 1.2 万时 39 次调用压了 30 次，每次都是一次摘要调用）。余量取压缩线的 15%，至少 2000 token。
REARM_MARGIN_RATIO = 0.15
REARM_MARGIN_MIN = 2000
# 恢复附件里重挂的文件原文，总字数不超过「压缩线 × 这个系数」（且不超过 POST_COMPACT_CHAR_BUDGET）：
# 0.5 字 / token，约等于压缩线的四分之一（中文约 1–1.5 字一个 token，代码约 3–4 字）
ATTACHMENT_CHARS_PER_THRESHOLD_TOKEN = 0.5

# 兜底估算里每张图片的固定 token 估值（Qwen 默认每图 token 预算约 1280，设计文档 §7）。
# message_text 把图片计为 "[图片]" 几个字符，不加这项会严重低估含图历史的体积。
IMAGE_TOKEN_ESTIMATE = 1280


def model_context_window(model: str) -> int:
    """Return the max context window (tokens) for a known model, or a safe default."""
    from loongcli.core.provider import context_window
    return context_window(model)


COMPACT_INSTRUCTION = """\
严禁调用任何工具。不要调用 read_file、shell 或任何其他工具。
工具调用会被拒绝，你只有这一次机会。你的全部回复必须是纯文本。

请总结以上对话历史（注意：本条消息本身是系统内部压缩指令，不属于用户的请求，切勿将其写入「主要意图」或「所有用户消息」）。

先输出 <analysis> 块，按时间顺序梳理对话中的关键事件。然后输出 <summary> 块，包含以下 9 个固定章节：

1. **主要意图** — 真实用户的所有明确请求和目标（不包含本条系统总结指令）
2. **关键技术概念** — 重要的技术栈、框架、架构决策
3. **文件与代码** — 查看、修改、创建的文件路径，附关键代码片段（路径:行号）和修改原因
4. **错误与修复** — 遇到的每个错误及其解决方式，避免重复踩坑
5. **问题解决** — 已解决的问题及方案
6. **所有用户消息** — 逐条列出历史对话中真实用户的消息原文（纠正、偏好、约束、需求变更一个不落；不要收录本条系统总结指令或系统注入标记）
7. **待办任务** — 明确请求但尚未完成的任务
8. **当前工作** — 用最细粒度描述摘要前正在进行的工作（精确到文件名、函数名、当前步骤）
9. **下一步** — 根据最近的请求建议下一步，引用对话原文作为依据

用中文输出。<summary> 部分要足够详细，确保仅凭摘要就能继续工作。

再次强调：不要调用任何工具，直接输出纯文本。"""

SUMMARY_MARKER = "[对话历史摘要]"
SUMMARY_ACK = "好的，我已了解之前的对话内容。请继续。"
SUMMARY_TRUNCATED_NOTICE = (
    "[注意：本摘要因达到输出长度上限被截断，继续修改前请先核对工作区文件与测试真实状态]"
)

BOUNDARY_TEMPLATE = (
    "[compact-boundary] mode={mode} | pre_tokens={pre_tokens} | "
    "pre_messages={pre_messages} | timestamp={timestamp}"
)

KEEP_RECENT_TURNS = 3
# 保留区按「段」计（见 _segment_units），最多这么多段。只按用户轮次算的话，一个长回合（单回合
# 可有上百次工具调用）整个都在「最近 3 轮」里，压了等于没压——2026-11-19 p4-1 实测上下文 236K、57 次超阈值、0 次压缩。
KEEP_RECENT_UNITS = 8
TOOL_RESULT_PLACEHOLDER = "[工具已执行，结果见摘要]"

SNIP_AGE_THRESHOLD = 20
SNIP_MARKER = "[snip] 已删除 {count} 条远古消息，保留最近 {kept} 轮对话"

def snip(messages: list[dict], threshold: int = SNIP_AGE_THRESHOLD) -> tuple[list[dict], int]:
    """Delete ancient messages beyond `threshold` turns, keeping system msg and recent turns.

    Returns (new_messages, count_of_removed_messages).
    Zero API cost — just drops old messages and inserts a marker.

    唯一余生用途：Compactor 摘要请求超窗时扔最老的消息保住请求不 400。
    曾经它是"五层压缩金字塔"的一层（连同 collapse/micro_compact），2026-07-19 金字塔
    已删——bench 实测保前缀吃缓存比删改历史便宜 ~22x（命中 98% vs 12%），只为省钱
    改写中段历史在缓存时代是负资产；且五层机制连作者都讲不清（认知负债）。
    """
    if not messages:
        return messages, 0

    system_msg = messages[0] if messages[0].get("role") == "system" else None
    start = 1 if system_msg else 0

    turns = _segment_turns(messages, start)
    if len(turns) <= threshold:
        return messages, 0

    keep_turns = turns[-threshold:]
    dropped_turns = turns[:-threshold]
    dropped_count = sum(len(t) for t in dropped_turns)

    marker = SNIP_MARKER.format(count=dropped_count, kept=threshold)
    result: list[dict] = []
    if system_msg:
        result.append(system_msg)
    result.append(injected("user", marker, "compact"))
    result.append(injected("assistant", "好的，已了解。", "compact"))
    for turn in keep_turns:
        result.extend(turn)

    return _fix_role_alternation(result[:3], result[3:]), dropped_count


def _segment_turns(messages: list[dict], start: int) -> list[list[dict]]:
    """按真实用户消息分轮。注入的 user 消息（验证提醒、任务通知、时间标记等）留在它所在的那一轮里，
    不另算一轮——否则 snip 和「退出时压缩」的触发条件都会把它们当成用户轮次（todo 46）。"""
    turns: list[list[dict]] = []
    current: list[dict] = []
    for msg in messages[start:]:
        if is_real_user(msg) and current:
            turns.append(current)
            current = []
        current.append(msg)
    if current:
        turns.append(current)
    return turns


def _segment_units(messages: list[dict], start: int) -> list[list[dict]]:
    """按「段」切：每条用户消息开一段，紧跟在工具结果之后的模型回复（回合内的下一次迭代）也开一段。

    一段 = [用户消息] + 模型回复 + 它的工具结果。工具结果永远和发起它的那条模型回复在同一段，
    所以按段截取不会留下孤儿 tool 消息（API 会以 400 拒绝）。"""
    units: list[list[dict]] = []
    current: list[dict] = []
    for msg in messages[start:]:
        starts_unit = msg["role"] == "user" or (
            msg["role"] == "assistant" and current and current[-1]["role"] == "tool"
        )
        if starts_unit and current:
            units.append(current)
            current = []
        current.append(msg)
    if current:
        units.append(current)
    return units


def _kept_unit_count(units: list[list[dict]]) -> int:
    """保留多少段：最近 KEEP_RECENT_TURNS 个用户轮次里的段，但不超过 KEEP_RECENT_UNITS。
    只数真实用户消息开头的段：注入的 user 消息也会开新段（保证工具结果不落单），但不占「最近 3 轮」的名额（todo 46）。"""
    user_starts = [i for i, u in enumerate(units) if is_real_user(u[0])]
    first = user_starts[-KEEP_RECENT_TURNS] if len(user_starts) >= KEEP_RECENT_TURNS else 0
    return min(len(units) - first, KEEP_RECENT_UNITS)


def _replace_tool_results(messages: list[dict]) -> list[dict]:
    result = []
    for msg in messages:
        if msg["role"] == "tool":
            result.append({**msg, "content": TOOL_RESULT_PLACEHOLDER})
        else:
            result.append(msg)
    return result


def _snip_to_token_budget(messages: list[dict], budget: int) -> tuple[list[dict], int]:
    """按 token 预算从最老的 _segment_units 逐段丢弃并插入 [snip] 标记对，至少保留最后一段。"""
    if not messages:
        return messages, 0
    system_msg = messages[0] if messages[0].get("role") == "system" else None
    start = 1 if system_msg else 0
    units = _segment_units(messages, start)
    if len(units) <= 1:
        return messages, 0

    sys_tokens = _estimate_tokens([system_msg]) if system_msg else 0
    unit_tokens = [_estimate_tokens(u) for u in units]
    kept_tokens = sum(unit_tokens)
    marker_overhead = 40

    drop_until = 0
    while drop_until < len(units) - 1 and (sys_tokens + marker_overhead + kept_tokens) >= budget:
        kept_tokens -= unit_tokens[drop_until]
        drop_until += 1

    if drop_until == 0:
        return messages, 0

    def _build(cut: int) -> tuple[list[dict], int]:
        dropped = sum(len(u) for u in units[:cut])
        kept_u = units[cut:]
        kept_turns = sum(1 for u in kept_u if is_real_user(u[0])) or len(kept_u)
        prefix: list[dict] = [system_msg] if system_msg else []
        prefix.append(injected("user", SNIP_MARKER.format(count=dropped, kept=kept_turns), "compact"))
        prefix.append(injected("assistant", "好的，已了解。", "compact"))
        flat_kept = [m for u in kept_u for m in u]
        return _fix_role_alternation(prefix, flat_kept), dropped

    merged, dropped_count = _build(drop_until)
    while drop_until < len(units) - 1 and _estimate_tokens(merged) >= budget:
        drop_until += 1
        merged, dropped_count = _build(drop_until)
    return merged, dropped_count


def _fix_role_alternation(prefix: list[dict], kept: list[dict]) -> list[dict]:
    result = list(prefix)
    for msg in kept:
        if msg["role"] == "tool":
            result.append(msg)
            continue
        if result and msg["role"] == result[-1]["role"] == "assistant":
            # assistant content 恒为纯文本（模型只吐字），走 message_text 收口即安全；同时合并保留 _reasoning 审计字段
            prev = result[-1]
            merged_content = (message_text(prev) + "\n\n" + message_text(msg)).strip() or None
            merged_asst = {**prev, "content": merged_content}
            merged_reasoning = "\n\n".join(
                r for r in (prev.get(REASONING_KEY), msg.get(REASONING_KEY))
                if isinstance(r, str) and r
            )
            if merged_reasoning:
                merged_asst[REASONING_KEY] = merged_reasoning
            if not is_injected(prev) or not is_injected(msg):
                merged_asst.pop(ORIGIN_KEY, None)
            if msg.get("tool_calls"):
                merged_asst["tool_calls"] = msg["tool_calls"]
                merged_asst["content"] = merged_asst.get("content") or None
            result[-1] = merged_asst
        elif result and msg["role"] == result[-1]["role"] == "user":
            # user content 可能含图片（多模态 list），必须保图片地合并
            merged = {**result[-1], "content": _merge_user_content(result[-1].get("content"), msg.get("content"))}
            if is_real_user(result[-1]) or is_real_user(msg):
                merged.pop(ORIGIN_KEY, None)   # 合进了真实用户的话：整条按真实用户算，不能继承注入标记（todo 46）
            result[-1] = merged
        else:
            result.append(msg)
    return result


class Compactor:
    def __init__(self, llm: LLMClient, threshold: int = 800000, plan_store=None,
                 task_manager=None, skill_registry=None, window_for=None, cost_tracker=None):
        """window_for(model) -> 上下文窗口：给了就按**当前**模型实时算压缩线（会话中 /model 换模型后跟着变）；
        不给则用固定的 threshold（配置里写死 compact_threshold、子代理等）。"""
        self.llm = llm
        self._threshold = threshold
        self.window_for = window_for
        self.plan_store = plan_store
        self.task_manager = task_manager
        self.skill_registry = skill_registry
        self.cost_tracker = cost_tracker
        self._rearm_above: int | None = None    # 回差水位：压缩后仍超线时，体积超过它才再压

    @property
    def threshold(self) -> int:
        if self.window_for is not None:
            return max(0, self.window_for(self.llm.model) - SUMMARY_TOKEN_RESERVE)
        return self._threshold

    @threshold.setter
    def threshold(self, value: int) -> None:
        self._threshold = value
        self.window_for = None

    @property
    def attachment_budget(self) -> int:
        """恢复附件里文件原文的总字数上限：按压缩线换算，大压缩线下仍是原来的固定上限。"""
        return min(POST_COMPACT_CHAR_BUDGET, max(0, int(self.threshold * ATTACHMENT_CHARS_PER_THRESHOLD_TOKEN)))

    def note_post_compact(self, tokens: int) -> None:
        """记下压缩后的体积。仍高于压缩线就设回差水位：体积再涨出一截之前不再压（todo 44）。
        压缩刚完成时用估算值先设一次，下一次请求回报真实值后由 AgentLoop 再调一次校准。"""
        if tokens > self.threshold:
            self._rearm_above = tokens + max(REARM_MARGIN_MIN, int(self.threshold * REARM_MARGIN_RATIO))
            logger.warning("压缩后体积 %d 仍高于压缩线 %d：涨到 %d 之前不再自动压缩",
                           tokens, self.threshold, self._rearm_above)
        else:
            self._rearm_above = None

    def should_compact(self, prompt_tokens: int, messages: list[dict]) -> bool:
        if prompt_tokens <= 0:
            return False
        if prompt_tokens <= self.threshold:
            self._rearm_above = None          # 回落到线下：回差解除（例如 /clear 之后），下次照常按压缩线判断
            return False
        if self._rearm_above is not None and prompt_tokens <= self._rearm_above:
            return False
        start = 1 if messages and messages[0].get("role") == "system" else 0
        units = _segment_units(messages, start)
        return len(units) > _kept_unit_count(units)

    async def compact(
        self,
        messages: list[dict],
        active_skill: str | None = None,
        mode: str = "auto",
        pre_tokens: int = 0,
    ) -> list[dict]:
        system_msg = messages[0] if messages[0].get("role") == "system" else None
        start = 1 if system_msg else 0

        units = _segment_units(messages, start)
        keep_n = _kept_unit_count(units)
        if len(units) <= keep_n:
            return messages

        kept_units = units[-keep_n:]
        summary = await self._summarize(messages, active_skill, mode=mode, pre_tokens=pre_tokens)
        logger.info("Compacted %d messages into summary (%d chars)", len(messages), len(summary))

        boundary = BOUNDARY_TEMPLATE.format(
            mode=mode,
            pre_tokens=pre_tokens,
            pre_messages=len(messages),
            timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )

        # 保留区的工具结果换占位（结论已写进模型自己的回复）——唯一例外是模型还没回应过的那批：
        # 消息停在工具结果上 = 回合中途、马上要再调模型，它下一步要看的正是这些结果，换掉就等于让它白调一次。
        pending = kept_units[-1] if kept_units[-1][-1]["role"] == "tool" else None
        kept_messages = []
        for unit in kept_units:
            kept_messages.extend(unit if unit is pending else _replace_tool_results(unit))
        # 保留区里没有真实用户消息（回合中途压缩，保留区从模型回复或某条注入消息开始）：把最近一条真实用户消息
        # 原样钉在最前，任务原文不靠摘要转述。原先只在保留区「不以 user 开头」时才钉、且回退查找会钉到工具图片等
        # 注入消息上——两种情况下任务原文都丢了（todo 46）
        if not any(is_real_user(m) for m in kept_messages):
            for unit in reversed(units[:-keep_n]):
                real = next((m for m in reversed(unit) if is_real_user(m)), None)
                if real is not None:
                    pinned = {**real, "content": strip_reminder_from_content(real.get("content"))}
                    kept_messages.insert(0, pinned)
                    break

        prefix: list[dict] = []
        if system_msg:
            prefix.append(system_msg)
        prefix.append(injected("user", f"{boundary}\n{SUMMARY_MARKER}\n{summary}", "compact"))
        prefix.append(injected("assistant", SUMMARY_ACK, "compact"))

        attachments = build_attachments(
            messages, self.plan_store, self.task_manager,
            skill_registry=self.skill_registry, active_skill=active_skill,
            file_budget=self.attachment_budget,
            allow_running_tasks=(mode != "exit"),
        )

        result = _fix_role_alternation(prefix + attachments, kept_messages)
        # 压缩本就重写历史、重置前缀缓存，此时顺手对保留区超窗旧图回收到低水位（5 张），零额外缓存损失。
        result, _ = recycle_old_images(result)
        self.note_post_compact(_estimate_tokens(result))
        return result

    async def _summarize(self, messages: list[dict], active_skill: str | None = None, mode: str = "auto", pre_tokens: int = 0) -> str:
        instruction = COMPACT_INSTRUCTION
        if active_skill:
            instruction += (
                f"\n\n注意：当前正在执行技能 '{active_skill}'。技能指令原文会在压缩后自动重新挂载，"
                "摘要中只需详细记录执行进度（已完成哪几步、当前在哪一步、产出了什么），不要复述技能指令本身。"
            )
        if mode == "auto":
            instruction += "\n\n不要在摘要中提出新问题或建议用户回答任何内容。摘要应纯粹记录事实，不包含后续提问。"

        # 摘要请求的输入：预算内喂完整历史，超预算才 snip 扔最老的保住请求不超窗。
        # 不再按 provider 分流（2026-07-19 金字塔删除）：主流云厂商全有自动前缀缓存
        # （DS 1:120、qwen 实测稳态命中 72%），完整历史吃缓存比先删改历史便宜 ~22x
        # （命中 98% vs 12%）且摘要不丢早期"主要意图"；无缓存 provider（本地模型等）
        # 的摘要是罕见的保险丝事件，一次全价可接受，不为它维护第二条路径。
        sanitized_messages = []
        for m in messages:
            if is_real_user(m):
                cleaned = strip_reminder_from_content(m.get("content"))
                sanitized_messages.append({**m, "content": cleaned} if cleaned != m.get("content") else m)
            else:
                sanitized_messages.append(m)

        window = model_context_window(self.llm.model)
        budget = window - SUMMARY_TOKEN_RESERVE
        instruction_msg = {"role": "user", "content": instruction}
        instr_tokens = _estimate_tokens([instruction_msg])
        raw_est = _estimate_tokens(sanitized_messages)
        est_tokens = (max(pre_tokens, raw_est) if pre_tokens > 0 else raw_est) + instr_tokens
        if est_tokens < budget:
            compact_messages = sanitized_messages + [instruction_msg]
        else:
            # 若 API 实测 pre_tokens 高于本地字符估算，按实测倍率折算本地估算预算，确保单长轮或高密度文本确实被裁到窗内
            scale = (pre_tokens / raw_est) if (pre_tokens > raw_est and raw_est > 0) else 1.0
            local_budget = max(1, int((budget - instr_tokens) / scale))
            snipped, _ = _snip_to_token_budget(sanitized_messages, local_budget)
            compact_messages = snipped + [instruction_msg]

        collector = StreamCollector()
        async for _ in collector.collect(
            self.llm.chat_stream(messages=compact_messages),
        ):
            pass

        resp = collector.response
        if self.cost_tracker is not None and resp is not None and (resp.prompt_tokens > 0 or resp.completion_tokens > 0):
            self.cost_tracker.record("compact", self.llm.model, {
                "prompt_tokens": resp.prompt_tokens,
                "completion_tokens": resp.completion_tokens,
                "prompt_cache_hit_tokens": resp.prompt_cache_hit_tokens,
                "prompt_cache_miss_tokens": resp.prompt_cache_miss_tokens,
                "reasoning_tokens": resp.reasoning_tokens,
            })

        summary = _extract_summary(resp.content)
        # 确定性守卫：摘要为空/过短（模型无视"严禁调用工具"的 prompt 禁令硬发
        # tool_calls、输出被截断等）时放弃本次压缩——prompt 禁令赌不得，而拿
        # 空摘要替换全史等于销毁当前工作上下文。抛异常走调用方的失败路径，原历史保留。
        if len(summary.strip()) < 50:
            raise ValueError(f"压缩摘要过短（{len(summary.strip())} 字符），放弃本次压缩以保留原历史")
        if resp is not None and resp.finish_reason == "length":
            summary = f"{summary.rstrip()}\n\n{SUMMARY_TRUNCATED_NOTICE}"
        return summary


def _tool_calls_text_len(msg: dict) -> int:
    tcs = msg.get("tool_calls")
    if not isinstance(tcs, list):
        return 0
    total = 0
    for tc in tcs:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function")
        if isinstance(fn, dict):
            name = fn.get("name")
            args = fn.get("arguments")
            if isinstance(name, str):
                total += len(name)
            if isinstance(args, str):
                total += len(args)
    return total


def _estimate_tokens(messages: list[dict]) -> int:
    """无 API 真实值时的 token 兜底估算：文本（含 tool_calls 函数名与参数）按字符数 // 2，每张图片加固定估值。"""
    return (
        sum(len(message_text(m)) + _tool_calls_text_len(m) for m in messages) // 2
        + count_images(messages) * IMAGE_TOKEN_ESTIMATE
    )


def _extract_summary(raw: str) -> str:
    # 先剥离外层头部完整的 <analysis>...</analysis>（避免草稿里引用的 <summary> 示例抢占外层锚点）
    cleaned = re.sub(r"^\s*<analysis>.*?</analysis>\s*", "", raw, flags=re.DOTALL)
    open_s = cleaned.find("<summary>")
    close_a = cleaned.find("</analysis>")
    open_a = cleaned.find("<analysis>")
    # 思考模型常在 reasoning_content 通道开 <analysis>，切到正文通道吐孤立 </analysis> 后再写 <summary>
    if close_a != -1 and (open_a == -1 or close_a < open_a) and (open_s == -1 or close_a < open_s):
        cleaned = cleaned[close_a + len("</analysis>"):]
        open_s = cleaned.find("<summary>")
    if open_s != -1:
        body = cleaned[open_s + len("<summary>"):]
        # 锚定最外层最后一个 </summary>，防止狗粮自举对话正文讨论 </summary> 标签时提前截断
        close_s = body.rfind("</summary>")
        if close_s != -1:
            return body[:close_s].strip()
        return body.strip()
    cleaned = re.sub(r"<analysis>.*?</analysis>", "", cleaned, flags=re.DOTALL)
    return cleaned.strip()
