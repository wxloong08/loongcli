from __future__ import annotations
import asyncio
import hashlib
import json
import logging
import os
import re
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass
from typing import AsyncIterator, Awaitable, Callable

from loongcli.core.llm import LLMClient, MAX_IMAGES_PER_REQUEST, describe_error
from loongcli.core.events import TextDelta, ToolCallStart, ToolCallResult, AgentDone, CompactStart, CompactNotice, TaskNotification, ConfirmRequest, BatchProgress, PlanApproval, QueuedInputInjected
from loongcli.core.stream_collector import StreamCollector
from loongcli.core.compact import Compactor, _estimate_tokens
from loongcli.core.messages import (
    message_text, has_images, count_images, build_user_content, recycle_old_images, parse_image_sentinel,
    KEEP_RECENT_IMAGES, MEMORY_REMINDER, PLAN_MODE_REMINDER, PLAN_EXIT_REMINDER,
    ORIGIN_KEY, injected, is_real_user, strip_memory_reminder,
)
from loongcli.core.circuit_breaker import CompactCircuitBreaker
from loongcli.core.telemetry import EventLogger, NULL_TELEMETRY
from loongcli.core.tool_result_manager import ToolResultManager
from loongcli.core.resume_gap import date_rollover_messages
from loongcli.tools.base import ToolRegistry, validate_tool_args, _type_label
from loongcli.tools.routing import AgentRole, PLAN_READ_ONLY_DELEGATE, SUBAGENT_READ_ONLY_TOOLS
from loongcli.security.permissions import PermissionChecker, Decision, PermissionMode
from loongcli.security.auto_review import referenced_scripts
from loongcli.memory.conversation import ConversationStore, project_tool_results_dir
from loongcli.hooks.manager import HookManager, HookEvent
from loongcli.skills.registry import SkillRegistry
from loongcli.tools.shell import resolve_shell

logger = logging.getLogger(__name__)

_SHELL_EXIT_CODE_RE = re.compile(r"^\[exit code: (-?\d+)\b")
_COMMON_ERROR_PREFIXES = ("错误：", "⚠", "未找到技能 ", "MCP tool error")
_NON_SHELL_ERROR_PREFIXES = ("Error:", "Error ", "Failed to ")
_INTERRUPTED_TOOL_PREFIXES = (
    "[用户中断，该调用未执行完成]",
    "[上次会话异常中断，该工具调用未完成]",
)
_TASK_JSON_TOOLS = ("delegate", "batch_delegate", "task_status", "wait_tasks")
_WAIT_TASKS_NON_SUCCESS_STATUSES = ("failed", "timeout", "not_found", "running (timeout)")
_TOP_STATUS_FALLBACK_RE = re.compile(r'"status"\s*:\s*"(failed|timeout)"')
_BATCH_ZERO_COMPLETED_RE = re.compile(r'"completed"\s*:\s*0\b')
_BATCH_NONZERO_FAILED_RE = re.compile(r'"failed"\s*:\s*[1-9]\d*')
_BATCH_NONZERO_TIMEOUT_RE = re.compile(r'"timed_out"\s*:\s*[1-9]\d*')
_WAIT_SUCCESS_OR_LIVE_RE = re.compile(r'"status"\s*:\s*"(?:completed|running)"')
_WAIT_FAIL_KIND_RE = re.compile(r'"status"\s*:\s*"(?:failed|not_found)"')
_WAIT_TIMEOUT_KIND_RE = re.compile(r'"status"\s*:\s*"(?:timeout|running \(timeout\))"')


def _truncated_task_json_failure_kind(tool_name: str, text: str) -> str | None:
    """超 60K 截断导致 JSON 解析失败时，从顶层保留头部（result/results 之前前 400 字符）回退识别失败/超时态。"""
    if tool_name == "wait_tasks":
        if _WAIT_SUCCESS_OR_LIVE_RE.search(text):
            return None
        if _WAIT_FAIL_KIND_RE.search(text):
            return "failed"
        if _WAIT_TIMEOUT_KIND_RE.search(text):
            return "timeout"
        return None

    top_head = re.split(r'"results?"\s*:', text[:600], maxsplit=1)[0][:400]
    m = _TOP_STATUS_FALLBACK_RE.search(top_head)
    if m:
        return m.group(1)
    if tool_name == "batch_delegate" and _BATCH_ZERO_COMPLETED_RE.search(top_head):
        if _BATCH_NONZERO_FAILED_RE.search(top_head):
            return "failed"
        if _BATCH_NONZERO_TIMEOUT_RE.search(top_head):
            return "timeout"
    return None


def _delegate_failure_kind(tool_name: str, text: str) -> str | None:
    """识别 delegate / batch_delegate / task_status / wait_tasks JSON 返回中的失败或超时终态（与 TUI / Web UI 同口径）。"""
    if tool_name not in _TASK_JSON_TOOLS or not text.startswith("{"):
        return None
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return _truncated_task_json_failure_kind(tool_name, text)
    if not isinstance(data, dict):
        return None
    status = data.get("status")
    if status in ("failed", "timeout"):
        return status
    if tool_name == "batch_delegate" and data.get("completed") == 0:
        if (data.get("failed") or 0) > 0:
            return "failed"
        if (data.get("timed_out") or 0) > 0:
            return "timeout"
    if tool_name == "wait_tasks":
        entries = data.get("results")
        if isinstance(entries, list) and entries and all(
            isinstance(e, dict) and e.get("status") in _WAIT_TASKS_NON_SUCCESS_STATUSES
            for e in entries
        ):
            if any(e.get("status") in ("failed", "not_found") for e in entries):
                return "failed"
            return "timeout"
    return None


def _is_tool_error_result(tool_name: str, result: object, tool_errored: bool) -> bool:
    """判定工具执行结果是否出错/被拦截/超时/中断，与 TUI tool_display 及 Web UI app.js 的徽章口径对齐。"""
    if tool_errored:
        return True
    if not isinstance(result, str):
        return False
    t = result.lstrip()
    if t.startswith(_COMMON_ERROR_PREFIXES) or t.startswith(_INTERRUPTED_TOOL_PREFIXES):
        return True
    if tool_name != "shell" and t.startswith(_NON_SHELL_ERROR_PREFIXES):
        return True
    if _delegate_failure_kind(tool_name, t) is not None:
        return True
    m = _SHELL_EXIT_CODE_RE.match(t)
    return bool(m and m.group(1) != "0")

# 整次 run_stream（一条用户消息的完整执行）的工具调用总额，不是迭代轮级——
# 曾名 PER_TURN，与当时结果截断器的迭代级 reset_turn() 撞名误导，2026-07-21 改名。
MAX_TOOL_CALLS_PER_RUN = 200
# 主代理的迭代兜底，与工具预算对齐。此前是 50：一轮迭代≈一次工具调用，50 轮永远先于
# 200 次工具预算触发，后者那条「收走工具 → 文字总结」的优雅收场通道形同虚设。真机
# dogfooding（2026-11，jobhunter 四个会话）首轮 4/4 撞 50，被截停 4 次之后用户的下一句
# 全是「继续」——100% 误杀。对齐后工具预算是先触发的成本闸，迭代上限退为纯兜底
# （只在「大量迭代不调工具」这种异常形态下才轮得到它）。子代理 30 / 协调者 80 不变。
DEFAULT_MAX_ITERATIONS = MAX_TOOL_CALLS_PER_RUN
LOOP_DETECT_THRESHOLD = 3
# 循环检测的最大周期：1=同参连打（AAA），2/3=交替模式（ABAB…/ABCABC…）。
# 仍是精确签名匹配——整周期原样重复满 THRESHOLD 遍才触发，合法的
# 编辑→测试交替每轮参数都在变，签名不同，不会误伤。
LOOP_DETECT_MAX_PERIOD = 3
_MIN_RECALL_LENGTH = 4

# 两条提示的措辞要点：归因必须落在「loongcli 的配置开关」上。旧措辞「当前模型未开启
# 视觉能力」被模型转述成「当前模型没有视觉能力」（2026-11-09 真机：deepseek-flash 明明
# 支持视觉，只是 roles.main.vision=false，模型却让用户手贴邮件正文）。门控是 harness
# 按配置做的，harness 并不知道模型支不支持——那就别替模型下结论。
NO_VISION_MSG = (
    "⚠ 图片未发送：loongcli 配置里当前角色的 vision 开关是关闭的（roles.<角色>.vision=false）。"
    "这只是配置开关，不代表模型不支持图片——若所用模型支持视觉，"
    "在 ~/.loongcli/config.json 把该角色的 vision 设为 true 后重启即可。"
)

# read_file 读到图片但模型无视觉时喂给模型的工具结果（明确失败，不静默注入垃圾）
NO_VISION_READ_MSG = (
    "⚠ 该文件是图片，但没有发给你：loongcli 配置里当前角色的 vision 开关是关闭的"
    "（roles.<角色>.vision=false）。这是 harness 的配置开关，不代表模型不支持图片——"
    "向用户转述时请如实说「loongcli 的 vision 配置未开启」，不要说成模型没有视觉能力。"
    "开启方法：在 ~/.loongcli/config.json 把该角色的 vision 设为 true 后重启。"
)

# read_file / MCP 读图时 TUI 展示的短文本占位（图片内容块直接放入 role: "tool" 消息，不再插假 user）
IMAGE_READ_PLACEHOLDER = "[图片已读取（{n} 张）]"

PLAN_MODE_TOOLS = frozenset({
    "read_file",
    "shell",  # 只读：执行层按 PermissionChecker.is_read_only_command 拦，见 _shell_read_only
    "recall", "search_history",  # 规划期查记忆/翻历史，通用任务的调研通道
    "skill", "web_search", "web_fetch",  # 纯只读调研/技能加载通道
    "delegate", "batch_delegate", "task_status", "wait_tasks", "stop_task",  # 规划期仅放行只读调研子代理
    "plan", "exit_plan_mode",
})

# 写文件的工具。一个回合的允许工具集里一个都没有 = 只读回合，shell 也必须只读——
# 否则 shell 就是绕过「不给写工具」的后门（规划阶段在用户批准计划之前）。
WRITE_TOOLS = frozenset({"write_file", "edit_file"})

def _read_only_shell_rejection(is_posix: bool | None = None) -> str:
    posix = resolve_shell().is_posix if is_posix is None else is_posix
    if posix:
        return (
            "⚠ 规划阶段 shell 只能跑只读命令：git status/log/diff/show/grep/ls-files、ls、cat、head、tail、"
            "sed -n '1,80p'、grep、rg、find（不含 -delete/-exec）、sort（不含 -o）、uniq、wc、strings、"
            "ps、tasklist、netstat -ano、reg query、pip show/list、python --version 等，"
            "不能带重定向（>）或命令替换（$(...)）。这条命令不在只读白名单内（可能修改状态，或涉及环境变量/敏感路径），"
            "等计划批准后再执行；核实环境请换成上面的只读命令。"
        )
    return (
        "⚠ 规划阶段 shell 只能跑只读命令：git status/log/diff/show/grep/ls-files、Get-ChildItem、Get-Content、"
        "Select-String、Select-Object、Sort-Object、Measure-Object、Get-Process、Get-NetTCPConnection、"
        "tasklist、netstat -ano、reg query、rg、pip show/list、python --version 等，"
        "不能带重定向（>）或命令替换（$(...)）。这条命令不在只读白名单内（可能修改状态，或涉及环境变量/敏感路径），"
        "等计划批准后再执行；核实环境请换成上面的只读命令。"
    )


READ_ONLY_SHELL_REJECTION = _read_only_shell_rejection()

TOOLS_EXHAUSTED_REMINDER_TEMPLATE = (
    "<system-reminder>"
    "已达到本次任务工具调用上限（{limit} 次），禁止再调用任何工具。"
    "请直接用纯文本汇报当前进展、已完成内容和下一步建议。"
    "</system-reminder>"
)

TOOL_ERROR_STREAK_THRESHOLD = 3
TOOL_ERROR_STREAK_REMINDER_TEMPLATE = (
    "<system-reminder>"
    "止损警告：工具 `{tool_name}` 已连续 {count} 次返回同类错误。"
    "继续微调参数盲试或派发 SubAgent 重复尝试均无法绕过该问题——请立即停止变参重试，"
    "先诊断宿主环境/前置条件根因；若属于本机安全策略拦截、权限受限或用户指定通道不通，"
    "请直接输出文本向用户如实报告阻塞。"
    "</system-reminder>"
)

SILENT_ITER_WITH_ERROR_THRESHOLD = 12
SILENT_ITER_HARD_THRESHOLD = 25
SILENT_RUN_REMINDER = (
    "<system-reminder>"
    "长程盲跑核查：你已连续多轮仅调用工具而未向用户输出任何正文说明。"
    "若核心前置条件与用户描述不符、指定通道受阻或已拿到阶段结论，"
    "请遵循够用即停原则立即输出文本向用户汇报，不要违背用户限定条件绕路探测或静默无限排查。"
    "</system-reminder>"
)
SUBAGENT_SILENT_RUN_REMINDER = (
    "<system-reminder>"
    "长程盲跑核查：你已连续多轮仅调用工具而未输出任何阶段结论。"
    "若核心前置条件不成立、遇到环境或权限硬阻塞，或已收集到足够证据，"
    "请遵循够用即停原则立即停止盲目排查，收敛整理已有发现与已知缺口并直接输出结论返回父代理。"
    "</system-reminder>"
)


def _silent_run_reminder_for_role(role: AgentRole) -> str:
    if role == AgentRole.MAIN:
        return SILENT_RUN_REMINDER
    return SUBAGENT_SILENT_RUN_REMINDER

_STREAM_DONE = object()

_KEEP_ERRCODE_RE = re.compile(r"\b(WinError|Errno|HTTP)\s*[:=]?\s*(-?\d+)\b", re.IGNORECASE)
_WIN_PATH_RE = re.compile(
    r"\b[A-Za-z]:[\\/](?:[^\s\"'`）：),;\]]| (?=[^\r\n\"'`）：),;\]]*[\\/]))*"
)
_UNIX_PATH_RE = re.compile(r"(?<![\w:])(?:/[\w.@+-]+){2,}")
_URL_RE = re.compile(r"https?://\S+")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b")
_QUOTED_RE = re.compile(r"\"[^\"]*\"|'[^']*'|`[^`]*`")
_CMD_NOT_FOUND_RE = re.compile(r":\s*[^:]+:\s*command not found\b", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\b\d+\b")


def _normalize_error_line(line: str) -> str:
    s = _KEEP_ERRCODE_RE.sub(lambda m: f"__{m.group(1).lower()}_{m.group(2)}__", line)
    s = _URL_RE.sub("<url>", s)
    s = _WIN_PATH_RE.sub("<path>", s)
    s = _UNIX_PATH_RE.sub("<path>", s)
    s = _IPV4_RE.sub("<ip>", s)
    s = _QUOTED_RE.sub("<str>", s)
    s = _CMD_NOT_FOUND_RE.sub(": <cmd>: command not found", s)
    s = _NUMBER_RE.sub("<n>", s)
    return " ".join(s.split())[:160]


def _normalize_error_signature(tool_name: str, result: object) -> str:
    """提取工具错误的归一化签名（忽略可变路径/行号/IP/引号字面量，保留核心错误码）。"""
    if not isinstance(result, str) or not result.strip():
        return f"{tool_name}:<non_str_error>"
    t = result.lstrip()
    del_kind = _delegate_failure_kind(tool_name, t)
    if del_kind is not None:
        return f"{tool_name}:{del_kind}"
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    first = lines[0]
    m = _SHELL_EXIT_CODE_RE.match(first)
    if m:
        code = m.group(1)
        body = [ln for ln in lines[1:] if not (ln.startswith("[") and ln.endswith("]"))]
        if not body:
            return f"shell:exit:{code}"
        detail = (
            body[-1]
            if any(ln.startswith("Traceback (most recent call last)") for ln in body)
            else body[0]
        )
        return f"shell:exit:{code}|{_normalize_error_line(detail)}"
    return f"{tool_name}|{_normalize_error_line(first)}"


def _append_content_reminder(content: object, reminder: str) -> object:
    if isinstance(content, list):
        return [*content, {"type": "text", "text": f"\n\n{reminder}"}]
    if isinstance(content, str) and content:
        return f"{content}\n\n{reminder}"
    return reminder


def _with_tail_reminder(messages: list[dict], reminder: str) -> list[dict]:
    """在请求副本尾部追加 <system-reminder>：绝不改写 messages[0]，不改原 self.messages，不插假 user。"""
    if len(messages) <= 1 or messages[-1].get("role") == "system":
        return [*messages, {"role": "user", "content": reminder}]
    last = messages[-1]
    content = last.get("content")
    if isinstance(content, list):
        new_content = [*content, {"type": "text", "text": f"\n\n{reminder}"}]
    elif isinstance(content, str) and content:
        new_content = f"{content}\n\n{reminder}"
    else:
        new_content = reminder
    return [*messages[:-1], {**last, "content": new_content}]


def _content_text_len(obj: object) -> int:
    if isinstance(obj, str):
        return len(obj)
    if isinstance(obj, list):
        return sum(
            len(b.get("text", ""))
            for b in obj
            if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
        )
    return 0


@dataclass
class AgentServices:
    """AgentLoop 的可选服务依赖集合——把散落在构造函数里的 9 个 service 收拢成一个包，
    构造点只传 services= 一项（此前 18 参构造函数的主要来源）。全部可选（默认 None），
    主装配注入全部、子代理/测试按需注入。内部仍用 self.<name> 引用，不改调用点。"""
    conversation_store: "ConversationStore | None" = None
    compactor: "Compactor | None" = None
    task_manager: object | None = None
    hook_manager: "HookManager | None" = None
    skill_registry: "SkillRegistry | None" = None
    system_prompt_builder: "Callable[[], str] | None" = None
    recall_engine: object | None = None
    auto_extractor: object | None = None
    checkpoint_manager: object | None = None
    telemetry: "EventLogger | None" = None
    # 每条用户消息末尾附一行「对照记忆」提醒（todo 30，方案 D）。只给主代理开；子代理、测试默认关
    memory_reminder: bool = False
    # 改代码收尾前未跑测试时的单次验证提醒（默认关，见 Config.verify_loop 278 会话复盘说明）
    verify_loop: bool = False
    # 启动后台预热钩子（git 上下文 + MCP 连接）：首屏渲染后异步跑，用户首条消息构造请求前 await 确保就绪
    ensure_ready: "Callable[[], Awaitable[None]] | None" = None


class AgentLoop:
    def __init__(
        self,
        llm: LLMClient,
        tool_registry: ToolRegistry,
        permission_checker: PermissionChecker,
        system_prompt: str = "",
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        max_tool_calls: int = MAX_TOOL_CALLS_PER_RUN,
        task=None,
        role: AgentRole = AgentRole.MAIN,
        interactive: bool = True,
        services: AgentServices | None = None,
    ):
        services = services or AgentServices()
        self.llm = llm
        self.tool_registry = tool_registry
        self.permission_checker = permission_checker
        self.role = role
        # 无人工交互通道（子代理 / 后台任务）：CONFIRM 无人应答，故直接当 DENY 处理，
        # 而不是 yield 一个无人消费的 ConfirmRequest（那会 await future 永久挂起）。见 run_stream。
        self.interactive = interactive
        self.max_iterations = max_iterations
        self.max_tool_calls = max_tool_calls
        self.task = task
        # 服务依赖从 services 包解出，内部引用保持 self.<name> 不变
        self.conversation_store = services.conversation_store
        self.compactor = services.compactor
        self.task_manager = services.task_manager
        self.hook_manager = services.hook_manager
        self.skill_registry = services.skill_registry
        self._system_prompt_builder = services.system_prompt_builder
        self.recall_engine = services.recall_engine
        self.auto_extractor = services.auto_extractor
        self.checkpoint_manager = services.checkpoint_manager
        # 空对象兜底：埋点处直接 emit，无需 None 检查
        self.telemetry = services.telemetry or NULL_TELEMETRY
        self.memory_reminder = services.memory_reminder
        self.verify_loop = services.verify_loop
        self._ensure_ready = services.ensure_ready
        self.cost_tracker = None
        self.plan_store = None
        self.lsp_manager = None
        self._plan_mode: bool = False
        self._active_plan_id: str | None = None
        self._last_checkpoint: str | None = None
        self._files_modified_this_turn: list[str] = []
        self._existed_before_turn: dict[str, bool] = {}
        self._created_files_this_turn: set[str] = set()
        # 读后写硬闸的状态表：normcase(resolve(path)) → (mtime_ns, size)。
        # 覆盖已存在的文件前必须本会话读过且读后未被外部改动——防「凭（compact 后
        # 退化的）记忆整篇重写」这一事故根因。每个 AgentLoop 实例独立，子代理同样约束。
        self._file_read_state: dict[str, tuple[int, int]] = {}
        self._test_ran_this_turn: bool = False
        # 本回合是否已发过验证提醒：一回合最多一次，提醒之后模型再改代码也不再追问（只提醒、不重试）
        self._verify_nudged: bool = False
        self._turn_tools: list[dict] | None = None
        self._last_prompt_tokens = 0
        self.token_usage = {
            "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
            "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 0,
            "reasoning_tokens": 0,
        }
        self._tool_call_count = 0
        self._turn_tool_execs = 0
        self._turn_blocked_calls = 0
        self._iteration_limit_hit = False
        self._recent_tool_sigs: deque[str] = deque(
            maxlen=LOOP_DETECT_THRESHOLD * LOOP_DETECT_MAX_PERIOD
        )
        # 同工具连续同类错误计数（补齐精确参数 MD5 对变参盲试的盲区）：tool_name -> (归一化签名, 连续次数)
        self._tool_error_streaks: dict[str, tuple[str, int]] = {}
        # 当前 shell 错误连击是否包含非只读命令错误（防止穿插 ls 等只读探测成功冲掉非只读错误连击）
        self._shell_streak_has_rw: bool = False
        self._iter_tool_errors: int = 0
        # 自动记忆写入通知（写入可见化：落库即曝光，人眼是第五道闸）
        self.memory_notices: list[dict] = []
        # 本轮允许调用的工具名集合；None = 无限制（派发层硬闸用，区别于 _turn_tools 的 API 参数语义）
        self._turn_tool_names: set[str] | None = None
        self._turn_disable_tools: bool = False
        self._turn_allowed_tools: set[str] | None = None
        self._turn_read_only: bool = False  # 本回合工具集不含写工具时，shell 只读，见 _shell_read_only
        self._force_read_only: bool = False  # 规划期派发的只读调研子代理强制只读
        self._plan_exit_notice_pending: bool = False  # 手动退出规划模式后，下一轮尾部提示一次已恢复写权限
        # 撞单轮工具上限后置位：保持 tools/messages[0] 不变，尾部注入 <system-reminder> 收尾；模型硬发调用直接拒并终止
        self._tools_exhausted: bool = False
        self._exhausted_strikes: int = 0
        # 任何工具结果超过 HARD_CAP 时全量落盘、上下文留头尾预览 + 指针；主/子代理各自
        # manager 共用项目级目录（uuid 文件名无碰撞）。懒建目录，构造期无副作用。
        self._result_manager = ToolResultManager(spill_dir=project_tool_results_dir())
        self._compact_breaker = CompactCircuitBreaker()
        self._calibrate_after_compact = False   # 压缩后下一次请求回报真实体积时，拿它校准压缩器的回差水位（todo 44）
        # 执行中排队的用户插话：TUI key listener 在轮次运行时 queue_user_input()，
        # run_stream 在迭代边界 drain 注入。单事件循环内同步操作，无需锁。
        self._queued_user_inputs: list[str] = []
        # 上一回合开始时的本地日期：会话开过午夜时据此插「日期变更」标记（见 resume_gap）。
        # None = 本进程还没跑过回合，系统提示里的日期是新鲜的，不需要标记。
        self._last_turn_date = None
        self.messages: list[dict] = []
        if system_prompt:
            self.messages.append({"role": "system", "content": system_prompt})

    def _persist(self):
        if self.conversation_store:
            self.conversation_store.save(self.messages)

    def _persist_checkpoint(self):
        """回合内的尽力落盘：失败只记日志，不打断正在进行的回合。

        回合收尾的 _persist 失败会如实抛出（那是最后一次机会）；中途这次只是保险，
        磁盘暂时写不进去不该让一个本来能跑完的回合夭折。"""
        try:
            self._persist()
        except Exception:
            logger.warning("回合内落盘失败（不影响本回合继续）", exc_info=True)

    def _effective_prompt_tokens(self) -> int:
        """自动压缩的触发依据。优先用 API 报的真实 prompt_tokens；provider 不
        回报 usage 时（部分本地 / 代理端点）它恒为 0，回退到基于消息的字符估算——否则
        自动压缩会因"token 数未知"永不触发，上下文无界增长直到 API 400。
        故意不改 should_compact 的"0=无信息"纯语义，只在此处收口。"""
        if self._last_prompt_tokens > 0:
            return self._last_prompt_tokens
        return _estimate_tokens(self.messages)

    def abort_turn(self):
        """用户中断回合（Ctrl+C）后的消息一致性修复。

        取消打在任意 await 点，可能停在「assistant 带 tool_calls 已入列、
        部分工具结果未回」的中间态——不补占位的话，下一次请求会被 API
        以孤儿 tool_call 拒绝（400），会话就废了。修复后落盘。"""
        last_assistant = None
        for i in range(len(self.messages) - 1, -1, -1):
            if self.messages[i].get("role") == "assistant":
                last_assistant = i
                break
        if last_assistant is not None:
            answered = {
                m.get("tool_call_id")
                for m in self.messages[last_assistant + 1:]
                if m.get("role") == "tool"
            }
            for tc in self.messages[last_assistant].get("tool_calls") or []:
                if tc.get("id") not in answered:
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tc.get("id"),
                        "content": "[用户中断，该调用未执行完成]",
                        ORIGIN_KEY: "abort",
                    })
        self.messages.append(injected("user", "[用户中断了本回合]", "abort"))
        self.messages.append(injected("assistant", "好的，已停止。", "abort"))
        self._persist()

    def queue_user_input(self, text: str) -> None:
        """轮次执行中排队一条用户消息，下一迭代边界注入。只应由 TUI 调用——
        非交互模式与子代理不触碰此接口，行为与排队功能出现前逐字节一致。"""
        self._queued_user_inputs.append(text)

    def take_queued_inputs(self) -> list[str]:
        """取走并清空排队消息（轮内 drain 与轮末收尾共用）。"""
        taken = self._queued_user_inputs
        self._queued_user_inputs = []
        return taken

    def enter_plan_mode(self):
        self._plan_mode = True
        self._plan_exit_notice_pending = False
        # 回合中途进入规划模式时立刻收紧执行层派发硬闸（不动 _turn_tools 和 messages[0]，保 KV 缓存）
        if self._turn_tool_names is not None:
            self.refresh_turn_tools()

    def exit_plan_mode(self, plan_id: str | None = None):
        was_plan = self._plan_mode
        self._plan_mode = False
        # 审批通过时写入新 plan_id；用户手动切出规划模式（plan_id=None）保留会话既有活跃计划
        if plan_id is not None:
            self._active_plan_id = plan_id
        self._plan_exit_notice_pending = bool(was_plan and plan_id is None)
        if self._turn_tool_names is not None:
            self.refresh_turn_tools()

    @property
    def plan_mode(self) -> bool:
        return self._plan_mode

    @property
    def run_hit_limit(self) -> bool:
        """最近一次运行是不是被单次运行的上限截停的（迭代轮数用完，或工具调用数用完、工具被收走）。"""
        return self._iteration_limit_hit or self._tools_exhausted

    @property
    def turn_tool_calls(self) -> int:
        """最近一个回合实际执行的工具调用数（回合开始清零）。"""
        return self._tool_call_count

    def _review_context(self) -> tuple[str, str]:
        """自动审核用的上下文：(目标, 计划当前步骤)。审核器据此判断命令是否超出当前步骤范围。

        目标取真实用户消息——多轮会话同时拼入首条背景与最新一条用户指令，
        防止首轮「先读代码出方案」在后续用户已确认或提新 bug 后仍被审核器当成只读约束（todo 47.2）。"""
        goal = ""
        real_users = [m for m in self.messages if is_real_user(m)]
        if real_users:
            first_text = strip_memory_reminder(message_text(real_users[0])).strip()
            last_text = strip_memory_reminder(message_text(real_users[-1])).strip()
            if len(real_users) > 1 and last_text and last_text != first_text:
                head = first_text[:240]
                tail = last_text[: max(100, 485 - len(head))]
                goal = f"{head}\n当前轮用户最新指令：{tail}"[:500]
            else:
                goal = first_text[:500]
        else:
            # 一条真实用户消息都没有时退回任意第一条 user——摘要里至少转述了任务
            first = next((m for m in self.messages if m.get("role") == "user"), None)
            if first:
                goal = strip_memory_reminder(message_text(first))[:500]
        step = ""
        if self.plan_store:
            plan = None
            if self._active_plan_id:
                cand = self.plan_store.load(self._active_plan_id)
                if cand and getattr(cand, "status", "active") == "active":
                    plan = cand
            if plan is None:
                list_fn = getattr(self.plan_store, "list_plans", None)
                active_plans = list_fn(status="active") if callable(list_fn) else []
                if isinstance(active_plans, list) and active_plans:
                    plan = active_plans[0]
            if plan:
                cur = next((s for s in plan.steps if s.status in ("in_progress", "pending")), None)
                if cur:
                    step = f"{cur.number}. {cur.description}"[:500]
        return goal, step

    def _build_plan_injection(self) -> str:
        """保留兼容方法：为保住前缀 KV 缓存，进出规划模式与活跃计划推进均不再改写 messages[0]。"""
        return ""

    def _rebuild_system_prompt(self):
        if not self._system_prompt_builder:
            return
        if not self.messages or self.messages[0].get("role") != "system":
            return
        base = self._system_prompt_builder()
        self.messages[0] = {"role": "system", "content": base}

    @staticmethod
    def _tool_signature(name: str, args: dict) -> str:
        raw = json.dumps({"n": name, "a": args}, sort_keys=True)
        return hashlib.md5(raw.encode()).hexdigest()

    @staticmethod
    def _extract_file_args(name: str, args: dict) -> list[str]:
        """Extract file paths from tool arguments for checkpointing."""
        files = []
        file_keys = ("file_path", "path", "target_file")
        for key in file_keys:
            if key in args and isinstance(args[key], str):
                files.append(args[key])
        return files

    @staticmethod
    def _file_state_key(path: str) -> str | None:
        """路径归一化为状态表 key。Windows 路径大小写不敏感，normcase 防同文件两个 key。"""
        try:
            return os.path.normcase(str(Path(path).resolve()))
        except (OSError, ValueError):
            return None

    def _record_file_state(self, path: str) -> None:
        key = self._file_state_key(path)
        if not key:
            return
        try:
            st = os.stat(key)
            self._file_read_state[key] = (st.st_mtime_ns, st.st_size)
        except OSError:
            pass

    def _check_write_gate(self, tool_name: str, args: dict) -> str | None:
        """读后写硬闸：修改已存在的文件前，要求本会话读过且读后未被外部改动。

        新文件放行；未读过或已被外部修改则拒绝执行并要求先 read_file——
        确定性代码闸门，不靠 LLM 自觉（prompt 规则在 compact 后会退化）。"""
        from loongcli.core.checkpoint import MODIFY_TOOLS
        if tool_name not in MODIFY_TOOLS:
            return None
        for f in self._extract_file_args(tool_name, args):
            key = self._file_state_key(f)
            if not key or not os.path.isfile(key):
                continue
            recorded = self._file_read_state.get(key)
            if recorded is None:
                return (
                    f"错误：文件已存在且本会话未读取过：{f}\n"
                    f"先用 read_file 查看当前内容，再决定用 edit_file 修改或确认覆盖。"
                )
            try:
                st = os.stat(key)
            except OSError:
                continue
            if (st.st_mtime_ns, st.st_size) != recorded:
                return (
                    f"错误：文件在读取后被外部修改：{f}\n"
                    f"请重新 read_file 获取当前内容后再修改。"
                )
        return None

    def _resolve_turn_file(self, f: str) -> tuple[Path, str]:
        """解析工具路径为 (绝对路径, 归一键)，供本回合新建/删除判定使用。"""
        p = Path(f)
        if not p.is_absolute():
            base = self.checkpoint_manager.cwd if self.checkpoint_manager else Path.cwd()
            p = base / p
        norm = os.path.normcase(os.path.abspath(str(p)))
        return p, norm

    def _maybe_checkpoint(self, tool_name: str, args: dict) -> None:
        """Save a checkpoint before file-modifying tool calls."""
        if not self.checkpoint_manager:
            return
        from loongcli.core.checkpoint import MODIFY_TOOLS
        if tool_name not in MODIFY_TOOLS:
            return
        try:
            files = self._extract_file_args(tool_name, args)
            self._last_checkpoint = self.checkpoint_manager.save(files)
        except Exception:
            logger.debug("checkpoint save failed", exc_info=True)

    def _release_checkpoint(self) -> None:
        """成功路径：只解除当前引用，快照本身留着，供 /rollback 会话内随时恢复。

        不在成功时 discard，是因为要防的不是「执行中抛异常」（那条路径由
        _restore_checkpoint 兜），而是「几轮之后用户才发现内容被改坏」。留存量由
        CheckpointManager 封顶（MAX_CHECKPOINTS 淘汰最旧），不会无界增长。
        注意快照索引只在内存里、不跨会话——进程退出后旧快照即不可恢复。"""
        self._last_checkpoint = None

    def _restore_checkpoint(self) -> None:
        """修改类工具抛异常后回滚到最近一次 checkpoint。

        恢复修改前的文件内容，使执行中途抛异常（磁盘满、编码崩溃等）
        不会留下半写的文件。
        """
        if self._last_checkpoint and self.checkpoint_manager:
            try:
                self.checkpoint_manager.restore(self._last_checkpoint)
            except Exception:
                logger.debug("checkpoint restore failed", exc_info=True)
            self._last_checkpoint = None

    def _check_loop(self, name: str, args: dict) -> str | None:
        """精确签名循环检测，周期 1~LOOP_DETECT_MAX_PERIOD。

        旧实现只比较相邻调用（周期 1），A-B-A-B 交替每次都与上一次不同、
        计数永远归零，抓不到。改为签名窗口：末尾 period×THRESHOLD 个签名
        恰为同一 period 元组原样平铺时触发。升序扫周期，纯 AAA 由周期 1
        先报，不会重复归因到更大周期。"""
        sig = self._tool_signature(name, args)
        self._recent_tool_sigs.append(sig)
        sigs = list(self._recent_tool_sigs)
        for period in range(1, LOOP_DETECT_MAX_PERIOD + 1):
            need = period * LOOP_DETECT_THRESHOLD
            if len(sigs) < need:
                break  # need 随 period 递增，更大的周期更不够
            window = sigs[-need:]
            cycle = window[:period]
            if any(window[i] != cycle[i % period] for i in range(need)):
                continue
            if period == 1:
                run = 0
                for s in reversed(sigs):
                    if s != sig:
                        break
                    run += 1
                return (
                    f"⚠ 检测到循环：{name} 已用相同参数连续调用 {run} 次。"
                    "请换一种思路或向用户说明无法完成。"
                )
            return (
                f"⚠ 检测到循环：最近 {need} 次工具调用构成周期 {period} 的交替重复"
                f"（同一组调用原样重复 {LOOP_DETECT_THRESHOLD} 遍，没有新信息进入）。"
                "请换一种思路或向用户说明无法完成。"
            )
        return None

    async def _exec_tool_stream(self, tool_name: str, args: dict):
        gate_err = self._check_write_gate(tool_name, args)
        if gate_err:
            yield ("__result__", gate_err)
            return
        if self.verify_loop and tool_name in ("write_file", "edit_file"):
            for fp in self._extract_file_args(tool_name, args):
                p, key = self._resolve_turn_file(fp)
                self._existed_before_turn.setdefault(key, p.exists())
        self._maybe_checkpoint(tool_name, args)
        tool = self.tool_registry._tools.get(tool_name)
        if not tool or not getattr(tool, 'supports_progress', False):
            async for kind, data in self._exec_with_retry(tool_name, args):
                yield (kind, data)
            return

        queue: asyncio.Queue = asyncio.Queue()
        tool._progress_callback = lambda evt: queue.put_nowait(evt)

        async def _run_and_notify():
            try:
                return await self._exec_with_retry_single(tool_name, args)
            finally:
                queue.put_nowait(_STREAM_DONE)

        exec_task = asyncio.create_task(_run_and_notify())
        try:
            while True:
                evt = await queue.get()
                if evt is _STREAM_DONE:
                    break
                yield ("__progress__", evt)

            while not queue.empty():
                evt = queue.get_nowait()
                if evt is not _STREAM_DONE:
                    yield ("__progress__", evt)

            result = await exec_task
            yield ("__result__", result)
        except Exception as e:
            logger.warning("Tool %s failed: %s", tool_name, e)
            yield ("__error__", f"⚠ 工具执行失败: {e}")
        finally:
            # 本协程被取消（stop_task / Esc）时 CancelledError 打在 queue.get() 或 yield 处，
            # 而 exec_task 是独立 asyncio 任务，不随消费者消亡——不收走的话，
            # 工具协程连同 shell 子进程一起变孤儿。取消后等它跑完自己的清理再继续传播。
            if not exec_task.done():
                exec_task.cancel()
                try:
                    await exec_task
                except (asyncio.CancelledError, Exception):
                    pass
            elif not exec_task.cancelled():
                exec_task.exception()
            tool._progress_callback = None

    async def _exec_with_retry_single(self, tool_name: str, args: dict):
        """Execute a tool once, used by progress-supporting tools (retry not
        supported for streaming tools — too complex to re-stream)."""
        return await self.tool_registry.execute_by_name(tool_name, args)

    async def _exec_with_retry(self, tool_name: str, args: dict):
        """Execute tool with one automatic retry on ToolError."""
        from loongcli.tools.errors import ToolError

        last_error = None
        for attempt in range(2):
            try:
                result = await self.tool_registry.execute_by_name(tool_name, args)
                yield ("__result__", result)
                return
            except ToolError as e:
                last_error = e
                if e.retryable and attempt == 0:
                    await asyncio.sleep(e.retry_after)
                    continue
                yield ("__error__", f"⚠ 工具执行失败: {e.message}")
                return
            except Exception as e:
                logger.warning("Tool %s failed: %s", tool_name, e)
                yield ("__error__", f"⚠ 工具执行失败: {e}")
                return

    def _detect_active_skill(self) -> str | None:
        for msg in reversed(self.messages):
            # content 可能是多模态 list，经 message_text 取纯文本再做正则匹配
            content = message_text(msg)
            match = re.search(r"\[自动加载 skill:\s*(\S+)\]", content)
            if match:
                return match.group(1)
            match = re.search(r"## 技能:\s*(\S+)", content)
            if match:
                return match.group(1)
        return None

    def _emit_tool_exec(
        self, tool_name: str, tc: dict, exec_t0: float,
        result: object, stored: object, tool_errored: bool = False,
    ) -> None:
        self._turn_tool_execs += 1
        raw_chars = _content_text_len(result)
        stored_chars = _content_text_len(stored)
        self.telemetry.emit(
            "tool_exec", name=tool_name, role=self.role.value, tool_call_id=tc.get("id", ""),
            duration_ms=int((time.monotonic() - exec_t0) * 1000),
            result_chars=raw_chars,
            truncated=stored_chars < raw_chars,
            error=_is_tool_error_result(tool_name, result, tool_errored),
        )

    def _is_readonly_shell_call(self, tool_name: str, tool_args: dict | None) -> bool:
        if tool_name != "shell":
            return False
        cmd = tool_args.get("command", "") if isinstance(tool_args, dict) else ""
        check_ro = getattr(self.permission_checker, "is_read_only_command", None)
        return bool(isinstance(cmd, str) and cmd.strip() and callable(check_ro) and check_ro(cmd))

    def _finalize_tool_result(
        self, tool_name: str, tc: dict, exec_t0: float,
        raw_result: object, stored: object, *,
        tool_errored: bool = False, skip_streak: bool = False,
        tool_args: dict | None = None,
    ) -> None:
        """统一收口工具结果入列、遥测埋点与连续同类错误止损 <system-reminder> 追加。"""
        is_err = _is_tool_error_result(tool_name, raw_result, tool_errored)
        is_ro_shell = self._is_readonly_shell_call(tool_name, tool_args) if not skip_streak else False
        sig = _normalize_error_signature(tool_name, raw_result) if is_err else ""
        # 只读 shell 带 2>/dev/null 探测不存在的路径/目录时（如 find/ls 无错误正文的裸退出码），
        # 属于正常环境摸底信号，不计入盲跑错误数，也不跨不同探测命令累加宿主错误连击。
        is_benign_ro_probe = (
            is_err
            and not skip_streak
            and tool_name == "shell"
            and is_ro_shell
            and sig.startswith("shell:exit:")
            and "|" not in sig
        )
        if is_err and not is_benign_ro_probe:
            self._iter_tool_errors += 1
        final_stored = stored
        if not skip_streak and not is_benign_ro_probe:
            if is_err:
                prev_sig, prev_cnt = self._tool_error_streaks.get(tool_name, ("", 0))
                if sig == prev_sig:
                    cnt = prev_cnt + 1
                    if tool_name == "shell" and not is_ro_shell:
                        self._shell_streak_has_rw = True
                else:
                    cnt = 1
                    if tool_name == "shell":
                        self._shell_streak_has_rw = not is_ro_shell
                self._tool_error_streaks[tool_name] = (sig, cnt)
                if cnt >= TOOL_ERROR_STREAK_THRESHOLD:
                    final_stored = _append_content_reminder(
                        stored,
                        TOOL_ERROR_STREAK_REMINDER_TEMPLATE.format(tool_name=tool_name, count=cnt),
                    )
            else:
                # 只读 shell（如 ls / git status 探测）执行成功时，不清空非只读 shell 已累积的错误连击
                if not (tool_name == "shell" and is_ro_shell and self._shell_streak_has_rw):
                    self._tool_error_streaks.pop(tool_name, None)
                    if tool_name == "shell":
                        self._shell_streak_has_rw = False
        self.messages.append({
            "role": "tool",
            "tool_call_id": tc["id"],
            "content": final_stored,
        })
        # truncated 对比用附加 <system-reminder> 前的 stored，防止提醒字数影响截断埋点
        self._emit_tool_exec(tool_name, tc, exec_t0, raw_result, stored, tool_errored=tool_errored)

    async def _dispatch_tool_call(self, tc: dict) -> AsyncIterator:
        """处理单次工具调用：解析参数 → 各类短路检查 → 权限 → 执行 → 结果落库。

        作为异步生成器，把事件（ToolCallStart/Result、ConfirmRequest、PlanApproval、
        执行进度）透传给 run_stream 再上抛给调用方——ConfirmRequest/PlanApproval 的
        future 由调用方在请求下一个事件前 resolve，委托对 await 时序透明。plan 审批
        对工具集的调整写回 self._turn_tools。从 run_stream 抽出以缩小主循环、隔离这段
        安全攸关的逻辑，便于独立阅读与测试。
        """
        tool_name = tc["function"]["name"]
        exec_t0 = time.monotonic()
        # 模型以自由文本流式拼接工具参数；流被截断或调用是幻觉时会产出非法 JSON。
        # 绝不能让它逃出循环（会击穿整个 TUI）——转成一条工具错误喂回模型，
        # 让它下一轮自行改正。
        raw_args = tc["function"].get("arguments") or ""
        try:
            args = json.loads(raw_args) if raw_args.strip() else {}
        except (json.JSONDecodeError, TypeError) as e:
            self._turn_blocked_calls += 1
            result = (
                f"⚠ 工具参数不是合法 JSON，无法解析：{e}。"
                "请检查参数格式后重新调用。"
            )
            yield ToolCallResult(tool_name=tool_name, result=result)
            self._finalize_tool_result(tool_name, tc, exec_t0, result, result, tool_errored=True)
            return
        if not isinstance(args, dict):
            self._turn_blocked_calls += 1
            result = f"错误：工具 {tool_name} 的参数必须是 JSON 对象（object），实际为 {_type_label(args)}。"
            yield ToolCallResult(tool_name=tool_name, result=result)
            self._finalize_tool_result(tool_name, tc, exec_t0, result, result, tool_errored=True)
            return
        exec_t0 = time.monotonic()
        yield ToolCallStart(tool_name=tool_name, arguments=args)

        # 撞单轮工具上限后的硬闸：保持 tools 原样不动但执行层直接拒绝任何工具调用（兼容 max_tool_calls <= 0）
        if self._tools_exhausted or self._tool_call_count >= self.max_tool_calls:
            self._tools_exhausted = True
            self._turn_blocked_calls += 1
            result = (
                f"⚠ 已达本次任务工具调用上限（{self.max_tool_calls}次），"
                "禁止继续调用工具，请直接用纯文本汇报当前进展。"
            )
            yield ToolCallResult(tool_name=tool_name, result=result)
            self._finalize_tool_result(tool_name, tc, exec_t0, result, result, tool_errored=True, skip_streak=True)
            return

        # 前置检查工具是否已在注册表中：避免未注册的幻觉工具名（如 seerxng__placeholder）在规划模式下
        # 被误报为「规划模式下不可用，审批通过后所有工具自动恢复」，误导模型以为该工具真实存在。
        if not self._turn_disable_tools and tool_name not in self.tool_registry._tools:
            self._turn_blocked_calls += 1
            result = f"错误：未知工具 {tool_name!r}，请检查工具名称拼写（仅调用工具定义列表中存在的工具）。"
            yield ToolCallResult(tool_name=tool_name, result=result)
            self._finalize_tool_result(tool_name, tc, exec_t0, result, result, tool_errored=True)
            return

        # exit_plan_mode 静态常驻注册以保 KV 缓存；普通模式下被误调由执行层直接明确报错
        if tool_name == "exit_plan_mode" and not self._plan_mode:
            self._turn_blocked_calls += 1
            result = "错误：当前不在规划模式中，无需调用 exit_plan_mode。"
            yield ToolCallResult(tool_name=tool_name, result=result)
            self._finalize_tool_result(tool_name, tc, exec_t0, result, result, tool_errored=True)
            return

        # 派发层硬闸：tools 列表为保 KV 缓存不缩减，规划模式与受限回合由执行层确定性拦下。
        if self._turn_tool_names is not None:
            if tool_name not in self._turn_tool_names:
                self._turn_blocked_calls += 1
                if self._plan_mode:
                    result = (
                        f"⚠ 规划模式下工具 {tool_name} 不可用，只能使用只读调研工具"
                        "（`read_file`、只读 `shell`、`recall`、`search_history`、`skill`、"
                        "只读 `delegate`/`batch_delegate` 及已配置的只读/调研工具）。"
                        "若用户的请求本身仅为只读调研、分析或问答，无需后续修改文件或执行变更操作，"
                        "调研完成后直接输出文字结论即可，不要创建 plan，也不要调用 `exit_plan_mode`；"
                        "若需后续修改，请完成调研后用 plan 工具制定计划，再调用 exit_plan_mode 提交用户审批——审批通过后所有工具自动恢复。"
                    )
                else:
                    result = f"⚠ 工具 {tool_name} 不在本轮允许的工具列表中。"
                yield ToolCallResult(tool_name=tool_name, result=result)
                self._finalize_tool_result(tool_name, tc, exec_t0, result, result, tool_errored=True)
                return

        # 规划期派发子代理硬闸：仅放行只读探索子代理，禁止 coordinator 与写工具分配
        if self._plan_mode and tool_name in ("delegate", "batch_delegate"):
            sub_reject = None
            if tool_name == "delegate":
                if args.get("coordinator"):
                    sub_reject = "⚠ 规划模式下仅支持只读调研子代理，不支持 coordinator 模式。"
                elif isinstance(args.get("tools"), list):
                    disallowed = [t for t in args["tools"] if isinstance(t, str) and t not in SUBAGENT_READ_ONLY_TOOLS]
                    if disallowed:
                        sub_reject = f"⚠ 规划模式下子代理仅限只读调研，禁止分配工具：{', '.join(disallowed)}。"
            elif tool_name == "batch_delegate" and isinstance(args.get("tasks"), list):
                for task_item in args["tasks"]:
                    if isinstance(task_item, dict) and isinstance(task_item.get("tools"), list):
                        disallowed = [
                            t for t in task_item["tools"]
                            if isinstance(t, str) and t not in SUBAGENT_READ_ONLY_TOOLS
                        ]
                        if disallowed:
                            sub_reject = f"⚠ 规划模式下子代理仅限只读调研，禁止分配工具：{', '.join(disallowed)}。"
                            break
            if sub_reject:
                self._turn_blocked_calls += 1
                yield ToolCallResult(tool_name=tool_name, result=sub_reject)
                self._finalize_tool_result(tool_name, tc, exec_t0, sub_reject, sub_reject, tool_errored=True)
                return

        # 只读回合的 shell 闸：确定性白名单判定，不赌模型自觉，也不用小模型猜（误放行 = 批准前就执行了写操作）。
        # 仅在 command 为 str 时判只读；command 缺失/null/非字符串留给下方参数 schema 校验报准确的参数错误。
        if (tool_name == "shell"
                and self._shell_read_only()
                and isinstance(args.get("command"), str)
                and args["command"].strip()
                and not self.permission_checker.is_read_only_command(args["command"])):
            self._turn_blocked_calls += 1
            rejection = _read_only_shell_rejection()
            yield ToolCallResult(tool_name=tool_name, result=rejection)
            self._finalize_tool_result(tool_name, tc, exec_t0, rejection, rejection, tool_errored=True)
            return

        # 前置 schema 校验与归一化：赶在 Hook / PermissionChecker / AutoReviewer 之前拦下
        # {"command": null}、{"path": 123} 等坏参数——既避免权限层在非字符串上崩溃，也避免对必然失败的调用弹确认框
        tool_obj = self.tool_registry._tools.get(tool_name)
        if tool_obj is not None:
            cleaned_args, arg_err = validate_tool_args(tool_obj, args)
            if arg_err is not None:
                self._turn_blocked_calls += 1
                yield ToolCallResult(tool_name=tool_name, result=arg_err)
                self._finalize_tool_result(tool_name, tc, exec_t0, arg_err, arg_err, tool_errored=True)
                return
            args = cleaned_args

        loop_warning = self._check_loop(tool_name, args)
        if loop_warning:
            self._turn_blocked_calls += 1
            yield ToolCallResult(tool_name=tool_name, result=loop_warning)
            self._finalize_tool_result(tool_name, tc, exec_t0, loop_warning, loop_warning, tool_errored=True, skip_streak=True)
            return

        # 仅统计真正通过前置硬闸、放行进入权限/执行阶段的调用
        self._tool_call_count += 1

        if self.hook_manager:
            pre = await self.hook_manager.run(
                HookEvent.PRE_TOOL_USE,
                {"tool": tool_name, "arguments": args},
                tool_name=tool_name,
            )
            if pre.blocked:
                result = f"⚠ Hook 拦截: {pre.reason}"
                yield ToolCallResult(tool_name=tool_name, result=result)
                self._finalize_tool_result(tool_name, tc, exec_t0, result, result, tool_errored=True)
                return

        # 外部 MCP 工具能做任意 I/O，且是提示注入的主要目标——必须走确认层。
        # 由工具实例的 is_mcp 标记判定，而非按名字猜（MCP 工具名形如 server__tool）。
        is_mcp_tool = bool(getattr(tool_obj, "is_mcp", False))
        mcp_server = getattr(tool_obj, "server_name", None) if is_mcp_tool else None
        decision, reason = self.permission_checker.check_tool(
            tool_name, args, is_mcp=is_mcp_tool, mcp_server=mcp_server,
        )
        tool_errored = False

        reviewer = getattr(self.permission_checker, "auto_reviewer", None)
        if (decision == Decision.CONFIRM and reviewer is not None
                and self.permission_checker.mode == PermissionMode.AUTO):
            # AUTO 档：本该弹确认的调用交给审核器（主代理与子代理同一路径）。放行 → 按 ALLOW 往下走；
            # 拦下（含审核失败）→ 不执行，理由回给模型，让它停下来问人
            goal, step = self._review_context()
            review_t0 = time.monotonic()
            cwd_now = os.getcwd()
            review = await reviewer.review(
                tool_name, args, goal=goal, step=step, cwd=cwd_now,
                files=referenced_scripts(
                    tool_name, args, self.permission_checker.project_root, cwd=Path(cwd_now),
                ),
            )
            self.telemetry.emit(
                "auto_review", role=self.role.value, tool_call_id=tc.get("id", ""), name=tool_name,
                verdict="allow" if review.allowed else "block", category=review.category,
                cached=review.cached, failed=review.failed,
                duration_ms=int((time.monotonic() - review_t0) * 1000),
            )
            if review.allowed:
                decision = Decision.ALLOW
            else:
                decision = Decision.DENY
                reason = (f"自动审核拦下（{review.category}）：{review.reason}。"
                          "需要这么做就停下来向用户说明要做什么、为什么，由用户决定")

        if decision == Decision.DENY:
            result = f"⚠ 操作被禁止: {reason}"
        elif decision == Decision.CONFIRM and not self.interactive:
            result = f"⚠ 需用户确认的操作在子代理/非交互上下文中自动拒绝（{reason}）"
        elif decision == Decision.CONFIRM:
            # 结果：True = 批准；False = 拒绝；字符串 = 拒绝并附用户给模型的说明
            future: asyncio.Future[bool | str] = asyncio.get_running_loop().create_future()
            yield ConfirmRequest(
                tool_name=tool_name,
                arguments=args,
                risk_reason=reason,
                future=future,
            )
            answer = await future
            approved = answer is True
            if approved:
                self.permission_checker.record_approval(tool_name, args, is_mcp=is_mcp_tool)
                result = None
                async for kind, data in self._exec_tool_stream(tool_name, args):
                    if kind == "__progress__":
                        yield data
                    else:
                        result = data
                        tool_errored = kind == "__error__"
            else:
                result = f"⚠ 用户拒绝了此操作（{reason}）"
                if isinstance(answer, str) and answer.strip():
                    result += f"。用户说明：{answer.strip()}"
        else:
            result = None
            plan_ro_token = (
                PLAN_READ_ONLY_DELEGATE.set(True)
                if self._plan_mode and tool_name in ("delegate", "batch_delegate")
                else None
            )
            try:
                async for kind, data in self._exec_tool_stream(tool_name, args):
                    if kind == "__progress__":
                        yield data
                    else:
                        result = data
                        tool_errored = kind == "__error__"
            finally:
                if plan_ro_token is not None:
                    PLAN_READ_ONLY_DELEGATE.reset(plan_ro_token)

        if self.hook_manager:
            await self.hook_manager.run(
                HookEvent.POST_TOOL_USE,
                {"tool": tool_name, "arguments": args, "result": result},
                tool_name=tool_name,
            )

        if self.lsp_manager and tool_name in ("edit_file", "write_file"):
            for fp in self._extract_file_args(tool_name, args):
                await self.lsp_manager.invalidate_doc(fp)

        # 读后写闸门与本回合改动记录：只在实际写/改成功时更新（工具报错或被拒绝不记，单次新建新文件也正常计入，todo 47.3）
        if isinstance(result, str) and not tool_errored:
            if tool_name == "read_file" and not result.startswith(("错误", "⚠")):
                if not (parse_image_sentinel(result) and not getattr(self.llm, "vision", False)):
                    self._record_file_state(args.get("path", ""))
            elif tool_name in ("write_file", "edit_file") and result.startswith("成功"):
                files = self._extract_file_args(tool_name, args)
                for fp in files:
                    self._record_file_state(fp)
                if self.verify_loop:
                    from loongcli.core.verify_loop import filter_code_files
                    for fp in files:
                        p, key = self._resolve_turn_file(fp)
                        if self._existed_before_turn.get(key) is False and p.exists():
                            self._created_files_this_turn.add(key)
                            self._files_modified_this_turn.append(fp)
                        elif self._existed_before_turn.get(key) is True:
                            self._files_modified_this_turn.append(fp)
                    # 只有改了代码才作废「已测过」：测完把证据写进 todo.md/README 不该再招来一次验证提醒
                    if filter_code_files(files):
                        self._test_ran_this_turn = False

        if self.verify_loop and tool_name == "shell" and isinstance(result, str):
            from loongcli.core.verify_loop import detect_test_failure, is_test_command
            # 最后一次改动之后跑过「通过的」测试，收尾时就不用提醒验证；改文件会把它清回 False
            if is_test_command(args.get("command", "")) and not detect_test_failure(result):
                self._test_ran_this_turn = True

        approval_data = None
        if (tool_name == "exit_plan_mode"
                and isinstance(result, str)
                and result.startswith('{"__plan_approval__":')):
            try:
                parsed = json.loads(result)
                # 两个 key 都必需——载荷畸形时落到「按普通工具结果处理」，不崩溃。
                approval_data = (parsed["plan_id"], parsed["plan_summary"])
            except (json.JSONDecodeError, KeyError, TypeError):
                approval_data = None

        if approval_data is not None:
            plan_id, plan_summary = approval_data
            approval_future: asyncio.Future[str] = asyncio.get_running_loop().create_future()
            yield PlanApproval(
                plan_id=plan_id,
                plan_summary=plan_summary,
                future=approval_future,
            )
            user_response = await approval_future
            store = self.plan_store or getattr(tool_obj, "_plan_store", None)
            if user_response in ("approve", "approve_auto_edits"):
                if store:
                    approved_plan = store.load(plan_id)
                    if approved_plan and approved_plan.status == "draft":
                        approved_plan.status = "active"
                        store.save(approved_plan)
                self.exit_plan_mode(plan_id=plan_id)
                # 调研和执行原本共用一次运行的工具调用上限：批准后从零算，大计划不至于执行到一半撞上限（todo 46）
                self._tool_call_count = 0
                self._tools_exhausted = self.max_tool_calls <= 0
                self._exhausted_strikes = 0
                if user_response == "approve_auto_edits":
                    # 安全语义收在 agent 层：TUI 只回传选择字符串
                    self.permission_checker.auto_accept_edits = True
                    result = (
                        "计划已批准（本会话文件编辑自动接受，敏感路径除外）。"
                        f"现在按计划执行，所有工具已恢复。\n\n{plan_summary}"
                    )
                else:
                    result = f"计划已批准。现在按计划执行，所有工具已恢复。\n\n{plan_summary}"
            elif user_response == "cancel":
                # 取消审批：将草稿标为 abandoned 防孤儿残留，同时退出规划模式，并提示模型不要重复复读完整方案
                if store:
                    draft = store.load(plan_id)
                    if draft and draft.status in ("draft", "active"):
                        draft.status = "abandoned"
                        store.save(draft)
                self.exit_plan_mode(plan_id=None)
                result = (
                    "⚠ 用户取消了计划（草稿已标记为 abandoned），已退出规划模式。"
                    "注意：刚才的方案与步骤卡片已在用户屏幕上完整展示，"
                    "请简短确认或仅补充必要说明，不要把已展示过的完整方案/报告重新输出一遍。"
                )
            else:
                result = (
                    f"用户要求修改计划：{user_response}\n"
                    "请根据反馈调整计划，然后重新调用 exit_plan_mode 提交。"
                    "注意：计划再次获批之前你仍处于规划模式，只能使用只读工具，不要开始执行。"
                )

        # 修改类工具执行中抛异常时留有备份——回滚该文件，避免半写损坏；
        # 成功则保留快照供 /rollback（会话内随时可恢复）。
        if tool_errored:
            self._restore_checkpoint()
        else:
            self._release_checkpoint()

        # read_file / MCP 读到图片：结果是 sentinel。vision 开启时直接把文字说明与 image_url
        # 内容块列表放入本条 role: "tool" 消息（不再插入假 user 消息，避免打断 assistant→tool
        # 回合结构与用户轮次语义；模型思考过程另以内部键 _reasoning 留存本地并在发 API 前自动剥离）。
        # vision 关闭时维持明确错误文本，不发 image_url。
        display_result = result
        tool_content: object = result
        sentinel = parse_image_sentinel(result) if isinstance(result, str) else None
        if sentinel:
            images, extra_text = sentinel
            if getattr(self.llm, "vision", False):
                placeholder = IMAGE_READ_PLACEHOLDER.format(n=len(images))
                # MCP 工具可能图文混排（如截图 + 页面说明），TUI 展示与 tool 消息均保留附带文本
                display_result = f"{extra_text}\n{placeholder}" if extra_text else placeholder
                source = args.get("path") or ""
                label = f"[工具 {tool_name} 返回的图片{'：' + source if source else ''}]"
                text_part = f"{extra_text}\n{label}" if extra_text else label
                tool_content = [
                    {"type": "text", "text": text_part},
                    *({"type": "image_url", "image_url": {"url": ref}} for ref, _ in images),
                ]
            else:
                display_result = f"{NO_VISION_READ_MSG}\n{extra_text}" if extra_text else NO_VISION_READ_MSG
                tool_content = display_result

        yield ToolCallResult(tool_name=tool_name, result=display_result)

        stored = (
            self._result_manager.process(tool_name, tool_content)
            if isinstance(tool_content, (str, list)) else tool_content
        )
        # 截断判定用文本长度对比（只有超过 HARD_CAP 落盘时才会变短）。
        # tool_call_id：事件和会话里的工具调用按 id 对上，不靠顺序——上下文压缩会删掉前段消息，
        # 按顺序对齐会错位（dogfood 补人工判断时，压缩过的 p4-2 算不出时间线）
        self._finalize_tool_result(
            tool_name, tc, exec_t0, tool_content, stored,
            tool_errored=tool_errored, tool_args=args,
        )
        if self._tool_call_count >= self.max_tool_calls:
            self._tools_exhausted = True

    async def _inject_recall(self, user_input: str) -> None:
        """记忆语义召回并注入。注入到当前 user message 之前——每轮变化的召回内容尽量靠近
        末尾，不打断 system prompt + 工具 schema + 历史对话的前缀缓存（实测 bench/cache_probe.py：
        position 1 注入命中 ~53%，末尾 ~99%）。失败静默跳过，不影响主流程。"""
        if not (self.recall_engine and len(user_input.strip()) >= _MIN_RECALL_LENGTH):
            return
        recall_t0 = time.monotonic()
        try:
            recalled = await self.recall_engine.auto_recall(user_input)
            self.telemetry.emit(
                "recall", count=len(recalled or []),
                duration_ms=int((time.monotonic() - recall_t0) * 1000),
            )
            if not recalled:
                return
            # 先删掉上一轮的召回注入，避免跨轮累积
            self.messages = [
                m for m in self.messages
                if not (m.get("role") == "system" and message_text(m).startswith("# 相关记忆"))
            ]
            injection = self.recall_engine.format_for_injection(recalled)
            if self.messages and self.messages[-1].get("role") == "user":
                insert_idx = len(self.messages) - 1
            else:
                insert_idx = len(self.messages)
            self.messages.insert(insert_idx, injected("system", injection, "recall"))
        except Exception as e:
            logger.warning("Memory recall failed: %s", e)

    async def _maybe_auto_compact(self) -> AsyncIterator:
        """回合边界自动压缩：达阈值且未熔断时，归档原文后 LLM 摘要重建 messages。触发依据用
        _effective_prompt_tokens（provider 不回报 usage 时回退估算）。产出 CompactStart/CompactNotice
        事件透传给调用方（故为异步生成器）。"""
        if not (self.compactor
                and not self._compact_breaker.is_open
                and self.compactor.should_compact(self._effective_prompt_tokens(), self.messages)):
            return
        before = len(self.messages)
        yield CompactStart(message_count=before)
        compact_ok = False
        try:
            active_skill = self._detect_active_skill()
            if self.conversation_store:
                # 压缩会就地替换 messages，先归档原文，否则完整历史在磁盘上也会丢失
                self.conversation_store.archive_segment(self.messages, reason="auto-compact")
            self.messages = await self.compactor.compact(
                self.messages, active_skill=active_skill,
                mode="auto", pre_tokens=self._last_prompt_tokens,
            )
            self._compact_breaker.record_success()
            self._rebuild_system_prompt()
            # 触发依据是「上一次请求的 prompt_tokens」——压完到下一次请求之前它还是旧的大数，不清零的话
            # 下一迭代会拿它再压一次。清零后退回按当前消息估算，下一次请求回报真实值再接管。
            self._last_prompt_tokens = 0
            self._calibrate_after_compact = True
            compact_ok = True
        except Exception as e:
            logger.warning("Compact failed: %s", e)
            self._compact_breaker.record_failure()
        self.telemetry.emit(
            "compact", mode="auto", before=before, after=len(self.messages), ok=compact_ok,
        )
        yield CompactNotice(before=before, after=len(self.messages))

    def _prepare_turn_tools(self, disable_tools: bool, allowed_tools: set[str] | None) -> None:
        """构造本轮工具集。为保住前缀 KV 缓存，进出规划模式绝不增删发往模型的 _turn_tools；
        规划模式的只读约束完全通过执行层允许集 _turn_tool_names 与权限闸口确定性拦截。"""
        self._turn_disable_tools = disable_tools
        self._turn_allowed_tools = allowed_tools
        if disable_tools:
            self._turn_tools = None
            self._turn_tool_names = set()
            self._turn_read_only = False
            return
        schemas = self.tool_registry.get_tool_schemas(role=self.role) or []
        if allowed_tools is not None:
            schemas = [s for s in schemas if s["function"]["name"] in allowed_tools]
        self._turn_tools = schemas or None
        if self._plan_mode:
            self._turn_tool_names = set()
            for s in schemas:
                tname = s["function"]["name"]
                tobj = self.tool_registry._tools.get(tname)
                if tname in PLAN_MODE_TOOLS:
                    self._turn_tool_names.add(tname)
                elif (
                    getattr(tobj, "is_mcp", False) is True
                    and getattr(tobj, "is_read_only_incompatible", False) is not True
                ):
                    self._turn_tool_names.add(tname)
        else:
            self._turn_tool_names = {s["function"]["name"] for s in schemas}
        # 调用方给的工具集里没有写工具 → 本回合只读
        self._turn_read_only = allowed_tools is not None and not (allowed_tools & WRITE_TOOLS)

    def refresh_turn_tools(self) -> None:
        """按当前 _plan_mode 与本轮约束重算 _turn_tools 与 _turn_tool_names。"""
        self._prepare_turn_tools(self._turn_disable_tools, self._turn_allowed_tools)

    def _recycle_images_if_needed(self) -> None:
        """高低水位批回收：常规回合仅在总图数越过单请求硬顶（MAX_IMAGES_PER_REQUEST=20）时触发，
        一次性回落到 KEEP_RECENT_IMAGES（5 张）；20 张以内绝不中段改写老消息，保住前缀 KV 缓存。"""
        if count_images(self.messages) > MAX_IMAGES_PER_REQUEST:
            self.messages, recycled = recycle_old_images(self.messages, keep_recent=KEEP_RECENT_IMAGES)
            if recycled:
                logger.info(
                    "已回收 %d 张旧图片（总图数超出 %d 张上限，批回收至保留窗口 %d 张），原图仍在本地图片库",
                    recycled, MAX_IMAGES_PER_REQUEST, KEEP_RECENT_IMAGES,
                )

    def _shell_read_only(self) -> bool:
        """shell 此刻是否只能跑只读命令：规划模式、只读工具集回合、规划期只读子代理、协调者角色。
        现算而非存标志：规划获批（_plan_mode 清零）后自然恢复。"""
        return self._plan_mode or self._turn_read_only or self._force_read_only or self.role == AgentRole.COORDINATOR

    async def run_stream(
        self,
        user_input: str,
        disable_tools: bool = False,
        allowed_tools: set[str] | None = None,
        images: list[str] | None = None,
        origin: str | None = None,
    ) -> AsyncIterator:
        """薄包装：turn 级遥测。end 事件在 finally 里发——正常收尾、异常、
        用户 Esc 取消（CancelledError/GeneratorExit）都有归宿，aborted 标记区分。
        对事件流与 future 协议完全透明，逻辑全部在 _run_stream_impl。"""
        t0 = time.monotonic()
        self._tool_call_count = 0
        self._turn_tool_execs = 0
        self._turn_blocked_calls = 0
        self.telemetry.emit(
            "turn", phase="start", role=self.role.value,
            input_chars=len(user_input), input_images=len(images or []),
            plan_mode=self._plan_mode,
        )
        aborted = False
        try:
            async for ev in self._run_stream_impl(
                user_input, disable_tools=disable_tools,
                allowed_tools=allowed_tools, images=images, origin=origin,
            ):
                yield ev
        except (asyncio.CancelledError, GeneratorExit):
            aborted = True
            raise
        finally:
            self.telemetry.emit(
                "turn", phase="end", role=self.role.value,
                duration_ms=int((time.monotonic() - t0) * 1000),
                tool_calls=self._tool_call_count,
                tool_execs=self._turn_tool_execs,
                blocked_calls=self._turn_blocked_calls,
                aborted=aborted,
            )

    async def _run_stream_impl(
        self,
        user_input: str,
        disable_tools: bool = False,
        allowed_tools: set[str] | None = None,
        images: list[str] | None = None,
        origin: str | None = None,
    ) -> AsyncIterator:
        """origin：这次输入是 harness 自己合成的（如计划执行提示等）时给来源名——消息会带上来源标记、
        不算用户轮次，也不拼记忆提醒（提醒是给用户提问用的，todo 46）。真实用户输入不传。"""
        # 带图但模型未开视觉 → 立刻拒绝，连文件都不读（首要配置错误，早失败）。
        if images and not getattr(self.llm, "vision", False):
            yield AgentDone(content=NO_VISION_MSG, failed=True)
            return
        # 启动期后台预热（git 上下文 + MCP 连接）：构造首条请求与工具清单前确保就绪，异常安全降级不崩溃
        if self._ensure_ready is not None:
            try:
                await self._ensure_ready()
            except Exception:
                logger.warning("启动预热失败，已安全降级继续", exc_info=True)
        # 有图则把 user 消息构造成多模态 list content；图片加载失败给明确错误。
        # 方案 D（todo 30）：用户消息末尾附一行「对照记忆」。长上下文里记忆就在系统提示中却不被照做——
        # 实测 15 万字历史下违反率 37%，附这一行降到 11%（bench/memory_adherence_eval.py）。
        # 只追加、从不删改，前缀缓存不受影响；每轮只多几十字
        model_input = user_input
        if self.memory_reminder and not origin:
            model_input += MEMORY_REMINDER
        if self._plan_mode:
            model_input += PLAN_MODE_REMINDER
            self._plan_exit_notice_pending = False
        elif self._plan_exit_notice_pending:
            model_input += PLAN_EXIT_REMINDER
            self._plan_exit_notice_pending = False
        if images:
            try:
                content = build_user_content(model_input, images)
            except (FileNotFoundError, ValueError, OSError) as e:
                yield AgentDone(content=f"⚠ 图片加载失败：{e}", failed=True)
                return
        else:
            content = model_input
        # 会话开过了午夜：系统提示里的「今天日期」已过期，在用户消息之前追加一对标记
        # （append-only，不动 messages[0]，不破前缀缓存）。
        now = datetime.now()
        self.messages.extend(date_rollover_messages(self._last_turn_date, now))
        self._last_turn_date = now.date()
        # 排空两轮对话间隙完成的后台任务通知：放在本轮用户消息之前，配成 user+assistant 注入对
        # （与 date_rollover_messages / resume_gap_messages 同构），既让模型第一跳即见后台结果，
        # 又严格保持角色交替，避免 DeepSeek / Gemini 出现连续 user 消息。
        if self.task_manager:
            gap_notifs = self.task_manager.drain_notifications()
            if gap_notifs:
                texts = [self.task_manager.format_notification(n) for n in gap_notifs]
                self.messages.append(injected("user", "\n\n".join(texts), "notify"))
                self.messages.append(injected("assistant", "好的，已了解。", "notify"))
                for notif in gap_notifs:
                    yield TaskNotification(
                        task_id=notif["task_id"],
                        result=notif["result"],
                    )
        turn_user_start_idx = len(self.messages)
        compacted_this_turn = False
        produced_assistant_this_turn = False
        self.messages.append(injected("user", content, origin) if origin else {"role": "user", "content": content})
        self._recycle_images_if_needed()
        self._tool_call_count = 0
        self._turn_tool_execs = 0
        self._turn_blocked_calls = 0
        self._iteration_limit_hit = False
        self._recent_tool_sigs.clear()
        self._tool_error_streaks.clear()
        self._shell_streak_has_rw = False
        self._iter_tool_errors = 0
        self._tools_exhausted = self.max_tool_calls <= 0
        self._exhausted_strikes = 0
        self._files_modified_this_turn = []
        self._existed_before_turn = {}
        self._created_files_this_turn = set()
        self._test_ran_this_turn = False
        self._verify_nudged = False

        await self._inject_recall(user_input)

        self._prepare_turn_tools(disable_tools, allowed_tools)

        def _cleanup_unanswered_tail_on_early_fail() -> None:
            """本轮尚未产出任何 assistant 回复即因 LLM 异常或连续空响应失败时，回滚本轮孤立 user 输入；
            若期间已发生压缩或中途插话使末尾停在 user，则补齐配对中断应答并尽力落盘，杜绝跨回合连续 user。"""
            if not produced_assistant_this_turn and not compacted_this_turn:
                del self.messages[turn_user_start_idx:]
                return
            if self.messages and self.messages[-1].get("role") == "user":
                self.messages.append(injected("assistant", "好的，已停止。", "abort"))
                self._persist_checkpoint()

        empty_retries = 0  # 空响应（只思考不作答）本轮已重试次数，上限 1 防打摆子烧钱
        silent_iters = 0
        silent_tool_errors = 0
        silent_reminded = False
        for iteration in range(self.max_iterations):
            # 执行中插话在迭代顶部注入：上一迭代的 assistant(tool_calls)→tool×N 序列
            # 已完整落库，此刻插 user 消息 API 合法（与 mailbox 注入同一时间点）；
            # 排在 verify/mailbox 注入之后 = 离模型注意力最近。
            for queued_text in self.take_queued_inputs():
                self.messages.append({"role": "user", "content": queued_text})
                yield QueuedInputInjected(text=queued_text)
            # 压缩检查放在每次调模型之前，而不是只在回合开头：长回合可有上百次工具调用，
            # 只在开头查的话回合内上下文再大也不会压（2026-11-19 p4-1：236K、57 次超阈值、0 次压缩）。
            # 此刻上一迭代的 assistant(tool_calls)→tool×N 已完整落库，按段截取不会留下孤儿 tool 消息。
            async for ev in self._maybe_auto_compact():
                if isinstance(ev, CompactNotice):
                    compacted_this_turn = True
                yield ev
            exhausted_this_iter = self._tools_exhausted
            collector = StreamCollector()

            # 请求永远发完整历史，不做任何中段删改（collapse 金字塔已删，2026-07-19）：
            # 主流云厂商全有自动前缀缓存（DS 1:120、qwen 实测 72% 命中），改写历史省
            # token = 打破前缀缓存 = 负优化（bench 实测 22x）；本地模型 token 免费，
            # 只剩窗口约束——由入口截断 + Compactor 近窗保险丝兜住。
            if exhausted_this_iter:
                # 触及工具上限收尾：保持 _turn_tools 与 messages[0] 原样不动（保前缀 KV 缓存），
                # 仅关闭执行层工具允许集，并在请求尾部追加 <system-reminder> 要求直接纯文本汇报进展。
                self._turn_tool_names = set()
                api_messages = _with_tail_reminder(
                    self.messages,
                    TOOLS_EXHAUSTED_REMINDER_TEMPLATE.format(limit=self.max_tool_calls),
                )
            elif not silent_reminded and (
                (silent_tool_errors > 0 and silent_iters >= SILENT_ITER_WITH_ERROR_THRESHOLD)
                or (silent_iters >= SILENT_ITER_HARD_THRESHOLD)
            ):
                silent_reminded = True
                silent_tool_errors = 0
                api_messages = _with_tail_reminder(
                    self.messages, _silent_run_reminder_for_role(self.role),
                )
            else:
                api_messages = self.messages

            llm_t0 = time.monotonic()
            try:
                async for event in collector.collect(
                    self.llm.chat_stream(messages=api_messages, tools=self._turn_tools),
                ):
                    yield event
            except Exception as e:
                err = describe_error(e)
                logger.warning("LLM call failed: %s", err)
                _cleanup_unanswered_tail_on_early_fail()
                self.telemetry.emit(
                    "llm_call", role=self.role.value, model=self.llm.model,
                    iteration=iteration, error=err,
                    duration_ms=int((time.monotonic() - llm_t0) * 1000),
                )
                yield AgentDone(content=f"⚠ LLM 调用失败: {err}", failed=True)
                return

            response = collector.response
            self.telemetry.emit(
                "llm_call", role=self.role.value, model=self.llm.model,
                iteration=iteration, finish_reason=response.finish_reason,
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                cache_hit=response.prompt_cache_hit_tokens,
                cache_miss=response.prompt_cache_miss_tokens,
                reasoning=response.reasoning_tokens,
                duration_ms=int((time.monotonic() - llm_t0) * 1000),
            )

            if response.prompt_tokens > 0:
                self._last_prompt_tokens = response.prompt_tokens
            if self._calibrate_after_compact and self.compactor:
                # 压缩时按字符估算设了回差水位；真实体积（含工具定义）通常更大，用它重设，避免下一次检查就又压一遍
                self.compactor.note_post_compact(self._effective_prompt_tokens())
                self._calibrate_after_compact = False
            self.token_usage["prompt_tokens"] += response.prompt_tokens
            self.token_usage["completion_tokens"] += response.completion_tokens
            self.token_usage["total_tokens"] += response.total_tokens
            self.token_usage["prompt_cache_hit_tokens"] += response.prompt_cache_hit_tokens
            self.token_usage["prompt_cache_miss_tokens"] += response.prompt_cache_miss_tokens
            self.token_usage["reasoning_tokens"] += response.reasoning_tokens

            if self.cost_tracker:
                usage_snap = {
                    "prompt_tokens": response.prompt_tokens,
                    "completion_tokens": response.completion_tokens,
                    "prompt_cache_hit_tokens": response.prompt_cache_hit_tokens,
                    "prompt_cache_miss_tokens": response.prompt_cache_miss_tokens,
                    "reasoning_tokens": response.reasoning_tokens,
                }
                self.cost_tracker.record(self.role.value, self.llm.model, usage_snap)

            if not response.tool_calls:
                # 空响应（DeepSeek reasoner 偶发：只吐 reasoning、正文零字节就收流）：
                # 空 assistant 消息不入历史（污染上下文），原地重试一次——消息未变，
                # 重发大概率命中缓存；仍空则显式报错，绝不静默收场。
                if not (response.content or "").strip():
                    logger.warning(
                        "空响应：finish_reason=%s reasoning_tokens=%d（已重试 %d 次）",
                        response.finish_reason or "?", response.reasoning_tokens, empty_retries,
                    )
                    if empty_retries < 1:
                        empty_retries += 1
                        continue
                    _cleanup_unanswered_tail_on_early_fail()
                    yield AgentDone(content=(
                        f"⚠ 模型连续两次只输出思考、未产生正文回复"
                        f"（finish_reason={response.finish_reason or '未知'}，"
                        f"thinking {response.reasoning_tokens} tokens）。请重试或换个问法。"
                    ), failed=True)
                    return

                self.messages.append(response.to_message())
                produced_assistant_this_turn = True

                # 验证提醒：改了代码、最后一次改动之后没有通过的测试 → 提醒一次再收尾。
                # 一回合最多一次，提醒后的那一轮无论结果如何都直接收尾（只提醒、不重试，见 verify_loop 模块说明）。
                # 最后一次迭代不提醒：提醒后要再跑一次迭代让模型处理，没有了就会落到「已达到迭代上限」，
                # 把一个正常答完的回合报成撞上限（todo 46，agy 交叉审查发现）
                if (self.verify_loop and self._files_modified_this_turn and not self._verify_nudged
                        and not self._test_ran_this_turn and iteration + 1 < self.max_iterations):
                    from loongcli.core.verify_loop import build_verify_prompt, filter_code_files
                    from loongcli.core.test_discovery import discover_test_command

                    # 剔除「本回合新建、但在收尾前已被 agent 自己删掉」的临时诊断脚本（净改动为零，如 scripts/_tmp_zoom.py，todo 47.3）
                    live_modified = [
                        f for f in self._files_modified_this_turn
                        if not (
                            (resolved := self._resolve_turn_file(f))[1] in self._created_files_this_turn
                            and not resolved[0].exists()
                        )
                    ]
                    code_files = list(dict.fromkeys(filter_code_files(live_modified)))
                    if code_files:
                        test_cmd = discover_test_command(changed_files=code_files)
                        self._verify_nudged = True
                        self.telemetry.emit(
                            "verify", phase="start",
                            test_command=test_cmd, changed_files=len(code_files),
                        )
                        prompt = build_verify_prompt(
                            # 只列代码文件（已去重保序：同一文件本回合改 N 次只列一次，真机 setup_env.py 列过 3 遍）
                            changed_files=code_files,
                            test_command=test_cmd,
                        )
                        self.messages.append(injected("user", prompt, "verify"))
                        self._files_modified_this_turn = []
                        continue  # 让模型处理验证提醒
                    self._files_modified_this_turn = []

                # 收尾前检查信箱：子代理在最后一轮纯文本回复期间收到的消息不能静默丢弃；
                # 最后一次迭代不触发（与 verify_loop 同理，避免把正常收尾误报为撞迭代上限）。
                if self.task and iteration + 1 < self.max_iterations:
                    pending_mails = self.task.drain_mailbox()
                    if pending_mails:
                        for mail in pending_mails:
                            self.messages.append(injected("user", mail, "notify"))
                        self._persist_checkpoint()
                        continue

                self._persist()
                yield AgentDone(content=response.content, displayed=True)
                return

            self.messages.append(response.to_message())
            produced_assistant_this_turn = True

            self._iter_tool_errors = 0
            for tc in response.tool_calls:
                async for event in self._dispatch_tool_call(tc):
                    yield event

            plan_progressed = self._iter_tool_errors == 0 and any(
                tc.get("function", {}).get("name") == "plan"
                and '"update_step"' in (tc.get("function", {}).get("arguments") or "")
                for tc in response.tool_calls
            )
            if (response.content or "").strip() or plan_progressed:
                silent_iters = 0
                silent_tool_errors = 0
                silent_reminded = False
            else:
                silent_iters += 1
                silent_tool_errors += self._iter_tool_errors

            # 收尾轮中模型仍执意返回 tool_calls：执行层已拒绝执行并补齐 tool 响应，
            # 立即安全终止本回合，不陷入死循环也不浪费 token
            if exhausted_this_iter and response.tool_calls:
                self._exhausted_strikes += 1
                msg = (
                    f"⚠ 已达本次任务工具调用上限（{self.max_tool_calls}次），"
                    "收尾轮中模型仍尝试调用工具，已拒绝执行并强制结束本次执行。请拆分任务或换个说法重试。"
                )
                self.messages.append({"role": "assistant", "content": msg})
                self._persist()
                yield AgentDone(content=msg)
                return

            # 若本轮读图使总图数越过单请求硬顶（20 张），按高低水位批回收旧图
            self._recycle_images_if_needed()

            if self.task:
                for mail in self.task.drain_mailbox():
                    self.messages.append(injected("user", mail, "notify"))

            if self.task_manager:
                notifs = self.task_manager.drain_notifications()
                if notifs:
                    texts = [self.task_manager.format_notification(n) for n in notifs]
                    self.messages.append(injected("user", "\n\n".join(texts), "notify"))
                    for notif in notifs:
                        yield TaskNotification(
                            task_id=notif["task_id"],
                            result=notif["result"],
                        )

            # 逐迭代落盘：此刻 assistant(tool_calls) → tool×N（及随后的图片/mailbox 注入）
            # 已完整入列，序列对 API 合法，从这里 resume 可以直接续。此前只在回合收尾
            # 落盘——进程中途冻结/崩溃/被杀就丢整个回合，而工具的副作用（写文件、git、
            # 外部写入）已经发生，resume 后模型对它们一无所知（2026-11-13 事故：丢了
            # 含 stash + rebase 的一回合）。实测 1.4MB/878 条消息的会话单次 save 17ms。
            self._persist_checkpoint()

        # 说明写进历史：此前只 yield 给界面、不入 messages——历史停在一条 tool 结果上，
        # 用户说「继续」后模型不知道上一回合是被截停的（会当成自己说完了）。
        self._iteration_limit_hit = True
        msg = (
            f"⚠ 已达到迭代上限（{self.max_iterations}轮），自动停止。"
            "任务可能尚未完成——输入「继续」可接着做。"
        )
        self.messages.append({"role": "assistant", "content": msg})
        self._persist()
        yield AgentDone(content=msg)
