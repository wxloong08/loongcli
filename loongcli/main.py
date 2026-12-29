from __future__ import annotations
import argparse
import asyncio
import builtins
import json
import logging
import logging.handlers
import os
import sys
from pathlib import Path

_ORIG_INPUT = builtins.input


def _sanitize_windows_vt_term() -> bool:
    """Windows 真实 VT100 控制台防伪 TERM=dumb 退化与模态框死锁。

    Windows 原生控制台默认不设 TERM；若由非交互父进程/IDE 任务启动并继承了 TERM=dumb/unknown，
    但当前句柄实测支持 Win32 VT100（Windows Terminal / ConPTY / WinPTY），保留 TERM=dumb 会让
    Rich 退化为 80 列无色、prompt_toolkit 进入不重绘 _message 的 Dumb Terminal，导致确认框/审批框/
    选择器因模态键绑定吞键而画面不渲染（真机录制 plan 审批死锁实锤）。仅在确认为真实 Win32 VT100
    控制台时清除伪 TERM；管道或非 VT100 环境原样不动。
    """
    if sys.platform != "win32":
        return False
    term = os.environ.get("TERM", "")
    if term.lower() not in ("dumb", "unknown"):
        return False
    try:
        from prompt_toolkit.output.windows10 import is_win_vt100_enabled
        if is_win_vt100_enabled():
            os.environ.pop("TERM", None)
            return True
    except Exception:
        pass
    return False

from rich.console import Console
from rich.panel import Panel

from loongcli.core.config import (
    LEGACY_TOP_LEVEL_KEYS, Config, ConfigError, ProfileError, atomic_write_config, resolve_profile,
)
from loongcli.core.agent import AgentLoop, AgentServices, _is_tool_error_result
from loongcli.core.compact import Compactor
from loongcli.core.prompts import get_system_prompt
from loongcli.core.git_context import GitContext, collect_git_context, read_git_branch_fast
from loongcli.tools.base import ToolRegistry
from loongcli.tools.read_file import ReadFileTool
from loongcli.tools.write_file import WriteFileTool
from loongcli.tools.edit_file import EditFileTool
from loongcli.tools.shell import ShellTool
from loongcli.tools.recall import RecallTool
from loongcli.tools.memorize import MemorizeTool
from loongcli.tools.plan_tool import PlanTool
from loongcli.plan.store import PlanStore
from loongcli.tools.agent_tool import AgentTool
from loongcli.tools.batch_delegate import BatchDelegateTool
from loongcli.tools.task_status import TaskStatusTool
from loongcli.tools.wait_tasks import WaitTasksTool
from loongcli.tools.stop_task import StopTaskTool
from loongcli.tools.exit_plan_mode import ExitPlanModeTool
from loongcli.core.task import TaskManager
from loongcli.memory.memory_router import MemoryRouter
from loongcli.memory.migrate import migrate_kv_to_markdown
from loongcli.memory.recall_engine import RecallEngine
from loongcli.memory.auto_extract import AutoExtractor
from loongcli.memory.conversation import ConversationStore, project_memory_dir, project_tasks_dir
from loongcli.core.checkpoint import CheckpointManager
from loongcli.core.provider import ModelRouter
from loongcli.security.permissions import PermissionChecker, PermissionMode
from loongcli.mcp.manager import MCPManager
from loongcli.hooks.manager import HookManager, HookEvent
from loongcli.skills.registry import SkillRegistry
from loongcli.tools.skill import SkillTool
from loongcli.core.cost import CostTracker
from loongcli.lsp.server_manager import LSPServerManager
from loongcli.tui.app import TUI


def _setup_logging() -> None:
    """日志进文件（~/.loongcli/logs/loongcli.log），不进终端。

    不配置的话 Python 的 lastResort 兜底 handler 会把 WARNING 裸打到 stderr，
    在 TUI 里穿插破坏渲染——工具失败等信息已由事件流展示（✗ 块），终端再打一遍纯属噪音。
    轮转上限 5MB×2，防止长期使用日志无界膨胀。已配置过（含测试注入 handler）则不重复配。
    """
    root = logging.getLogger()
    if root.handlers:
        return
    log_dir = Path.home() / ".loongcli" / "logs"
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        handler = logging.handlers.RotatingFileHandler(
            log_dir / "loongcli.log", maxBytes=5 * 1024 * 1024, backupCount=2, encoding="utf-8",
        )
    except OSError:
        # 日志目录建不了就静默降级（只关掉裸 stderr 输出），绝不因日志阻塞主流程
        logging.raiseExceptions = False
        root.addHandler(logging.NullHandler())
        return
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root.addHandler(handler)
    root.setLevel(logging.INFO)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="loongcli",
        description="Loong Agent CLI — 通用 AI Agent 终端工具",
    )
    parser.add_argument(
        "prompt", nargs="?", default=None,
        help="直接提问（非交互模式），支持管道输入",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--continue", dest="continue_session", action="store_true",
        help="恢复最近一个会话",
    )
    group.add_argument(
        "--resume", action="store_true",
        help="浏览历史会话并选择一个继续",
    )
    perm_group = parser.add_mutually_exclusive_group()
    perm_group.add_argument(
        "--dangerously-skip-permissions", action="store_true",
        help="跳过所有权限确认（灾难性操作仍会拦截）",
    )
    perm_group.add_argument(
        "--auto-permissions", action="store_true",
        help="本该确认的操作交给小模型自动审核：普通开发操作放行，危险操作拦下并让模型停下来问人（适合多步任务长跑）",
    )
    parser.add_argument(
        "--setup", action="store_true",
        help="重新运行配置向导（providers/roles/视觉模型）",
    )
    parser.add_argument(
        "--migrate-cc", action="store_true",
        help="从 Claude Code 迁移当前项目的会话与记忆",
    )
    parser.add_argument(
        "--output-format", choices=["text", "json"], default="text",
        help="非交互模式输出格式（默认 text）",
    )
    parser.add_argument(
        "--no-stream", action="store_true",
        help="非交互模式下不流式输出，等待完整回复",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="非交互模式下显示工具调用详情（输出到 stderr）",
    )
    parser.add_argument(
        "--profile", default=None,
        help="使用指定的 model profile（config.json 中定义），主要供评测脚本切换模型",
    )
    parser.add_argument(
        "--image", action="append", default=None, metavar="PATH",
        help="附带图片一起提问（可重复）。需当前 role 配置 vision: true 且模型支持图片",
    )
    return parser.parse_args()


def _build_prompt(args) -> str | None:
    parts = []
    if not sys.stdin.isatty():
        stdin_content = sys.stdin.read().strip()
        if stdin_content:
            parts.append(stdin_content)
    if args.prompt:
        parts.append(args.prompt)
    return "\n\n".join(parts) if parts else None


async def _run_noninteractive(agent: AgentLoop, prompt: str, args, mcp: MCPManager) -> int:
    """非交互执行一次任务，返回进程退出码：执行失败（见 AgentDone.failed）为 1，否则 0。"""
    from loongcli.core.events import TextDelta, ThinkingDelta, ToolCallStart, ToolCallResult, AgentDone, ConfirmRequest, PlanApproval

    stderr = Console(file=sys.stderr, no_color=True)
    output_json = args.output_format == "json"
    stream = not args.no_stream
    verbose = args.verbose

    buffer = ""
    thinking_buffer = ""
    tool_log: list[dict] = []
    done = None

    async for event in agent.run_stream(prompt, images=args.image):
        if isinstance(event, ThinkingDelta):
            thinking_buffer += event.text

        elif isinstance(event, TextDelta):
            buffer += event.text
            if stream and not output_json:
                sys.stdout.write(event.text)
                sys.stdout.flush()

        elif isinstance(event, ToolCallStart):
            if verbose:
                stderr.print(f"⚙ {event.tool_name}({_brief(event.arguments)})")

        elif isinstance(event, ToolCallResult):
            if verbose:
                raw_res = event.result if isinstance(event.result, str) else str(event.result)
                preview = raw_res[:200] + "..." if len(raw_res) > 200 else raw_res
                mark = "✗" if _is_tool_error_result(event.tool_name, event.result, False) else "✓"
                stderr.print(f"{mark} {event.tool_name}: {preview}", markup=False)
            tool_log.append({"tool": event.tool_name, "result": event.result})

        elif isinstance(event, ConfirmRequest):
            if verbose:
                stderr.print(f"⚠ 自动拒绝: {event.tool_name} — {event.risk_reason}")
            event.future.set_result(False)

        elif isinstance(event, PlanApproval):
            if verbose:
                stderr.print(f"⚠ 非交互模式无法人工审批计划 {event.plan_id}，自动取消")
            event.future.set_result("cancel")

        elif isinstance(event, AgentDone):
            done = event

    # 没在流式阶段上过屏的终局消息（LLM 调用失败、达到迭代上限等）此前在这里被静默丢掉：
    # 失败的写 stderr / JSON 的 error 字段；其余（上限提示）照常并入正文
    note = done.content if done and not done.displayed else ""
    failed = bool(done and done.failed)
    if note and not failed:
        note = ("\n" if buffer and not buffer.endswith("\n") else "") + note
        buffer += note
        if stream and not output_json:
            sys.stdout.write(note)
            sys.stdout.flush()

    if output_json:
        result = {"content": buffer}
        if failed:
            result["error"] = note or "执行失败"
        if thinking_buffer:
            result["reasoning_content"] = thinking_buffer
        if verbose:
            result["tool_calls"] = tool_log
        result["usage"] = agent.token_usage
        if agent.cost_tracker:
            result["cost"] = agent.cost_tracker.summary_dict()
        sys.stdout.write(json.dumps(result, ensure_ascii=False, indent=2))
        sys.stdout.write("\n")
    elif not stream:
        sys.stdout.write(buffer)
        sys.stdout.write("\n")
    else:
        if not buffer.endswith("\n"):
            sys.stdout.write("\n")
    if failed and not output_json:
        sys.stderr.write((note or "执行失败") + "\n")

    await mcp.disconnect_all()
    return 1 if failed else 0


def _brief(args: dict) -> str:
    parts = []
    for k, v in args.items():
        s = str(v)
        if len(s) > 40:
            s = s[:40] + "..."
        parts.append(f"{k}={s}")
    return ", ".join(parts)


def _has_running_event_loop() -> bool:
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


def _is_interactive_tty() -> bool:
    return (
        builtins.input is _ORIG_INPUT
        and sys.stdin.isatty()
        and sys.stdout.isatty()
    )


def _clean_api_key(raw: str) -> str:
    """剥除粘贴 API Key 时误带的首尾空白、外层配对引号与 Bearer 前缀。"""
    s = raw.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        s = s[1:-1].strip()
    if s.lower().startswith("bearer ") and len(s) > 7:
        s = s[7:].strip()
    return s


def _prompt_secret(label: str, *, _input=None, _output=None) -> str:
    """读取 API Key：真实交互终端下用星号掩码（防录屏/旁人窥屏且粘贴有 * 反馈），
    运行在外层 asyncio 事件循环内时启用 in_thread=True 防 RuntimeWarning 与回退明文；
    单测 mock builtins.input 或非 TTY 管道下自动回退 input()。"""
    if _input is None and _output is None and not _is_interactive_tty():
        return _clean_api_key(input(label))
    try:
        in_thread = _has_running_event_loop()
        if _input is not None or _output is not None:
            from prompt_toolkit.shortcuts import PromptSession
            val = PromptSession(input=_input, output=_output).prompt(
                label, is_password=True, in_thread=in_thread,
            )
        else:
            from prompt_toolkit import prompt as pt_prompt
            val = pt_prompt(label, is_password=True, in_thread=in_thread)
        return _clean_api_key(val)
    except (KeyboardInterrupt, EOFError):
        raise
    except Exception:
        return _clean_api_key(input(label))


def _prompt_text(label: str, default: str = "") -> str:
    """读取单行配置项：真实 TTY 下走 prompt_toolkit 支持退格/方向键编辑，单测/非 TTY 走 input()。"""
    if not _is_interactive_tty():
        return input(label).strip() or default
    try:
        from prompt_toolkit import prompt as pt_prompt
        return pt_prompt(label, in_thread=_has_running_event_loop()).strip() or default
    except (KeyboardInterrupt, EOFError):
        raise
    except Exception:
        return input(label).strip() or default


def _select_option_tty(
    title: str,
    items: list[tuple[str, str]],
    *,
    default_index: int = 0,
    _input=None,
    _output=None,
) -> int:
    """真实终端方向键单选菜单（↑↓/jk 移动 · 1-9 定位 · Enter 确认 · Esc/Ctrl+C 取消），选完自动擦除收拢。"""
    from prompt_toolkit.application import Application
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.layout import Layout
    from prompt_toolkit.layout.containers import Window
    from prompt_toolkit.layout.controls import FormattedTextControl
    from rich.cells import cell_len

    selected = max(0, min(default_index, len(items) - 1))
    name_width = max((cell_len(name) for name, _ in items), default=8)

    def _render():
        frags: list[tuple[str, str]] = [
            ("bold", f"  {title}"),
            ("fg:ansibrightblack", "  ↑↓ 选择 · 1-4 定位 · Enter 确认 · Esc 取消\n\n"),
        ]
        for idx, (name, desc) in enumerate(items):
            pad = " " * (name_width - cell_len(name) + 3)
            nl = "\n" if idx < len(items) - 1 else ""
            if idx == selected:
                frags.append(("fg:ansicyan bold", f"  ❯ {name}"))
                frags.append(("", pad))
                frags.append(("fg:ansiwhite", f"{desc}{nl}"))
            else:
                frags.append(("", f"    {name}{pad}"))
                frags.append(("fg:ansibrightblack", f"{desc}{nl}"))
        return frags

    kb = KeyBindings()

    @kb.add("up")
    @kb.add("k")
    def _up(event):
        nonlocal selected
        selected = (selected - 1) % len(items)

    @kb.add("down")
    @kb.add("j")
    def _down(event):
        nonlocal selected
        selected = (selected + 1) % len(items)

    for digit_idx in range(min(9, len(items))):
        @kb.add(str(digit_idx + 1))
        def _pick_digit(event, idx=digit_idx):
            nonlocal selected
            selected = idx

    @kb.add("enter")
    def _confirm(event):
        event.app.exit(result=selected)

    @kb.add("escape", eager=True)
    @kb.add("c-c")
    @kb.add("c-d")
    def _cancel(event):
        event.app.exit(exception=KeyboardInterrupt())

    app = Application(
        layout=Layout(Window(FormattedTextControl(_render, show_cursor=False), always_hide_cursor=True)),
        key_bindings=kb,
        erase_when_done=True,
        full_screen=False,
        input=_input,
        output=_output,
    )
    return int(app.run(in_thread=_has_running_event_loop()))


def _probe_provider_key(base_url: str, api_key: str) -> tuple[str, str]:
    """0-token 快速探活（GET {base_url}/models，5s 超时）：
    返回 ('ok', '') | ('auth_error', 简短原因) | ('skipped', 简短原因)。"""
    if not base_url or not api_key:
        return "skipped", "无端点"
    import openai
    from loongcli.core.llm import describe_error

    try:
        with openai.OpenAI(
            api_key=api_key,
            base_url=base_url,
            max_retries=0,
            timeout=openai.Timeout(5.0, connect=4.0),
        ) as client:
            client.models.list()
        return "ok", ""
    except Exception as e:
        status = getattr(e, "status_code", None)
        desc = describe_error(e).lower()
        if status in (401, 403) or (
            status == 400 and any(k in desc for k in ("api key", "api_key", "apikey", "invalid key", "authentication"))
        ):
            return "auth_error", f"HTTP {status}" if status else "认证失败"
        return "skipped", f"HTTP {status}" if status else type(e).__name__


def _print_onboarding_banner(console: Console, config_path: Path) -> None:
    """首次配置抬头：复用欢迎页 5×10 金色龙角像素标，视觉与主界面统一。"""
    from rich.padding import Padding
    from rich.table import Table
    from rich.text import Text
    from loongcli import __version__
    from loongcli.tui.cards import BRAND_GOLD, LOGO_WIDTH, logo

    try:
        rel = config_path.resolve().relative_to(Path.home().resolve())
        display_path = f"~/{rel.as_posix()}"
    except (ValueError, OSError):
        display_path = str(config_path)

    body = Text()
    body.append("loongcli", style=f"bold {BRAND_GOLD}")
    body.append(f" v{__version__}", style="dim")
    body.append(" · 首次配置\n", style="bold")
    body.append("选供应商 → 粘密钥 → 确认模型（3 步直达对话）\n", style="dim")
    body.append("密钥仅存本机 ", style="dim")
    body.append(display_path, style="cyan")
    body.append(" · 随时可运行 ", style="dim")
    body.append("loongcli --setup", style="cyan")
    body.append(" 重配", style="dim")

    console.print()
    if console.width >= 60:
        grid = Table.grid(padding=(0, 3, 0, 0))
        grid.add_column(no_wrap=True)
        grid.add_column(overflow="fold")
        grid.add_row(logo(), body)
        console.print(Padding(grid, (0, 2), expand=False))
    else:
        console.print(Padding(body, (0, 2), expand=False))
    console.print()


def _infer_default_vision(provider_name: str, model: str) -> bool | None:
    """已知模型的视觉能力自动判定；返回 None 表示未知、需问用户一句。"""
    m = model.strip().lower()
    if provider_name == "deepseek":
        # 官方 Models & Pricing：deepseek-flash 原生支持 Vision，deepseek-v4-pro 不支持
        return m.startswith("deepseek-flash")
    if provider_name == "gemini":
        return True
    if provider_name == "qwen" and (m.startswith(("qwen3.7", "qwen3.8", "qwen4")) or "vl" in m or "omni" in m):
        return True
    return None


def _onboarding(console: Console, cfg: Config, *, probe_fn=None) -> Config:
    """首次运行 / --setup 的极简配置向导，写出 providers+roles 规范结构。

    设计取向：3 步直达对话（选供应商 → 粘贴 Key 并 0-token 验活 → 确认模型）。
    - 真实终端下采用方向键点选菜单与真星号掩码输入，选完原地收拢为单行确认；
    - 主力自带视觉时不再追问第二视觉供应商，砍掉新手心智负担；
    - 思考档位按 model_caps 自动对齐（DeepSeek→max、Gemini 4 Neon→xhigh 等），消除首跑档位告警；
    - 不能关思考的模型（Gemini 3/4）为 sub/utility 显式写最低档 low，避免落回服务端默认 high。
    """
    from loongcli.core.llm import _infer_provider
    from loongcli.core.model_caps import OFF, resolve_caps

    config_path = Path.home() / ".loongcli" / "config.json"
    interactive = _is_interactive_tty()

    _print_onboarding_banner(console, config_path)

    presets = [
        ("deepseek", "DeepSeek", "推荐 · deepseek-flash · 1M 上下文 + 原生看图",
         "https://api.deepseek.com", "deepseek-flash", "https://platform.deepseek.com/api_keys"),
        ("gemini", "Gemini", "Google AI Studio · gemini-4-neon · 原生看图",
         "https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-4-neon", "https://aistudio.google.com/apikey"),
        ("qwen", "Qwen / 百炼", "阿里云百炼 · qwen4-max · 原生看图",
         "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen4-max", "https://bailian.console.aliyun.com/"),
        ("", "自定义端点", "OpenAI 兼容接口（GLM / OpenRouter / 本地 vLLM 等）",
         "", "", ""),
    ]
    menu = {str(i + 1): item for i, item in enumerate(presets)}

    try:
        picked_idx: int | None = None
        if interactive:
            try:
                picked_idx = _select_option_tty(
                    "1. 选择主力模型供应商",
                    [(title, desc) for _, title, desc, *_ in presets],
                )
            except (KeyboardInterrupt, EOFError):
                raise
            except Exception:
                picked_idx = None

        if picked_idx is not None:
            name, short_label, _desc, base_url, default_model, key_url = presets[picked_idx]
            console.print(f"  [green]✓[/green] 供应商      [bold]{short_label}[/bold]")
        else:
            console.print("  [bold]1. 选择主力模型供应商[/bold]")
            for k, (_, short_label, desc, *_rest) in menu.items():
                console.print(f"     {k}. {short_label}  [dim]{desc}[/dim]")
            choice = input("  选择 [1-4，回车=1]: ").strip() or "1"
            name, short_label, _desc, base_url, default_model, key_url = menu.get(choice, presets[0])

        if not name:
            name = _prompt_text("  供应商名称（如 glm / openrouter）: ", "custom")
            base_url = _prompt_text("  Base URL: ")
        if key_url:
            console.print(f"  [dim]  获取密钥 → {key_url}[/dim]")

        api_key = _prompt_secret("  2. 粘贴 API Key: ")
        if not api_key:
            console.print("  [yellow]未输入 API Key，已跳过写入[/yellow]")
            console.print(f"  稍后可运行 [cyan]loongcli --setup[/cyan] 或编辑 [cyan]{config_path}[/cyan]")
            return cfg

        # 0-token 在线探活：真实 TTY 默认启用（单测可通过 probe_fn 注入，纯 mock input 单测默认跳过不连外网）
        active_probe = probe_fn or (_probe_provider_key if interactive and base_url else None)
        if active_probe is not None and base_url:
            def _run_probe(url: str, key: str) -> tuple[str, str]:
                if interactive and console.is_terminal:
                    with console.status("  [dim]验证 API Key 连接中…[/dim]", spinner="dots"):
                        return active_probe(url, key)
                return active_probe(url, key)

            p_status, p_detail = _run_probe(base_url, api_key)
            if p_status == "ok":
                console.print("  [green]✓[/green] [dim]API Key 在线验证通过[/dim]")
            elif p_status == "skipped":
                console.print("  [dim]  （端点不支持 /models 或网络受限，已跳过在线核验）[/dim]")
            else:
                while p_status == "auth_error":
                    console.print(
                        f"  [red]✗ API Key 验证未通过（{p_detail}：密钥无效，请检查是否少粘了字符）[/red]"
                    )
                    retry_key = _prompt_secret("  重新粘贴 API Key [直接回车保留原值]: ")
                    if not retry_key:
                        console.print("  [yellow]⚠ 已跳过在线验证，保留刚才输入的密钥继续[/yellow]")
                        break
                    api_key = retry_key
                    p_status, p_detail = _run_probe(base_url, api_key)
                    if p_status == "ok":
                        console.print("  [green]✓[/green] [dim]API Key 在线验证通过[/dim]")
                    elif p_status == "skipped":
                        console.print("  [dim]  （端点不支持 /models 或网络受限，已跳过在线核验）[/dim]")

        if default_model:
            model = _prompt_text(f"  3. 主力模型 [回车={default_model}]: ", default_model)
        else:
            model = _prompt_text("  3. 主力模型: ", "deepseek-flash")

        known_vision = _infer_default_vision(name, model)
        if known_vision is not None:
            vision = known_vision
        else:
            vision = _prompt_text("  该模型支持看图（Vision）？[y/N]: ").lower() in ("y", "yes")
        vflag = {"vision": True} if vision else {}

        # 按模型能力表选合法最高思考档位（如 DeepSeek 为 max，Gemini 4 Neon 为 xhigh，普通 Gemini 4 / Qwen 为 high）
        provider_type = _infer_provider(base_url)
        caps = resolve_caps(model, provider_type)
        effort_levels = [lv for lv in caps.levels if lv != OFF]
        top_effort = effort_levels[-1] if effort_levels else "high"
        if caps.can_disable:
            light_thinking: dict = {"thinking": False}
        else:
            # Gemini 3/4 无法关闭思考：显式设为最低档 low，防止服务端静默按默认 high 跑子代理与自动审核
            light_thinking = {"thinking": True, "reasoning_effort": effort_levels[0] if effort_levels else "low"}

        providers = {name: {"api_key": api_key, "base_url": base_url}}
        utility_model = "deepseek-flash" if name == "deepseek" else model
        roles: dict[str, dict] = {
            "main": {"provider": name, "model": model, "thinking": True, "reasoning_effort": top_effort, **vflag},
            "sub": {"provider": name, "model": model, **light_thinking, **vflag},
            "utility": {"provider": name, "model": utility_model, **light_thinking},
        }

        # 主力已支持看图时直接完成，不再盘问第二供应商；仅在主力无视觉时给可选支线
        if not vision:
            extra = _prompt_text("  主力模型不支持看图，要补充一个视觉供应商吗？[y/N]: ").lower()
            if extra in ("y", "yes"):
                presets2 = [
                    ("deepseek", "DeepSeek", "deepseek-flash", "https://api.deepseek.com", "deepseek-flash"),
                    ("gemini", "Gemini", "gemini-4-neon", "https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-4-neon"),
                    ("qwen", "Qwen / 百炼", "qwen4-max", "https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen4-max"),
                    ("", "自定义端点", "自定义视觉模型", "", ""),
                ]
                menu2 = {str(i + 1): (n, b, dm) for i, (n, _lbl, _d, b, dm) in enumerate(presets2)}
                idx2: int | None = None
                if interactive:
                    try:
                        idx2 = _select_option_tty(
                            "选择视觉供应商",
                            [(lbl, d) for _, lbl, d, *_ in presets2],
                        )
                    except (KeyboardInterrupt, EOFError):
                        raise
                    except Exception:
                        idx2 = None
                if idx2 is not None:
                    n2, lbl2, _d2, b2, dm2 = presets2[idx2]
                    console.print(f"  [green]✓[/green] 视觉供应商  [bold]{lbl2}[/bold]")
                else:
                    console.print("     1. DeepSeek (deepseek-flash)  2. Gemini  3. Qwen  4. 自定义")
                    c2 = input("  选择 [1-4，回车=1]: ").strip() or "1"
                    n2, b2, dm2 = menu2.get(c2, menu2["1"])
                if not n2:
                    n2 = _prompt_text("  供应商名称: ", "provider2")
                    b2 = _prompt_text("  Base URL: ")
                k2 = _prompt_secret(f"  {n2} 的 API Key: ")
                m2 = _prompt_text(f"  模型 [回车={dm2}]: ", dm2) if dm2 else _prompt_text("  模型: ")
                if k2 and m2:
                    kv2 = _infer_default_vision(n2, m2)
                    v2 = kv2 if kv2 is not None else (
                        _prompt_text("  该模型支持视觉（看图）？[Y/n]: ").lower() not in ("n", "no")
                    )
                    if n2 in providers and b2 == providers[n2]["base_url"]:
                        pass
                    else:
                        providers[n2] = {"api_key": k2, "base_url": b2}
                    roles["vision"] = {"provider": n2, "model": m2, "vision": v2}
                else:
                    console.print("  [yellow]视觉供应商信息不全，已跳过[/yellow]")
    except (KeyboardInterrupt, EOFError):
        console.print()
        console.print("  [dim]已取消配置[/dim]")
        return cfg

    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception:
        data = {}
    data["providers"] = {**data.get("providers", {}), **providers}
    data["roles"] = {**data.get("roles", {}), **roles}
    for k in LEGACY_TOP_LEVEL_KEYS:  # 旧版顶层字段已不再支持，留着会让 Config.load 报错
        data.pop(k, None)
    atomic_write_config(
        config_path,
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
    )

    console.print()
    console.print(f"  [green]✓ 配置已就绪[/green] → [cyan]{config_path}[/cyan]")
    summary = f"    主力模型: {name}:{model} (thinking {top_effort}" + (" · 支持看图)" if vision else ")")
    if "vision" in roles:
        summary += f"   视觉角色: {roles['vision']['provider']}:{roles['vision']['model']}"
    console.print(f"[dim]{summary}[/dim]")

    try:
        return Config.load()
    except ConfigError as e:  # 向导只管 providers/roles，配置里别处仍有问题时照样报出来
        console.print(f"  [red]配置已写入，但仍有问题：{e}[/red]")
        return Config()


def _apply_profile(llm, cfg: Config, name: str) -> str:
    """把主模型切到 --profile 指定的模型；返回错误信息，成功返回空串。

    profile 一律经 resolve_profile 解析：key 和 base_url 只从它引用的 provider 取，对不上就明确报错，
    不回退到当前 key（回退会把主供应商的 key 发给别家端点，todo 29）。
    必须走 LLMClient.switch()：只改 model/client 会让 provider 类型、base_url、vision 停在主角色上，
    发给别家的请求会带着 DeepSeek 专有参数（extra_body.thinking、effort=max）——2026-12-01 接 Gemini 时发现。
    """
    try:
        p = resolve_profile(cfg, name)
    except ProfileError as e:
        return str(e)
    llm.switch(p.model, api_key=p.api_key, base_url=p.base_url, vision=p.vision)
    return ""


def _format_cwd_display(cwd: Path | None = None) -> str:
    """欢迎页展示用工作目录：位于用户主目录下时简写为 ~，其余原样展示。"""
    p = (cwd or Path.cwd()).resolve()
    try:
        rel = p.relative_to(Path.home().resolve())
        return "~" if str(rel) == "." else f"~/{rel.as_posix()}"
    except (ValueError, OSError):
        return str(p)


def _format_mcp_status(mcp: MCPManager | None) -> str:
    """已连接 MCP 的紧凑摘要（如 `MCP: searxng(4)`），不用英文复数模板 `server(s)/tool(s)`。"""
    if mcp is None or mcp.server_count <= 0:
        return ""
    counts: dict[str, int] = {}
    for srv in getattr(mcp, "_sessions", {}):
        counts[srv] = 0
    for tool in getattr(mcp, "_tools", []):
        srv = getattr(tool, "server_name", "")
        if srv:
            counts[srv] = counts.get(srv, 0) + 1
    parts = [f"{name}({cnt})" for name, cnt in counts.items()]
    return f"MCP: {', '.join(parts)}" if parts else ""


def _build_welcome_status_items(
    *,
    cwd: Path | None = None,
    branch: str = "",
    perm_mode: PermissionMode = PermissionMode.DEFAULT,
    mcp: MCPManager | None = None,
) -> list[str]:
    """构建欢迎页状态条目：只保留安全锚点（cwd / 分支 / 高危权限），去掉与底栏重复的项。"""
    items = [_format_cwd_display(cwd)]
    if branch:
        items.append(f"分支 {branch}")
    mcp_brief = _format_mcp_status(mcp)
    if mcp_brief:
        items.append(mcp_brief)
    if perm_mode == PermissionMode.SKIP:
        items.append("⚠ 权限：跳过确认")
    elif perm_mode == PermissionMode.AUTO:
        items.append("权限：自动审核")
    return items


class _WarmupController:
    """启动期后台预热控制器（完整 git 上下文 + MCP 连接）。

    ensure_ready() 用 asyncio.shield 保护预热任务：慢速 MCP 预热期用户按 Esc 中断首轮时，
    只取消当前轮次的等待而不杀死后台预热任务，防止已取消的 warmup_task 把后续所有轮次锁死；
    若预热任务本身被外部取消或抛异常，则清理引用并标记完成以安全降级。
    """

    def __init__(
        self,
        *,
        mcp: MCPManager,
        registry: ToolRegistry,
        warmup_state: dict[str, GitContext],
        noninteractive: bool = False,
        collect_git=collect_git_context,
        on_rebuilt=None,
    ) -> None:
        self._mcp = mcp
        self._registry = registry
        self._warmup_state = warmup_state
        self._noninteractive = noninteractive
        self._collect_git = collect_git
        self.on_rebuilt = on_rebuilt
        self.task: asyncio.Task | None = None
        self.done = False

    async def _run(self) -> None:
        log = logging.getLogger(__name__)
        git_res, mcp_res = await asyncio.gather(
            asyncio.to_thread(self._collect_git),
            self._mcp.connect_all(),
            return_exceptions=True,
        )
        if isinstance(git_res, GitContext):
            self._warmup_state["git_ctx"] = git_res
        elif isinstance(git_res, BaseException):
            log.warning("后台采集 git 上下文失败，已安全降级: %s", git_res)
        if isinstance(mcp_res, list):
            if mcp_res:
                self._mcp.register_tools(self._registry)
        elif isinstance(mcp_res, BaseException):
            log.warning("MCP 后台连接失败，已安全降级: %s", mcp_res)
            if self._noninteractive:
                print(f"MCP 连接失败: {mcp_res}", file=sys.stderr)
        self.done = True
        if self.on_rebuilt is not None:
            self.on_rebuilt()

    def start(self) -> None:
        if self.done or self.task is not None:
            return
        self.task = asyncio.create_task(self._run())

    async def ensure_ready(self) -> None:
        if self.done:
            return
        if self.task is not None and self.task.cancelled():
            logging.getLogger(__name__).warning("启动预热任务已取消，已安全降级")
            self.task = None
            self.done = True
            return
        if self.task is None:
            self.start()
        task = self.task
        if task is not None:
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                if task.cancelled():
                    logging.getLogger(__name__).warning("启动预热任务被取消，已安全降级")
                    self.task = None
                    self.done = True
                    cur = asyncio.current_task()
                    if cur is None or cur.cancelling() == 0:
                        return
                raise
            except Exception as e:
                logging.getLogger(__name__).warning("启动预热异常，已安全降级: %s", e)
                self.task = None
                self.done = True

    async def close(self) -> None:
        if self.task is not None and not self.task.done():
            self.task.cancel()
            try:
                await self.task
            except (asyncio.CancelledError, Exception):
                pass


async def _async_main():
    _sanitize_windows_vt_term()
    args = _parse_args()
    console = Console()

    # 迁移不需要 API/配置，先于 onboarding 处理并直接退出
    if getattr(args, "migrate_cc", False):
        from loongcli.migrate_cc import run_migration
        sys.exit(run_migration(console))

    # --setup 强制重跑向导；否则仅在完全未配置时首跑触发
    setup_requested = getattr(args, "setup", False)
    try:
        cfg = Config.load()
    except ConfigError as e:
        # 配置不合法：明确报错退出。唯一例外是 --setup——向导重写配置（顺带清掉旧字段），不需要先读通旧的
        if not setup_requested:
            console.print(f"[red]配置有误：{e}[/red]")
            sys.exit(1)
        cfg = Config()

    prompt = _build_prompt(args)
    # --image 也触发非交互模式（哪怕没有文本 prompt，只发图也走一次性问答）
    noninteractive = prompt is not None or bool(args.image)
    if noninteractive and prompt is None:
        prompt = ""

    if setup_requested:
        if not sys.stdin.isatty():
            console.print("[red]--setup 需要交互式终端[/red]")
            sys.exit(1)
        cfg = _onboarding(console, cfg)

    if not cfg.providers:
        if sys.stdin.isatty() and not noninteractive and not setup_requested:
            cfg = _onboarding(console, cfg)
        if not cfg.providers:
            console.print("[red]未配置模型供应商[/red]：运行 loongcli --setup，或按 README「配置」一节编辑 ~/.loongcli/config.json")
            sys.exit(1)

    cost_tracker = CostTracker()
    router = ModelRouter.from_config(cfg)
    if hasattr(router, "bind_cost_tracker"):
        router.bind_cost_tracker(cost_tracker)
    llm = router.client("main")
    # 子代理用 sub 角色的 client（默认 thinking=False，更快更省）。不因"模型名与 main
    # 相同"就置 None——LLMClient 还携带 thinking/reasoning_effort/vision 等按角色不同的
    # 状态，只比 model 名会把 sub 的 thinking=False 丢掉，让子代理误用 main 的 max 级
    # 深度推理（默认配置 main/sub 同模型时必然触发）。多一个 client 对象成本可忽略。
    sub_llm = router.client("sub")

    if args.profile:
        err = _apply_profile(llm, cfg, args.profile)
        if err:
            console.print(f"[red]{err}[/red]")
            sys.exit(1)
    # 启动时的思考档位也按模型能力吸附（如 roles.main 写了 max、模型却是没有 xhigh 的 Gemini 4 Carbon），todo 37
    from loongcli.core.model_caps import snap_llm
    snap_note = snap_llm(cfg, llm)
    if snap_note:
        console.print(f"[yellow]{snap_note}[/yellow]")
    memory_dir = Path.home() / ".loongcli" / "memory"
    migrate_kv_to_markdown(memory_dir)
    # 两层记忆：全局库只留跨项目 user 记忆，project/feedback/reference 落当前项目库。
    # 鸭子类型兼容原 MarkdownMemoryStore 接口，下游（memorize/recall/auto_extract/
    # prompts/web/forget）全部不感知。
    memory = MemoryRouter(global_dir=memory_dir, project_dir=project_memory_dir())
    try:
        memory.refresh_indexes()  # 旧索引裁掉了老记忆，按全量规则重建一次（todo 27.3b）
    except OSError as e:
        logging.getLogger(__name__).warning("重建记忆索引失败: %s", e)
    conversation = ConversationStore()

    resumed = False
    restored_messages: list[dict] | None = None
    structured_state: dict | None = None

    def _try_resume(sid: str) -> bool:
        nonlocal structured_state, restored_messages, resumed
        ss = conversation.resume_structured(sid)
        if ss:
            structured_state = ss
            resumed = True
            return True
        msgs = conversation.resume(sid)
        if msgs:
            restored_messages = msgs
            resumed = True
            return True
        return False

    if not noninteractive:
        if args.continue_session:
            sessions = conversation.list_sessions(limit=1)
            if sessions:
                sid = sessions[0]["session_id"]
                if _try_resume(sid):
                    mode = "structured" if structured_state else "compact"
                    console.print(
                        f"[dim]恢复会话 ({mode}): {sid} "
                        f"— {sessions[0].get('title', '(无标题)')}[/dim]"
                    )
            if not resumed:
                console.print("[yellow]没有可恢复的会话，启动新会话[/yellow]")

        elif args.resume:
            tui = TUI(memory=memory, config=cfg)
            session_id = await tui.pick_session(conversation)
            if session_id:
                _try_resume(session_id)
            if not resumed:
                console.print("[dim]启动新会话[/dim]")

    registry = ToolRegistry()
    registry.register(ReadFileTool())
    registry.register(WriteFileTool())
    registry.register(EditFileTool())
    registry.register(ShellTool())
    # grep/glob 不注册：shell 的 git grep / grep / git ls-files / ls 覆盖（只读白名单内免确认），
    # 历史上模型已经更常在 shell 里直接搜（2026-11-19，见 tasks/todo.md 第 11 项）。
    registry.register(RecallTool(memory))
    registry.register(MemorizeTool(memory, session_provider=lambda: conversation.session_id))
    from loongcli.tools.search_history import SearchHistoryTool
    registry.register(SearchHistoryTool(conversation))
    plan_store = PlanStore(project_dir=Path.cwd())
    plan_tool = PlanTool(plan_store)
    registry.register(plan_tool)
    # 联网搜索 / 读网页：DeepSeek Search & Fetch，key 复用 providers.deepseek；没配 deepseek 就不注册（todo 32）
    from loongcli.tools.web_search import build_web_tools
    for web_tool in build_web_tools(cfg.providers):
        registry.register(web_tool)

    mcp = MCPManager(servers=cfg.mcp_servers)

    skill_registry = SkillRegistry(project_dir=Path.cwd(), extra_dirs=cfg.skill_dirs)
    skill_tool = SkillTool(skill_registry)
    registry.register(skill_tool)

    if args.dangerously_skip_permissions:
        perm_mode = PermissionMode.SKIP
    elif getattr(args, "auto_permissions", False):
        perm_mode = PermissionMode.AUTO
    else:
        perm_mode = PermissionMode.DEFAULT
    # config.json 的 mcpServers.<name>.trusted: true → 该 server 全部工具免确认
    # （用户手写标记=信任声明；子代理共享同一 checker，信任集自动传播）
    trusted_mcp = {
        name for name, s in (cfg.mcp_servers or {}).items()
        if isinstance(s, dict) and s.get("trusted")
    }
    perm_checker = PermissionChecker(mode=perm_mode, trusted_mcp_servers=trusted_mcp)
    # 子任务 trace 树：<project>/tasks/<task_id>.json，meta 带 parent_task_id 成链
    task_manager = TaskManager(trace_dir=project_tasks_dir())
    hook_manager = HookManager.from_config(cfg.hooks)

    # 结构化事件流：会话旁 {session_id}.events.jsonl；子代理共享同一实例（role 字段区分）
    from loongcli.core.telemetry import EventLogger
    telemetry = EventLogger.for_session(conversation)

    registry.register(AgentTool(
        task_manager=task_manager,
        llm=llm,
        parent_registry=registry,
        security=perm_checker,
        sub_llm=sub_llm,
        telemetry=telemetry,
        hook_manager=hook_manager,
        cost_tracker=cost_tracker,
    ))
    registry.register(BatchDelegateTool(
        task_manager=task_manager,
        llm=llm,
        parent_registry=registry,
        security=perm_checker,
        sub_llm=sub_llm,
        telemetry=telemetry,
        hook_manager=hook_manager,
        cost_tracker=cost_tracker,
    ))
    registry.register(TaskStatusTool(task_manager))
    registry.register(WaitTasksTool(task_manager))
    registry.register(StopTaskTool(task_manager))
    exit_plan_tool = ExitPlanModeTool()
    exit_plan_tool.bind_plan_store(plan_store)
    registry.register(exit_plan_tool)

    # lsp_* 工具不再注册（历史调用合计 2 次）；manager 保留——编辑文件时给已启动的语言服务器作废缓存，未启动则无开销。
    lsp_manager = LSPServerManager(workspace_root=Path.cwd())

    # 会话级快照族：这三个源整个会话只采集一次，之后所有重建复用同一份。
    # _rebuild_system_prompt 在计划执行期每轮触发且重拼整个提示词，不固定住的话
    # git dirty 清单随每次改文件变、计划摘要随每步推进变、记忆索引随 memorize 变，
    # messages[0] 就每轮都变，前缀缓存连同其后的全部对话历史一起作废。
    # 三者的实时性都另有更便宜的通道：git 用 git status、计划看 update_step 返回值、
    # 新记忆在 memorize 返回值里，故固定住不损失能力（提示词里各自标了快照）。
    # 首屏前只做零子进程的 .git/HEAD 读取；完整 session_git_ctx 与 mcp.connect_all()
    # 推迟到首屏画出 ❯ 后后台并发预热，并在用户发出第一条消息构造请求前 await 确保就绪。
    fast_branch = read_git_branch_fast()
    warmup_state: dict[str, GitContext] = {
        "git_ctx": GitContext(is_repo=bool(fast_branch), branch=fast_branch),
    }
    session_plan_text = plan_store.format_for_prompt()
    session_memory_index = memory.get_index(max_bytes=25_000)

    warmup = _WarmupController(
        mcp=mcp,
        registry=registry,
        warmup_state=warmup_state,
        noninteractive=noninteractive,
    )

    # 系统提示词的模型身份必须用实际生效的 main client（roles.main），
    # 身份按实际在用的 llm.model 告诉模型（曾读顶层 cfg.model，会把身份说错，如 qwen 被告知自己是 deepseek；该字段已于 2026-12-03 删除）
    system_prompt = get_system_prompt(model=llm.model, memory=memory, mcp=mcp, plan_store=plan_store,
                                      skills=skill_registry, git_ctx=warmup_state["git_ctx"],
                                      plan_text=session_plan_text, memory_index=session_memory_index)
    # 压缩线：配置里写死了就用固定值；否则按当前模型的窗口实时算（/model 换模型后跟着变）
    compactor = Compactor(llm=llm, plan_store=plan_store, task_manager=task_manager, skill_registry=skill_registry,
                          cost_tracker=cost_tracker,
                          **({"threshold": cfg.compact_threshold} if cfg.compact_threshold
                             else {"window_for": router.context_window_for_model}))

    utility_llm = router.client("utility")
    if perm_mode == PermissionMode.AUTO:
        from loongcli.security.auto_review import AutoReviewer
        perm_checker.auto_reviewer = AutoReviewer(utility_llm)
    # 自动召回默认关（cfg.auto_recall）：索引全量常驻，主模型需要时自己调 recall（todo 27.3b）
    recall_engine = RecallEngine(memory=memory, llm=utility_llm) if cfg.auto_recall else None
    # 退出时自动记忆提取默认关（cfg.auto_extract）：实跑中易产出单次个案/过程噪音，
    # 设 config.json 的 auto_extract: true 可按需恢复
    auto_extractor = (
        AutoExtractor(
            memory=memory, llm=utility_llm,
            # 溯源：lambda 晚绑定，resume 换 session 后写入的记忆仍指向正确会话
            session_provider=lambda: conversation.session_id,
        )
        if getattr(cfg, "auto_extract", False)
        else None
    )

    checkpoint_mgr = CheckpointManager(cwd=Path.cwd())

    agent = AgentLoop(
        llm=llm,
        tool_registry=registry,
        permission_checker=perm_checker,
        system_prompt=system_prompt,
        services=AgentServices(
            conversation_store=conversation,
            compactor=compactor,
            task_manager=task_manager,
            hook_manager=hook_manager,
            skill_registry=skill_registry,
            system_prompt_builder=lambda: get_system_prompt(
                model=llm.model, memory=memory, mcp=mcp, plan_store=plan_store,
                skills=skill_registry, git_ctx=warmup_state["git_ctx"],
                plan_text=session_plan_text, memory_index=session_memory_index,
            ),
            recall_engine=recall_engine,
            memory_reminder=cfg.memory_reminder and bool(memory.list_all()),
            verify_loop=cfg.verify_loop,
            auto_extractor=auto_extractor,
            checkpoint_manager=checkpoint_mgr,
            telemetry=telemetry,
            ensure_ready=warmup.ensure_ready,
        ),
    )
    warmup.on_rebuilt = agent._rebuild_system_prompt
    agent.cost_tracker = cost_tracker
    agent.plan_store = plan_store
    agent.lsp_manager = lsp_manager
    exit_plan_tool.bind_agent(agent)
    plan_tool.bind_agent(agent)  # 草稿覆盖需要知道当前活跃计划，防误删

    if structured_state:
        # Structured resume: rebuild context from state instead of raw messages
        from loongcli.core.compact import SUMMARY_MARKER, SUMMARY_ACK
        from loongcli.core.attachments import (
            restore_files, plan_status, task_status, format_interrupted_tasks,
            ATTACHMENT_MARKER, ATTACHMENT_ACK,
        )
        from loongcli.core.messages import injected

        # Inject summary as conversation history
        if structured_state.get("summary"):
            agent.messages.append(injected("user", f"{SUMMARY_MARKER}\n{structured_state['summary']}", "compact"))
            agent.messages.append(injected("assistant", SUMMARY_ACK, "compact"))

        # Rebuild file attachments + plan/task status from live stores
        sections: list[str] = []
        file_section = restore_files(structured_state.get("recent_files", []))
        if file_section:
            sections.append(file_section)
        ps = plan_status(plan_store)
        if ps:
            sections.append(ps)
        ts = format_interrupted_tasks(structured_state.get("active_tasks")) or task_status(task_manager)
        if ts:
            sections.append(ts)
        if sections:
            content = f"{ATTACHMENT_MARKER}\n\n" + "\n\n".join(sections)
            agent.messages.append(injected("user", content, "attachment"))
            agent.messages.append(injected("assistant", ATTACHMENT_ACK, "attachment"))
        resumed_plan_id = structured_state.get("plan_id")
        if resumed_plan_id and plan_store.load(resumed_plan_id):
            agent._active_plan_id = resumed_plan_id
    elif restored_messages:
        non_system = [m for m in restored_messages if m.get("role") != "system"]
        agent.messages = [agent.messages[0]] + non_system if agent.messages else non_system

    if resumed:
        # 时间跳跃标记：重建 system 修的是「现在几点」，这里补的是「过去几点」。
        # 放在恢复的历史之后、用户新输入之前，两条恢复路径（structured / raw）共用。
        from loongcli.core.resume_gap import resume_gap_messages
        agent.messages.extend(resume_gap_messages(conversation.meta.get("updated_at", "")))

    await hook_manager.run(HookEvent.SESSION_START, {
        "session_id": conversation.session_id,
        "model": llm.model,
        "resumed": resumed,
        "noninteractive": noninteractive,
    })

    exit_code = 0
    try:
        if noninteractive:
            exit_code = await _run_noninteractive(agent, prompt, args, mcp)
        else:
            tui = TUI(memory=memory, config=cfg, skill_registry=skill_registry, plan_store=plan_store)
            status_parts = _build_welcome_status_items(
                cwd=Path.cwd(),
                branch=fast_branch,
                perm_mode=perm_mode,
            )
            await tui.start(
                agent,
                resumed=resumed,
                status_items=status_parts,
                on_started=warmup.start,
            )
    finally:
        await warmup.close()
        from loongcli.core.compact import _segment_turns, KEEP_RECENT_TURNS
        start = 1 if agent.messages and agent.messages[0].get("role") == "system" else 0
        turns = _segment_turns(agent.messages, start)
        if not noninteractive and len(turns) > KEEP_RECENT_TURNS:
            try:
                from rich.live import Live
                from rich.spinner import Spinner
                from loongcli.core.compact import SUMMARY_MARKER
                from loongcli.core.attachments import extract_recent_files
                from loongcli.core.task import TaskStatus

                spinner = Spinner("dots", text="[dim]压缩会话摘要中...[/dim]")
                with Live(spinner, console=console, refresh_per_second=8):
                    active_skill = agent._detect_active_skill()
                    compact_msgs = await compactor.compact(
                        agent.messages, active_skill=active_skill, mode="exit",
                    )
                    # Extract structured state for smart resume
                    recent_files = extract_recent_files(agent.messages)

                    summary = ""
                    marker = SUMMARY_MARKER
                    for m in compact_msgs:
                        if m.get("role") == "user" and marker in m.get("content", ""):
                            content = m["content"]
                            idx = content.find(marker)
                            if idx >= 0:
                                summary = content[idx + len(marker):].strip()
                            break

                    active_tasks = []
                    for t in task_manager._tasks.values():
                        if t.status == TaskStatus.RUNNING:
                            active_tasks.append({"id": t.id, "prompt": t.prompt[:200]})

                    plan_id = None
                    active_plans = plan_store.get_active_plans()
                    if active_plans:
                        plan_id = active_plans[0].id

                    conversation.save_compact(compact_msgs, structured_state={
                        "summary": summary,
                        "recent_files": recent_files,
                        "plan_id": plan_id,
                        "active_tasks": active_tasks,
                    })
                console.print("[dim]会话摘要已保存[/dim]")
            except Exception:
                # 退出压缩失败不阻断退出（原始 append-only 历史仍在，--continue 不受影响），
                # 但记进日志——静默 pass 会让结构化 resume 丢失时排障无迹可循。
                logging.getLogger(__name__).exception("退出压缩失败，跳过结构化 resume 保存")

            # 自动记忆提取仅在会话退出时触发一次（不再每回合触发）：此时已有完整历史，
            # 能自然区分"跨会话耐久的事实"和"过程性的 skill 产出/中间判断"。提取异步
            # 进行、失败静默跳过——丢失不丢源，原始对话已全量落盘。
            if auto_extractor:
                try:
                    await auto_extractor.extract(list(agent.messages))
                except Exception:
                    logger = logging.getLogger(__name__)
                    logger.debug("退出时自动记忆提取失败", exc_info=True)

        await hook_manager.run(HookEvent.SESSION_END, {
            "session_id": conversation.session_id,
        })
        await mcp.disconnect_all()
        await lsp_manager.shutdown_all()
    return exit_code


def _run_web():
    parser = argparse.ArgumentParser(
        prog="loongcli web",
        description="启动本地 Web 页面：会话浏览（只读）+ 记忆管理",
    )
    parser.add_argument("--port", type=int, default=None, help="监听端口（默认 8765，被占用自动递增）")
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    args = parser.parse_args(sys.argv[2:])

    import webbrowser
    from loongcli.web.api import WebAPI
    from loongcli.web.server import DEFAULT_PORT, create_server, server_url

    # 与主程序同构：web 独立进程也走两层路由，记忆列表/CRUD 覆盖当前项目库 + 全局库
    memory = MemoryRouter(
        global_dir=Path.home() / ".loongcli" / "memory",
        project_dir=project_memory_dir(),
    )
    server = create_server(api=WebAPI(memory_store=memory), port=args.port or DEFAULT_PORT)
    url = server_url(server)
    console = Console()
    console.print(f"[bold cyan]loongcli web[/bold cyan] 运行在 [link={url}]{url}[/link]（Ctrl+C 退出）")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        console.print("\n已停止")
    finally:
        server.server_close()


def main():
    _setup_logging()
    if sys.argv[1:2] == ["web"]:
        _run_web()
        return
    if sys.argv[1:2] == ["export-replay"]:
        from loongcli.web.replay import run_export_replay
        sys.exit(run_export_replay(sys.argv[2:]))
    sys.exit(asyncio.run(_async_main()) or 0)


if __name__ == "__main__":
    main()
