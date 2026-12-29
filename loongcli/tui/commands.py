from __future__ import annotations
import json
import os
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rich.console import Console
from rich.markup import escape
from rich.padding import Padding
from loongcli.tui.mdstream import LeftMarkdown as Markdown   # 原版 h1 套满宽盒子，拉窄窗口会碎
from loongcli.tui.cards import Section, section

_CMD_PADDING = (0, 2)  # 与 TUI.PADDING 对齐：斜杠命令输出统一 2 格左缩进


if TYPE_CHECKING:
    from loongcli.core.agent import AgentLoop
    from loongcli.core.config import Config
    from loongcli.memory.markdown_store import MarkdownMemoryStore


class SlashCommand(ABC):
    name: str
    description: str
    usage: str = ""

    @abstractmethod
    async def run(self, args: list[str], ctx: CommandContext) -> None:
        ...


class CommandContext:
    def __init__(
        self,
        console: Console,
        agent: AgentLoop,
        memory: MarkdownMemoryStore | None = None,
        registry: CommandRegistry | None = None,
        tui: Any = None,
        config: Config | None = None,
    ):
        self.console = console
        self.agent = agent
        self.memory = memory
        self.registry = registry
        self.tui = tui
        self.config = config

    def print(self, renderable: Any, *, highlight: bool = True) -> None:
        """统一补齐 2 格左缩进（对齐滚动区左缘；Section 自带缩进不重复包裹）。"""
        if isinstance(renderable, Section):
            self.console.print(renderable)
            return
        self.console.print(Padding(renderable, _CMD_PADDING, expand=False), highlight=highlight)


class CommandRegistry:
    def __init__(self):
        self._commands: dict[str, SlashCommand] = {}

    def register(self, cmd: SlashCommand):
        self._commands[cmd.name] = cmd

    def get(self, name: str) -> SlashCommand | None:
        return self._commands.get(name)

    def all_commands(self) -> list[SlashCommand]:
        return list(self._commands.values())


class HelpCommand(SlashCommand):
    name = "help"
    description = "显示所有可用命令"

    async def run(self, args: list[str], ctx: CommandContext) -> None:
        lines = []
        for cmd in sorted(ctx.registry.all_commands(), key=lambda c: c.name):
            usage = f" {cmd.usage}" if cmd.usage else ""
            lines.append(f"  [bold cyan]/{cmd.name}[/bold cyan]{usage} — {cmd.description}")
        lines.append(f"  [bold cyan]/exit[/bold cyan] — 退出")
        ctx.print(section("\n".join(lines), title="命令列表"))


class ClearCommand(SlashCommand):
    name = "clear"
    description = "清空当前对话历史"

    async def run(self, args: list[str], ctx: CommandContext) -> None:
        agent = ctx.agent
        if agent.conversation_store:
            agent.conversation_store.archive_segment(agent.messages, reason="clear")
        agent.messages = (
            agent.messages[:1]
            if agent.messages and agent.messages[0].get("role") == "system"
            else []
        )
        agent._last_prompt_tokens = 0
        agent._calibrate_after_compact = False
        if getattr(agent, "_file_read_state", None) is not None:
            agent._file_read_state.clear()
        if getattr(agent, "_queued_user_inputs", None) is not None:
            agent._queued_user_inputs.clear()
        if ctx.tui is not None and getattr(ctx.tui, "detail_store", None) is not None:
            ctx.tui.detail_store.clear()
        agent._persist()
        ctx.print("[cyan]✓ 对话已清空[/cyan]")


def _vision_for_model(config, model: str) -> bool:
    """从 roles 配置里查该模型是否标了 vision（同模型继承）。查不到按 False——
    宁可拒图也别把图喂给可能是纯文本的模型（显式失败优于静默腐败）。"""
    if config and getattr(config, "role_bindings", None):
        for bind in config.role_bindings.values():
            if bind.model == model and bind.vision:
                return True
    return False


def _persist_main_role(
    model: str, provider: str | None, vision: bool, config_path: Path | None = None,
) -> str:
    """把当前主力模型写回 config.json 的 roles.main（/model --save）。返回文件路径。"""
    path = config_path or Path.home() / ".loongcli" / "config.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        data = {}
    main = data.setdefault("roles", {}).setdefault("main", {})
    if provider:
        main["provider"] = provider
    main["model"] = model
    # 只在确知有视觉能力时写 vision=True；不写 False——裸模型名切换时 vision 解析不到
    # 会退成 False，无条件写会把用户手工设的 roles.main.vision:true 清掉。显式关闭请编辑 config。
    if vision:
        main["vision"] = True
    from loongcli.core.config import atomic_write_config
    atomic_write_config(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return str(path)


def _print_snap(ctx: CommandContext, llm) -> None:
    """切换模型后把思考档位吸附到新模型支持的档（todo 37）；调整了就提示一句。"""
    from loongcli.core.model_caps import snap_llm
    note = snap_llm(ctx.config, llm)
    if note:
        # highlight=False：Rich 默认把文本里的数字自动上色（gemini-4-hydrogen 的 4 变白）；escape 防模型名里的 [ 被当成标记
        ctx.print(f"[yellow]{escape(note)}[/yellow]", highlight=False)


def _switch_entry(ctx: CommandContext, entry, level: str | None = None) -> None:
    from loongcli.tui.model_picker import switch_to
    llm = ctx.agent.llm
    try:
        note = switch_to(entry, ctx.config, llm, level)
    except ValueError as e:
        ctx.print(f"[red]{e}[/red]")
        return
    effort = llm.reasoning_effort if llm.thinking else "off"
    ctx.print(f"[green]✓ 已切换到[/green] [bold cyan]{escape(entry.label)}[/bold cyan] "
                      f"[dim]({escape(entry.model)} · {escape(entry.provider)} · 思考 {effort})[/dim]", highlight=False)
    if note:
        ctx.print(f"[yellow]{escape(note)}[/yellow]", highlight=False)


def _switch_provider(ctx: CommandContext, prov_name: str, prov, model: str, save: bool, via: str = "") -> None:
    """跨供应商切换：端点 / 密钥 / provider_type / vision 一起换。provider:model 和裸模型名自动改道共用。"""
    llm = ctx.agent.llm
    llm.switch(model=model, api_key=prov.api_key, base_url=prov.base_url,
               vision=_vision_for_model(ctx.config, model))
    ctx.print(
        f"[green]✓ 已切换到[/green] [bold cyan]{escape(model)}[/bold cyan] "
        f"[dim]@ {escape(prov.base_url)}{escape(via)}[/dim]", highlight=False)
    _print_snap(ctx, llm)
    if save:
        p = _persist_main_role(model, prov_name, llm.vision)
        ctx.print(f"[dim]✓ 已持久化到 roles.main → {escape(str(p))}[/dim]", highlight=False)


async def _open_model_picker(ctx: CommandContext, query: str = "") -> bool:
    """有常驻输入框时打开选择器并处理结果，返回 True；没有输入框（非交互、测试）返回 False，由调用方退回文字输出。
    只在本会话生效，不写 config（持久化走 /model <名> --save）。"""
    tui = ctx.tui
    if not (tui and getattr(tui, "_bar_active", False) and getattr(tui, "_bar", None)):
        return False
    from loongcli.core.model_caps import current_level
    from loongcli.tui.model_picker import ModelPicker, build_entries, current_index
    entries = build_entries(ctx.config)
    if not entries:
        return False
    llm = ctx.agent.llm
    picker = ModelPicker(entries, current=current_index(entries, llm), level=current_level(llm), query=query)
    picked = await tui._bar.pick_model(picker)
    if picked is None:
        ctx.print("[dim]切换模型 → （Esc，未改动）[/dim]")
        return True
    entry, level = picked
    _switch_entry(ctx, entry, level)
    return True


class ModelCommand(SlashCommand):
    name = "model"
    description = "查看或切换模型（provider:model 跨供应商；加 --save 持久化到 config）"
    usage = "[provider:model|profile|model_name] [--save]"

    async def run(self, args: list[str], ctx: CommandContext) -> None:
        llm = ctx.agent.llm
        save = "--save" in args
        unknown = [a for a in args if a.startswith("--") and a != "--save"]
        args = [a for a in args if not a.startswith("--")]
        providers = ", ".join(ctx.config.providers) if ctx.config and ctx.config.providers else "无"
        if unknown:
            ctx.print(f"[red]未知选项：{escape(' '.join(unknown))}[/red]（/model 只认 --save）", highlight=False)
            return
        if len(args) > 1:
            # 第二个词以前被静默丢掉（/model gemini-4-hydrogen google 照样留在原端点）：明确拒绝，指向已有的 provider:model 写法
            ctx.print(
                f"[red]/model 只接受一个模型参数[/red]，多出：{escape(' '.join(args[1:]))}。"
                f"跨供应商用 /model <provider>:<model>，如 /model gemini:gemini-4-hydrogen（已配置的 provider：{escape(providers)}）",
                highlight=False)
            return
        if not args and ctx.config and await _open_model_picker(ctx):
            return
        if not args:
            vision_label = " [magenta](vision)[/magenta]" if getattr(llm, "vision", False) else ""
            ctx.print(
                f"当前模型: [bold cyan]{escape(llm.model)}[/bold cyan]{vision_label} "
                f"[dim]{escape(getattr(llm, 'base_url', ''))}[/dim]", highlight=False
            )
            if ctx.config and ctx.config.model_profiles:
                names = ", ".join(ctx.config.list_profiles())
                ctx.print(f"可用 profiles: [dim]{names}[/dim]")
            if ctx.config and ctx.config.providers:
                names = ", ".join(ctx.config.providers)
                ctx.print(f"可用 providers: [dim]{names}[/dim]（跨供应商用 /model <provider>:<model>）")
            return

        name = args[0]

        # provider:model 语法——跨供应商切换，端点/密钥/provider_type/vision 一起换
        if ":" in name:
            prov_name, _, model = name.partition(":")
            prov = (ctx.config.providers or {}).get(prov_name) if ctx.config else None
            if not prov or not model:
                ctx.print(f"[red]未配置 provider '{escape(prov_name)}'[/red]（见 config.json providers 段，"
                                  f"已配置：{escape(providers)}）", highlight=False)
                return
            _switch_provider(ctx, prov_name, prov, model, save)
            return

        if ctx.config and ctx.config.get_profile(name):
            # 与 --profile 同一个解析口：key/base_url 只从引用的 provider 取，解析失败就报错、不切换。
            # 此前这里在 profile 没配 key 时回退到顶层 api_key，再空就沿用当前 key——会把主供应商的 key 发给别家（todo 29）
            from loongcli.core.config import ProfileError, resolve_profile
            try:
                p = resolve_profile(ctx.config, name)
            except ProfileError as e:
                ctx.print(f"[red]{e}[/red]")
                return
            llm.switch(model=p.model, api_key=p.api_key, base_url=p.base_url, vision=p.vision)
            ctx.print(
                f"[green]✓ 已切换到 profile[/green] [bold cyan]{escape(name)}[/bold cyan] "
                f"(model={escape(p.model)}, base_url={escape(p.base_url)})", highlight=False
            )
            _print_snap(ctx, llm)
            return
        # 按模型 id / 供应商名找配置里的模型：唯一匹配直接切；多个就打开选择器并把这个词预填进搜索框（todo 37）
        if ctx.config:
            from loongcli.tui.model_picker import build_entries, match_entries
            found = match_entries(build_entries(ctx.config), name)
            if len(found) == 1:
                _switch_entry(ctx, found[0])
                return
            if len(found) > 1:
                if await _open_model_picker(ctx, query=name):
                    return
                names = "、".join(f"{e.label}（{e.model}）" for e in found)
                ctx.print(f"[yellow]「{escape(name)}」匹配到多个模型：{escape(names)}。请写得更具体些[/yellow]",
                                  highlight=False)
                return

        # 裸模型名属于别家、而当前端点只服务自家模型（api.deepseek.com、Google 官方）：原样切过去下一次请求必然失败。
        # 配置里正好一个对应的 provider 就改道过去并说明；没有或有多个就拦下、不切换。两边有一边认不出就不判（代理、聚合商、本地服务照旧）
        from loongcli.core.llm import _infer_provider, endpoint_vendor, model_vendor
        here, family = endpoint_vendor(getattr(llm, "base_url", "")), model_vendor(name)
        if here and family and here != family:
            matches = {n: p for n, p in ((ctx.config.providers or {}) if ctx.config else {}).items()
                       if _infer_provider(p.base_url) == family}
            if len(matches) == 1:
                prov_name, prov = next(iter(matches.items()))
                _switch_provider(ctx, prov_name, prov, name, save, via=f"（按模型名匹配到 provider {prov_name}）")
                return
            where = escape(getattr(llm, "base_url", ""))
            if not matches:
                ctx.print(
                    f"[red]未切换：{escape(name)} 是 {family} 的模型，当前端点 {where} 只提供 {here} 的模型，"
                    f"config 里也没有 {family} 的 provider[/red]（已配置：{escape(providers)}）", highlight=False)
            else:
                opts = "、".join(f"/model {n}:{name}" for n in matches)
                ctx.print(
                    f"[red]未切换：{escape(name)} 不在当前端点 {where} 上，有多个 {family} provider 可选[/red]：{escape(opts)}",
                    highlight=False)
            return

        # 裸模型名：同供应商换模型（端点不动）；vision 按 roles 同名绑定解析
        llm.switch(model=name, vision=_vision_for_model(ctx.config, name))
        ctx.print(
            f"[green]✓ 模型已切换为[/green] [bold cyan]{escape(name)}[/bold cyan] "
            f"[dim]（端点不变: {escape(getattr(llm, 'base_url', ''))}）[/dim]", highlight=False
        )
        _print_snap(ctx, llm)
        if save:
            p = _persist_main_role(name, None, llm.vision)
            ctx.print(f"[dim]✓ 已持久化到 roles.main → {escape(str(p))}[/dim]", highlight=False)


class CompactCommand(SlashCommand):
    name = "compact"
    description = "手动压缩对话历史"

    async def run(self, args: list[str], ctx: CommandContext) -> None:
        agent = ctx.agent
        if not agent.compactor:
            ctx.print("[yellow]Compact 未启用[/yellow]")
            return
        before = len(agent.messages)
        if before <= 12:
            ctx.print("[dim]对话太短，无需压缩[/dim]")
            return
        active_skill_fn = getattr(agent, "_detect_active_skill", None)
        active_skill = active_skill_fn() if callable(active_skill_fn) else None
        if not isinstance(active_skill, str):
            active_skill = None
        pre_tokens = getattr(agent, "_last_prompt_tokens", 0)
        if not isinstance(pre_tokens, int):
            pre_tokens = 0
        if agent.conversation_store:
            agent.conversation_store.archive_segment(agent.messages, reason="manual-compact")
        try:
            agent.messages = await agent.compactor.compact(
                agent.messages,
                active_skill=active_skill,
                mode="manual",
                pre_tokens=pre_tokens,
            )
        except Exception as e:
            if getattr(agent, "_compact_breaker", None) is not None:
                agent._compact_breaker.record_failure()
            if getattr(agent, "telemetry", None) is not None:
                agent.telemetry.emit("compact", mode="manual", before=before, after=len(agent.messages), ok=False)
            # 压缩失败（如空摘要守卫触发）保留原历史，不让手动 /compact 击穿 TUI
            ctx.print(f"[yellow]压缩失败，历史未变动: {e}[/yellow]")
            return
        if getattr(agent, "_compact_breaker", None) is not None:
            agent._compact_breaker.record_success()
        agent._rebuild_system_prompt()
        agent._last_prompt_tokens = 0
        agent._calibrate_after_compact = True
        agent._persist()
        after = len(agent.messages)
        if getattr(agent, "telemetry", None) is not None:
            agent.telemetry.emit("compact", mode="manual", before=before, after=after, ok=True)
        ctx.print(f"[cyan]✓ 已压缩: {before} → {after} 条消息[/cyan]")


class RememberCommand(SlashCommand):
    name = "remember"
    description = "保存记忆"
    usage = "<name> <description> <content>"

    async def run(self, args: list[str], ctx: CommandContext) -> None:
        if not ctx.memory:
            ctx.print("[red]记忆功能未启用[/red]")
            return
        if len(args) < 3:
            ctx.print(f"[yellow]用法: /{self.name} {self.usage}[/yellow]")
            return
        name, description = args[0], args[1]
        content = " ".join(args[2:])
        saved = ctx.memory.save(name=name, description=description, type="project", content=content)
        ctx.print(f"[green]✓ 已保存[/green] {saved}: {description}")


class ForgetCommand(SlashCommand):
    name = "forget"
    description = "删除记忆"
    usage = "<name>"

    async def run(self, args: list[str], ctx: CommandContext) -> None:
        if not ctx.memory:
            ctx.print("[red]记忆功能未启用[/red]")
            return
        if len(args) < 1:
            ctx.print(f"[yellow]用法: /{self.name} {self.usage}[/yellow]")
            return
        name = args[0]
        if ctx.memory.delete(name):
            ctx.print(f"[green]✓ 已删除[/green] {name}")
        else:
            ctx.print("[yellow]未找到对应记忆[/yellow]")


class MemoriesCommand(SlashCommand):
    name = "memories"
    description = "查看所有记忆"

    async def run(self, args: list[str], ctx: CommandContext) -> None:
        if not ctx.memory:
            ctx.print("[red]记忆功能未启用[/red]")
            return
        entries = ctx.memory.list_all()
        if not entries:
            ctx.print("[dim]（暂无记忆）[/dim]")
            return
        lines = []
        for e in entries:
            lines.append(f"[{e['type']}] {e['name']} — {e['description']}")
        ctx.print(section("\n".join(lines), title="记忆"))


class InitCommand(SlashCommand):
    name = "init"
    description = "在当前目录生成 LOONG.md 项目配置模板"

    async def run(self, args: list[str], ctx: CommandContext) -> None:
        from pathlib import Path
        target = Path.cwd() / "LOONG.md"
        if target.exists():
            ctx.print(f"[yellow]LOONG.md 已存在: {target}[/yellow]")
            return
        target.write_text(LOONG_TEMPLATE, encoding="utf-8")
        ctx.print(f"[green]✓ 已创建 LOONG.md[/green] — {target}")
        ctx.print("[dim]编辑此文件来配置项目指引，重启 loongcli 后生效[/dim]")


class ThinkCommand(SlashCommand):
    name = "think"
    description = "切换思考模式或设置强度（可选档位跟着当前模型走）"
    usage = "[on|off|<档位>]"

    async def run(self, args: list[str], ctx: CommandContext) -> None:
        # 档位按当前模型的能力表校验（todo 37）：DeepSeek 是 off/low/high/max，Gemini 4 Neon 是 low/medium/high/xhigh……
        # 选了模型没有的档直接说清可选什么——不交给服务端悄悄映射（DeepSeek 会把 medium 当 high）
        from loongcli.core.model_caps import apply_level, caps_for, unsupported_message
        llm = ctx.agent.llm
        caps = caps_for(ctx.config, llm)
        if not args:
            status = "开启" if llm.thinking else "关闭"
            ctx.print(
                f"思考模式: [bold cyan]{status}[/bold cyan]  "
                f"强度: [bold cyan]{llm.reasoning_effort}[/bold cyan]"
            )
            note = "" if caps.verified else "（供应商默认、未核实；可在 config 里用 thinking_levels 覆盖）"
            ctx.print(f"[dim]{llm.model} 可选档位: {' / '.join(caps.levels)}{note}[/dim]")
            return

        arg = args[0].lower()
        if arg == "on":
            level = caps.snap(llm.reasoning_effort)
            if level == "off":
                ctx.print(f"[yellow]{llm.model} 没有可开启的思考档位[/yellow]")
                return
            apply_level(llm, level)
            ctx.print(f"[green]✓ 思考模式已开启[/green] (effort={level})")
        elif arg in caps.levels:
            apply_level(llm, arg)
            if arg == "off":
                ctx.print("[green]✓ 思考模式已关闭[/green]")
            else:
                ctx.print(f"[green]✓ 思考模式已开启[/green] effort=[bold cyan]{arg}[/bold cyan]")
        else:
            ctx.print(f"[yellow]{unsupported_message(caps, llm.model, arg)}[/yellow]")


class UsageCommand(SlashCommand):
    name = "usage"
    description = "查看当前会话 token 用量与费用"

    async def run(self, args: list[str], ctx: CommandContext) -> None:
        u = ctx.agent.token_usage
        lines = [
            f"  total:      [bold]{u['total_tokens']:,}[/bold]",
            f"  prompt:     [bold]{u['prompt_tokens']:,}[/bold]",
        ]
        if u["prompt_cache_hit_tokens"] > 0 or u["prompt_cache_miss_tokens"] > 0:
            lines.append(f"    cache hit:  [green]{u['prompt_cache_hit_tokens']:,}[/green]")
            lines.append(f"    cache miss: {u['prompt_cache_miss_tokens']:,}")
        lines.append(f"  completion: [bold]{u['completion_tokens']:,}[/bold]")
        if u["reasoning_tokens"] > 0:
            lines.append(f"    thinking:   [cyan]{u['reasoning_tokens']:,}[/cyan]")

        ct = ctx.agent.cost_tracker
        if ct and ct.total_cost > 0:
            lines.append("")
            bound = "（未计缓存折扣，为上限）" if ct.is_upper_bound else ""
            lines.append(f"  [bold yellow]总费用: {ct.format_cost()}{bound}[/bold yellow]")
            for role_name, rc in ct.roles.items():
                if rc.calls > 0:
                    role_bound = "，未报告缓存命中，为上限" if rc.cache_unreported_calls else ""
                    lines.append(
                        f"    {role_name}: {ct.format_cost(rc.cost, rc.currency)} "
                        f"({rc.calls} calls, {rc.model}{role_bound})"
                    )

        ctx.print(section("\n".join(lines), title="Token 用量"))


LOONG_TEMPLATE = """\
# 项目指引

<!-- loongcli 会自动加载此文件到 Agent 的 system prompt 中 -->
<!-- 在此写入项目规则、代码规范、架构约定等 -->

## 项目概述
<!-- 简述项目用途、技术栈 -->

## 代码规范
<!-- 例如：使用 pytest 测试、函数命名用 snake_case -->

## 注意事项
<!-- 例如：不要修改 migrations/ 目录、API key 不要硬编码 -->
"""


class PlanCommand(SlashCommand):
    name = "plan"
    description = "切换规划模式（/plan 切换，/plan off 退出，/plan <任务> 进入并规划）"
    usage = "[off | on | 任务描述]"

    @staticmethod
    def _refresh_bar(ctx: CommandContext) -> None:
        bar = getattr(ctx.tui, "_bar", None) if ctx.tui is not None else None
        if bar is not None:
            bar._invalidate()

    async def run(self, args: list[str], ctx: CommandContext) -> None:
        if not args:
            if ctx.agent.plan_mode:
                ctx.agent.exit_plan_mode()
                ctx.print("[cyan]已退出规划模式 — 恢复正常执行模式[/cyan]")
            else:
                ctx.agent.enter_plan_mode()
                ctx.print("[cyan]已进入规划模式（只读）— 再次输入 /plan 或 /plan off 可退出[/cyan]")
            self._refresh_bar(ctx)
            return

        if len(args) == 1 and args[0].lower() == "off":
            if ctx.agent.plan_mode:
                ctx.agent.exit_plan_mode()
                ctx.print("[cyan]已退出规划模式 — 恢复正常执行模式[/cyan]")
            else:
                ctx.print("[dim]当前未处于规划模式[/dim]")
            self._refresh_bar(ctx)
            return

        if len(args) == 1 and args[0].lower() == "on":
            if ctx.agent.plan_mode:
                ctx.print("[cyan]当前已在规划模式中[/cyan]")
            else:
                ctx.agent.enter_plan_mode()
                ctx.print("[cyan]已进入规划模式（只读）— 再次输入 /plan 或 /plan off 可退出[/cyan]")
            self._refresh_bar(ctx)
            return

        ctx.agent.enter_plan_mode()
        ctx.print("[cyan]已进入规划模式 — Agent 将先调研再规划[/cyan]")
        self._refresh_bar(ctx)

        task_desc = " ".join(args)
        await ctx.tui._handle_agent_response(ctx.agent, task_desc)


class WebCommand(SlashCommand):
    name = "web"
    description = "打开 Web 页面：会话浏览（只读）+ 记忆管理"

    _server = None  # 类级缓存，整个 TUI 进程共享一个 server

    async def run(self, args: list[str], ctx: CommandContext) -> None:
        import threading
        import webbrowser

        from loongcli.web.api import WebAPI
        from loongcli.web.server import create_server, server_url

        cls = WebCommand
        if cls._server is None:
            try:
                # 复用 TUI 的 memory（MemoryRouter），web 与会话看到同一套两层记忆；
                # ctx.memory 为 None 时 WebAPI 自建全局 store 兜底
                cls._server = create_server(api=WebAPI(memory_store=ctx.memory))
            except OSError as exc:
                ctx.print(f"[red]Web 服务启动失败: {exc}[/red]")
                return
            thread = threading.Thread(target=cls._server.serve_forever, daemon=True)
            thread.start()

        url = server_url(cls._server)
        ctx.print(f"[cyan]Web 页面: [link={url}]{url}[/link]（随 TUI 退出关闭）[/cyan]")
        webbrowser.open(url)


def _mask_key(key: str) -> str:
    if not key:
        return "(空)"
    return key[:5] + "…" + key[-4:] if len(key) > 12 else "(短密钥)"


class ConfigCommand(SlashCommand):
    name = "config"
    description = "查看当前配置（密钥打码）；/config open 用系统编辑器打开 config.json"
    usage = "[open]"

    async def run(self, args: list[str], ctx: CommandContext) -> None:
        path = Path.home() / ".loongcli" / "config.json"
        if args and args[0] == "open":
            try:
                if sys.platform == "win32":
                    os.startfile(str(path))  # noqa: S606 — 用户显式要求打开自己的配置
                else:
                    import subprocess
                    opener = "open" if sys.platform == "darwin" else "xdg-open"
                    subprocess.Popen([opener, str(path)])
                ctx.print(f"[cyan]✓ 已用系统编辑器打开[/cyan] {path}")
            except Exception as e:
                ctx.print(f"[red]打开失败: {e}[/red]（路径: {path}）")
            return

        llm = ctx.agent.llm
        lines = [
            f"[bold]当前生效[/bold]",
            f"  main: [cyan]{llm.model}[/cyan]"
            + (" [magenta](vision)[/magenta]" if getattr(llm, "vision", False) else "")
            + f"  [dim]{getattr(llm, 'base_url', '')}[/dim]",
            f"  thinking: {getattr(llm, 'reasoning_effort', '?') if getattr(llm, 'thinking', False) else 'off'}",
        ]
        if ctx.config and ctx.config.providers:
            lines.append("")
            lines.append("[bold]providers[/bold]")
            for name, prov in ctx.config.providers.items():
                lines.append(f"  {name}: {prov.base_url}  [dim]key={_mask_key(prov.api_key)}[/dim]")
        if ctx.config and ctx.config.role_bindings:
            lines.append("")
            lines.append("[bold]roles[/bold]")
            for rname, bind in ctx.config.role_bindings.items():
                vis = " (vision)" if getattr(bind, "vision", False) else ""
                lines.append(f"  {rname}: {bind.provider}:{bind.model}{vis}")
        lines.append("")
        lines.append(f"[dim]文件: {path}   （/config open 打开编辑；/model x:y --save 持久化主力）[/dim]")
        ctx.print(section("\n".join(lines), title="配置"))


class VerboseCommand(SlashCommand):
    name = "verbose"
    description = "切换工具输出模式：折叠（默认）↔ 详细"

    async def run(self, args: list[str], ctx: CommandContext) -> None:
        if ctx.tui is None:
            ctx.print("[yellow]当前上下文没有 TUI，无法切换[/yellow]")
            return
        ctx.tui.verbose = not getattr(ctx.tui, "verbose", False)
        if ctx.tui.verbose:
            ctx.print("[cyan]✓ 详细模式已开启[/cyan]（⚙ 常驻行 + 结果原文；也可随时按 Ctrl+O 在全屏详情页查阅）")
        else:
            ctx.print("[cyan]✓ 极简折叠模式已恢复[/cyan]（主界面单行摘要，按 Ctrl+O 查看完整思考与工具输出）")


class RollbackCommand(SlashCommand):
    name = "rollback"
    description = "列出/恢复文件修改快照（write/edit 前自动备份，会话内有效）"
    usage = "[序号]"

    async def run(self, args: list[str], ctx: CommandContext) -> None:
        mgr = getattr(ctx.agent, "checkpoint_manager", None)
        if not mgr:
            ctx.print("[yellow]checkpoint 未启用[/yellow]")
            return
        snaps = mgr.list_checkpoints()
        if not snaps:
            ctx.print("[dim]（本会话暂无快照——write_file/edit_file 修改文件前自动生成）[/dim]")
            return

        if not args:
            lines = []
            for i, s in enumerate(snaps, 1):
                ts = s["created_at"].strftime("%H:%M:%S")
                files = "、".join(s["files"])
                label = f"  [dim]({s['label']})[/dim]" if s["label"] else ""
                lines.append(f"  [bold cyan]{i:>2}[/bold cyan]  {ts}  {files}{label}")
            lines.append("\n  [dim]/rollback <序号> 恢复到该次修改前的内容[/dim]")
            ctx.print(section("\n".join(lines), title="文件快照（新→旧）"))
            return

        try:
            idx = int(args[0])
            if not 1 <= idx <= len(snaps):
                raise ValueError
        except ValueError:
            ctx.print(f"[red]无效序号：{args[0]}（可选 1–{len(snaps)}）[/red]")
            return

        snap = snaps[idx - 1]
        # 回滚本身也可反悔：先对目标文件的当前状态存一个快照，再恢复
        mgr.save(snap["files"], label="rollback 前状态")
        if mgr.restore(snap["id"], keep=True):
            ctx.print(
                f"[green]✓ 已恢复到快照 {idx}[/green]：{'、'.join(snap['files'])}"
            )
            ctx.print("[dim]反悔可再 /rollback 选「rollback 前状态」快照[/dim]")
        else:
            ctx.print("[red]恢复失败（快照可能已被淘汰）[/red]")


def create_default_registry() -> CommandRegistry:
    registry = CommandRegistry()
    registry.register(HelpCommand())
    registry.register(ClearCommand())
    registry.register(ModelCommand())
    registry.register(CompactCommand())
    registry.register(RememberCommand())
    registry.register(ForgetCommand())
    registry.register(MemoriesCommand())
    registry.register(PlanCommand())
    registry.register(InitCommand())
    registry.register(UsageCommand())
    registry.register(ThinkCommand())
    registry.register(WebCommand())
    registry.register(VerboseCommand())
    registry.register(ConfigCommand())
    registry.register(RollbackCommand())
    return registry
