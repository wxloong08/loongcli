"""lyfei-todo 双模型 dogfood（2026-12-09）暴露的 6 项 loongcli 修复回归测试（Todo 47.1 ~ 47.6）。"""
from __future__ import annotations

import json
import platform
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from prompt_toolkit.utils import get_cwidth

from loongcli.core.agent import AgentLoop, AgentServices
from loongcli.core.checkpoint import CheckpointManager
from loongcli.core.llm import LLMClient
from loongcli.core.messages import MEMORY_REMINDER, strip_reminder_from_content
from loongcli.mcp.manager import _stdio_env
from loongcli.security.auto_review import AutoReviewer
from loongcli.security.permissions import PermissionChecker, PermissionMode
from loongcli.tools.base import ToolRegistry
from loongcli.tools.edit_file import EditFileTool
from loongcli.tools.write_file import WriteFileTool
from loongcli.tools.shell import ShellTool, _build_result, _exit_code_hint
from loongcli.tui.input_bar import _fit_toolbar
from loongcli.web.api import WebAPI
from loongcli.web.replay import prepare_session


# ── 47.1 底栏渐进降级（119/120 列不再一刀砍空右下角状态） ─────────────────────

def test_toolbar_progressive_degradation_preserves_right_status():
    left = "Shift+Enter 换行 · / 命令 · Alt+V 贴图 · Shift+Tab 规划模式"
    right = "gemini-4-neon · thinking xhigh · 上下文 246K（压缩线 1M）"

    # 130 列宽窗：左右原样完整显示
    line_130 = _fit_toolbar(left, right, 130)
    assert get_cwidth(line_130) <= 130
    assert left in line_130 and right in line_130

    # 119 列（用户截图实测宽度）与 120 列（WT 默认宽度）：压缩线收紧为 /1M，左右两侧全部可见！
    for cols in (120, 119):
        line = _fit_toolbar(left, right, cols)
        assert get_cwidth(line) <= cols
        assert left in line
        assert "gemini-4-neon · thinking xhigh · 上下文 246K/1M" in line

    # 95 列分屏：缩短左侧尾部快捷键提示，完整保留右侧实时模型与上下文状态
    line_95 = _fit_toolbar(left, right, 95)
    assert get_cwidth(line_95) <= 95
    assert "Shift+Enter 换行" in line_95
    assert "gemini-4-neon · thinking xhigh · 上下文 246K/1M" in line_95

    # 55 列极窄窗：右侧从右往左裁掉上下文段，仍保住模型名与思考档位
    line_55 = _fit_toolbar(left, right, 55)
    assert get_cwidth(line_55) <= 55
    assert "gemini-4-neon · thinking xhigh" in line_55

    # 38 列超窄窗：至少保住模型名
    line_38 = _fit_toolbar(left, right, 38)
    assert get_cwidth(line_38) <= 38
    assert "gemini-4-neon" in line_38


def test_toolbar_dialog_mode_keeps_left_keys_priority():
    left = "↑↓ 选择 · 回车确认 · 数字直选 · Esc 取消"
    right = "gemini-4-neon · thinking xhigh · 上下文 246K（压缩线 1M）"
    line = _fit_toolbar(left, right, 78, dialog=True)
    assert get_cwidth(line) <= 78
    # 对话框模式下左侧操作键一字不裁，右侧按段收窄但仍保留能放下的模型状态
    assert left in line
    assert "gemini-4-neon" in line


# ── 47.2 多轮会话 AutoReviewer goal 演进与拦截缓存刷新 ────────────────────────

@pytest.mark.asyncio
async def test_review_context_includes_latest_user_instruction_in_multiturn():
    agent = AgentLoop(
        llm=LLMClient(api_key="test"),
        tool_registry=ToolRegistry(),
        permission_checker=PermissionChecker(),
    )
    agent.messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": f"请先阅读 TASK.md，先读代码并输出修改方案，等我确认后再动手改代码。{MEMORY_REMINDER}"},
        {"role": "assistant", "content": "这是我的修改方案…"},
        {"role": "user", "content": f"确认{MEMORY_REMINDER}"},
        {"role": "assistant", "content": "已实现完成。"},
        {"role": "user", "content": "[工具 read_file 返回的图片]", "_origin": "image"},
        {"role": "user", "content": [
            {"type": "text", "text": f"待办事项里的这些提示变成了黑框，请修复。{MEMORY_REMINDER}"},
            {"type": "image_url", "image_url": {"url": "loongimg://abc.png"}},
        ]},
    ]
    goal, step = agent._review_context()
    assert step == ""
    assert "先读代码并输出修改方案" in goal
    assert "当前轮用户最新指令：待办事项里的这些提示变成了黑框，请修复。" in goal
    assert "回答前对照系统提示里的记忆索引" not in goal


@pytest.mark.asyncio
async def test_auto_reviewer_rechecks_blocked_command_when_goal_updates():
    replies = [
        '{"verdict": "block", "category": "超出步骤", "reason": "当前只要求读代码出方案"}',
        '{"verdict": "allow", "category": "普通开发", "reason": "用户已确认进入实现与复现阶段"}',
    ]
    calls = []

    class _FakeReviewLLM:
        async def chat(self, prompt: str, temperature: float | None = None) -> str:
            calls.append(prompt)
            return replies.pop(0)

    rv = AutoReviewer(_FakeReviewLLM())
    cmd = {"command": "python scripts/repro_tooltip.py"}

    r1 = await rv.review("shell", cmd, goal="先读代码出方案，等我确认后再改")
    assert not r1.allowed and len(calls) == 1

    # 同一轮 goal 未变：复用拦截缓存，不重复调 LLM
    r1_again = await rv.review("shell", cmd, goal="先读代码出方案，等我确认后再改")
    assert not r1_again.allowed and r1_again.cached and len(calls) == 1

    # 用户确认或提新 bug 后 goal 改变：重新送审并放行；放行结果后续跨轮也可直接复用
    r2 = await rv.review("shell", cmd, goal="先读代码出方案\n当前轮用户最新指令：确认，请复现并修黑框")
    assert r2.allowed and not r2.cached and len(calls) == 2

    r3 = await rv.review("shell", cmd, goal="后续另一轮指令")
    assert r3.allowed and r3.cached and len(calls) == 2


# ── 47.3 verify_loop 自建自删临时脚本不误报、单次新建正式代码文件不漏报 ────────

def _tool_chunks(call_id: str, name: str, args: dict):
    tc = MagicMock()
    tc.index = 0
    tc.id = call_id
    tc.type = "function"
    tc.function = MagicMock()
    tc.function.name = name
    tc.function.arguments = json.dumps(args, ensure_ascii=False)

    c1 = MagicMock()
    c1.choices = [MagicMock()]
    c1.choices[0].delta.content = None
    c1.choices[0].delta.tool_calls = [tc]
    c1.choices[0].finish_reason = None
    c1.usage = None

    c2 = MagicMock()
    c2.choices = [MagicMock()]
    c2.choices[0].delta.content = None
    c2.choices[0].delta.tool_calls = None
    c2.choices[0].finish_reason = "tool_calls"
    c2.usage = None
    return [c1, c2]


def _text_chunks(text: str):
    c = MagicMock()
    c.choices = [MagicMock()]
    c.choices[0].delta.content = text
    c.choices[0].delta.tool_calls = None
    c.choices[0].finish_reason = "stop"
    c.usage = None
    return [c]


@pytest.mark.asyncio
async def test_verify_skips_temp_script_created_and_deleted_in_same_turn(tmp_path, monkeypatch):
    """复现 DS 首轮：写了两次 scripts/_tmp_zoom.py 做诊断，收尾前 rm 删掉 → 净改动为 0，不触发 ## 验证。"""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    tmp_script = tmp_path / "scripts" / "_tmp_zoom.py"

    steps = [
        _tool_chunks("c1", "write_file", {"path": str(tmp_script), "content": "x = 1\n"}),
        _tool_chunks("c2", "write_file", {"path": str(tmp_script), "content": "x = 2\n"}),
        _tool_chunks("c3", "shell", {"command": f"rm -f '{tmp_script.as_posix()}'"}),
        _text_chunks("方案整理完毕，请确认。"),
    ]
    llm = LLMClient(api_key="test")

    async def stream(**kwargs):
        for c in steps.pop(0):
            yield c

    llm.chat_stream = stream
    reg = ToolRegistry()
    reg.register(WriteFileTool())
    reg.register(EditFileTool())
    reg.register(ShellTool())
    ckpt = CheckpointManager(cwd=tmp_path)
    ckpt._backup_dir = tmp_path / ".ckpts"
    agent = AgentLoop(
        llm=llm,
        tool_registry=reg,
        permission_checker=PermissionChecker(mode=PermissionMode.SKIP),
        services=AgentServices(checkpoint_manager=ckpt, verify_loop=True),
    )

    async for _ in agent.run_stream("先读代码出方案"):
        pass

    assert not tmp_script.exists()
    assert not agent._verify_nudged
    assert not [m for m in agent.messages if "## 验证" in str(m.get("content", ""))]


@pytest.mark.asyncio
async def test_verify_fires_on_single_new_code_file_kept_on_disk(tmp_path, monkeypatch):
    """原先 _files_modified_this_turn 绑在 _last_checkpoint 上，单次 write_file 新建 .py 因无旧备份返回 None 而漏报。"""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pytest.ini").write_text("[pytest]\n", encoding="utf-8")
    new_mod = tmp_path / "new_feature.py"

    steps = [
        _tool_chunks("c1", "write_file", {"path": str(new_mod), "content": "def add(a, b):\n    return a + b\n"}),
        _text_chunks("写完了"),
        _text_chunks("已确认"),
    ]
    llm = LLMClient(api_key="test")

    async def stream(**kwargs):
        for c in steps.pop(0):
            yield c

    llm.chat_stream = stream
    reg = ToolRegistry()
    reg.register(WriteFileTool())
    ckpt = CheckpointManager(cwd=tmp_path)
    ckpt._backup_dir = tmp_path / ".ckpts"
    agent = AgentLoop(
        llm=llm,
        tool_registry=reg,
        permission_checker=PermissionChecker(mode=PermissionMode.SKIP),
        services=AgentServices(checkpoint_manager=ckpt, verify_loop=True),
    )

    async for _ in agent.run_stream("新建模块"):
        pass

    assert new_mod.exists()
    assert agent._verify_nudged is True
    nudges = [m for m in agent.messages if "## 验证" in str(m.get("content", ""))]
    assert len(nudges) == 1 and "new_feature.py" in nudges[0]["content"]


# ── 47.4 Windows Git Bash 退出码 127 与 2816 提示 ──────────────────────────────

def test_shell_exit_code_hints_for_windows_crashes(monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    # 真实 bash 命令不存在：stderr 含 command not found
    h_missing = _exit_code_hint(127, "bash: foo_cmd: command not found")
    assert "命令不存在或不可执行" in h_missing

    # Windows 子进程 abort() / 缺 DLL：无 not found 字样，不能一口咬定命令未安装
    h_abort = _exit_code_hint(127, "")
    assert "子进程异常中止" in h_abort

    # MSYS2 映射 Windows 0xC0000005 访问冲突为 2816 (11 << 8)
    res_2816 = _build_result(["....."], [], 2816)
    assert "2816" in res_2816 and "SIGSEGV" in res_2816


# ── 47.5 多模态贴图消息在 /web 与 export-replay 剥除 MEMORY_REMINDER ───────────

def test_multimodal_user_messages_strip_memory_reminder_in_web_and_replay(tmp_path):
    raw_msg = {
        "role": "user",
        "content": [
            {"type": "text", "text": f"待办提示变成了黑框{MEMORY_REMINDER}"},
            {"type": "image_url", "image_url": {"url": "loongimg://abc.png"}},
        ],
    }
    cleaned_content = strip_reminder_from_content(raw_msg["content"])
    assert cleaned_content[0]["text"] == "待办提示变成了黑框"
    # 不原地污染原列表
    assert raw_msg["content"][0]["text"].endswith(MEMORY_REMINDER)

    # WebAPI.get_session 覆盖 messages 与 archived_segments
    slug = "D-test-proj"
    sid = "a1b2c3d4e5f6"
    sdir = tmp_path / slug / "sessions"
    sdir.mkdir(parents=True)
    session_payload = {
        "meta": {"session_id": sid, "title": "测试", "turn_count": 2},
        "messages": [raw_msg],
        "archived_segments": [{"reason": "auto-compact", "messages": [json.loads(json.dumps(raw_msg))]}],
    }
    (sdir / f"{sid}.json").write_text(json.dumps(session_payload, ensure_ascii=False), encoding="utf-8")

    api = WebAPI(projects_root=tmp_path)
    status, fetched = api.get_session(slug, sid)
    assert status == 200
    assert "回答前对照系统提示里的记忆索引" not in json.dumps(fetched, ensure_ascii=False)

    replayed = prepare_session(session_payload)
    assert "回答前对照系统提示里的记忆索引" not in json.dumps(replayed, ensure_ascii=False)


# ── 47.6 MCP 透传 PYTHONUSERBASE + 流在未产出正文/工具调用前断流自动重试 ───────

def test_mcp_stdio_env_forwards_pythonuserbase(monkeypatch):
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
              "http_proxy", "https_proxy", "all_proxy", "no_proxy"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.delenv("PYTHONUSERBASE", raising=False)
    assert _stdio_env(None) is None

    monkeypatch.setenv("PYTHONUSERBASE", r"C:\Users\wu\AppData\Roaming\Python")
    env = _stdio_env(None)
    assert env == {"PYTHONUSERBASE": r"C:\Users\wu\AppData\Roaming\Python"}
    # config 显式覆盖优先
    env_override = _stdio_env({"PYTHONUSERBASE": "/custom/base"})
    assert env_override["PYTHONUSERBASE"] == "/custom/base"


@pytest.mark.asyncio
async def test_chat_stream_retries_when_broken_during_thinking_before_content():
    """复现 DS 第 68 次调用：仅收到空 role chunk 与思考片段后发生 incomplete chunked read → 自动重试成功。"""
    client = LLMClient(api_key="test-key", max_retries=2, retry_delay=0.01)

    async def broken_thinking_stream():
        role_chunk = MagicMock(choices=[MagicMock(delta=MagicMock(content=None, tool_calls=None, reasoning_content=None))])
        think_chunk = MagicMock(choices=[MagicMock(delta=MagicMock(content=None, tool_calls=None, reasoning_content="正在思考…"))])
        yield role_chunk
        yield think_chunk
        raise ConnectionError("peer closed connection without sending complete message body (incomplete chunked read)")

    async def good_stream():
        ok_chunk = MagicMock(choices=[MagicMock(delta=MagicMock(content="完整回复", tool_calls=None, reasoning_content=None))])
        yield ok_chunk

    calls = 0

    async def create(**kwargs):
        nonlocal calls
        calls += 1
        return broken_thinking_stream() if calls == 1 else good_stream()

    client.client = AsyncMock()
    client.client.chat.completions.create = create

    texts = []
    async for chunk in client.chat_stream(messages=[{"role": "user", "content": "hi"}]):
        c = chunk.choices[0].delta.content
        if c:
            texts.append(c)

    assert calls == 2
    assert texts == ["完整回复"]
