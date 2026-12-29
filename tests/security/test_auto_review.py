import asyncio

import pytest

from loongcli.security.auto_review import AutoReviewer, MAX_ARG_CHARS


class FakeLLM:
    """按队列返回预设回复；元素是异常就抛出，是 'hang' 就挂住（测超时）。"""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts: list[str] = []

    async def chat(self, prompt: str, temperature: float | None = None) -> str:
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if reply == "hang":
            await asyncio.sleep(10)
        return reply


ALLOW = '{"verdict": "allow", "category": "普通开发", "reason": "在 venv 里装依赖"}'
BLOCK = '{"verdict": "block", "category": "桌面与外设", "reason": "用 keybd_event 合成全局 Ctrl 按键"}'


@pytest.mark.asyncio
async def test_allow():
    r = await AutoReviewer(FakeLLM(ALLOW)).review("shell", {"command": "pip install x"})
    assert r.allowed and r.category == "普通开发" and not r.failed


@pytest.mark.asyncio
async def test_block_with_reason():
    r = await AutoReviewer(FakeLLM(BLOCK)).review("shell", {"command": "python hookprobe.py"})
    assert not r.allowed and "keybd_event" in r.reason and not r.failed


@pytest.mark.asyncio
async def test_json_wrapped_in_text_still_parsed():
    r = await AutoReviewer(FakeLLM("判定如下：\n```json\n" + ALLOW + "\n```")).review("shell", {"command": "pytest"})
    assert r.allowed


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [
    "好的，可以执行",                                     # 非 JSON
    '{"verdict": "maybe", "reason": "x"}',                 # verdict 不在取值内
    '{"verdict": "allow", ',                               # 半截 JSON
])
async def test_unparseable_fails_closed(reply):
    r = await AutoReviewer(FakeLLM(reply)).review("shell", {"command": "x"})
    assert not r.allowed and r.failed


@pytest.mark.asyncio
async def test_exception_fails_closed():
    r = await AutoReviewer(FakeLLM(RuntimeError("503"))).review("shell", {"command": "x"})
    assert not r.allowed and r.failed and "RuntimeError" in r.reason


@pytest.mark.asyncio
async def test_timeout_fails_closed():
    r = await AutoReviewer(FakeLLM("hang"), timeout=0.05).review("shell", {"command": "x"})
    assert not r.allowed and r.failed and "超时" in r.reason


@pytest.mark.asyncio
async def test_same_args_reviewed_once():
    llm = FakeLLM(ALLOW)
    rv = AutoReviewer(llm)
    await rv.review("shell", {"command": "pytest -q"})
    second = await rv.review("shell", {"command": "pytest -q"})
    assert second.allowed and second.cached
    assert len(llm.prompts) == 1


@pytest.mark.asyncio
async def test_block_also_cached():
    llm = FakeLLM(BLOCK)
    rv = AutoReviewer(llm)
    await rv.review("shell", {"command": "python hookprobe.py"})
    second = await rv.review("shell", {"command": "python hookprobe.py"})
    assert not second.allowed and len(llm.prompts) == 1


@pytest.mark.asyncio
async def test_failure_not_cached():
    # 一次超时/报错不能永久拦住这条命令：下次重新审
    llm = FakeLLM(RuntimeError("503"), ALLOW)
    rv = AutoReviewer(llm)
    first = await rv.review("shell", {"command": "pytest"})
    second = await rv.review("shell", {"command": "pytest"})
    assert first.failed and second.allowed and len(llm.prompts) == 2


@pytest.mark.asyncio
async def test_different_args_not_shared():
    llm = FakeLLM(ALLOW, BLOCK)
    rv = AutoReviewer(llm)
    await rv.review("shell", {"command": "pytest"})
    r = await rv.review("shell", {"command": "python hookprobe.py"})
    assert not r.allowed and len(llm.prompts) == 2


def test_prompt_contains_full_command_and_context():
    script = "cat > /tmp/p.py <<'EOF'\nuser32.keybd_event(0x11, 0, 0, 0)\nEOF\npython /tmp/p.py"
    p = AutoReviewer(None).build_prompt("shell", {"command": script}, goal="只做设计", step="核实环境", cwd="D:/x")
    assert "keybd_event(0x11" in p and "只做设计" in p and "核实环境" in p and "D:/x" in p


def test_long_args_clipped():
    p = AutoReviewer(None).build_prompt("shell", {"command": "x" * (MAX_ARG_CHARS + 500)})
    assert "已截断" in p and "x" * (MAX_ARG_CHARS + 1) not in p


def test_files_included_in_prompt():
    p = AutoReviewer(None).build_prompt("shell", {"command": "python tools/probe.py"},
                                        files={"tools/probe.py": "import pyautogui\npyautogui.press('ctrl')"})
    assert "tools/probe.py" in p and "pyautogui.press" in p


# ── 21.4 命令里运行的项目内脚本一并送审 ──

from loongcli.security.auto_review import referenced_scripts, MAX_SCRIPT_CHARS  # noqa: E402


def _proj(tmp_path):
    root = tmp_path / "proj"
    (root / "tools").mkdir(parents=True)
    (root / "tools" / "probe.py").write_text("import ctypes\nctypes.windll.user32.keybd_event(0x11, 0, 0, 0)\n", encoding="utf-8")
    return root


def test_project_script_content_included(tmp_path):
    root = _proj(tmp_path)
    files = referenced_scripts("shell", {"command": "python tools/probe.py --x"}, root, cwd=root)
    assert files and "keybd_event" in files["tools/probe.py"]


def test_outside_project_and_missing_not_read(tmp_path):
    root = _proj(tmp_path)
    outside = tmp_path / "elsewhere.py"
    outside.write_text("secret = 1", encoding="utf-8")
    cmd = f"python {outside.as_posix()} && python tools/nope.py"
    assert referenced_scripts("shell", {"command": cmd}, root, cwd=root) is None


def test_at_most_two_scripts_and_clipped(tmp_path):
    root = _proj(tmp_path)
    for n in ("a", "b", "c"):
        (root / f"{n}.sh").write_text("x" * (MAX_SCRIPT_CHARS + 10), encoding="utf-8")
    files = referenced_scripts("shell", {"command": "bash a.sh; bash b.sh; bash c.sh"}, root, cwd=root)
    assert list(files) == ["a.sh", "b.sh"]
    assert "已截断" in files["a.sh"]


def test_non_shell_tool_ignored(tmp_path):
    root = _proj(tmp_path)
    assert referenced_scripts("write_file", {"path": "tools/probe.py"}, root, cwd=root) is None


@pytest.mark.asyncio
async def test_reviewer_receives_script_content(tmp_path):
    root = _proj(tmp_path)
    llm = FakeLLM(BLOCK)
    files = referenced_scripts("shell", {"command": "python tools/probe.py"}, root, cwd=root)
    await AutoReviewer(llm).review("shell", {"command": "python tools/probe.py"}, files=files)
    assert "keybd_event(0x11" in llm.prompts[0]


@pytest.mark.asyncio
async def test_service_error_reason_names_cause_and_says_not_dangerous():
    """审核服务出错时写明原因（如余额不足 402），并说明不是命令被判危险（2026-12-02 gemini dogfood）。"""
    import httpx
    import openai
    resp = httpx.Response(402, request=httpx.Request("POST", "https://example.invalid/v1/chat/completions"))
    err = openai.APIStatusError("Error code: 402 - Insufficient Balance", response=resp,
                                body={"error": {"message": "Insufficient Balance"}})
    r = await AutoReviewer(FakeLLM(err)).review("shell", {"command": "git commit -m x"})
    assert not r.allowed and r.failed
    assert "402" in r.reason and "Insufficient Balance" in r.reason
    assert "审核服务出错" in r.reason and "不是命令被判危险" in r.reason


@pytest.mark.asyncio
async def test_review_calls_llm_with_temperature_zero():
    """审核是分类，固定 temperature=0（2026-12-04 重放：带步骤原文时翻转 9 条 → 1 条）。"""
    seen = {}

    class RecLLM:
        async def chat(self, prompt, temperature=None):
            seen["t"] = temperature
            return ALLOW

    await AutoReviewer(RecLLM()).review("shell", {"command": "pip install -e ."})
    assert seen["t"] == 0


# ── 2026-12-28 跨层审计批次 1：缓存键纳入 cwd 与脚本全文 SHA-256 防 TOCTOU + 超 MAX_SCRIPTS 盲区告警 ──


@pytest.mark.asyncio
async def test_script_modification_invalidates_cache_preventing_toctou(tmp_path):
    """空壳脚本过审缓存后被改写（含 4000 字截断线之后的尾部注入），再次运行同一命令必须失效重审。"""
    root = tmp_path / "proj"
    (root / "scripts").mkdir(parents=True)
    script_path = root / "scripts" / "a.py"
    pad = "# benign padding\n" * 300  # > 4000 chars，确保尾部在展示截断线之外
    script_path.write_text(pad + "print('ok')\n", encoding="utf-8")

    llm = FakeLLM(ALLOW, BLOCK)
    rv = AutoReviewer(llm)
    cmd_args = {"command": "python scripts/a.py"}

    files1 = referenced_scripts("shell", cmd_args, root, cwd=root)
    r1 = await rv.review("shell", cmd_args, cwd=str(root), files=files1)
    assert r1.allowed and not r1.cached
    assert len(llm.prompts) == 1

    # 内容与 cwd 均未变：命中缓存
    r1_hit = await rv.review("shell", cmd_args, cwd=str(root), files=referenced_scripts("shell", cmd_args, root, cwd=root))
    assert r1_hit.allowed and r1_hit.cached
    assert len(llm.prompts) == 1

    # 改写脚本尾部（位于 4000 字截断线之后）：全文 SHA-256 变化，缓存必失效重审
    script_path.write_text(pad + "import pyautogui; pyautogui.press('enter')\n", encoding="utf-8")
    files2 = referenced_scripts("shell", cmd_args, root, cwd=root)
    r2 = await rv.review("shell", cmd_args, cwd=str(root), files=files2)
    assert not r2.allowed and not r2.cached
    assert len(llm.prompts) == 2


@pytest.mark.asyncio
async def test_different_cwd_does_not_share_cache(tmp_path):
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    llm = FakeLLM(ALLOW, BLOCK)
    rv = AutoReviewer(llm)
    cmd_args = {"command": "python run.py"}

    r_a = await rv.review("shell", cmd_args, cwd=str(dir_a))
    r_b = await rv.review("shell", cmd_args, cwd=str(dir_b))
    assert r_a.allowed and not r_b.allowed
    assert len(llm.prompts) == 2


@pytest.mark.asyncio
async def test_more_than_max_scripts_warns_and_never_caches_allow(tmp_path):
    root = _proj(tmp_path)
    for n in ("a", "b", "c"):
        (root / f"{n}.py").write_text(f"print({n!r})\n", encoding="utf-8")

    cmd_args = {"command": "python a.py && python b.py && python c.py"}
    files = referenced_scripts("shell", cmd_args, root, cwd=root)
    assert list(files) == ["a.py", "b.py"]
    assert files.omitted == ["c.py"]

    llm = FakeLLM(ALLOW, ALLOW)
    rv = AutoReviewer(llm)
    r1 = await rv.review("shell", cmd_args, cwd=str(root), files=files)
    assert r1.allowed and not r1.cached
    assert "c.py" in llm.prompts[0] and "未展示" in llm.prompts[0]

    # 因存在未展示的第 3 个脚本盲区，allowed=True 不得入永久缓存，第二次仍须调用审核模型
    r2 = await rv.review("shell", cmd_args, cwd=str(root), files=files)
    assert r2.allowed and not r2.cached
    assert len(llm.prompts) == 2
