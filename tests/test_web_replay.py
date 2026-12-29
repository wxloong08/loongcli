"""loongcli export-replay：敏感串扫描、导出内容、确认流程（todo 43）。"""
from __future__ import annotations

import io
import json
import re

import pytest

from loongcli.core.messages import MEMORY_REMINDER
from loongcli.web import replay


def _session(*messages, title="演示会话"):
    return {"meta": {"session_id": "abcdef123456", "title": title,
                     "created_at": "2026-12-07T01:02:03+00:00", "updated_at": "2026-12-07T02:00:00+00:00",
                     "turn_count": 1},
            "messages": list(messages)}


def _kinds(data):
    return {(f.kind, f.text) for f in replay.scan_sensitive(data)}


# ── 扫描 ───────────────────────────────────────────────

@pytest.mark.parametrize("text,kind,shown", [
    (r"打开 D:\HKUDS\loongcli\main.py 看看", "路径", r"D:\HKUDS\loongcli\main.py"),
    ("配置在 /home/alice/.config/x 里", "路径", "/home/alice/.config/x"),
    ("看 ~/.ssh/config", "路径", "~/.ssh/config"),
    ("服务器 64.49.28.77 上", "IP", "64.49.28.77"),
    ("Tailscale 地址 100.74.237.59。", "IP", "100.74.237.59"),
    ("发到 someone@example.com", "邮箱", "someone@example.com"),
    ("电话 13812345678", "手机号", "13812345678"),
    ("-----BEGIN OPENSSH PRIVATE KEY-----", "私钥", "-----BEGIN OPENSSH PRIVATE KEY-----"),
])
def test_scan_detects_plain_kinds(text, kind, shown):
    assert (kind, shown) in _kinds(_session({"role": "user", "content": text}))


@pytest.mark.parametrize("text,shown", [
    # 2026-12-07 真实会话试跑时的三种噪音：中文接在路径后面、Markdown 反引号、目录末尾的分隔符
    (r"在 C:\Users\wu\.claude\projects，在这里找看看。", r"C:\Users\wu\.claude\projects"),
    (r"读 `D:\skills\jobhunter\tracker.py` 再说", r"D:\skills\jobhunter\tracker.py"),
    ("目录 C:/Users/wu/.loongcli/projects/ 下", "C:/Users/wu/.loongcli/projects"),
    (r"报告 D:\out\尊嘉资产_专家_2026-07-17.md 写好了", r"D:\out\尊嘉资产_专家_2026-07-17.md"),   # 文件名里的中文要留着
])
def test_scan_path_boundaries(text, shown):
    paths = {f.text for f in replay.scan_sensitive(_session({"role": "user", "content": text})) if f.kind == "路径"}
    assert paths == {shown}


@pytest.mark.parametrize("secret", [
    "sk-abcdefghijklmnop1234",
    "ghp_" + "a" * 30,
    "AKIA" + "ABCDEFGHIJKLMNOP",
    "AIza" + "b" * 35,
    "Bearer " + "c" * 30,
    "api_key=" + "d" * 12,
    'password: "' + "e" * 10 + '"',
])
def test_scan_detects_and_masks_secrets(secret):
    findings = replay.scan_sensitive(_session({"role": "user", "content": f"x {secret} y"}))
    keys = [f for f in findings if f.kind == "密钥"]
    assert keys, secret
    assert all("…（" in f.text for f in keys)                # 报告里只露前 4 个字符
    assert all(secret[6:] not in f.text for f in keys)


@pytest.mark.parametrize("text", [
    "服务监听 127.0.0.1:8765",
    "绑定 0.0.0.0",
    "https://example.org/docs",            # URL 里的 s:/ 不算 Windows 路径
    "版本 3.11 发布，时间戳 1796558032123",  # 13 位毫秒时间戳不算手机号
    r"正则 flags:\-x 里的转义",              # 「s:\-」不是盘符路径（真实会话里的误报）
    # 工具参数里 JSON 转义的 Python 代码（2026-12-09 演示会话里的 3 处误报）
    r'{"content": "try:\n    x()\nexcept OSError as e:\n    pass\nwith open(p) as f:\n    f.read()"}',
    r'{"command": "python -c \"for ch in s:\n    tot += 1\""}',
])
def test_scan_ignores_benign(text):
    assert replay.scan_sensitive(_session({"role": "user", "content": text})) == []


def test_scan_reports_location_and_dedups():
    data = _session(
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "t1", "function": {"name": "shell", "arguments": json.dumps({"command": "ping 64.49.28.77"})}}]},
        {"role": "tool", "tool_call_id": "t1", "content": "PING 64.49.28.77 ok"},
    )
    findings = replay.scan_sensitive(data)
    assert len(findings) == 1                                   # 同一个 IP 只报一次
    assert findings[0].where == "messages[0] 调用 shell 的参数"   # 记第一次出现的位置


def test_scan_covers_title_archived_and_compact():
    data = _session(title="修 64.49.28.77 的问题")
    data["archived_segments"] = [{"messages": [{"role": "user", "content": "a@b.io"}]}]
    data["compact_messages"] = [{"role": "user", "content": "~/.secret/x"}]
    assert {f.kind for f in replay.scan_sensitive(data)} == {"IP", "邮箱", "路径"}


# ── 导出前处理 ───────────────────────────────────────────

def test_prepare_drops_system_and_reminder():
    data = _session({"role": "system", "content": "LOONG.md 全文 + 记忆索引"},
                    {"role": "user", "content": "帮我修 bug" + MEMORY_REMINDER})
    out = replay.prepare_session(data)
    assert [m["role"] for m in out["messages"]] == ["user"]
    assert out["messages"][0]["content"] == "帮我修 bug"
    assert data["messages"][0]["role"] == "system"              # 原数据不动
    kept = replay.prepare_session(data, include_system=True)
    assert kept["messages"][0]["role"] == "system"


# ── 写出 ─────────────────────────────────────────────────

def test_write_replay_is_self_contained(tmp_path):
    files = replay.write_replay(_session({"role": "user", "content": "你好"}), tmp_path, "demo-repo")
    assert {f.name for f in files} == {"index.html", "replay-data.js", "app.js", "style.css", "marked.min.js"}
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "/static/" not in html                                # 相对路径，file:// 能找到
    assert html.index("replay-data.js") < html.index("app.js")   # 数据先于 app.js 载入
    for f in files:                                              # 不引用任何外部资源
        text = f.read_text(encoding="utf-8")
        assert not re.search(r"""(?:src|href)=["']https?://|@import|url\(\s*["']?https?:""", text), f.name
    js = (tmp_path / "replay-data.js").read_text(encoding="utf-8")
    payload = json.loads(js.removeprefix("window.LOONG_REPLAY = ").rstrip().rstrip(";"))
    assert payload["label"] == "demo-repo" and payload["session"]["messages"][0]["content"] == "你好"


# ── 命令入口 ──────────────────────────────────────────────

@pytest.fixture
def session_file(tmp_path):
    def make(*messages):
        d = tmp_path / "projects" / "X-demo-repo" / "sessions"
        d.mkdir(parents=True, exist_ok=True)
        f = d / "abcdef123456.json"
        f.write_text(json.dumps(_session(*messages), ensure_ascii=False), encoding="utf-8")
        return f
    return make


class _Stdin(io.StringIO):
    def __init__(self, text="", tty=False):
        super().__init__(text)
        self._tty = tty

    def isatty(self):
        return self._tty


def test_cli_clean_session_exports(session_file, tmp_path):
    out = io.StringIO()
    code = replay.run_export_replay([str(session_file({"role": "user", "content": "你好"})), "-o", str(tmp_path / "o")],
                                    stdin=_Stdin(), out=out)
    assert code == 0 and (tmp_path / "o" / "index.html").exists()
    assert "没有发现疑似敏感内容" in out.getvalue()


def test_cli_findings_abort_when_noninteractive(session_file, tmp_path):
    out = io.StringIO()
    f = session_file({"role": "user", "content": "连 64.49.28.77"})
    code = replay.run_export_replay([str(f), "-o", str(tmp_path / "o")], stdin=_Stdin(), out=out)
    assert code == 2 and not (tmp_path / "o").exists()
    assert "64.49.28.77" in out.getvalue() and "--yes" in out.getvalue()


def test_cli_findings_with_yes_exports(session_file, tmp_path):
    f = session_file({"role": "user", "content": "连 64.49.28.77"})
    code = replay.run_export_replay([str(f), "-o", str(tmp_path / "o"), "--yes"], stdin=_Stdin(), out=io.StringIO())
    assert code == 0 and (tmp_path / "o" / "replay-data.js").exists()


@pytest.mark.parametrize("answer,code", [("yes\n", 0), ("y\n", 2), ("\n", 2)])
def test_cli_interactive_confirmation(session_file, tmp_path, answer, code):
    f = session_file({"role": "user", "content": "连 64.49.28.77"})
    rc = replay.run_export_replay([str(f), "-o", str(tmp_path / "o")], stdin=_Stdin(answer, tty=True), out=io.StringIO())
    assert rc == code
    assert (tmp_path / "o" / "index.html").exists() == (code == 0)


def test_cli_refuses_nonempty_out_dir(session_file, tmp_path):
    (tmp_path / "o").mkdir()
    (tmp_path / "o" / "keep.txt").write_text("x")
    f = session_file({"role": "user", "content": "你好"})
    assert replay.run_export_replay([str(f), "-o", str(tmp_path / "o")], stdin=_Stdin(), out=io.StringIO()) == 1
    assert replay.run_export_replay([str(f), "-o", str(tmp_path / "o"), "--force"], stdin=_Stdin(), out=io.StringIO()) == 0
    assert (tmp_path / "o" / "keep.txt").exists()


def test_cli_unknown_session(tmp_path, monkeypatch):
    monkeypatch.setattr("loongcli.memory.conversation._projects_root", lambda: tmp_path / "projects")
    out = io.StringIO()
    assert replay.run_export_replay(["ffffffffffff", "-o", str(tmp_path / "o")], stdin=_Stdin(), out=out) == 1
    assert "找不到会话" in out.getvalue()


def test_label_is_basename_not_slug(session_file):
    label, _ = replay.find_session(str(session_file({"role": "user", "content": "x"})))
    assert label == "repo"            # 路径还原不出来时取 slug 最后一段，绝不把整条 slug（X-demo-repo）放到页面上


# ── 页首说明（--note / --note-file） ─────────────────────────

def _payload(out_dir):
    js = (out_dir / "replay-data.js").read_text(encoding="utf-8")
    return json.loads(js.removeprefix("window.LOONG_REPLAY = ").rstrip().rstrip(";"))


def test_note_is_embedded(session_file, tmp_path):
    f = session_file({"role": "user", "content": "你好"})
    code = replay.run_export_replay([str(f), "-o", str(tmp_path / "o"), "--note", "演示条件：压缩线调到 1.7 万"],
                                    stdin=_Stdin(), out=io.StringIO())
    assert code == 0
    assert _payload(tmp_path / "o")["session"]["replay_note"] == "演示条件：压缩线调到 1.7 万"


def test_note_file_multiline(session_file, tmp_path):
    note = tmp_path / "note.md"
    note.write_text("**规划模式**\n\n- 第一条\n- 第二条\n", encoding="utf-8")
    f = session_file({"role": "user", "content": "你好"})
    assert replay.run_export_replay([str(f), "-o", str(tmp_path / "o"), "--note-file", str(note)],
                                    stdin=_Stdin(), out=io.StringIO()) == 0
    assert _payload(tmp_path / "o")["session"]["replay_note"] == "**规划模式**\n\n- 第一条\n- 第二条"


def test_note_is_scanned_too(session_file, tmp_path):
    """说明也会公开：写进说明里的敏感串同样要拦。"""
    f = session_file({"role": "user", "content": "你好"})
    out = io.StringIO()
    code = replay.run_export_replay([str(f), "-o", str(tmp_path / "o"), "--note", "服务器在 64.49.28.77"],
                                    stdin=_Stdin(), out=out)
    assert code == 2 and "页首说明" in out.getvalue()


def test_note_and_note_file_are_exclusive(session_file, tmp_path):
    f = session_file({"role": "user", "content": "你好"})
    with pytest.raises(SystemExit):
        replay.run_export_replay([str(f), "-o", str(tmp_path / "o"), "--note", "a", "--note-file", "b.md"],
                                 stdin=_Stdin(), out=io.StringIO())


def test_missing_note_file_is_an_error(session_file, tmp_path):
    f = session_file({"role": "user", "content": "你好"})
    out = io.StringIO()
    assert replay.run_export_replay([str(f), "-o", str(tmp_path / "o"), "--note-file", str(tmp_path / "nope.md")],
                                    stdin=_Stdin(), out=out) == 1
    assert not (tmp_path / "o").exists()


def test_no_note_means_no_key(session_file, tmp_path):
    f = session_file({"role": "user", "content": "你好"})
    replay.run_export_replay([str(f), "-o", str(tmp_path / "o")], stdin=_Stdin(), out=io.StringIO())
    assert "replay_note" not in _payload(tmp_path / "o")["session"]


# ── 页面标题（--title / 截断补省略号） ─────────────────────────

def _titled(title, first):
    return {"meta": {"title": title}, "messages": [{"role": "user", "content": first}]}


def test_display_title_untruncated_is_unchanged():
    assert replay.display_title(_titled("修一个测试", "修一个测试")) == "修一个测试"


def test_display_title_backs_off_to_a_break_and_adds_ellipsis():
    first = "给 mdtable 的命令行加一个 --json 选项：format 输出解析后的表格（header、align、rows），stats 输出统计"
    title = first[:60]
    got = replay.display_title(_titled(title, first))
    assert got.endswith("…") and not got.endswith("、…")
    assert first.startswith(got[:-1]) and len(got) <= 61
    assert got[:-1].endswith("align")            # 退到「、」处，不停在半个词「row」上


def test_display_title_without_nearby_break_just_adds_ellipsis():
    first = "a" * 80
    assert replay.display_title(_titled("a" * 60, first)) == "a" * 60 + "…"


def test_display_title_uses_first_message_from_archived_segment():
    data = {"meta": {"title": "x" * 60}, "archived_segments": [{"messages": [{"role": "user", "content": "x" * 90}]}],
            "messages": [{"role": "user", "content": "[compact-boundary] …"}]}
    assert replay.display_title(data).endswith("…")


def test_cli_title_flag_overrides(session_file, tmp_path):
    f = session_file({"role": "user", "content": "你好"})
    replay.run_export_replay([str(f), "-o", str(tmp_path / "o"), "--title", "规划模式：加 --json"],
                             stdin=_Stdin(), out=io.StringIO())
    assert _payload(tmp_path / "o")["session"]["meta"]["title"] == "规划模式：加 --json"


def test_cli_title_is_scanned(session_file, tmp_path):
    f = session_file({"role": "user", "content": "你好"})
    out = io.StringIO()
    assert replay.run_export_replay([str(f), "-o", str(tmp_path / "o"), "--title", "连 64.49.28.77"],
                                    stdin=_Stdin(), out=out) == 2
    assert "标题" in out.getvalue()


def test_app_js_tool_badge_reports_exit_plan_mode_errors():
    """#24：exit_plan_mode 返回错误时徽章必须标「出错」，而非无条件标「计划审批」。"""
    import shutil
    import subprocess
    from pathlib import Path
    from loongcli.core.subproc import isolated_console_kwargs

    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    app_js = Path(replay.__file__).resolve().parent / "static" / "app.js"
    script = (
        "const fs = require('fs');"
        f"const src = fs.readFileSync({json.dumps(str(app_js))}, 'utf8');"
        "const m = src.match(/const BLOCK_REASONS = [\\s\\S]*?\\nfunction toolBadge[\\s\\S]*?\\n\\}/);"
        "eval(m[0]);"
        "console.log(JSON.stringify({"
        "  err: toolBadge('exit_plan_mode', '错误：当前不在规划模式中。', true),"
        "  exec_err: toolBadge('write_file', '⚠ 工具执行失败: disk full', true),"
        "  warn: toolBadge('exit_plan_mode', '⚠ 操作被禁止', true),"
        "  cancel_plan: toolBadge('exit_plan_mode', '⚠ 用户取消了计划（草稿已标记为 abandoned），已退出规划模式。', true),"
        "  url_fail: toolBadge('searxng__url_read', 'Failed to read URL: timeout', true),"
        "  shell_benign_fail_word: toolBadge('shell', 'Failed to hit optional cache, fallback ok', true),"
        "  ok: toolBadge('exit_plan_mode', '计划已批准。', true),"
        "  pending: toolBadge('exit_plan_mode', '', false),"
        "}));"
    )
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True, **isolated_console_kwargs())
    res = json.loads(proc.stdout)
    assert res["err"] == ["error", "出错"]
    assert res["exec_err"] == ["error", "出错"]
    assert res["warn"] == ["warn", "被拦下"]
    assert res["cancel_plan"] == ["warn", "提示"]
    assert res["url_fail"] == ["error", "出错"]
    assert res["shell_benign_fail_word"] is None
    assert res["ok"] == ["approve", "计划审批"]
    assert res["pending"] == ["approve", "计划审批"]


def test_scan_sensitive_and_prepare_session_cover_reasoning():
    """第 4 项：_reasoning 随离线回放保留，且导出前敏感串扫描必须覆盖思考过程。"""
    data = {
        "meta": {"session_id": "abc", "title": "排查"},
        "messages": [
            {"role": "user", "content": "查一下"},
            {"role": "assistant", "content": "已完成", "_reasoning": "我先检查跳板 64.49.28.77 上的日志"},
        ],
        "archived_segments": [{
            "archived_at": "2026-12-26T00:00:00Z",
            "reason": "auto-compact",
            "message_count": 1,
            "messages": [
                {"role": "assistant", "content": None, "_reasoning": "读取 C:\\Users\\wu\\secret.txt"},
            ],
        }],
    }
    prepared = replay.prepare_session(data)
    assert prepared["messages"][1]["_reasoning"] == "我先检查跳板 64.49.28.77 上的日志"
    assert prepared["archived_segments"][0]["messages"][0]["_reasoning"] == "读取 C:\\Users\\wu\\secret.txt"

    findings = replay.scan_sensitive(prepared)
    assert any(f.kind == "IP" and f.text == "64.49.28.77" and "思考过程" in f.where for f in findings)
    assert any(f.kind == "路径" and "思考过程" in f.where for f in findings)


def test_app_js_reasoning_details_and_delegate_interrupt_badges():
    """第 4 & 7 项：app.js 渲染默认折叠的思考过程块，并对中断占位及 delegate/batch_delegate 失败超时标出一致徽章。"""
    import shutil
    import subprocess
    from pathlib import Path
    from loongcli.core.subproc import isolated_console_kwargs

    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    app_js = Path(replay.__file__).resolve().parent / "static" / "app.js"
    script = (
        "const fs = require('fs');"
        f"const src = fs.readFileSync({json.dumps(str(app_js))}, 'utf8');"
        "const escM = src.match(/function esc\\(s\\)[\\s\\S]*?\\n\\}/);"
        "const badgeM = src.match(/const BLOCK_REASONS = [\\s\\S]*?\\nfunction renderReasoningBlock[\\s\\S]*?\\n\\}/);"
        "eval(escM[0] + '\\n' + badgeM[0]);"
        "console.log(JSON.stringify({"
        "  abort: toolBadge('shell', '[用户中断，该调用未执行完成]', true),"
        "  crash: toolBadge('shell', '[上次会话异常中断，该工具调用未完成]', true),"
        "  del_fail: toolBadge('delegate', '{\"status\": \"failed\", \"task_id\": \"t1\", \"result\": \"err\"}', true),"
        "  del_to: toolBadge('delegate', '{\"status\": \"timeout\", \"task_id\": \"t1\", \"message\": \"timeout\"}', true),"
        "  del_ok: toolBadge('delegate', '{\"status\": \"completed\", \"task_id\": \"t1\", \"result\": \"ok\"}', true),"
        "  batch_fail: toolBadge('batch_delegate', '{\"completed\": 0, \"timed_out\": 0, \"failed\": 2}', true),"
        "  batch_to: toolBadge('batch_delegate', '{\"completed\": 0, \"timed_out\": 2, \"failed\": 0}', true),"
        "  batch_partial: toolBadge('batch_delegate', '{\"completed\": 1, \"timed_out\": 0, \"failed\": 1}', true),"
        "  reasoning_html: renderReasoningBlock('先看报错<script>alert(1)</script>再定位根因'),"
        "}));"
    )
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True, **isolated_console_kwargs())
    res = json.loads(proc.stdout)
    assert res["abort"] == ["warn", "已中断"]
    assert res["crash"] == ["warn", "已中断"]
    assert res["del_fail"] == ["error", "失败"]
    assert res["del_to"] == ["error", "已超时"]
    assert res["del_ok"] is None
    assert res["batch_fail"] == ["error", "失败"]
    assert res["batch_to"] == ["error", "已超时"]
    assert res["batch_partial"] is None
    html = res["reasoning_html"]
    assert '<details class="tool-block reasoning-block">' in html
    assert " open" not in html.split(">", 1)[0]
    assert "思考过程（" in html and "字）" in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html


def test_prepare_session_redacts_multimodal_images_and_scan_detects_raw_images(session_file, tmp_path):
    """2026-12-28 批次 3 第 12 项：prepare_session 默认把 user/tool 多模态消息里的 image_url 脱敏为 [图片已省略]，
    防 loongimg:// 死链与截图 base64 外泄；未经脱敏的数据直调 scan_sensitive 可检出图片块，CLI 导出提示脱敏数量。"""
    raw_msgs = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "看这张报错截图"},
                {"type": "image_url", "image_url": {"url": "loongimg://deadbeef12345678.png"}},
            ],
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "function": {"name": "read_file", "arguments": '{"path":"shot.png"}'}}],
        },
        {
            "role": "tool",
            "tool_call_id": "c1",
            "content": [
                {"type": "text", "text": "[工具 read_file 返回的图片]"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,SECRET_BASE64_PAYLOAD"}},
            ],
        },
    ]
    raw_data = _session(*raw_msgs)

    # 未脱敏直扫：能报出 2 处图片块
    raw_findings = [f for f in replay.scan_sensitive(raw_data) if f.kind == "图片"]
    assert len(raw_findings) == 2

    # prepare_session 默认脱敏后：零 image_url、零死链、零 base64 泄漏
    prepared = replay.prepare_session(raw_data)
    serialized = json.dumps(prepared, ensure_ascii=False)
    assert "loongimg://" not in serialized
    assert "SECRET_BASE64_PAYLOAD" not in serialized
    assert "[图片已省略]" in serialized
    assert replay.scan_sensitive(prepared) == []

    # CLI 导出输出清晰提示脱敏数量
    f = session_file(*raw_msgs)
    out = io.StringIO()
    rc = replay.run_export_replay([str(f), "-o", str(tmp_path / "out_img")], stdin=_Stdin(), out=out)
    assert rc == 0
    assert "2 处图片块" in out.getvalue()
    exported_js = (tmp_path / "out_img" / "replay-data.js").read_text(encoding="utf-8")
    assert "loongimg://" not in exported_js and "SECRET_BASE64_PAYLOAD" not in exported_js


def test_app_js_batch4_truncated_json_badges_block_reasons_and_multimodal_tool_result():
    """2026-12-28 批次 4 第 13 & 14 项：Node 实跑 app.js 验证 60K 截断 JSON 回退、task_status/wait_tasks、
    新增 BLOCK_REASONS / 硬错误前缀归类，以及 renderToolBlock 对多模态数组使用 contentText 可读渲染。"""
    import shutil
    import subprocess
    from pathlib import Path
    from loongcli.core.subproc import isolated_console_kwargs

    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    app_js = Path(replay.__file__).resolve().parent / "static" / "app.js"
    script = (
        "const fs = require('fs');"
        f"const src = fs.readFileSync({json.dumps(str(app_js))}, 'utf8');"
        "const escM = src.match(/function esc\\(s\\)[\\s\\S]*?\\n\\}/);"
        "const badgeM = src.match(/const BLOCK_REASONS = [\\s\\S]*?\\nfunction renderToolBlock[\\s\\S]*?\\n\\}/);"
        "const ctM = src.match(/function contentText\\(content\\)[\\s\\S]*?\\n\\}/);"
        "eval(escM[0] + '\\n' + ctM[0] + '\\n' + badgeM[0]);"
        "const truncBatchFail = '{\\n  \"warning\": \"2/2 失败\",\\n  \"completed\": 0,\\n  \"timed_out\": 0,\\n  \"failed\": 2,\\n  \"results\": [{\"half';\n"
        "const truncBatchTo = '{\\n  \"warning\": \"2/2 超时\",\\n  \"completed\": 0,\\n  \"timed_out\": 2,\\n  \"failed\": 0,\\n  \"results\": [{\"half';\n"
        "const truncBatchPartial = '{\\n  \"warning\": \"1/2 失败\",\\n  \"completed\": 1,\\n  \"timed_out\": 0,\\n  \"failed\": 1,\\n  \"results\": [{\"status\":\"failed\",\"half';\n"
        "const truncTaskStatus = '{\\n  \"task_id\": \"t1\",\\n  \"status\": \"failed\",\\n  \"prompt\": \"p\",\\n  \"result\": \"half';\n"
        "const waitFail = JSON.stringify({results: [{task_id: 'a', status: 'failed'}, {task_id: 'b', status: 'not_found'}], timed_out: []});\n"
        "const waitTo = JSON.stringify({results: [{task_id: 'a', status: 'running (timeout)'}], timed_out: ['a']});\n"
        "const waitPartial = JSON.stringify({results: [{task_id: 'a', status: 'completed'}, {task_id: 'b', status: 'failed'}], timed_out: []});\n"
        "const mmHtml = renderToolBlock({function: {name: 'read_file', arguments: '{\"path\":\"a.png\"}'}}, "
        "{content: [{type: 'text', text: '截图说明'}, {type: 'image_url', image_url: {url: 'loongimg://abc.png'}}]});\n"
        "console.log(JSON.stringify({"
        "  trunc_bf: toolBadge('batch_delegate', truncBatchFail, true),"
        "  trunc_bt: toolBadge('batch_delegate', truncBatchTo, true),"
        "  trunc_bp: toolBadge('batch_delegate', truncBatchPartial, true),"
        "  trunc_ts: toolBadge('task_status', truncTaskStatus, true),"
        "  wt_fail: toolBadge('wait_tasks', waitFail, true),"
        "  wt_to: toolBadge('wait_tasks', waitTo, true),"
        "  wt_partial: toolBadge('wait_tasks', waitPartial, true),"
        "  plan_block: toolBadge('write_file', '⚠ 规划模式下工具 write_file 不可用', true),"
        "  limit_block: toolBadge('shell', '⚠ 已达本次任务工具调用上限（200次）', true),"
        "  cmd_timeout: toolBadge('shell', '⚠ 命令超时（120秒）', true),"
        "  bad_json: toolBadge('shell', '⚠ 工具参数不是合法 JSON，无法解析', true),"
        "  loop_err: toolBadge('shell', '⚠ 检测到循环：shell 已用相同参数连续调用 3 次。', true),"
        "  mm_html: mmHtml,"
        "}));"
    )
    proc = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True, **isolated_console_kwargs())
    res = json.loads(proc.stdout)
    assert res["trunc_bf"] == ["error", "失败"]
    assert res["trunc_bt"] == ["error", "已超时"]
    assert res["trunc_bp"] is None
    assert res["trunc_ts"] == ["error", "失败"]
    assert res["wt_fail"] == ["error", "失败"]
    assert res["wt_to"] == ["error", "已超时"]
    assert res["wt_partial"] is None
    assert res["plan_block"] == ["warn", "被拦下"]
    assert res["limit_block"] == ["warn", "被拦下"]
    assert res["cmd_timeout"] == ["error", "出错"]
    assert res["bad_json"] == ["error", "出错"]
    assert res["loop_err"] == ["error", "出错"]
    assert "截图说明\n[图片]" in res["mm_html"]
    assert "image_url" not in res["mm_html"]


def test_scan_sensitive_ignores_json_escaped_python_decorators_and_trims_newline_escape():
    """46853f65f07a 真机回归：JSON 参数里的 `\\n@pytest.mark.parametrize` 不误报为邮箱，`\\nalice@example.com` 不误吞前缀 n。"""
    data = _session({
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "c1",
            "function": {
                "name": "write_file",
                "arguments": '{"path":"t.py","content":"import pytest\\n@pytest.mark.parametrize(\'x\', [1])\\ndef test_x(x): pass\\n# mail:\\nalice@example.com"}',
            },
        }],
    })
    emails = [f.text for f in replay.scan_sensitive(data) if f.kind == "邮箱"]
    assert emails == ["alice@example.com"]
