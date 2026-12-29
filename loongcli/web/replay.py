"""会话导出成离线静态回放页（todo 43）：`loongcli export-replay <会话> -o <目录>`。

复用 /web 的会话详情渲染：拷贝同一套 index.html / app.js / style.css / marked.min.js，会话数据写进 replay-data.js
（`window.LOONG_REPLAY = {...}`），app.js 看到它就进回放模式。用 `<script src>` 而不是 fetch：
双击打开是 file://，浏览器不让 fetch 本地文件，script 标签可以。

导出前扫描疑似敏感串并要求确认——回放页是要公开挂出去的，真实会话里常有路径、IP、密钥。
扫描是提醒，不是保证：正则认不出的私人信息（人名、公司名）只能靠人看。
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

STATIC_DIR = Path(__file__).parent / "static"
STATIC_FILES = ("app.js", "style.css", "marked.min.js")
DATA_FILE = "replay-data.js"

_MAX_REPORT_LINES = 60

_PATH_TAIL = r"[^\s\"'<>|*?`，。；：、！？（）【】「」《》]*"
_TRAILING = ".,;:)]`\\/，。；：、）」】"     # 命中末尾去掉这些（句末标点、Markdown 反引号、目录末尾的分隔符）

# (类别, 正则, 是否打码)。打码的只露前 4 个字符：报告本身也会出现在终端和日志里
_PATTERNS: list[tuple[str, re.Pattern, bool]] = [
    ("私钥", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), False),
    ("密钥", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"), True),
    ("密钥", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}|\bgithub_pat_[A-Za-z0-9_]{20,}"), True),
    ("密钥", re.compile(r"\bAKIA[0-9A-Z]{16}\b"), True),
    ("密钥", re.compile(r"\bAIza[0-9A-Za-z_-]{35}"), True),
    ("密钥", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}"), True),
    ("密钥", re.compile(r"\bBearer\s+[A-Za-z0-9._~+/-]{20,}=*"), True),
    ("密钥", re.compile(r"(?i)\b(?:api[_-]?key|secret|token|password|passwd)\b[\"']?\s*[:=]\s*[\"']?[^\s\"',;]{8,}"), True),
    ("邮箱", re.compile(
        r"(?<!\\)(?:(?<=\\[nrt])[A-Za-z0-9._%+-]+|(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+)@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    ), False),
    ("IP", re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])"), False),
    ("手机号", re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"), False),
    # 盘符后面必须真跟着名字（防「s:\-」这种）；路径到空白、引号、反引号、中文标点为止——中文字本身允许（文件名里常有）
    ("路径", re.compile(r"\b[A-Za-z]:[\\/]+[\w.~$]" + _PATH_TAIL), False),
    ("路径", re.compile(r"(?<![\w.:])/(?:home|Users|root)/[\w.~$]" + _PATH_TAIL), False),   # 前面是「:」就是 C:/Users 的一部分
    ("路径", re.compile(r"(?<![\w/])~[\\/][\w.~$]" + _PATH_TAIL), False),
]
# 工具参数是 JSON 转义过的代码：`except ... as e:\n`、`for ch in s:\n` 里「单字母 + 冒号 + \n」长得像盘符路径
#（2026-12-09 录演示会话时 3 处误报）。整个命中只有「字母:\n / \t / \r」就是转义字符，不是路径
_CODE_ESCAPE = re.compile(r"[A-Za-z]:\\[ntr]")
# 本机回环、通配地址、版本号似的全零：命中也没有泄露意义
_IP_IGNORE = {"127.0.0.1", "0.0.0.0", "255.255.255.255"}


@dataclass(frozen=True)
class Finding:
    kind: str
    text: str        # 已打码（密钥类）
    where: str       # 第一次出现的位置，如「messages[12] 工具 shell 的结果」


def _mask(s: str) -> str:
    return f"{s[:4]}…（{len(s)} 字符）"


def _iter_session_message_lists(data: dict):
    yield "messages", data.get("messages") or []
    for i, seg in enumerate(data.get("archived_segments") or []):
        yield f"archived_segments[{i}]", seg.get("messages") or []
    yield "compact_messages", data.get("compact_messages") or []


def _count_image_blocks(data: dict) -> int:
    count = 0
    for _, msgs in _iter_session_message_lists(data):
        for m in msgs:
            content = m.get("content") if isinstance(m, dict) else None
            if isinstance(content, list):
                count += sum(1 for p in content if isinstance(p, dict) and p.get("type") == "image_url")
    return count


def _image_block_label(url: str) -> str:
    if url.startswith("data:"):
        head = url.split(",", 1)[0][:32]
        return f"{head},…（内联 base64 图片，{len(url)} 字符）"
    if url.startswith("loongimg://"):
        return f"{url}（本地图片缓存引用，离线页无法加载）"
    return url[:80] + ("…" if len(url) > 80 else "")


def _texts(data: dict):
    """遍历回放页会显示的所有文字，产出 (位置, 文字)。"""
    title = (data.get("meta") or {}).get("title")
    if title:
        yield "标题", title
    if data.get("replay_note"):
        yield "页首说明", data["replay_note"]
    for name, msgs in _iter_session_message_lists(data):
        names = {}
        for i, m in enumerate(msgs):
            where = f"{name}[{i}]"
            content = m.get("content")
            if isinstance(content, list):
                content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
            if m.get("role") == "tool":
                tool = names.get(m.get("tool_call_id"), "?")
                where += f" 工具 {tool} 的结果"
            else:
                where += f" {m.get('role', '?')}"
            if content:
                yield where, str(content)
            reasoning = m.get("_reasoning")
            if isinstance(reasoning, str) and reasoning:
                yield f"{where} 思考过程", reasoning
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                names[tc.get("id")] = fn.get("name", "?")
                if fn.get("arguments"):
                    yield f"{name}[{i}] 调用 {fn.get('name', '?')} 的参数", str(fn["arguments"])


def scan_sensitive(data: dict) -> list[Finding]:
    """找出疑似敏感串（及未脱敏的原始 image_url 块），同一个串只报一次（记第一次出现的位置），按类别排序。"""
    seen: dict[tuple[str, str], Finding] = {}
    for where, text in _texts(data):
        for kind, pattern, masked in _PATTERNS:
            for m in pattern.finditer(text):
                hit = m.group(0).rstrip(_TRAILING)
                if kind == "IP" and hit in _IP_IGNORE:
                    continue
                if kind == "路径" and _CODE_ESCAPE.fullmatch(hit):
                    continue
                key = (kind, hit)
                if key not in seen:
                    seen[key] = Finding(kind, _mask(hit) if masked else hit, where)
    # 若传入未经 prepare_session 脱敏的原始数据，显式报出 image_url 块（可能含截图隐私或死链）
    for name, msgs in _iter_session_message_lists(data):
        names = {}
        for i, m in enumerate(msgs):
            if not isinstance(m, dict):
                continue
            for tc in m.get("tool_calls") or []:
                fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
                names[tc.get("id")] = fn.get("name", "?")
            content = m.get("content")
            if not isinstance(content, list):
                continue
            where = f"{name}[{i}]"
            if m.get("role") == "tool":
                where += f" 工具 {names.get(m.get('tool_call_id'), '?')} 的结果"
            else:
                where += f" {m.get('role', '?')}"
            for p in content:
                if isinstance(p, dict) and p.get("type") == "image_url":
                    url = str((p.get("image_url") or {}).get("url") or "")
                    label = _image_block_label(url or "image_url")
                    key = ("图片", label)
                    if key not in seen:
                        seen[key] = Finding("图片", label, where)
    order = {k: i for i, (k, _, _) in enumerate(_PATTERNS)}
    order["图片"] = len(order)
    return sorted(seen.values(), key=lambda f: (order[f.kind], f.text))


def _redact_image_blocks(content):
    if not isinstance(content, list):
        return content
    return [
        {"type": "text", "text": "[图片已省略]"}
        if isinstance(p, dict) and p.get("type") == "image_url"
        else p
        for p in content
    ]


def prepare_session(data: dict, include_system: bool = False) -> dict:
    """回放页要显示的数据：默认去掉 system 消息（装着 LOONG.md、记忆索引），去掉用户消息末尾的记忆提醒行，
    并将多模态消息中的 image_url 块脱敏替换为 `[图片已省略]` 文本块，防止 loongimg:// 死链与未审查截图隐私外泄。"""
    from loongcli.core.messages import strip_reminder_from_content
    out = copy.deepcopy(data)

    def clean(msgs: list) -> list:
        kept = []
        for m in msgs or []:
            if m.get("role") == "system" and not include_system:
                continue
            if m.get("role") == "user":
                m["content"] = strip_reminder_from_content(m.get("content"))
            if isinstance(m.get("content"), list):
                m["content"] = _redact_image_blocks(m["content"])
            kept.append(m)
        return kept

    from loongcli.core.attachments import downgrade_stale_running_tasks
    out["messages"] = downgrade_stale_running_tasks(clean(out.get("messages")))
    if "compact_messages" in out:
        out["compact_messages"] = downgrade_stale_running_tasks(clean(out["compact_messages"]))
    for seg in out.get("archived_segments") or []:
        seg["messages"] = clean(seg.get("messages"))
    return out


_TITLE_BREAKS = " ，。；、,.;:：/"


def display_title(data: dict) -> str:
    """会话标题是首条用户消息的前 60 字，截断时没有省略号，还常停在词中间（「header、align、row」「mdtable/w」）。
    是截断出来的就退到最近的空格 / 标点（只往回退最多 15 个字），再补「…」；本来就完整的原样返回。"""
    title = ((data.get("meta") or {}).get("title") or "").strip()
    msgs = [*(m for seg in data.get("archived_segments") or [] for m in seg.get("messages") or []),
            *(data.get("messages") or [])]
    from loongcli.core.messages import is_real_user
    first = next((m["content"] for m in msgs if is_real_user(m) and isinstance(m.get("content"), str)), "")
    first = first.replace("\n", " ").strip()
    if not title or len(first) <= len(title) or not first.startswith(title):
        return title
    cut = max(title.rfind(c) for c in _TITLE_BREAKS)
    if 0 < cut and cut >= len(title) - 15:
        title = title[:cut]
    return title.rstrip(" ，、,;；:：/") + "…"


def write_replay(data: dict, out_dir: Path, label: str) -> list[Path]:
    """写出离线回放页，返回写出的文件。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in STATIC_FILES:
        shutil.copyfile(STATIC_DIR / name, out_dir / name)
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    html = html.replace('"/static/', '"')            # 绝对路径 → 相对路径，file:// 下才找得到
    html = html.replace('<script src="marked.min.js"></script>',
                        f'<script src="{DATA_FILE}"></script>\n<script src="marked.min.js"></script>', 1)
    (out_dir / "index.html").write_text(html, encoding="utf-8")
    payload = {"label": label, "session": data}
    (out_dir / DATA_FILE).write_text(
        "window.LOONG_REPLAY = " + json.dumps(payload, ensure_ascii=False) + ";\n", encoding="utf-8")
    return [out_dir / n for n in ("index.html", DATA_FILE, *STATIC_FILES)]


def _label_for(project_root: Path) -> str:
    """回放页上显示的项目名：只给目录名（vps-picker），不给 slug——slug 是整条路径（D-HKUDS-loongcli），会暴露目录结构。"""
    from loongcli.memory.project_index import resolve_project_path
    path = resolve_project_path(project_root.name, project_root)
    return Path(path).name if path else project_root.name.rsplit("-", 1)[-1]


def find_session(arg: str, projects_root: Path | None = None) -> tuple[str, dict]:
    """会话参数 → (项目名, 会话数据)。可以是会话 JSON 文件路径，或会话 ID（先找当前项目，再找全部项目，必须唯一）。"""
    from loongcli.memory.conversation import _projects_root, current_project_slug
    p = Path(arg)
    if p.suffix == ".json" and p.is_file():
        return _label_for(p.parent.parent), json.loads(p.read_text(encoding="utf-8"))
    root = projects_root or _projects_root()
    sid = arg.removesuffix(".json")
    current = root / current_project_slug() / "sessions" / f"{sid}.json"
    hits = [current] if current.is_file() else sorted(root.glob(f"*/sessions/{sid}.json"))
    if not hits:
        raise FileNotFoundError(f"找不到会话 {arg}（既不是会话文件路径，~/.loongcli/projects 下也没有这个 ID）")
    if len(hits) > 1:
        raise FileNotFoundError(f"会话 ID {arg} 在多个项目里都有，请直接给文件路径：" + "、".join(map(str, hits)))
    return _label_for(hits[0].parent.parent), json.loads(hits[0].read_text(encoding="utf-8"))


def format_findings(findings: list[Finding]) -> str:
    lines = [f"  [{f.kind}] {f.text}    ← {f.where}" for f in findings[:_MAX_REPORT_LINES]]
    if len(findings) > _MAX_REPORT_LINES:
        lines.append(f"  …另有 {len(findings) - _MAX_REPORT_LINES} 处")
    return "\n".join(lines)


def run_export_replay(argv: list[str], stdin=None, out=None) -> int:
    """命令入口。退出码：0 成功；1 参数 / 会话错误；2 有疑似敏感内容且未确认。"""
    stdin, out = stdin or sys.stdin, out or sys.stdout
    parser = argparse.ArgumentParser(
        prog="loongcli export-replay",
        description="把一段会话导出成可离线打开的静态回放页（复用 /web 的会话详情页）")
    parser.add_argument("session", help="会话 ID（当前项目优先）或会话 JSON 文件路径")
    parser.add_argument("-o", "--out", required=True, help="输出目录（不存在会新建；已存在且非空需加 --force）")
    parser.add_argument("--yes", action="store_true", help="扫到疑似敏感内容也直接导出（非交互 / 测试用）")
    parser.add_argument("--include-system", action="store_true", help="保留 system 消息（默认去掉：里面有 LOONG.md 和记忆索引）")
    parser.add_argument("--force", action="store_true", help="输出目录非空也写入（覆盖同名文件）")
    note = parser.add_mutually_exclusive_group()
    note.add_argument("--note", help="页首说明（Markdown），如演示条件、需要提醒读者的地方")
    note.add_argument("--note-file", help="从文件读页首说明（多行 Markdown 用这个）")
    parser.add_argument("--title", help="页面标题（默认用会话标题；那是首条消息截出来的，截断时补「…」）")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    if out_dir.exists() and any(out_dir.iterdir()) and not args.force:
        print(f"输出目录 {out_dir} 已存在且非空；确认覆盖请加 --force", file=out)
        return 1
    try:
        label, raw = find_session(args.session)
        note_text = Path(args.note_file).read_text(encoding="utf-8") if args.note_file else args.note
    except (OSError, json.JSONDecodeError) as e:      # FileNotFoundError 是 OSError 的子类
        print(str(e), file=out)
        return 1

    omitted_images = _count_image_blocks(raw)
    data = prepare_session(raw, include_system=args.include_system)
    data.setdefault("meta", {})["title"] = args.title.strip() if args.title and args.title.strip() else display_title(data)
    if note_text and note_text.strip():
        data["replay_note"] = note_text.strip()       # 放进会公开的数据里：下面的扫描一并覆盖它
    if omitted_images:
        print(f"多模态脱敏：已将 {omitted_images} 处图片块自动替换为 [图片已省略]（防死链与截图隐私外泄）。", file=out)
    findings = scan_sensitive(data)
    if findings:
        print(f"导出前扫描：发现 {len(findings)} 处疑似敏感内容（回放页会原样显示它们）：", file=out)
        print(format_findings(findings), file=out)
        if not args.yes:
            if not stdin.isatty():
                print("非交互环境下未确认，已中止。确认无误后加 --yes 重新运行。", file=out)
                return 2
            print("仍要导出？输入 yes 确认，其他任何输入取消：", end=" ", file=out, flush=True)
            if stdin.readline().strip().lower() != "yes":
                print("已取消，没有写任何文件。", file=out)
                return 2
    else:
        print("导出前扫描：没有发现疑似敏感内容（正则认不出人名、公司名等，发布前仍请人工过一遍）。", file=out)

    files = write_replay(data, out_dir, label)
    print(f"已导出 {len(files)} 个文件到 {out_dir}，用浏览器直接打开 index.html 即可。", file=out)
    return 0
