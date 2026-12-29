"""消息内容工具：统一处理 str content 与多模态 list content。

引入视觉输入后，一条消息的 content 可能是字符串，也可能是 OpenAI 内容块列表
（text / image_url 混排）。全管线凡是对 content 做字符串操作（标题、token 估算、
正则匹配、压缩合并的文本侧），都必须经此收口，避免 str 假设被多模态消息打崩。
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

# 扩展名 → MIME，识别不了再靠 magic bytes 兜底
_IMAGE_MIME = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".gif": "image/gif", ".webp": "image/webp", ".bmp": "image/bmp",
}
_MIME_TO_EXT = {
    "image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif",
    "image/webp": ".webp", "image/bmp": ".bmp",
}
_MAX_IMAGE_FILE_BYTES = 10 * 1024 * 1024  # 单张原图上限 10MB

# 图片引用协议：消息里只存 loongimg://<内容哈希>.<ext>，原图落盘 images_dir()，
# 发 API 时（chat_stream 收口）才内联成 base64 data URL。避免 session JSON 被
# base64 撑爆、resume/归档反复复制大 blob（设计文档 §3 持久化决策）。
IMAGE_REF_PREFIX = "loongimg://"

# 旧图回收：全局只保留最近 N 张，更旧的替换为占位文本。图片原子不可截断、
# 无法被文本摘要，回收是控 context 的唯一手段（设计文档 §7：必需项）。
KEEP_RECENT_IMAGES = 5
IMAGE_DROPPED_PLACEHOLDER = "[图片已省略：超出保留窗口]"
IMAGE_LOST_PLACEHOLDER = "[图片已丢失：本地图片缓存不存在]"
NO_VISION_HISTORY_IMAGE_PLACEHOLDER = "[历史图片已省略：当前模型未开启 vision]"

# 识别输入里的图片路径：双/单引号包裹，或无空格的裸路径。终端拖文件通常粘贴成路径。
_IMG_EXT = r"png|jpe?g|gif|webp|bmp"
_IMG_PATH_RE = re.compile(
    rf'"([^"]+\.(?:{_IMG_EXT}))"'
    rf"|'([^']+\.(?:{_IMG_EXT}))'"
    rf"|(\S+\.(?:{_IMG_EXT}))",
    re.IGNORECASE,
)


# 方案 D（todo 30）：每条用户消息末尾附的「对照记忆」提醒。措辞与 bench/memory_adherence_eval.py 的
# REMIND_LINE 一致，改了要重跑评测。只发给模型；回放、会话预览、web 查看时用 strip_memory_reminder 去掉
MEMORY_REMINDER = "\n\n（回答前对照系统提示里的记忆索引：适用的记忆必须照做，需要细节先用 recall 取正文。）"

# 规划模式尾注（只追加在消息尾部、绝不改写 messages[0]，保住前缀 KV 缓存）
PLAN_MODE_REMINDER = (
    "\n\n<system-reminder>"
    "当前处于规划模式（只读）：禁止写入/修改文件或执行破坏性命令，仅可使用只读调研工具"
    "（`read_file`、只读 `shell`、`recall`、`search_history`、`skill`、"
    "只读 `delegate`/`batch_delegate` 及已配置的只读/调研工具）。"
    "若用户的请求本身仅为只读调研、分析或问答，无需后续修改文件或执行变更操作，"
    "调研完成后直接输出文字结论即可，不要创建 plan，也不要调用 `exit_plan_mode`。"
    "若任务需要后续修改或执行变更，请在调研完成后用 plan 工具创建或更新计划，"
    "再调用 `exit_plan_mode` 提交用户审批。"
    "</system-reminder>"
)
PLAN_EXIT_REMINDER = (
    "\n\n<system-reminder>"
    "已退出规划模式，所有工具与写权限已恢复正常。"
    "</system-reminder>"
)

_INJECTED_REMINDERS = (MEMORY_REMINDER, PLAN_MODE_REMINDER, PLAN_EXIT_REMINDER)
_LEGACY_PLAN_REMINDER_RE = re.compile(
    r"\n*<system-reminder>(?:当前处于规划模式（只读）|已退出规划模式).*?</system-reminder>",
    re.DOTALL,
)


def strip_memory_reminder(text: str) -> str:
    """去掉用户消息里自动附加的提醒行（给人看、生成标题的地方用）。

    纯文本消息的提醒在最末尾；带图的多模态消息经 message_text 拼接后，提醒后面还会紧跟 `[图片]`
    或 `[图片已省略：超出保留窗口]`，只看 endswith 会漏剥（todo 47.5）。
    """
    if not isinstance(text, str):
        return text
    for reminder in _INJECTED_REMINDERS:
        if reminder in text:
            text = text.replace(reminder, "")
    if "<system-reminder>" in text:
        text = _LEGACY_PLAN_REMINDER_RE.sub("", text)
    return text


def strip_reminder_from_content(content):
    """去掉用户消息 content 里的记忆提醒行：兼容纯文本 str 与多模态 list（Alt+V 贴图消息，todo 47.5）。
    返回新值，不原地改动传入的 list / dict。"""
    if isinstance(content, str):
        return strip_memory_reminder(content)
    if isinstance(content, list):
        return [
            {**part, "text": strip_memory_reminder(part["text"])}
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)
            else part
            for part in content
        ]
    return content


# 提醒行的开头几个字：会话标题是截断过的（换行变空格、只留 60 字），整句提醒匹配不上，按开头定位
_REMINDER_HEAD = MEMORY_REMINDER.strip()[:6]


def strip_reminder_from_title(title: str) -> str:
    """会话标题里去掉提醒行的残片（2026-12-06 发现：会话列表标题都带着「（回答前对照系统提示里的记忆索引…」）。
    新会话在 save 时就去掉了；这个给磁盘上已有的旧标题用。"""
    if not isinstance(title, str):
        return title
    i = title.find(_REMINDER_HEAD)
    return title[:i].rstrip() if i > 0 else title


# ── 运行时注入的消息（todo 46）──────────────────────────────────
# loongcli 自己往历史里加的消息——验证提醒、压缩摘要与恢复附件、日期 / resume 标记、子代理来信与任务通知、工具读到的图片、
# 中断标记、计划执行的合成提示——大多只能以 role=user 发给模型，但它们不是用户说的话。轮次计数、压缩保留区的
# 「最近 3 轮」、钉任务原文、自动审核取的「目标」、TUI / web / 回放的展示都要把它们和真实用户消息分开。
# 新消息带 ORIGIN_KEY 标来源（真实用户消息不带）；发请求前 strip_internal_keys 在副本上去掉所有「_」开头的键
#（LLMClient.chat_stream 单点）。旧会话没有标记：退回下面的前缀 / 固定应答表——字面量与 compact、attachments、
# resume_gap、verify_loop、task、agent 里的常量一致，tests/core/test_injected_messages.py 逐个核对，改了那边这里要跟着改。
ORIGIN_KEY = "_origin"
# 模型思考过程本地留痕键：随会话 .json、归档段与子代理 trace .json 完整落盘供 Web UI / 事故回放审计；
# 发往任何 LLM API 前由 strip_internal_keys() 自动剥离，零 API 兼容风险、零前缀缓存破坏。
REASONING_KEY = "_reasoning"

_LEGACY_USER_PREFIXES = (
    "[compact-boundary]", "[对话历史摘要]", "[压缩后上下文恢复]", "[snip]",
    "[会话恢复]", "[日期变更]", "[用户中断了本回合]", "[task-notification]", "## 验证",
    "[工具",   # 工具读到的图片「[工具 read_file 返回的图片…]」，以及旧会话里的「[工具结果已省略]」
)
_LEGACY_ACKS = frozenset({
    "好的，我已了解之前的对话内容。请继续。",
    "好的，我已了解恢复的上下文信息，继续工作。",
    "好的，已了解。",
    "好的，已停止。",
    "好的，我已注意到这段时间跳跃，历史中的相对时间按当时理解。",
    "好的，我已注意到日期变更，后续按新日期推算。",
})


def injected(role: str, content, origin: str) -> dict:
    """构造一条带来源标记的注入消息。"""
    return {"role": role, "content": content, ORIGIN_KEY: origin}


def is_injected(msg: dict) -> bool:
    """这条消息是不是 loongcli 自己注入的（不是用户说的、也不是模型的正常回复）。"""
    if msg.get(ORIGIN_KEY):
        return True
    role = msg.get("role")
    if role == "user":
        return message_text(msg).startswith(_LEGACY_USER_PREFIXES)
    if role == "assistant":
        content = msg.get("content")
        return isinstance(content, str) and content.strip() in _LEGACY_ACKS
    return False


def is_real_user(msg: dict) -> bool:
    """真实的用户消息：role=user 且不是注入的。"""
    return msg.get("role") == "user" and not is_injected(msg)


def strip_internal_keys(messages: list[dict]) -> list[dict]:
    """发请求前去掉所有「_」开头的内部键（如 _origin）：OpenAI 兼容服务可能以 400 拒绝未知字段。
    返回新列表；有内部键的消息换成浅拷贝，原消息（会话里要存的那份）不动。"""
    return [{k: v for k, v in m.items() if not k.startswith("_")} if any(k.startswith("_") for k in m) else m
            for m in messages]


def message_text(msg: dict) -> str:
    """提取一条消息的纯文本，兼容 str content 和多模态 list content。

    - str：原样返回。
    - list（内容块）：拼接 text 块；image_url 等非文本块计为占位符（不参与文本）。
    - None / 其他：返回 ""。
    """
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if not isinstance(block, dict):
                parts.append(str(block))
                continue
            btype = block.get("type")
            if btype == "text":
                parts.append(block.get("text", ""))
            elif btype == "image_url":
                parts.append("[图片]")
            else:
                parts.append(f"[{btype or '未知内容'}]")
        return "".join(parts)
    return ""


def has_images(messages: list[dict]) -> bool:
    """messages 里是否含任何 image_url 内容块。用于视觉能力门控。"""
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "image_url":
                return True
    return False


def to_content_parts(content) -> list:
    """把 content 归一成 OpenAI 内容块列表：str → [text 块]；list 原样拷贝；None/空 → []。

    用于需要保留图片块的场景（如合并相邻消息），区别于 message_text（只取文本）。
    """
    if isinstance(content, list):
        return list(content)
    if content:
        return [{"type": "text", "text": content}]
    return []


def merge_user_content(a, b):
    """合并相邻 user 消息的 content：纯文本走字符串拼接；任一为多模态 list 时，
    归一成内容块列表拼接，保留图片块不丢。"""
    if isinstance(a, str) and isinstance(b, str):
        return a + "\n\n" + b
    return to_content_parts(a) + to_content_parts(b)


def merge_consecutive_user_messages(messages: list[dict]) -> list[dict]:
    """合并相邻 role=='user' 消息，保护多模态图片块与真实用户标记（含任一真实用户则剥离 _origin）。"""
    if len(messages) < 2:
        return list(messages)
    out: list[dict] = []
    for msg in messages:
        if (
            out
            and isinstance(msg, dict)
            and isinstance(out[-1], dict)
            and msg.get("role") == "user"
            and out[-1].get("role") == "user"
        ):
            prev = out[-1]
            merged = {
                **prev,
                "content": merge_user_content(prev.get("content"), msg.get("content")),
            }
            if is_real_user(prev) or is_real_user(msg):
                merged.pop(ORIGIN_KEY, None)
            out[-1] = merged
        else:
            out.append(msg)
    return out


def _sniff_mime(raw: bytes) -> str | None:
    """靠 magic bytes 识别常见图片格式（扩展名不可靠时兜底）。"""
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith(b"GIF87a") or raw.startswith(b"GIF89a"):
        return "image/gif"
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    # BMP 仅看 2 字节 "BM" 会把 "BM25…" 等纯文本误判为图片；
    # 校验 14 字节 BITMAPFILEHEADER：保留字段 [6:10] 必为 0，且 bfSize >= bfOffBits >= 14。
    if len(raw) >= 14 and raw[:2] == b"BM" and raw[6:10] == b"\x00\x00\x00\x00":
        file_size = int.from_bytes(raw[2:6], "little")
        pixel_offset = int.from_bytes(raw[10:14], "little")
        if 14 <= pixel_offset <= file_size:
            return "image/bmp"
    return None


def _read_valid_image(path: str) -> tuple[bytes, str]:
    """读取并校验图片文件，返回 (原始字节, MIME)。

    文件不存在 → FileNotFoundError；过大或格式识别不了 → ValueError。
    先按扩展名定 MIME，不认识再用 magic bytes 兜底。只读一次文件。
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"图片不存在：{path}")
    raw = p.read_bytes()
    if len(raw) > _MAX_IMAGE_FILE_BYTES:
        raise ValueError(
            f"图片过大（{len(raw) / 1024 / 1024:.1f}MB，"
            f"上限 {_MAX_IMAGE_FILE_BYTES // 1024 // 1024}MB）：{path}"
        )
    mime = _IMAGE_MIME.get(p.suffix.lower()) or _sniff_mime(raw)
    if mime is None:
        raise ValueError(f"无法识别的图片格式：{path}")
    return raw, mime


def image_to_data_url(path: str) -> str:
    """读取图片文件，返回 base64 data URL。校验规则同 _read_valid_image。"""
    raw, mime = _read_valid_image(path)
    data = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{data}"


def images_dir() -> Path:
    """本地图片库目录（内容哈希命名存储）。独立函数便于测试重定向。"""
    return Path.home() / ".loongcli" / "images"


def store_image_bytes(raw: bytes) -> str:
    """把图片字节按内容哈希存入本地图片库，返回 loongimg:// 引用。

    格式一律以 magic bytes 实测为准——外部来源（MCP server）声明的 mime 可能
    乱标，垃圾字节存成 .png 会在发 API 时才炸。识别不了或超大抛 ValueError。
    同内容图片天然去重（哈希同名，已存在则不重写）。
    """
    if len(raw) > _MAX_IMAGE_FILE_BYTES:
        raise ValueError(
            f"图片过大（{len(raw) / 1024 / 1024:.1f}MB，"
            f"上限 {_MAX_IMAGE_FILE_BYTES // 1024 // 1024}MB）"
        )
    mime = _sniff_mime(raw)
    if mime is None:
        raise ValueError("无法识别的图片格式")
    name = hashlib.sha256(raw).hexdigest()[:16] + _MIME_TO_EXT[mime]
    dest = images_dir() / name
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(raw)
    return IMAGE_REF_PREFIX + name


def store_image(path: str) -> str:
    """读取并校验图片文件，按内容哈希存入本地图片库，返回 loongimg:// 引用。

    校验失败向上抛，与 image_to_data_url 同规则——错误在入口处暴露，不留到发送时。
    """
    raw, _ = _read_valid_image(path)
    return store_image_bytes(raw)


def _ref_to_path(ref: str) -> Path:
    """loongimg:// 引用 → 图片库内文件路径。引用名含路径分隔符视为非法（防穿越）。"""
    name = ref[len(IMAGE_REF_PREFIX):]
    if not name or "/" in name or "\\" in name or ".." in name:
        raise ValueError(f"非法图片引用：{ref}")
    return images_dir() / name


def inline_image_refs(messages: list[dict]) -> list[dict]:
    """把消息里的 loongimg:// 引用内联成 base64 data URL，返回新列表（不改原消息）。

    发 API 前的唯一收口点（chat_stream 调用）。引用对应文件丢失时降级为
    占位文本块并告警——引用会留在历史里每轮重试，绝不能让一张丢图卡死会话。
    直传的 data URL / 外部 URL 原样透传。
    """
    out: list[dict] = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list) or not any(
            isinstance(b, dict) and b.get("type") == "image_url"
            and str((b.get("image_url") or {}).get("url", "")).startswith(IMAGE_REF_PREFIX)
            for b in content
        ):
            out.append(msg)
            continue
        new_content: list = []
        for block in content:
            url = ""
            if isinstance(block, dict) and block.get("type") == "image_url":
                url = str((block.get("image_url") or {}).get("url", ""))
            if not url.startswith(IMAGE_REF_PREFIX):
                new_content.append(block)
                continue
            try:
                data_url = image_to_data_url(str(_ref_to_path(url)))
                new_content.append({"type": "image_url", "image_url": {"url": data_url}})
            except (FileNotFoundError, ValueError, OSError) as e:
                logger.warning("图片引用无法内联，降级为占位文本：%s", e)
                new_content.append({"type": "text", "text": IMAGE_LOST_PLACEHOLDER})
        out.append({**msg, "content": new_content})
    return out


def count_images(messages: list[dict]) -> int:
    """统计 messages 里 image_url 内容块总数（用于 token 兜底估算等）。"""
    n = 0
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "image_url":
                n += 1
    return n


def recycle_old_images(
    messages: list[dict], keep_recent: int = KEEP_RECENT_IMAGES,
) -> tuple[list[dict], int]:
    """回收旧图片：把超出保留窗口的 image_url 块替换为占位文本块。

    当前轮的图片（最后一条 assistant 之后的消息里的）受保护不回收——用户一次
    附 6 张不能刚上传就丢 1 张，窗口只约束"旧"图；旧图预算 = keep_recent 减去
    当前轮张数。图片每轮全量重发且无法被文本摘要，回收是控 context/成本的唯一
    手段。原图仍在本地图片库，不会真丢。返回 (新消息列表, 回收张数)；无需回收
    时原列表原样返回。不修改传入的消息。
    """
    last_assistant = -1
    for i, msg in enumerate(messages):
        if msg.get("role") == "assistant":
            last_assistant = i

    old: list[tuple[int, int]] = []  # (消息下标, 内容块下标)，按出现顺序
    protected_count = 0
    for i, msg in enumerate(messages):
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for j, block in enumerate(content):
            if isinstance(block, dict) and block.get("type") == "image_url":
                if i > last_assistant:
                    protected_count += 1
                else:
                    old.append((i, j))

    budget = max(0, keep_recent - protected_count)
    if len(old) <= budget:
        return messages, 0

    drop = set(old[: len(old) - budget])
    touched = {i for i, _ in drop}
    out: list[dict] = []
    for i, msg in enumerate(messages):
        if i not in touched:
            out.append(msg)
            continue
        new_content = [
            {"type": "text", "text": IMAGE_DROPPED_PLACEHOLDER} if (i, j) in drop else block
            for j, block in enumerate(msg["content"])
        ]
        out.append({**msg, "content": new_content})
    return out, len(drop)


def detect_image_mime(path: str) -> str | None:
    """探测路径是否为图片文件，返回 MIME；非图片/读不了返回 None。

    扩展名优先（零 I/O），无扩展名再读头 16 字节 magic bytes 兜底。
    用于 read_file 的图片分支判定。
    """
    p = Path(path)
    if p.suffix:
        return _IMAGE_MIME.get(p.suffix.lower())
    try:
        with open(p, "rb") as f:
            head = f.read(16)
    except OSError:
        return None
    return _sniff_mime(head)


# 工具读到图片时的结果 sentinel：工具签名是 -> str，故约定一个瞬态 JSON 串，
# 由 agent 循环识别后在 vision 开启时直接把文字说明与 image_url 内容块列表放入
# 该条 role: "tool" 消息的 content 字段（不再插入假 user 消息，保护本轮推理与 KV 缓存）。
# read_file 单图、MCP 工具（如 Playwright 截图）可多图带文本；sentinel 永不落盘。
_IMAGE_SENTINEL_PREFIX = '{"__images__"'


def make_image_sentinel(images: list[tuple[str, str]], text: str = "") -> str:
    """构造图片工具结果的 sentinel JSON 串。images 为 (ref, mime) 列表。"""
    return json.dumps({
        "__images__": [{"ref": r, "mime": m} for r, m in images],
        "text": text,
    }, ensure_ascii=False)


def parse_image_sentinel(result: str) -> tuple[list[tuple[str, str]], str] | None:
    """工具结果若是图片 sentinel，返回 (图片列表, 附带文本)；否则 None（畸形不抛）。

    只认 loongimg:// 引用，任一引用非法则整体拒绝——sentinel 来自工具输出通道，
    不给注入任意 URL 留口子。
    """
    if not isinstance(result, str) or not result.startswith(_IMAGE_SENTINEL_PREFIX):
        return None
    try:
        data = json.loads(result)
        raw_images = data["__images__"]
        text = data.get("text", "")
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
    if not isinstance(raw_images, list) or not raw_images or not isinstance(text, str):
        return None
    images: list[tuple[str, str]] = []
    for item in raw_images:
        if not isinstance(item, dict):
            return None
        ref = item.get("ref")
        mime = item.get("mime", "")
        if not (isinstance(ref, str) and ref.startswith(IMAGE_REF_PREFIX) and isinstance(mime, str)):
            return None
        images.append((ref, mime))
    return images, text


def is_image_file(path: str) -> bool:
    """路径是否指向一个真实存在的图片文件（按扩展名判断）。用于 TUI 拖图折叠。"""
    p = Path(path)
    return p.suffix.lower() in _IMAGE_MIME and p.is_file()


def extract_image_paths(text: str) -> tuple[str, list[str]]:
    """从用户输入里识别"真实存在的图片文件路径"，抽出为图片列表。

    返回 (剩余文本, 路径列表)。支持双/单引号包裹或无空格的裸路径（终端拖入文件
    通常粘贴成路径）。**只在文件真实存在时才当图片**，避免把普通的 .png 提及误当附图；
    带空格的路径需加引号。用于 TUI 拖图/贴路径自动附图。
    """
    images: list[str] = []
    spans: list[tuple[int, int]] = []
    for m in _IMG_PATH_RE.finditer(text):
        path = m.group(1) or m.group(2) or m.group(3)
        candidate = path[8:] if path.lower().startswith("file:///") else path
        if Path(candidate).is_file():
            images.append(candidate)
            spans.append((m.start(), m.end()))
    if not images:
        return text, []
    cleaned = text
    for start, end in reversed(spans):
        cleaned = cleaned[:start] + cleaned[end:]
    return cleaned.strip(), images


def build_user_content(text: str, image_paths: list[str] | None):
    """构造 user 消息 content：无图返回原字符串；有图返回内容块列表（text + image_url）。

    图片存入本地图片库，消息里只放 loongimg:// 引用（发 API 时由 chat_stream
    统一内联）。空文本时省略 text 块。图片加载失败会向上抛（由调用方转成明确错误）。
    """
    if not image_paths:
        return text
    blocks: list[dict] = []
    if text:
        blocks.append({"type": "text", "text": text})
    for path in image_paths:
        blocks.append({"type": "image_url", "image_url": {"url": store_image(path)}})
    return blocks
