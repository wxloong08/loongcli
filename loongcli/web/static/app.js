/* loongcli archive SPA — hash 路由，无框架 */
"use strict";

const stage = document.getElementById("stage");
// 离线回放模式（loongcli export-replay）：replay-data.js 把会话放在这里，不连任何服务端
const REPLAY = window.LOONG_REPLAY || null;
const MEMORY_TYPES = ["user", "feedback", "project", "reference"];
const PAGE_CHUNK = 200;

/* ── 工具函数 ───────────────────────────────── */

function esc(s) {
  return String(s ?? "")
    .replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;").replaceAll("'", "&#39;");
}

/* 拦截危险协议的链接/图片：marked 默认不过滤 javascript:/data: URL */
function unsafeUrl(href) {
  const t = String(href ?? "").trim().toLowerCase();
  return t.startsWith("javascript:") || t.startsWith("data:") || t.startsWith("vbscript:");
}

marked.use({
  renderer: {
    link(href, title, text) { return unsafeUrl(href) ? text : false; },
    image(href, title, text) { return unsafeUrl(href) ? esc(text) : false; },
    // 原始 HTML（块级、行内）一律按文字显示，不执行：会话里抓来的网页、模型写的 HTML 片段都可能带脚本
    html(html) { return esc(html); },
  },
});

/* markdown 渲染。会话 / 记忆里的原始 HTML（如抓取的网页内容）不执行：由上面 marked.use 里的 html 渲染器
   转成文字显示，危险协议的链接 / 图片由 link / image 渲染器拦 */
function md(text) {
  // 不再整段预先转义 & 和 <：代码片段会被 marked 再转义一次，`a && b` 显示成「&amp;&amp;」（2026-12-09 演示回放里发现）。
  // 原始 HTML 交给上面的 html 渲染器处理，链接 / 图片的危险协议由 link / image 渲染器拦
  return `<div class="md">${marked.parse(String(text ?? ""))}</div>`;
}

function relTime(iso) {
  if (!iso) return "?";
  if (REPLAY) {   // 静态页会被很久以后打开，「3 天前」会过时：回放里写绝对时间
    const d = new Date(iso);
    if (isNaN(d)) return "?";
    const p = n => String(n).padStart(2, "0");
    return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
  }
  const sec = Math.floor((Date.now() - new Date(iso).getTime()) / 1000);
  if (isNaN(sec)) return "?";
  if (sec < 60) return "刚刚";
  if (sec < 3600) return `${Math.floor(sec / 60)} 分钟前`;
  if (sec < 86400) return `${Math.floor(sec / 3600)} 小时前`;
  const days = Math.floor(sec / 86400);
  if (days < 30) return `${days} 天前`;
  if (days < 365) return `${Math.floor(days / 30)} 个月前`;
  return `${Math.floor(days / 365)} 年前`;
}

function fmtSize(n) {
  if (n == null) return "?";
  if (n < 1024) return `${n}B`;
  if (n < 1048576) return `${(n / 1024).toFixed(1)}KB`;
  return `${(n / 1048576).toFixed(1)}MB`;
}

// slug → 下拉标签（后端按真实路径算的最短唯一尾部，如 vps-picker、a2/q17）；会话列表加载时填充
const projectLabels = {};

function projectLabel(slug) {
  return projectLabels[slug] || slug;
}

function toast(msg, isError = false) {
  const el = document.createElement("div");
  el.className = `toast${isError ? " toast-error" : ""}`;
  el.textContent = msg;
  document.getElementById("toast-zone").appendChild(el);
  setTimeout(() => el.remove(), 3800);
}

async function api(path, options = {}) {
  if (REPLAY) {
    if (/^\/api\/projects\/[^/]+\/sessions\/[^/?]+$/.test(path)) return structuredClone(REPLAY.session);
    throw new Error("离线回放只包含这一段会话");
  }
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await res.json().catch(() => ({ error: "响应解析失败" }));
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

/* ── 路由 ───────────────────────────────────── */

function route() {
  if (REPLAY) return renderSessionDetail(REPLAY.label, (REPLAY.session.meta || {}).session_id || "");
  const hash = location.hash.replace(/^#\/?/, "");
  const parts = hash.split("/").filter(Boolean).map(decodeURIComponent);

  document.querySelectorAll(".nav a").forEach(a => {
    a.classList.toggle("active", a.dataset.nav === (parts[0] || "sessions"));
  });

  if (parts[0] === "memories") {
    if (parts[1] === "new") return renderMemoryForm(null);
    if (parts[2] === "edit") return renderMemoryForm(parts[1]);
    if (parts[1]) return renderMemoryDetail(parts[1]);
    return renderMemoryList();
  }
  if (parts[0] === "sessions" && parts[1] && parts[2]) return renderSessionDetail(parts[1], parts[2]);
  return renderSessionList();
}

window.addEventListener("hashchange", route);

/* ── 会话列表 ───────────────────────────────── */

async function renderSessionList() {
  stage.innerHTML = `<div class="empty">加载中…</div>`;
  let data;
  try { data = await api("/api/projects"); }
  catch (e) { stage.innerHTML = `<div class="empty">${esc(e.message)}</div>`; return; }

  // 后端已排好序：当前项目 → 主组（按最近活动）→「评测 / 临时 / 已删除」组
  const projects = data.projects;
  projects.forEach(p => { projectLabels[p.slug] = p.label; });
  const main = projects.filter(p => p.group === "main");
  const other = projects.filter(p => p.group !== "main");
  const mainSlugs = main.map(p => p.slug);
  // 记住的选择只在主组里才恢复：落进下面那组（如一次性评测目录）就退回当前项目 / 主组第一个
  const saved = localStorage.getItem("loong.project");
  const selected = mainSlugs.includes(saved) ? saved
    : mainSlugs.includes(data.current) ? data.current
    : (main[0] || projects[0] || {}).slug;

  const REASON = { missing: "目录已删除", temp: "临时目录", batch: "批量评测" };
  const option = p => {
    const tip = (p.path || p.slug) + (p.reason ? ` · ${REASON[p.reason]}` : "");
    const cur = p.slug === data.current ? "（当前）" : "";
    return `<option value="${esc(p.slug)}" title="${esc(tip)}" data-path="${esc(p.path || "")}"` +
      `${p.slug === selected ? " selected" : ""}>${esc(p.label)}${cur} (${p.session_count})</option>`;
  };
  const options = main.map(option).join("") + (other.length
    ? `<optgroup label="评测 / 临时 / 已删除（${other.length}）">${other.map(option).join("")}</optgroup>` : "");
  const tipOf = slug => { const p = projects.find(x => x.slug === slug); return p ? (p.path || p.slug) : "选择项目"; };

  stage.innerHTML = `
    <div class="page-head">
      <div class="page-title">会话<span class="en">SESSIONS</span></div>
      <div class="page-sub">历史会话只读浏览 · ${main.length} 个项目${other.length ? `（另有 ${other.length} 个评测 / 临时 / 已删除）` : ""}</div>
    </div>
    <div class="toolbar">
      <select id="project-select" title="${esc(tipOf(selected))}">${options}</select>
      <input type="text" id="session-search" placeholder="⌕ 搜索标题…">
    </div>
    <div class="card-list" id="session-list"><div class="empty">加载中…</div></div>`;

  let sessions = [];
  let currentSlug = selected;

  const renderList = () => {
    const list = document.getElementById("session-list");
    const q = document.getElementById("session-search").value.trim().toLowerCase();
    const filtered = q ? sessions.filter(s => (s.title || "").toLowerCase().includes(q)) : sessions;
    if (!filtered.length) {
      list.innerHTML = `<div class="empty"><span class="glyph">空</span>${q ? "没有匹配的会话" : "该项目没有会话"}</div>`;
      return;
    }
    list.innerHTML = filtered.map(s => `
      <a class="card" href="#/sessions/${encodeURIComponent(currentSlug)}/${encodeURIComponent(s.session_id)}">
        <div class="card-title">${esc(s.title || "(无标题)")}</div>
        <div class="card-meta">
          <span>${relTime(s.updated_at)}</span>
          <span>${s.turn_count ?? "?"} 轮</span>
          <span>${fmtSize(s.file_size)}</span>
          <span>${esc(s.session_id)}</span>
        </div>
      </a>`).join("");
  };

  const loadSessions = async (slug) => {
    currentSlug = slug;
    try {
      const data = await api(`/api/projects/${encodeURIComponent(slug)}/sessions?limit=100`);
      sessions = data.sessions;
    } catch (e) {
      sessions = [];
      document.getElementById("session-list").innerHTML = `<div class="empty">${esc(e.message)}</div>`;
      return;
    }
    renderList();
  };

  const sel = document.getElementById("project-select");
  sel.addEventListener("change", () => {
    localStorage.setItem("loong.project", sel.value);
    sel.title = tipOf(sel.value);
    loadSessions(sel.value);
  });
  document.getElementById("session-search").addEventListener("input", renderList);

  if (selected) loadSessions(selected);
  else document.getElementById("session-list").innerHTML =
    `<div class="empty"><span class="glyph">空</span>还没有任何会话</div>`;
}

/* ── 会话详情 ───────────────────────────────── */

/* 工具结果按 tool_call_id 配对。归档区和当前上下文分开配：压缩后保留的近期轮次沿用同样的 id，
   结果却换成了「[工具已执行，结果见摘要]」——混在一张表里，归档区的调用会显示成后来的占位，原文看不到 */
function resultKey(m, id) {
  return (m.__archived ? "archived:" : "") + id;
}

function pairToolResults(messages) {
  const results = new Map();
  for (const m of messages) {
    if (m.role === "tool" && m.tool_call_id) results.set(resultKey(m, m.tool_call_id), m);
  }
  return results;
}

/* 折叠状态下也能一眼看出要紧的调用：被拦下 / 出错 / 计划审批，以及压缩后只剩占位的结果。
   一页几十个长得一样的工具条，读者不点开就看不到护栏起作用的那几次（2026-12-09 演示回放）。
   这些前缀要和工具结果的写法一致：⚠ … 来自权限 / 规划拦截，「错误：」来自工具异常，[exit code: N] 来自 shell */
const BLOCK_REASONS = ["操作被禁止", "规划阶段", "规划模式下", "工具调用上限", "用户拒绝", "拦截", "不在本轮允许", "需用户确认"];
const HARD_WARN_PREFIXES = ["⚠ 工具执行失败", "⚠ 命令超时", "⚠ 工具参数不是合法 JSON", "⚠ 检测到循环"];
const INTERRUPT_PREFIXES = ["[用户中断，该调用未执行完成]", "[上次会话异常中断，该工具调用未完成]"];
const TASK_JSON_TOOLS = new Set(["delegate", "batch_delegate", "task_status", "wait_tasks"]);
const WAIT_NON_SUCCESS = new Set(["failed", "timeout", "not_found", "running (timeout)"]);

function truncatedTaskFailureBadge(name, trimmed) {
  if (name === "wait_tasks") {
    if (/"status"\s*:\s*"(?:completed|running)"/.test(trimmed)) return null;
    if (/"status"\s*:\s*"(?:failed|not_found)"/.test(trimmed)) return ["error", "失败"];
    if (/"status"\s*:\s*"(?:timeout|running \(timeout\))"/.test(trimmed)) return ["error", "已超时"];
    return null;
  }
  const topHead = trimmed.slice(0, 600).split(/"results?"\s*:/)[0].slice(0, 400);
  const m = /"status"\s*:\s*"(failed|timeout)"/.exec(topHead);
  if (m) return ["error", m[1] === "failed" ? "失败" : "已超时"];
  if (name === "batch_delegate" && /"completed"\s*:\s*0\b/.test(topHead)) {
    if (/"failed"\s*:\s*[1-9]\d*/.test(topHead)) return ["error", "失败"];
    if (/"timed_out"\s*:\s*[1-9]\d*/.test(topHead)) return ["error", "已超时"];
  }
  return null;
}

function delegateFailureBadge(name, trimmed) {
  if (!TASK_JSON_TOOLS.has(name) || !trimmed.startsWith("{")) return null;
  try {
    const data = JSON.parse(trimmed);
    if (!data || typeof data !== "object") return null;
    if (data.status === "failed") return ["error", "失败"];
    if (data.status === "timeout") return ["error", "已超时"];
    if (name === "batch_delegate" && data.completed === 0) {
      if ((data.failed || 0) > 0) return ["error", "失败"];
      if ((data.timed_out || 0) > 0) return ["error", "已超时"];
    }
    if (name === "wait_tasks" && Array.isArray(data.results) && data.results.length > 0) {
      if (data.results.every(e => e && WAIT_NON_SUCCESS.has(e.status))) {
        return data.results.some(e => e.status === "failed" || e.status === "not_found")
          ? ["error", "失败"] : ["error", "已超时"];
      }
    }
  } catch {
    return truncatedTaskFailureBadge(name, trimmed);
  }
  return null;
}

function toolBadge(name, resultText, hasResult) {
  if (!hasResult) {
    return name === "exit_plan_mode" ? ["approve", "计划审批"] : null;
  }
  const t = String(resultText).trimStart();
  if (t.startsWith("[工具已执行，结果见摘要]")) return ["archived", "结果已归档"];
  if (INTERRUPT_PREFIXES.some(p => t.startsWith(p))) return ["warn", "已中断"];
  if (HARD_WARN_PREFIXES.some(p => t.startsWith(p))) return ["error", "出错"];
  if (t.startsWith("⚠")) return ["warn", BLOCK_REASONS.some(k => t.includes(k)) ? "被拦下" : "提示"];
  if (t.startsWith("错误：") || t.startsWith("未找到技能 ") || t.startsWith("MCP tool error")) return ["error", "出错"];
  if (name !== "shell" && (t.startsWith("Error:") || t.startsWith("Error ") || t.startsWith("Failed to "))) return ["error", "出错"];
  const delBadge = delegateFailureBadge(name, t);
  if (delBadge) return delBadge;
  const exit = /^\[exit code: (-?\d+)/.exec(t);
  if (exit && exit[1] !== "0") return ["error", `退出码 ${exit[1]}`];
  if (name === "exit_plan_mode") return ["approve", "计划审批"];
  return null;
}

function renderReasoningBlock(reasoning) {
  const text = String(reasoning ?? "");
  const preview = text.replace(/\s+/g, " ").trim().slice(0, 80);
  return `
    <details class="tool-block reasoning-block">
      <summary>
        <span class="tool-name">思考过程（${text.length.toLocaleString()} 字）</span>
        <span class="tool-args-preview">${esc(preview)}</span>
      </summary>
      <div class="tool-body"><pre>${esc(text)}</pre></div>
    </details>`;
}

function renderToolBlock(tc, result) {
  let args = tc.function?.arguments ?? "";
  let argsPretty = args;
  try { argsPretty = JSON.stringify(JSON.parse(args), null, 2); } catch { /* 保持原样 */ }
  const preview = args.replace(/\s+/g, " ").slice(0, 80);
  const resultText = result ? contentText(result.content) : "(无结果)";
  const name = tc.function?.name || "?";
  const badge = toolBadge(name, resultText, Boolean(result));
  const cls = ["tool-block", name === "plan" || name === "exit_plan_mode" ? "tool-plan" : "",
               badge ? `tool-${badge[0]}` : ""].filter(Boolean).join(" ");
  return `
    <details class="${cls}">
      <summary>
        <span class="tool-name">${esc(name)}</span>
        <span class="tool-args-preview">${esc(preview)}</span>
        ${badge ? `<span class="tool-badge badge-${badge[0]}">${esc(badge[1])}</span>` : ""}
      </summary>
      <div class="tool-body">
        <h5>ARGUMENTS</h5>
        <pre>${esc(argsPretty)}</pre>
        <h5>RESULT</h5>
        <pre>${esc(resultText)}</pre>
      </div>
    </details>`;
}

/* 机器注入的上下文管道消息：压缩摘要 / 恢复附件一条能顶几屏，人类浏览时是
   噪音，默认折叠、点击展开（同工具调用块）。marker/ack 字面量须与
   core/compact.py 与 core/attachments.py 的常量保持一致。 */
const CONTEXT_MARKERS = [
  // 摘要是压缩器生成的规范 markdown，渲染无风险；恢复附件装的是任意文件
  // 原文（含 ``` 围栏），md 渲染遇文件自带围栏即嵌套破碎，且审计场景要
  // 忠实字节——保持 pre 原样。
  ["[对话历史摘要]", "对话历史摘要", "md"],
  ["[压缩后上下文恢复]", "压缩后上下文恢复", "pre"],
];
const CONTEXT_ACKS = new Set([
  "好的，我已了解之前的对话内容。请继续。",
  "好的，我已了解恢复的上下文信息，继续工作。",
]);

/* 摘要消息开头有一行压缩边界（core/compact.py 的 [compact-boundary] mode=… | pre_tokens=… | pre_messages=…），
   后面才是 [对话历史摘要]。只认开头标记时整段摘要会当成一条巨大的用户消息显示——拆出边界行，数字放进折叠块的说明里 */
const ARCHIVE_REASONS = {
  "auto-compact": "自动压缩", "manual-compact": "手动压缩（/compact）", "resume": "会话恢复时", "clear": "/clear 清空前",
};

function splitBoundary(text) {
  if (!text.startsWith("[compact-boundary]")) return [text, ""];
  const nl = text.indexOf("\n");
  const head = nl < 0 ? text : text.slice(0, nl);
  const tokens = /pre_tokens=(\d+)/.exec(head), count = /pre_messages=(\d+)/.exec(head);
  const note = [tokens && `压缩前 ${Number(tokens[1]).toLocaleString()} tokens`, count && `${count[1]} 条消息`]
    .filter(Boolean).join(" · ");
  return [nl < 0 ? "" : text.slice(nl + 1), note];
}

function renderContextBlock(label, body, mode, note = "") {
  const inner = mode === "md" ? md(body) : `<pre>${esc(body)}</pre>`;
  return `
    <details class="tool-block">
      <summary>
        <span class="tool-name">${esc(label)}</span>
        <span class="tool-args-preview">${note ? esc(note) + " · " : ""}${body.length.toLocaleString()} 字 · 机器注入的上下文</span>
      </summary>
      <div class="tool-body">${inner}</div>
    </details>`;
}

/* 带来源标记（_origin）的注入消息不是用户说的话（todo 46）：折叠成机器注入块，标上是什么。
   压缩摘要 / 恢复附件仍走上面 CONTEXT_MARKERS 的前缀判断（旧会话没有标记也能认出来）。 */
const ORIGIN_LABELS = {
  verify: ["验证提醒", "md"], goal: ["目标续跑提示", "md"], notify: ["子代理 / 后台任务的消息", "pre"],
  time: ["时间标记", "pre"], abort: ["中断标记", "pre"], image: ["工具读到的图片", "pre"],
};

function contentText(content) {
  if (content == null) return "";
  if (typeof content === "string") return content;
  if (!Array.isArray(content)) return JSON.stringify(content);
  // 多模态：文字原样，图片记一个占位（原先 JSON 原文整段显示）
  return content.map(p => (p && p.type === "text") ? p.text : "[图片]").join("\n");
}

function renderMessage(m, toolResults) {
  if (m.role === "user") {
    const raw = contentText(m.content);
    const [text, note] = splitBoundary(raw);
    for (const [marker, label, mode] of CONTEXT_MARKERS) {
      if (text.startsWith(marker)) {
        return renderContextBlock(label, text.slice(marker.length).trim(), mode, note);
      }
    }
    if (note) return renderContextBlock("压缩边界", text, "pre", note);   // 只有边界行、没有已知标记：也折叠，不当用户消息
    const origin = ORIGIN_LABELS[m._origin];
    if (origin) return renderContextBlock(origin[0], text, origin[1]);
    return `<div class="msg msg-user">${esc(text)}</div>`;
  }
  if (m.role === "system") {
    return `<div class="msg msg-system" data-sys hidden>` +
      `<span class="role-label">SYSTEM</span>${esc(m.content || "")}</div>`;
  }
  if (m.role === "assistant") {
    // 对折叠块的固定应答（"好的，我已了解…"）是协议噪音：并入 system 消息
    // 开关，默认隐藏，勾选"显示 system 消息"可见
    if (m._origin || (typeof m.content === "string" && CONTEXT_ACKS.has(m.content.trim()))) {
      return `<div class="msg msg-system" data-sys hidden>` +
        `<span class="role-label">ACK</span>${esc(m.content)}</div>`;
    }
    let html = "";
    if (typeof m._reasoning === "string" && m._reasoning.trim()) {
      html += renderReasoningBlock(m._reasoning);
    }
    if (m.content) html += md(m.content);
    for (const tc of m.tool_calls || []) {
      html += renderToolBlock(tc, toolResults.get(resultKey(m, tc.id)));
    }
    if (!html) return "";
    return `<div class="msg msg-assistant">${html}</div>`;
  }
  if (m.role === "tool") {
    if (m.tool_call_id) return "";  // 已归入 assistant 折叠块
    return `<div class="msg msg-system">` +
      `<span class="role-label">TOOL</span>${esc(String(m.content ?? ""))}</div>`;
  }
  if (m.role === "__boundary__") {
    return `<div class="archive-boundary">${esc(m.content)}</div>`;
  }
  if (m.role === "__context_cut__") {
    // 归档区 → 当前上下文：两行文字在长页面里一滑就过，改成带方向的提示条
    return `<div class="context-cut" id="context-cut">
      <div class="context-cut-above">▲ 以上是压缩前的对话，模型已看不到</div>
      <div class="context-cut-below">▼ 以下是模型当前看到的上下文</div>
    </div>`;
  }
  return "";
}

async function renderSessionDetail(slug, id) {
  stage.innerHTML = `<div class="empty">加载中…</div>`;
  let data;
  try { data = await api(`/api/projects/${encodeURIComponent(slug)}/sessions/${encodeURIComponent(id)}`); }
  catch (e) { stage.innerHTML = `<div class="empty">${esc(e.message)}</div>`; return; }

  const meta = data.meta || {};
  const hasCompact = Array.isArray(data.compact_messages) && data.compact_messages.length > 0;
  const archived = Array.isArray(data.archived_segments) ? data.archived_segments : [];
  // 导出时默认去掉了 system 消息：一条都没有就不放这个开关（勾了也什么都不出现）
  const hasSystem = [...(data.messages || []), ...(data.compact_messages || []),
                     ...archived.flatMap(s => s.messages || [])].some(m => m.role === "system");

  // 标题在说明上面：先告诉读者这是什么任务，再给录制条件
  stage.innerHTML = `
    <div class="crumb">${REPLAY ? "" : `<a href="#/sessions">会话</a> / `}${esc(projectLabel(slug))} / ${esc(id)}</div>
    <div class="page-head">
      <div class="page-title">${esc(meta.title || "(无标题)")}</div>
    </div>
    ${REPLAY && data.replay_note ? `<aside class="replay-note">${md(data.replay_note)}</aside>` : ""}
    <div class="dialog-meta">
      <span>创建 ${relTime(meta.created_at)}</span>
      <span>更新 ${relTime(meta.updated_at)}</span>
      <span>${meta.turn_count ?? "?"} 轮</span>
      ${hasSystem ? `<label class="toggle-sys"><input type="checkbox" id="toggle-sys"> 显示 system 消息</label>` : ""}
      ${archived.length ? `<label class="toggle-sys"><input type="checkbox" id="toggle-archive"> 完整历史（${archived.length} 个归档段）</label>
        <button type="button" class="jump-current" id="jump-current" hidden>跳到当前上下文 ↓</button>` : ""}
      ${hasCompact ? `<label class="toggle-sys"><input type="checkbox" id="toggle-compact"> 查看压缩后视图</label>` : ""}
    </div>
    <div id="dialog-zone"></div>`;

  const renderView = (useCompact) => {
    const showArchive = document.getElementById("toggle-archive")?.checked;
    let messages = useCompact ? data.compact_messages : (data.messages || []);
    if (showArchive && !useCompact) {
      // 归档段的消息复制一份带上临时标记（不改原数据），渲染时连续的一段包进 .archive-zone：左侧虚线、整体变淡
      const merged = [];
      archived.forEach((seg, i) => {
        const reason = ARCHIVE_REASONS[seg.reason] || seg.reason || "压缩";
        merged.push({
          role: "__boundary__", __archived: true,
          content: `归档段 ${i + 1}/${archived.length} · ${reason} · ${relTime(seg.archived_at)} · ${seg.message_count} 条`,
        });
        merged.push(...(seg.messages || []).map(m => ({ ...m, __archived: true })));
      });
      merged.push({ role: "__context_cut__" });
      merged.push(...messages);
      messages = merged;
    }
    const toolResults = pairToolResults(messages);
    const zone = document.getElementById("dialog-zone");
    let start = Math.max(0, messages.length - PAGE_CHUNK);

    const renderRange = () => {
      const visible = messages.slice(start);
      const moreBtn = start > 0
        ? `<button class="btn show-more-btn" id="show-more">↑ 加载更早的 ${Math.min(PAGE_CHUNK, start)} 条（共 ${messages.length} 条）</button>` : "";
      const parts = [];
      let archivedRun = null;
      const flush = () => {
        if (archivedRun) parts.push(`<div class="archive-zone">${archivedRun.join("")}</div>`);
        archivedRun = null;
      };
      for (const m of visible) {
        const html = renderMessage(m, toolResults);
        if (m.__archived) (archivedRun ??= []).push(html);
        else { flush(); parts.push(html); }
      }
      flush();
      zone.innerHTML = `${moreBtn}<div class="dialog">${parts.join("")}</div>`;
      syncSysVisibility();
      // 「跳到当前上下文」只在分界条已渲染出来时出现（分页时它可能还在没加载的那部分里）
      const jump = document.getElementById("jump-current");
      if (jump) jump.hidden = !document.getElementById("context-cut");
      document.getElementById("show-more")?.addEventListener("click", () => {
        start = Math.max(0, start - PAGE_CHUNK);
        renderRange();
      });
    };
    renderRange();
  };

  const syncSysVisibility = () => {
    const show = document.getElementById("toggle-sys")?.checked ?? false;   // 没有 system 消息时开关不存在
    document.querySelectorAll("[data-sys]").forEach(el => { el.hidden = !show; });
  };

  document.getElementById("toggle-sys")?.addEventListener("change", syncSysVisibility);
  document.getElementById("jump-current")?.addEventListener("click", () =>
    document.getElementById("context-cut")?.scrollIntoView({ behavior: "smooth", block: "center" }));
  document.getElementById("toggle-compact")?.addEventListener("change", e => renderView(e.target.checked));
  document.getElementById("toggle-archive")?.addEventListener("change", () =>
    renderView(document.getElementById("toggle-compact")?.checked || false));
  renderView(false);
}

/* ── 记忆列表 ───────────────────────────────── */

let memoryFilter = "";

async function renderMemoryList() {
  stage.innerHTML = `<div class="empty">加载中…</div>`;
  let data;
  try { data = await api(`/api/memories${memoryFilter ? `?type=${memoryFilter}` : ""}`); }
  catch (e) { stage.innerHTML = `<div class="empty">${esc(e.message)}</div>`; return; }

  const tabs = ["", ...MEMORY_TYPES].map(t =>
    `<button data-type="${t}" class="${t === memoryFilter ? "active" : ""}">${t || "全部"}</button>`).join("");

  stage.innerHTML = `
    <div class="page-head">
      <div class="page-title">记忆<span class="en">MEMORY</span></div>
      <div class="page-sub">当前项目库 + 全局库 · ${data.memories.length} 条</div>
    </div>
    <div class="toolbar">
      <div class="filter-tabs">${tabs}</div>
      <input type="text" id="memory-search" placeholder="⌕ 搜索名称/描述…">
      <button class="btn btn-gold" id="new-memory">+ 新建记忆</button>
    </div>
    <div class="card-list" id="memory-list"></div>`;

  const renderCards = () => {
    const q = document.getElementById("memory-search").value.trim().toLowerCase();
    const filtered = q
      ? data.memories.filter(m =>
          m.name.toLowerCase().includes(q) || (m.description || "").toLowerCase().includes(q))
      : data.memories;
    document.getElementById("memory-list").innerHTML = filtered.map(m => `
      <a class="card" href="#/memories/${encodeURIComponent(m.name)}">
        <div class="card-title"><span class="tag tag-${esc(m.type)}">${esc(m.type)}</span>${m.scope ? `&nbsp;<span class="tag tag-scope-${esc(m.scope)}">${m.scope === "global" ? "全局" : "项目"}</span>` : ""} &nbsp;${esc(m.name)}</div>
        <div class="card-meta">
          <span>${esc(m.description)}</span>
          <span>${relTime(m.updated_at)}</span>
        </div>
      </a>`).join("") || `<div class="empty"><span class="glyph">忘</span>${q ? "没有匹配的记忆" : "没有记忆"}</div>`;
  };
  renderCards();

  document.querySelectorAll(".filter-tabs button").forEach(b =>
    b.addEventListener("click", () => { memoryFilter = b.dataset.type; renderMemoryList(); }));
  document.getElementById("memory-search").addEventListener("input", renderCards);
  document.getElementById("new-memory").addEventListener("click", () => { location.hash = "#/memories/new"; });
}

/* ── 记忆详情 ───────────────────────────────── */

async function renderMemoryDetail(name) {
  stage.innerHTML = `<div class="empty">加载中…</div>`;
  let m;
  try { m = await api(`/api/memories/${encodeURIComponent(name)}`); }
  catch (e) { stage.innerHTML = `<div class="empty">${esc(e.message)}</div>`; return; }

  stage.innerHTML = `
    <div class="crumb"><a href="#/memories">记忆</a> / ${esc(m.name)}</div>
    <div class="memo-head">
      <div class="page-head" style="margin-bottom:0">
        <div class="page-title">${esc(m.name)}</div>
        <div class="page-sub"><span class="tag tag-${esc(m.type)}">${esc(m.type)}</span>${m.scope ? `&nbsp;<span class="tag tag-scope-${esc(m.scope)}">${m.scope === "global" ? "全局" : "项目"}</span>` : ""} &nbsp;${esc(m.description)}</div>
      </div>
      <div class="form-actions">
        <button class="btn" id="edit-btn">编辑</button>
        <button class="btn btn-danger" id="delete-btn">删除</button>
      </div>
    </div>
    <dl class="memo-frontmatter">
      <dt>CREATED</dt><dd>${esc(m.created_at || "?")}</dd>
      <dt>UPDATED</dt><dd>${esc(m.updated_at || "?")}</dd>
    </dl>
    ${md(m.content)}`;

  document.getElementById("edit-btn").addEventListener("click", () => {
    location.hash = `#/memories/${encodeURIComponent(m.name)}/edit`;
  });
  document.getElementById("delete-btn").addEventListener("click", async () => {
    if (!confirm(`确认删除记忆「${m.name}」？\n\n${m.description}\n\n此操作不可恢复。`)) return;
    try {
      await api(`/api/memories/${encodeURIComponent(m.name)}`, { method: "DELETE" });
      toast(`已删除 ${m.name}`);
      location.hash = "#/memories";
    } catch (e) { toast(e.message, true); }
  });
}

/* ── 记忆表单（新建/编辑） ───────────────────── */

async function renderMemoryForm(name) {
  let m = { name: "", description: "", type: "project", content: "" };
  if (name) {
    try { m = await api(`/api/memories/${encodeURIComponent(name)}`); }
    catch (e) { stage.innerHTML = `<div class="empty">${esc(e.message)}</div>`; return; }
  }

  const typeOptions = MEMORY_TYPES.map(t =>
    `<option value="${t}"${t === m.type ? " selected" : ""}>${t}</option>`).join("");

  stage.innerHTML = `
    <div class="crumb"><a href="#/memories">记忆</a> / ${name ? esc(name) : "新建"}</div>
    <div class="page-head">
      <div class="page-title">${name ? "编辑记忆" : "新建记忆"}<span class="en">${name ? "EDIT" : "NEW"}</span></div>
    </div>
    <form class="form" id="memory-form">
      <label>NAME（字母/数字/横线/下划线）
        <input type="text" id="f-name" value="${esc(m.name)}" ${name ? "readonly" : ""} required
               pattern="[A-Za-z0-9_-]+" placeholder="project-some-topic">
      </label>
      <label>TYPE
        <select id="f-type">${typeOptions}</select>
      </label>
      <label>DESCRIPTION（一句话摘要，用于索引与召回）
        <input type="text" id="f-desc" value="${esc(m.description)}" required maxlength="500">
      </label>
      <label>CONTENT（Markdown）
        <textarea id="f-content" required>${esc(m.content)}</textarea>
      </label>
      <div class="form-actions">
        <button type="submit" class="btn btn-gold">保存</button>
        <button type="button" class="btn" id="cancel-btn">取消</button>
      </div>
    </form>`;

  document.getElementById("cancel-btn").addEventListener("click", () => {
    location.hash = name ? `#/memories/${encodeURIComponent(name)}` : "#/memories";
  });

  document.getElementById("memory-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const body = {
      name: document.getElementById("f-name").value.trim(),
      type: document.getElementById("f-type").value,
      description: document.getElementById("f-desc").value.trim(),
      content: document.getElementById("f-content").value,
    };
    try {
      const result = name
        ? await api(`/api/memories/${encodeURIComponent(name)}`, { method: "PUT", body: JSON.stringify(body) })
        : await api("/api/memories", { method: "POST", body: JSON.stringify(body) });
      if (result.merged) toast(`描述与已有记忆相似，已合并到「${result.name}」`);
      else toast(`已保存 ${result.name}`);
      location.hash = `#/memories/${encodeURIComponent(result.name)}`;
    } catch (err) { toast(err.message, true); }
  });
}

/* ── 启动 ───────────────────────────────────── */

/* 主题：index.html 的 <head> 脚本已按「保存过的选择 → 系统偏好」设好 data-theme；没手动选过就继续跟随系统变化 */
function savedTheme() {
  try { return localStorage.getItem("loong.theme"); } catch { return null; }
}
const darkQuery = matchMedia("(prefers-color-scheme: dark)");
darkQuery.addEventListener("change", e => {
  if (!savedTheme()) document.documentElement.dataset.theme = e.matches ? "dark" : "light";
});

function themeLabel() {
  return document.documentElement.dataset.theme === "dark" ? "☀ 浅色" : "☾ 深色";
}

function toggleTheme(button) {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("loong.theme", next); } catch { /* 存不了就只对当前页生效 */ }
  button.textContent = themeLabel();
}

if (REPLAY) {
  projectLabels[REPLAY.label] = REPLAY.label;
  document.title = `${(REPLAY.session.meta || {}).title || "会话"} · loongcli 回放`;
  // 回放只有一页：侧栏里没有可点的东西，整页留一条空白像没加载完。去掉侧栏，换成顶部一行标题 + 主题切换，正文单栏居中
  document.body.classList.add("replay");
  const glyph = document.querySelector(".brand-glyph")?.innerHTML || "";
  document.querySelector(".rail")?.remove();
  const top = document.createElement("header");
  top.className = "replay-top";
  top.innerHTML = `
    <div class="replay-top-inner">
      <span class="replay-brand"><span class="brand-glyph">${glyph}</span>
        <span class="replay-brand-name">loongcli</span><span class="replay-brand-sub">· 离线回放</span></span>
      <button type="button" class="theme-toggle"></button>
    </div>`;
  document.querySelector(".frame").prepend(top);
  const button = top.querySelector(".theme-toggle");
  button.textContent = themeLabel();
  button.addEventListener("click", () => toggleTheme(button));
  darkQuery.addEventListener("change", () => { button.textContent = themeLabel(); });
} else if (!location.hash) location.hash = "#/sessions";
route();
