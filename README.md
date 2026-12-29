# loongcli

A general-purpose AI Agent CLI built from scratch, inspired by Claude Code's architecture. Independently implemented with streaming agent loop, multi-agent orchestration, LSP code navigation, cache-aware context management, and plan-driven execution.

![loongcli demo](assets/demo.gif)

## Session replays

Three real, unedited sessions on a small demo project, exported with `loongcli export-replay` and readable in the browser — including collapsible thinking traces (`_reasoning`) per step ([all replays](https://wxloong08.github.io/loongcli-demo/) · [demo repo](https://github.com/wxloong08/loongcli-demo)):

1. **[Plan Mode](https://wxloong08.github.io/loongcli-demo/replays/plan/)** — read-only research, a structured plan with acceptance criteria per step, approval in the terminal, then step-by-step execution.
2. **[Context compaction](https://wxloong08.github.io/loongcli-demo/replays/refactor/)** — automatic compaction mid-task with hysteresis, archiving earlier tool outputs and finishing seamlessly from the structured summary and restored file context (threshold lowered to 16K tokens for the demo).
3. **[Fixing a failing test](https://wxloong08.github.io/loongcli-demo/replays/fix/)** — reproduce failure, batch-read parser and renderer, apply minimal fix, verify full test suite and parse-render round-trip.

## Architecture

```
┌──────────────────────────────────────────────────────┐
│                      TUI Layer                       │
│  Persistent input · Merged tool trace · Ctrl+O view  │
├──────────────────────────────────────────────────────┤
│                     Agent Loop                       │
│  ReAct cycle · Plan Mode state machine · Verify loop │
├──────────┬───────────┬───────────────────────────────┤
│  Tools   │ Security  │     SubAgent System           │
│ Registry │ 3-layer   │  Delegate · Batch · Coordinator│
│ + Router │ + learning│  Message-passing · Semaphore  │
├──────────┴───────────┴───────────────────────────────┤
│    LSP Navigation    │   MCP Integration             │
│  5 tools · 13 langs  │  Stdio + HTTP transport       │
│  JSON-RPC · AutoDetect│  Tool schema merge           │
├──────────────────────┴───────────────────────────────┤
│                  Context Management                  │
│  Entry truncation · Compactor (archive + summarize)  │
├──────────────────────────────────────────────────────┤
│   Plan      │  Memory System   │  Skills  │  Hooks   │
│  CRUD+Steps │  Markdown store  │  Registry│  4 events│
│  Approval   │  Recall + Auto   │  AutoLoad│  Intercept│
└─────────────┴──────────────────┴──────────┴──────────┘
```

## Key Systems

### Agent Loop (`loongcli/core/agent.py`)

Streaming ReAct loop with tool calling:

- **Token-by-token streaming** via async generators
- **Plan Mode state machine** — agent voluntarily downgrades to read-only tools, creates structured plan, submits for user approval, then executes with step tracking
- **Verify loop (opt-in)** — optional single-turn test reminder before finishing unverified code edits (`verify_loop: true`; off by default after 278-session telemetry showed >98% strong-model self-test base rate made heuristic nudges 6/6 false positives)
- **Loop detection** — identical tool calls repeated 3+ times trigger a warning
- **Per-turn tool call cap** — prevents runaway tool usage

### Tool System (`loongcli/tools/`)

Pluggable tool registry with role-based access control:

- **24 built-in tools**: ReadFile, WriteFile, EditFile, Glob, Grep, Shell, Plan, Memorize, Recall, SearchHistory, Skill, Delegate, BatchDelegate, SendMessage, TaskStatus, WaitTasks, StopTask, EnterPlanMode, ExitPlanMode, and 5 LSP tools (GotoDefinition, FindReferences, SymbolSearch, Hover, Diagnostics)
- **Role-based routing** — 4 roles (Main, Coordinator, SubAgent, Background) with blacklist/whitelist per role
- **Permission learning** — approved tool patterns are remembered for the session

### LSP Semantic Code Navigation (`loongcli/lsp/`)

Language Server Protocol integration for precise code understanding:

- **5 tools**: definition jump, reference search, workspace symbol search, hover type info, diagnostics
- **13 languages**: Python, TypeScript/JS, Go, Rust, C/C++, Java, Ruby, PHP, C#, Lua, Zig
- **Self-implemented JSON-RPC 2.0** client over stdio (no external dependency)
- **Auto-detection** — detects project language from file extensions, lazily starts servers
- **Graceful degradation** — missing server? Returns install suggestion. Unsupported language? Falls back to grep

### SubAgent System (`loongcli/tools/agent_tool.py`)

Multi-agent orchestration with isolation:

- **Single delegation** (`delegate`) and **fan-out/fan-in** (`batch_delegate`)
- **Message passing** — `send_message` / `task_status` for inter-agent communication
- **Coordinator mode** — 4-phase pipeline with concurrency semaphore and depth limits
- **Auto-background** — long-running sub-agents promoted to background tasks
- **`wait_tasks` / `stop_task`** — aggregate results from async tasks, cancel runaway workers

### Plan Mode (`loongcli/core/agent.py`)

State machine for structured planning:

1. **Enter** — Agent calls `enter_plan_mode`, tools downgraded to read-only (read_file, glob, grep, LSP tools)
2. **Research** — Agent explores codebase with restricted tools
3. **Plan** — Creates structured plan via `plan` tool (title + concrete steps)
4. **Approve** — Calls `exit_plan_mode`, user sees plan and approves / rejects / gives feedback
5. **Execute** — Full tools restored, agent follows plan with step-by-step progress tracking

### Context Window Management

Disk-cache-aware, two mechanisms. (A 5-layer compression pyramid was built first, then measured against provider prefix caching and deliberately deleted — rewriting mid-history breaks the cache and costs ~22x more than replaying full history.)

- **Entry truncation** — tool results capped at append time (8K per result, 16K for errors, 30K per turn) with explicit markers so the agent can re-fetch a narrower view; history is never mutated, keeping the prefix cache hot
- **Compactor fuse** — near the window limit: archive originals to session storage, trim if over budget, LLM-summarize; circuit breaker stops after 3 consecutive failures

In practice the fuse rarely fires — 1M-token windows plus entry truncation keep normal sessions far below the threshold.

### Three-Layer Permission System (`loongcli/security/`)

```
Safety Floor (hardcoded) → Rule Engine (configurable) → User Confirm (interactive)
```

- **Session learning** — approved patterns (e.g., write to `src/`) auto-allowed for rest of session
- **Tiered model** — reads auto-pass, writes learn on approval, dangerous operations always confirm
- Common dangerous patterns (rm -rf, format, etc.) blocked at baseline level

Three permission modes, picked at launch:

| Mode | Flag | What happens to a call that would need confirmation | Use for |
|---|---|---|---|
| Default | — | You approve or reject it in the TUI | Interactive work |
| Auto review | `--auto-permissions` | A utility model reviews the full call (including the source of project scripts it runs) against the current request and plan step; ordinary dev work runs, risky actions are blocked and the agent is told to stop and ask you. Review timeouts, errors and unparseable output count as blocks | Unattended runs |
| Skip | `--dangerously-skip-permissions` | Runs it | Throwaway sandboxes only |

Auto review blocks: synthetic keyboard/mouse input, global input hooks, microphone/camera/screen capture, clipboard access, registry/startup/scheduled-task/service changes, global package installs, deletes or writes outside the project, pushes and outbound sends, download-and-execute, and killing processes the agent didn't start. The deterministic layers are unchanged in every mode — hard-blocked calls stay blocked and read-only calls never reach the reviewer. The reviewer is probabilistic: it lowers risk, it doesn't guarantee safety (`bench/auto_review_eval.py` measures it on a labeled set).

### Hook System (`loongcli/hooks/`)

User-programmable interception at 4 lifecycle events — deterministic policy enforced by the harness, not by prompt goodwill:

- **Events**: `PreToolUse` / `PostToolUse` / `SessionStart` / `SessionEnd`
- **Contract**: event context arrives as JSON on stdin; exit code `2` blocks the tool call (PreToolUse) and stdout becomes the reason fed back to the model — visible and recoverable, the agent adjusts course. Other non-zero exit codes log a warning without blocking (a broken hook must not paralyze the agent). Default 30s timeout, then the child process is explicitly killed
- **Matcher**: exact tool names, `a|b` alternation, `*` wildcard
- Runs **before** the permission checker, orthogonal to it — permissions are built-in rule tables, hooks are your arbitrary logic (query external state, call your own scripts)

Configure in `~/.loongcli/config.json`:

```json
{
  "hooks": {
    "PreToolUse": [
      {"matcher": "shell", "command": "python scripts/shell_guard.py", "timeout": 10}
    ],
    "PostToolUse": [
      {"matcher": "edit_file|write_file", "command": "python scripts/audit.py"}
    ],
    "SessionEnd": [
      {"matcher": "*", "command": "python scripts/notify.py"}
    ]
  }
}
```

A minimal PreToolUse guard:

```python
import json, sys

ctx = json.load(sys.stdin)          # {"tool": "shell", "arguments": {...}}
if ".env" in ctx["arguments"].get("command", ""):
    print("blocked by hook: command touches .env")
    sys.exit(2)                      # 2 = block; stdout becomes the reason
```

Typical uses: safety gates (block command patterns / protected paths), audit trails (append every tool call to your own log), automation (run formatter after edits), notifications (SessionEnd). Note the boundary with telemetry: the built-in event stream (`{session}.events.jsonl`) already records llm_call/tool_exec/compact/verify/recall in-process — read it for analysis; hooks are for pushing events into your own systems or intervening. Hooks currently fire for the main agent only (sub-agent tool calls are covered by the permission system, not hooks).

### Memory System (`loongcli/memory/`)

Markdown-based persistent memory with two-scope routing:

- **Two-layer stores** — user-scope facts live in a global store (`~/.loongcli/memory`); project/feedback/reference memories live in per-project stores (`~/.loongcli/projects/<slug>/memory`). A `MemoryRouter` routes writes by type, reads project-first with global fallback
- **Progressive disclosure** — system prompt carries the current project's index + the global index + one-line pointers to other projects' indexes (read on demand; three-segment budget ≤25KB)
- **Per-memory files** with YAML frontmatter (type, name, description); 4 types: user, feedback, project, reference
- **Full index + on-demand recall** — the index of every memory stays in the system prompt; the main model loads a memory's body with the `recall` tool when it needs it. Per-turn automatic recall (a side-query picking memories by description) is **off by default** (`"auto_recall": true` re-enables it): measured on 54 real messages its precision was 39% — mostly noise injected every turn (`bench/recall_precision_eval.py`, `bench/recall_c_eval.py`)
- **Memory reminder** — one line appended to each user message asking the model to check the memory index (`"memory_reminder"`, on by default). In ~150K-character contexts it cut "memory in context but not followed" from 37% to 11%, and it is append-only so the prompt cache is untouched (`bench/memory_adherence_eval.py`)
- **Auto-extraction** — fire-and-forget LLM extraction of memorable facts after each turn
- **Dedup** — Jaccard overlap merge on save

### Web UI (`loongcli/web/`)

Local browser interface for archives — zero new dependencies (stdlib `http.server`):

- **Session browser** — read-only view of full conversation history across all projects, with collapsible tool calls and markdown rendering. Read-only is enforced at the routing layer (only GET handlers exist).
- **Memory manager** — full CRUD over the markdown memory store, with type filtering and dedup-merge feedback
- **Two entry points** — `/web` slash command (daemon thread + auto-open browser) or standalone `loongcli web`
- **Localhost only** — binds 127.0.0.1, path-traversal guarded, tested
- **Offline replay export** — `loongcli export-replay <session-id> -o <dir>` writes one session as a static page (same renderer as the session view) that opens straight from disk with zero external requests. Before writing, it scans for likely-sensitive strings (paths, IPs, emails, phone numbers, keys/tokens) and asks for confirmation (`--yes` for non-interactive use); system messages are left out unless `--include-system`. `--note` / `--note-file` adds a short Markdown banner at the top of the page (recording conditions, things the reader should know); the note is scanned like the rest. `--title` sets the page title (by default the session title, which is the first message cut to 60 characters, gets a trailing `…` when it was cut). Replay pages drop the sidebar for a single column with a light/dark toggle, and collapsed tool calls carry badges for blocked calls, errors, the plan-approval step and results archived by compaction. The scan is a reminder, not a guarantee — names and other prose still need a human read before publishing.

See the [live session replays](#session-replays) above for interactive examples rendered with the same Web UI view — including collapsible thinking traces, tool status badges, and compaction archive boundaries.

### Multi-Provider Support (`loongcli/core/provider.py`)

- **Unified interface** for DeepSeek, Qwen, Gemini, OpenAI, Claude and local OpenAI-compatible endpoints — configured once in `providers` (see [Configuration](#configuration))
- **3-role routing** — main, sub, utility each configurable to different provider/model
- **Token cost tracking** — per-role pricing with built-in rate table, `/usage` command

## Setup

### One-command install (recommended)

```bash
uv tool install --python 3.12 git+https://github.com/wxloong08/loongcli
```

Only **`git`** and **`uv`** are needed — `uv` automatically downloads a standalone Python 3.12 runtime and installs `loongcli` into an isolated global environment (`~/.local/bin/loongcli`), so you do **not** need Python 3.12 pre-installed by your OS package manager or a manual `.venv`.

Run `loongcli` in any directory. On first launch, a 3-step interactive wizard (arrow-key provider picker for DeepSeek / Gemini / Qwen / custom OpenAI-compatible endpoint → masked API key paste with instant 0-token connectivity check → default model confirmation) writes `~/.loongcli/config.json` and drops straight into the prompt (re-run any time with `loongcli --setup`; upgrade later with `uv tool upgrade loongcli`).

<details>
<summary><b>Fresh machine / bare VPS prerequisites & troubleshooting (Git, uv, Python 3.12+, PATH)</b></summary>

- **Debian / Ubuntu bare VPS** (e.g. Debian 12 / Ubuntu 22.04 where `apt` ships Python 3.10/3.11 and neither `git` nor `uv` is pre-installed — 3 commands from scratch):
  ```bash
  sudo apt update && sudo apt install -y curl git   # omit sudo if logged in as root
  curl -LsSf https://astral.sh/uv/install.sh | sh && source "$HOME/.local/bin/env"
  uv tool install --python 3.12 git+https://github.com/wxloong08/loongcli
  ```
- **macOS**:
  ```bash
  xcode-select --install   # or: brew install git
  curl -LsSf https://astral.sh/uv/install.sh | sh && source "$HOME/.local/bin/env"
  uv tool install --python 3.12 git+https://github.com/wxloong08/loongcli
  ```
- **Windows (PowerShell)**:
  ```powershell
  winget install --id Git.Git -e
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  # Open a new PowerShell window so PATH refreshes, then:
  uv tool install --python 3.12 git+https://github.com/wxloong08/loongcli
  ```
- **Common errors**:
  - `uv: command not found` or `loongcli: command not found` right after installing → reload `PATH` via `source "$HOME/.local/bin/env"` (Linux/macOS) or open a new terminal (`uv tool update-shell` persists it across logins).
  - `Git executable not found` → install `git` first (`apt install -y git`, `dnf install -y git`, or `winget install --id Git.Git -e`).
  - Installing **without `uv`** (`pipx install git+https://github.com/wxloong08/loongcli` or `From source` below) → requires **`git`** + **Python 3.12+** (including `python3-venv` on Debian/Ubuntu). If your distro's `apt` does not carry `python3.12`, run `uv python install 3.12` instead of compiling from source or adding third-party PPAs.

</details>

### From source (with automatic PyPI mirror probing)

```bash
git clone https://github.com/wxloong08/loongcli.git
cd loongcli
python scripts/setup_env.py
```

`setup_env.py` creates a `.venv`, probes package indexes (TUNA → USTC → Tencent
Cloud → Aliyun → PyPI) and installs from the first one that answers — its own
probe, so a broken `pip.conf` mirror won't break the install. It then verifies
the install by importing `loongcli.main`, so a half-working environment fails
here instead of when you first run the CLI.

Manual editable install, if you prefer:

```bash
pip install -e .
loongcli
```

### Configuration

`~/.loongcli/config.json` has three model-related sections. Each API key is written exactly once, in `providers`:

```json
{
  "providers": {
    "deepseek": {"base_url": "https://api.deepseek.com", "api_key": "sk-..."},
    "gemini":   {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
                 "api_key_env": "GEMINI_API_KEY"}
  },
  "roles": {
    "main":    {"provider": "deepseek", "model": "deepseek-flash", "thinking": true,
                "reasoning_effort": "max", "context_window": "1M", "vision": true},
    "utility": {"provider": "deepseek", "model": "deepseek-flash"}
  },
  "models": {
    "gemini": {"provider": "gemini", "model": "gemini-4-neon", "vision": true}
  }
}
```

- **`providers`** — endpoint + credentials per vendor. `base_url` is required. The key is *either* `api_key` (stored in the file) *or* `api_key_env` (name of an environment variable to read it from — use this in containers/CI so the key never lands in a file). Setting both, or pointing `api_key_env` at a missing/empty variable, is a startup error. Omit both for keyless local endpoints.
- **`roles`** — which provider/model each role uses. `main` is required; `sub` (sub-agents) and `utility` (small side calls: auto-review, memory extraction) default to a copy of `main` with thinking off. Every role must reference an existing provider.
- **`models`** — optional named shortcuts. A profile only *references* a provider (`provider` + `model` + `vision`); it never carries its own key. An optional `thinking_levels` (e.g. `["off", "low", "high", "max"]`, `"off"` meaning thinking can be disabled) overrides the built-in thinking-level table for that model — useful for a model released after this version.

Switching models:

- `loongcli --profile gemini` — start with the `gemini` profile as the main model.
- `/model` — opens a picker over the configured models (the `roles.main` model plus every profile): type to filter by name, model id or provider, ↑/↓ to choose a model, ←/→ to choose its thinking level, Enter to switch, Esc to cancel. Session-only; add `--save` to a direct switch to persist it.
- `/model gemini` — same thing mid-session by name; `/model gemini-4-neon` or `/model deepseek` also work when they match exactly one configured model (several matches open the picker pre-filtered). `/model gemini:gemini-4-neon` switches to any `provider:model` without defining a profile.
- Thinking levels follow the model: DeepSeek offers `off / low / high / max`, Gemini 4 Neon and Hydrogen `low / medium / high / xhigh` (other Gemini 4 models stop at `high`, and Gemini 3/4 cannot turn thinking off). `/think <level>` rejects a level the current model doesn't have and lists the valid ones; any switch snaps the current level to the nearest one the new model supports (`xhigh` and `max` count as the same top tier) and says so. Unknown models get a provider default marked as unverified — override it with `thinking_levels`.

MCP servers go under `mcpServers`. A server exposes all of its tools by default, and every tool definition is sent on every request; list rarely-used ones in `"disabled_tools": ["tool_name", ...]` (raw tool names, no server prefix) to keep them out of the tool list and the system prompt. Unknown names log a warning.

Both paths resolve through the same function and fail loudly — an unknown profile or provider is an error, never a silent fallback to another provider's key. See [`config.json.example`](config.json.example) for a complete file.

Only this schema is accepted: the old top-level `api_key` / `model` / `base_url` fields (and implicit `DEEPSEEK_API_KEY` / `DSCLI_*` environment variables) are rejected at startup with a message naming the fields. `loongcli --setup` rewrites an old config into the new shape.

### Slash Commands & Keybindings

Main scrollback stays minimal (consecutive read-only explorations fold into one line, successful commands show a one-line summary, errors and `edit_file` diffs stay inline) so native terminal scroll and mouse selection work naturally:

- **`Ctrl+O`** — Open/close fullscreen read-only detail overlay (terminal alternate screen) to inspect full thinking traces and untruncated tool outputs (`↑↓/jk` scroll, `PgUp/PgDn` page, `[/]` jump steps, `/` filter, `a` toggle current turn / all turns, `Esc`/`Ctrl+O` return)
- **`Shift+Tab`** — Toggle Plan Mode (read-only research → structured plan → interactive approval)
- **`Alt+V`** — Paste screenshot directly from clipboard (`pip install "loongcli[clipboard]"`)
- **Type while running** — Queue an interjection injected before the agent's next step (`Esc` interrupts the active turn)

```
/help      — Show all commands          /plan [desc]   — Enter plan mode
/model     — Switch model/profile       /think [level] — Toggle thinking mode
/compact   — Manual compaction
/usage     — Token usage & cost
/remember  — Save memory                /forget        — Delete memory
/memories  — List memories              /init          — Create LOONG.md template
/clear     — Clear conversation         /verbose       — Toggle raw tool output mode
/config    — View/open config           /web           — Open Web UI (sessions + memory)
/rollback  — Restore file snapshots (auto-checkpoint before write/edit)
```

## Testing

```bash
pip install pytest pytest-asyncio
python -m pytest tests/ -q
```

2570+ unit tests covering agent loop, tool execution, LSP integration, plan mode, sub-agents, permissions, compaction, memory (two-layer routing), hooks, telemetry, web API, onboarding, and TUI.

## Project Structure

```
loongcli/
├── core/           # Agent loop, LLM client, compaction, config, events, provider
├── tools/          # Tool registry, built-in tools, role routing
├── lsp/            # LSP client, server manager, 5 navigation tools
├── tui/            # Terminal UI, persistent input bar, Ctrl+O detail viewer, 18 commands
├── security/       # Permission checker, safety floor, auto-reviewer, session learning
├── mcp/            # MCP client (stdio + HTTP)
├── memory/         # Markdown store, recall engine, auto-extraction
├── plan/           # Plan store, step tracking
├── skills/         # Skill registry, auto-activation
├── hooks/          # Lifecycle hook system (4 events)
└── web/            # Local Web UI: session browser (read-only), offline replay + memory CRUD
tests/              # 2570+ unit tests
```

## License

MIT
