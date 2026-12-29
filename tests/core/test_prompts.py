from unittest.mock import MagicMock
from loongcli.core.prompts import get_system_prompt
from loongcli.core.git_context import GitContext

# 环境段会注入 git 最近提交记录，提交标题可能恰好含被断言的字符串（如某次提交标题
# 带「记忆索引」四字）。凡断言「某字符串不在提示词里」或按位置比较的测试，都传一个
# 确定的非仓库 git_ctx 隔离掉 git log，否则测试会因无关的提交历史随机变红。
_CLEAN_GIT = GitContext(is_repo=False)


def test_prompt_contains_identity():
    prompt = get_system_prompt(model="deepseek-v4-flash")
    assert "loongcli" in prompt


def test_prompt_contains_all_sections():
    prompt = get_system_prompt(model="deepseek-v4-flash")
    assert "# 系统规则" in prompt
    assert "# 执行任务" in prompt
    assert "# 谨慎操作" in prompt
    assert "# 使用工具" in prompt
    assert "# 计划（Plan）使用" in prompt
    assert "# 技能（Skill）使用" in prompt
    assert "# 外部工具（MCP）" in prompt
    assert "# 交流风格" in prompt
    assert "# 环境" in prompt


def test_prompt_trimmed_conflicts_and_single_incident_patches():
    """第一刀提示词瘦身：去掉失效承诺、矛盾教条与单点事故补丁。"""
    # 只检查核心系统提示段（截断动态加载的项目指引，避免本机全局 LOONG.md 干扰断言）
    prompt = get_system_prompt(model="deepseek-v4-flash", git_ctx=_CLEAN_GIT).split("# 项目指引\n", 1)[0]
    for removed in (
        "默认不写注释",
        "A 商家/机器",
        "全局键盘",
        "v0/o1",
        "系统检测到项目测试命令时会告诉你",
        "工具列表：",
        "delegate 后用 task_status 轮询",
        "排除 delegate/task_status/recall",
        "你的第一件事就是判断当前任务与哪些",
        "jobhunter",
        "少用加粗、标题、列表",
        "调用工具前，用一句话说明你要做什么",
    ):
        assert removed not in prompt, f"不应再保留过时/冲突文案: {removed}"


def test_prompt_contains_tool_descriptions():
    prompt = get_system_prompt(model="deepseek-v4-flash", git_ctx=_CLEAN_GIT)
    for token in ["read_file", "edit_file", "shell", "git grep",
                  "delegate", "batch_delegate", "wait_tasks", "可使用 recall"]:
        assert token in prompt
    # grep/glob/send_message/enter_plan_mode/lsp_* 不再注册（2026-11-19）：提示里不能再指引模型去调它们，搜索改走 shell
    assert "- glob:" not in prompt and "- grep:" not in prompt and "send_message" not in prompt
    assert "调用 grep" not in prompt and "enter_plan_mode" not in prompt and "lsp_" not in prompt
    from loongcli.core.compact import COMPACT_INSTRUCTION
    assert "grep" not in COMPACT_INSTRUCTION and "glob" not in COMPACT_INSTRUCTION


def test_prompt_contains_model_name():
    prompt = get_system_prompt(model="deepseek-v4-pro")
    assert "deepseek-v4-pro" in prompt


def test_prompt_includes_memory():
    memory = MagicMock(spec=["get_index"])
    memory.get_index.return_value = "- [user-role](user-role.md) — Python developer"
    prompt = get_system_prompt(model="deepseek-v4-flash", memory=memory)
    assert "user-role" in prompt
    assert "记忆索引" in prompt


def test_prompt_does_not_duplicate_mcp_tool_descriptions():
    """MCP 工具的描述已在工具定义里，系统提示不再另列一遍（todo 28.2 去重）；通用用法一节仍在。"""
    mcp = MagicMock()
    mcp.get_tool_descriptions.return_value = "MCP 工具：\n- **searxng__url_read**: 读网页"
    prompt = get_system_prompt(model="deepseek-v4-flash", mcp=mcp)
    assert "searxng__url_read" not in prompt
    assert "# 外部工具（MCP）" in prompt


def test_prompt_includes_skills_listing():
    skills = MagicMock(spec=["build_listing"])
    skills.build_listing.return_value = "- debug: 调试工作流\n- tdd: 测试驱动开发"
    prompt = get_system_prompt(model="deepseek-v4-flash", skills=skills)
    assert "# 可用技能" in prompt
    assert "- debug: 调试工作流" in prompt
    # 对模型隐藏 disable-model-invocation 的技能——清单从工具 description 挪来时语义不变；
    # verbose=True 带一句话描述（自主触发的语义匹配靠它）
    skills.build_listing.assert_called_once_with(include_model_disabled=False, verbose=True)


def test_prompt_no_skills_section_when_empty():
    skills = MagicMock(spec=["build_listing"])
    skills.build_listing.return_value = ""
    prompt = get_system_prompt(model="deepseek-v4-flash", skills=skills, git_ctx=_CLEAN_GIT)
    assert "# 可用技能" not in prompt


def test_prompt_skills_section_position():
    # 按易变性排序：MCP（手写极少变）→ 技能清单（手动增删才变）→ 记忆索引（自动抽取会变）
    memory = MagicMock(spec=["get_index"])
    memory.get_index.return_value = "- [user-role](user-role.md) — Python developer"
    mcp = MagicMock()
    mcp.get_tool_descriptions.return_value = "MCP: searxng tools available"
    skills = MagicMock(spec=["build_listing"])
    skills.build_listing.return_value = "- debug: 调试工作流\n- tdd: 测试驱动开发"
    prompt = get_system_prompt(model="deepseek-v4-flash", memory=memory, mcp=mcp, skills=skills,
                               git_ctx=_CLEAN_GIT)
    assert prompt.index("# 可用技能") < prompt.index("记忆索引")


def test_prompt_no_memory_when_empty():
    memory = MagicMock(spec=["get_index"])
    memory.get_index.return_value = ""
    prompt = get_system_prompt(model="deepseek-v4-flash", memory=memory, git_ctx=_CLEAN_GIT)
    assert "记忆系统" in prompt
    assert "记忆索引" not in prompt


def test_prompt_environment_has_cwd():
    prompt = get_system_prompt(model="deepseek-v4-flash")
    assert "工作目录" in prompt


def test_prompt_skill_discipline():
    prompt = get_system_prompt(model="deepseek-v4-flash", git_ctx=_CLEAN_GIT)
    assert "# 技能（Skill）使用" in prompt
    assert "明显匹配" in prompt
    assert "SKILL.md" in prompt
    assert "第一件事" not in prompt  # 取消开口先加载一堆 skill 的强制绑架


def test_prompt_mcp_usage():
    # loongcli 核心提示应保持 MCP-无关：只给通用工具纪律，不硬编码具体 MCP 工具名/参数
    # （searxng 等工具的具体用法由各 MCP 自带描述提供）。直接查该节，避免误命中
    # 动态注入的 git 提交信息等无关内容。
    from loongcli.core.prompts import _mcp_usage_section
    section = _mcp_usage_section()
    assert "# 外部工具（MCP）" in section
    assert "搜索止损" in section
    assert "searxng" not in section   # 不耦合私有 MCP
    assert "language=" not in section


def test_prompt_identity_general_purpose():
    prompt = get_system_prompt(model="deepseek-v4-flash")
    assert "通用 AI Agent" in prompt
    assert "信息检索" in prompt


def test_prompt_identity_model_agnostic():
    # 身份不应硬编码具体 provider——loongcli 支持多 provider（动态模型名在环境节）。
    from loongcli.core.prompts import _identity_section
    assert "DeepSeek" not in _identity_section()
    assert "大语言模型" in _identity_section()


def test_prompt_critical_thinking_principles():
    # 通用推理原则：拉波波特法则（反稻草人）+ 同一思路失败两次止损（反 flailing）。
    prompt = get_system_prompt(model="deepseek-v4-flash")
    assert "拉波波特" in prompt
    assert "失败两次就停" in prompt


def test_prompt_compact_recovery_guidance():
    prompt = get_system_prompt(model="deepseek-v4-flash")
    assert "技能（skill）" in prompt
    assert "重新加载" in prompt


def test_prompt_content_accuracy_clause():
    """Must instruct against fabricating/inflating facts & numbers in output."""
    prompt = get_system_prompt(model="deepseek-v4-flash")
    assert "以来源为准" in prompt
    assert "不臆造" in prompt


def test_prompt_synthesis_discipline_clause():
    """主代理合成纪律：负面信号与矛盾证据如实呈现，不静默丢弃。"""
    prompt = get_system_prompt(model="deepseek-v4-flash", git_ctx=_CLEAN_GIT)
    assert "负面信号" in prompt
    assert "如实呈现" in prompt
    assert "静默丢弃" in prompt


def test_prompt_plan_usage():
    prompt = get_system_prompt(model="deepseek-v4-flash", git_ctx=_CLEAN_GIT)
    assert "计划（Plan）使用" in prompt
    assert "步骤粒度" in prompt
    assert "plan(complete)" in prompt
    assert "/goal" not in prompt
    assert "目标模式" not in prompt


def test_plan_field_rules_lightweight_and_no_forced_heavy_checkin():
    """轻量化计划流：不再强迫普通 3 步以上对话写四段式 approach 或每步 evidence JSON 打卡。"""
    from loongcli.tools.plan_tool import PlanTool
    props = PlanTool.parameters["properties"]
    assert "update" in props["operation"]["enum"]
    assert "可选" in props["approach"]["description"]
    assert "可选" in props["evidence"]["description"]
    assert "跳过理由" in props["step_output"]["description"]
    section = get_system_prompt(model="deepseek-v4-flash", git_ctx=_CLEAN_GIT).split("# 计划（Plan）使用", 1)[1].split("\n# ", 1)[0]
    assert "3 步以上的多步任务主动创建 plan" not in section
    assert 'operation="create"' in section
    assert "operation='create'" in PlanTool.description
    assert "plan(update)" in section
    assert "不强制打卡" in section


# ── 会话级快照族：前缀缓存的承重不变量 ────────────


class TestSessionPinnedSnapshots:
    """git_ctx / plan_text / memory_index 三个源固定后，系统提示词字节恒定。

    _rebuild_system_prompt 在计划执行期每轮触发且重拼整个提示词。这三个源
    任一每轮现采，messages[0] 就每轮都变，前缀缓存连同其后的全部对话历史
    一起作废。测试用「每次调用都返回不同值」的假源，验证固定住之后渲染仍
    字节一致——若哪天有人把某个源改回现采，这条会红。
    """

    def _drifting_memory(self):
        calls = {"n": 0}
        memory = MagicMock()

        def drift(max_bytes=25_000):
            calls["n"] += 1
            return f"- mem-{calls['n']} — 描述"

        memory.get_index = drift
        return memory, calls

    def _drifting_plan_store(self):
        calls = {"n": 0}
        store = MagicMock()

        def drift(*a, **kw):
            calls["n"] += 1
            return f"**Plan** ({calls['n']}/3 完成)"

        store.format_for_prompt = drift
        return store, calls

    def test_pinned_sources_keep_prompt_byte_stable(self, monkeypatch):
        from loongcli.core.git_context import GitContext

        git_calls: list[int] = []

        def drifting_git(cwd=None):
            git_calls.append(1)
            return GitContext(is_repo=True, branch=f"b{len(git_calls)}", main_branch="main")

        monkeypatch.setattr("loongcli.core.prompts.collect_git_context", drifting_git)
        memory, mem_calls = self._drifting_memory()
        store, plan_calls = self._drifting_plan_store()

        pinned = dict(
            git_ctx=GitContext(is_repo=True, branch="pinned", main_branch="main"),
            plan_text="**Plan** (0/3 完成)",
            memory_index="- mem-pinned — 描述",
        )
        first = get_system_prompt(model="m", memory=memory, plan_store=store, **pinned)
        second = get_system_prompt(model="m", memory=memory, plan_store=store, **pinned)

        assert first == second, "三个源都固定后，两次渲染必须字节一致"
        assert git_calls == [] and mem_calls["n"] == 0 and plan_calls["n"] == 0, (
            "传了快照就不该再去现采任何一个源"
        )

    def test_unpinned_sources_still_drift(self, monkeypatch):
        """不传则保持旧行为（现采）——供测试与一次性构建使用。"""
        from loongcli.core.git_context import GitContext

        monkeypatch.setattr(
            "loongcli.core.prompts.collect_git_context",
            lambda cwd=None: GitContext(is_repo=False),
        )
        memory, mem_calls = self._drifting_memory()
        a = get_system_prompt(model="m", memory=memory)
        b = get_system_prompt(model="m", memory=memory)
        assert a != b
        assert mem_calls["n"] == 2

    def test_snapshot_labels_present(self):
        """固定住就必须标注是快照，并指明拿最新状态的通道。"""
        memory = MagicMock()
        memory.get_index = lambda max_bytes=25_000: "- m — d"
        store = MagicMock()
        store.format_for_prompt = lambda *a, **kw: "**Plan** (0/1 完成)"
        prompt = get_system_prompt(
            model="m", memory=memory, plan_store=store,
            plan_text="**Plan** (0/1 完成)", memory_index="- m — d",
        )
        assert "会话开始时的快照" in prompt and "plan get" in prompt
        assert "会话开始时的快照" in prompt and "memorize 的返回值" in prompt


def test_prompt_includes_mcp_server_instructions_after_loong_md():
    """server 自带的 instructions 进系统提示（todo 33.1）；mock 返回非字符串时不进。"""
    mcp = MagicMock()
    mcp.get_instructions_section.return_value = "# MCP 服务说明\n## searxng\n用简洁关键词"
    prompt = get_system_prompt(model="deepseek-v4-flash", mcp=mcp, git_ctx=_CLEAN_GIT)
    assert "## searxng\n用简洁关键词" in prompt
    # 「# 环境」会撞上 LOONG.md 里的「## 环境与平台」，用环境段的完整开头定位
    assert prompt.index("# MCP 服务说明") < prompt.index("\n# 环境\n- 工作目录")
    bare = get_system_prompt(model="deepseek-v4-flash", mcp=MagicMock(), git_ctx=_CLEAN_GIT)
    assert "# MCP 服务说明" not in bare


def test_prompt_project_context_uses_generic_heading(monkeypatch):
    """项目指引段使用通用标题 `# 项目指引`，不再把 AGENTS.md 错标成 `(LOONG.md)`。"""
    monkeypatch.setattr(
        "loongcli.core.prompts.load_project_context",
        lambda: "<!-- AGENTS.md -->\n遵守测试规范",
    )
    prompt = get_system_prompt(model="deepseek-v4-flash", git_ctx=_CLEAN_GIT)
    assert "# 项目指引\n以下是项目维护者提供的指引，你必须遵守：\n\n<!-- AGENTS.md -->\n遵守测试规范" in prompt
    assert "# 项目指引 (LOONG.md)" not in prompt


def test_tools_section_warns_against_piping_into_tail_or_head():
    prompt = get_system_prompt(model="deepseek-v4-flash", git_ctx=_CLEAN_GIT)
    assert "| tail" in prompt and "| head" in prompt
    assert "吞掉真实退出码" in prompt


def test_prompt_bounds_full_disk_find_and_aligns_with_reference_files():
    """e2b5663e12db 回归：禁止无 -maxdepth 扫整盘根目录，且有参照文件时对齐其简洁度。"""
    prompt = get_system_prompt(model="deepseek-v4-flash", git_ctx=_CLEAN_GIT).split("# 项目指引\n", 1)[0]
    assert "-maxdepth" in prompt
    assert "全盘遍历" in prompt
    assert "参照文件或脚本" in prompt


def test_prompt_forbids_bypassing_user_channel_restrictions():
    """bb5ba35988f0 回归：用户指定的路径/跳板/范围限制不通时必须如实报错，严禁绕路外部探测。"""
    prompt = get_system_prompt(model="deepseek-v4-flash", git_ctx=_CLEAN_GIT).split("# 项目指引\n", 1)[0]
    assert "指定通道不通" in prompt
    assert "严禁擅自绕过用户限制" in prompt
    assert "外部第三方探测" in prompt


def test_prompt_memory_restraint_rules():
    """记忆提示词默认克制：绝大多数会话记 0 条，不再催模型每次纠正都立即保存。"""
    memory = MagicMock(spec=["get_index"])
    memory.get_index.return_value = ""
    prompt = get_system_prompt(model="deepseek-v4-flash", memory=memory, git_ctx=_CLEAN_GIT)
    assert "绝大多数会话应该记 0 条" in prompt
    assert "立即保存" not in prompt
    assert "污染全局库" in prompt


def test_prompt_and_exit_plan_mode_disambiguate_normal_vs_plan_mode():
    """fb654911eb8a 回归：明确仅在收到规划模式 <system-reminder> 时才调用 exit_plan_mode，普通模式下直接输出文字方案等批准。"""
    from loongcli.tools.exit_plan_mode import ExitPlanModeTool

    prompt = get_system_prompt(model="deepseek-v4-flash", git_ctx=_CLEAN_GIT).split("# 项目指引\n", 1)[0]
    assert "<system-reminder>当前处于规划模式" in prompt
    assert "不要调用 `exit_plan_mode`" in prompt
    assert "enter_plan_mode" not in prompt

    desc = ExitPlanModeTool.description
    assert "<system-reminder>当前处于规划模式" in desc
    assert "普通模式下不要调用" in desc
