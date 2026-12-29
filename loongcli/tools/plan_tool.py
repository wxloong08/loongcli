from __future__ import annotations
import json

from loongcli.tools.base import Tool
from loongcli.plan.store import PlanStore, Plan, PlanStep, STEP_STATUSES


class PlanTool(Tool):
    name = "plan"
    description = (
        "Manage persistent work plans that survive across sessions "
        "(必填 `operation` 参数：创建计划传 `operation='create'` 搭配 `title` 与 `steps`，"
        "推进传 `operation='update_step'`，完结传 `operation='complete'`). "
        "Use for multi-step tasks: create a plan, update step status as you work, "
        "mark completed when done. Active plans are shown at session start."
    )
    parameters = {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "enum": ["create", "update", "update_step", "get", "complete", "abandon", "list"],
                "description": (
                    "create: new plan with title+steps. "
                    "update: revise title/approach/steps of an active plan in place（也可传 step+description/criteria 修订单步）. "
                    "update_step: set step status/output（可顺带微调单步 description/criteria）. "
                    "get: show plan details. "
                    "complete/abandon: close a plan. "
                    "list: show all plans."
                ),
            },
            "plan_id": {
                "type": "string",
                "description": "Plan ID (required for update_step/complete/abandon; optional for update/get)",
            },
            "title": {
                "type": "string",
                "description": "Plan title (for create/update)",
            },
            "approach": {
                "type": "string",
                "description": (
                    "可选：简明方案摘要（Markdown，供复杂任务记录关键决定、范围取舍或待确认问题；简单任务可省略）。"
                ),
            },
            "steps": {
                "type": "array",
                "items": {
                    "anyOf": [
                        {"type": "string"},
                        {
                            "type": "object",
                            "properties": {
                                "description": {
                                    "type": "string",
                                    "description": "这一步做什么、产出什么（编码任务可具体到文件/函数）",
                                },
                                "criteria": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "maxItems": 5,
                                    "description": "可选：最多 5 条完成判据，方便复杂步骤自检。",
                                },
                            },
                            "required": ["description"],
                        },
                    ],
                },
                "description": "Steps (for create/update). 每步可直接写字符串，或写 {description, criteria?}。",
            },
            "description": {
                "type": "string",
                "description": "可选（for update_step / update）：微调该步骤的描述，不必重建整份计划。",
            },
            "criteria": {
                "type": "array",
                "items": {"type": "string"},
                "maxItems": 5,
                "description": "可选（for update_step / update）：替换该步骤的完成判据列表（最多 5 条）。",
            },
            "step": {
                "type": "integer",
                "description": "要更新的步骤编号，从 1 起，即计划里显示的编号（for update_step）",
            },
            "step_status": {
                "type": "string",
                "enum": list(STEP_STATUSES),
                "description": "New step status (for update_step)",
            },
            "step_output": {
                "type": "string",
                "description": "What was produced in this step (for update_step); 标 skipped 时必填跳过理由",
            },
            "evidence": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "criterion": {"type": "integer", "description": "判据编号，从 1 起"},
                        "text": {
                            "type": "string",
                            "description": "可选：补充证明该判据成立的简短说明（命令结果/文件位置等）。",
                        },
                    },
                    "required": ["criterion", "text"],
                },
                "description": "可选（for update_step）：为指定判据记录证据，不强制要求。",
            },
        },
        "required": ["operation"],
    }

    def __init__(self, plan_store: PlanStore):
        self._store = plan_store
        self._agent = None
        self._last_created: str | None = None

    def bind_agent(self, agent) -> None:
        """获知当前活跃计划——草稿覆盖时绝不误删已批准的计划。"""
        self._agent = agent

    async def execute(
        self,
        operation: str,
        plan_id: str | None = None,
        title: str | None = None,
        steps: list | None = None,
        step: int | None = None,
        step_status: str | None = None,
        step_output: str | None = None,
        evidence: list | None = None,
        approach: str | None = None,
        description: str | None = None,
        criteria: list | None = None,
    ) -> str:
        if operation == "create":
            return self._create(title, steps, approach)
        if operation in ("update", "revise", "update_plan"):
            return self._update(
                plan_id, title, steps, approach,
                step=step, description=description, criteria=criteria,
            )
        if operation == "update_step":
            return self._update_step(
                plan_id, step, step_status, step_output, evidence,
                description=description, criteria=criteria,
            )
        if operation == "get":
            return self._get(plan_id)
        if operation == "complete":
            return self._close(plan_id, "completed")
        if operation == "abandon":
            return self._close(plan_id, "abandoned")
        if operation == "list":
            return self._list()
        return f"错误：未知操作: {operation}"

    @staticmethod
    def _parse_steps(raw: list) -> tuple[list[PlanStep], str]:
        """把 create/update 的 steps 参数解析成 PlanStep；兼容纯字符串与 {description, criteria?}。"""
        parsed = []
        for i, item in enumerate(raw):
            if isinstance(item, str):
                desc = item.strip()
                if not desc:
                    return [], f"错误：步骤 {i + 1} 不能为空"
                parsed.append(PlanStep(index=i, description=desc, criteria=[]))
                continue
            if not isinstance(item, dict):
                return [], f"错误：步骤 {i + 1} 必须是字符串或包含 description 的对象"
            desc = str(item.get("description") or "").strip()
            raw_criteria = item.get("criteria")
            if raw_criteria is None:
                raw_criteria = []
            if not isinstance(raw_criteria, list):
                return [], f"错误：步骤 {i + 1} 的 criteria 必须是字符串数组（array）"
            criteria = [str(c).strip() for c in raw_criteria if str(c).strip()]
            if not desc:
                return [], f"错误：步骤 {i + 1} 缺 description"
            if len(criteria) > 5:
                return [], f"错误：步骤 {i + 1} 的 criteria 最多 5 条（现在 {len(criteria)} 条）"
            parsed.append(PlanStep(index=i, description=desc, criteria=criteria))
        return parsed, ""

    def _create(self, title: str | None, step_descs: list | None, approach: str | None = None) -> str:
        if not title:
            return "错误：需要 title"
        if not step_descs:
            return "错误：需要 steps"
        plan_steps, err = self._parse_steps(step_descs)
        if err:
            return err
        approach = (approach or "").strip()

        # 覆盖上一份未动工的草稿：规划阶段反复 create 属于正常迭代，但旧草稿会变成
        # 孤儿垃圾（真机：一轮连开三个 plan，两个成孤儿）。三重保护缺一不删——
        # 非当前活跃计划、状态 draft/active、所有步骤仍 pending（动过工的绝不删）。
        replaced = ""
        prev = self._last_created
        active_id = getattr(self._agent, "_active_plan_id", None) if self._agent else None
        if prev and prev != active_id:
            old = self._store.load(prev)
            if old and old.status in ("draft", "active") and all(s.status == "pending" for s in old.steps):
                self._store.delete(prev)
                replaced = f"（已覆盖未动工草稿 {prev}）"

        in_plan_mode = bool(self._agent and getattr(self._agent, "plan_mode", False) is True)
        plan = Plan(
            title=title,
            approach=approach,
            steps=plan_steps,
            status="draft" if in_plan_mode else "active",
        )
        self._store.save(plan)
        self._last_created = plan.id
        note = "（方案已保存，plan get 查看）" if approach else ""
        return f"计划已创建: {plan.id}{replaced}{note}\n{plan.format_summary()}"

    @staticmethod
    def _apply_step_revision(
        step: PlanStep, description: str | None, criteria: list | None,
    ) -> str:
        """原地微调单步的 description / criteria；校验失败返回错误串，成功返回空串。"""
        if description is not None:
            new_desc = str(description).strip()
            if not new_desc:
                return f"错误：步骤 {step.number} 的 description 不能为空"
            step.description = new_desc
        if criteria is not None:
            if not isinstance(criteria, list):
                return f"错误：步骤 {step.number} 的 criteria 必须是字符串数组（array）"
            new_criteria = [str(c).strip() for c in criteria if str(c).strip()]
            if len(new_criteria) > 5:
                return f"错误：步骤 {step.number} 的 criteria 最多 5 条（现在 {len(new_criteria)} 条）"
            if new_criteria != step.criteria:
                step.criteria = new_criteria
                step.evidence = [""] * len(new_criteria)
        return ""

    def _update(
        self,
        plan_id: str | None,
        title: str | None = None,
        step_descs: list | None = None,
        approach: str | None = None,
        *,
        step: int | None = None,
        description: str | None = None,
        criteria: list | None = None,
    ) -> str:
        """原位修订计划（title / approach / steps，或指定 step 微调单步），无需整份推倒重来。"""
        target_id = plan_id or self._last_created
        if not target_id:
            return "错误：需要 plan_id"
        plan = self._store.load(target_id)
        if not plan:
            return f"错误：未找到计划: {target_id}"
        if plan.status not in ("draft", "active"):
            return f"错误：计划 {target_id} 已关闭（状态：{plan.status}），不能再修改"
        if title is None and approach is None and step_descs is None and step is None:
            return "错误：请至少提供 title、approach、steps 或 step 之一进行修订"
        if step is not None and description is None and criteria is None:
            return "错误：指定 step 时请至少提供 description 或 criteria 之一"
        if title is not None:
            cleaned_title = title.strip()
            if not cleaned_title:
                return "错误：title 不能为空"
            plan.title = cleaned_title
        if approach is not None:
            plan.approach = approach.strip()
        if step_descs is not None:
            if not step_descs:
                return "错误：steps 不能为空"
            plan_steps, err = self._parse_steps(step_descs)
            if err:
                return err
            # 新旧步骤 description 相同时自动保留既有 status / output / criteria（含已有证据），优先同位匹配
            old_steps = plan.steps
            used_old: set[int] = set()
            for i, ns in enumerate(plan_steps):
                matched_idx: int | None = None
                if i < len(old_steps) and i not in used_old and old_steps[i].description == ns.description:
                    matched_idx = i
                else:
                    for j, cand in enumerate(old_steps):
                        if j not in used_old and cand.description == ns.description:
                            matched_idx = j
                            break
                if matched_idx is not None:
                    used_old.add(matched_idx)
                    old = old_steps[matched_idx]
                    ns.status = old.status
                    ns.output = old.output
                    if not ns.criteria and old.criteria:
                        ns.criteria = list(old.criteria)
                        ns.evidence = list(old.evidence)
                    elif ns.criteria == old.criteria:
                        ns.evidence = list(old.evidence)
            plan.steps = plan_steps
        if step is not None:
            if not plan.steps:
                return "错误：该计划没有任何步骤，无法更新"
            if isinstance(step, bool) or not isinstance(step, int) or not 1 <= step <= len(plan.steps):
                return f"错误：step {step} 超出范围（1-{len(plan.steps)}，从 1 起）"
            rev_err = self._apply_step_revision(plan.steps[step - 1], description, criteria)
            if rev_err:
                return rev_err
        self._store.save(plan)
        return f"计划 {plan.id} 已更新\n{plan.format_summary()}"

    def _update_step(
        self, plan_id: str | None, number: int | None,
        status: str | None, output: str | None, evidence: list | None = None,
        description: str | None = None, criteria: list | None = None,
    ) -> str:
        """number：步骤编号，从 1 起（对外编号一律从 1 起，见 PlanStep.number）。"""
        if not plan_id:
            return "错误：需要 plan_id"
        plan = self._store.load(plan_id)
        if not plan:
            return f"错误：未找到计划: {plan_id}"
        if plan.status not in ("draft", "active"):
            return f"错误：计划 {plan_id} 已关闭（状态：{plan.status}），不能再修改步骤"
        if status is not None and status not in STEP_STATUSES:
            return f"错误：无效的步骤状态 {status!r}，可选值：{' / '.join(STEP_STATUSES)}"
        in_plan_mode = bool(self._agent and getattr(self._agent, "plan_mode", False) is True)
        if (plan.status == "draft" or in_plan_mode) and status in ("in_progress", "completed", "skipped"):
            return (
                "错误：计划尚未批准执行，规划阶段不能推进步骤状态；"
                "如需调整步骤描述或判据请用 plan(operation='update')，"
                "待 exit_plan_mode 获批后再更新执行进度。"
            )
        if not plan.steps:
            return "错误：该计划没有任何步骤，无法更新"
        if number is None:
            return "错误：需要 step（步骤编号，从 1 起）"
        if not 1 <= number <= len(plan.steps):
            return f"错误：step {number} 超出范围（1-{len(plan.steps)}，从 1 起）"

        step = plan.steps[number - 1]
        rev_err = self._apply_step_revision(step, description, criteria)
        if rev_err:
            return rev_err
        if evidence and not step.criteria:
            return f"错误：步骤 {step.number} 没有定义判据，无需提交证据"
        # 先收证据：这次标完成即使被拒，已交的证据也留下，下次只补缺的那几条
        for item in evidence or []:
            if not isinstance(item, dict):
                return "错误：evidence 每项要写成 {\"criterion\": 判据编号, \"text\": 证据}"
            try:
                ci = int(item.get("criterion")) - 1          # 对外从 1 起
            except (TypeError, ValueError):
                ci = -1
            if not 0 <= ci < len(step.criteria):
                return (f"错误：判据编号 {item.get('criterion')} 超出范围"
                        f"（步骤 {step.number} 有 {len(step.criteria)} 条判据，编号 1-{len(step.criteria)}）")
            text = str(item.get("text") or "").strip()
            if text:
                step.evidence[ci] = text
        fresh_output = (output or "").strip()
        # 切换为 skipped 必须由本次调用显式提供跳过理由，禁止用历史残留的 step.output 蒙混过关
        skip_reason_ok = bool(fresh_output) or (step.status == "skipped" and bool(step.output.strip()))
        if fresh_output:
            step.output = output

        # 状态闸：跳过仍需写明理由；完成不再强制要求逐条 evidence JSON 打卡（轻量计划可直接标 completed）。
        rejected = ""
        if status == "skipped" and not skip_reason_ok:
            rejected = f"错误：步骤 {step.number} 未标跳过：需要在 step_output 写跳过理由"
        elif status:
            step.status = status
        self._store.save(plan)
        if rejected:
            return rejected

        # 回带完整计划而非只回进度计数：更新那一刻工具结果就把最新全貌送到模型眼前，
        # 而工具结果天然落在对话尾部、走前缀缓存、零额外代价。系统提示词里的活跃计划段
        # 因此不再携带 format_summary()——那段在 messages[0]，随进度改写它等于每完成
        # 一步就废掉整个前缀缓存（连同其后的全部对话历史）。信息在产生的那一刻送到，
        # 好过事后每轮补一遍。
        done, total = plan.progress()
        return (
            f"步骤 {step.number} 已更新 → {step.status}（进度 {done}/{total}）\n\n"
            f"{plan.format_summary()}"
        )

    def _get(self, plan_id: str | None) -> str:
        if not plan_id:
            # 纯只读查询，不走 get_active_plans() 以免把刚完成最后一步的计划静默关单写盘
            active = self._store.list_plans(status="active")
            if not active:
                return "没有活跃计划"
            return "\n\n".join(p.format_summary() for p in active)
        plan = self._store.load(plan_id)
        if not plan:
            return f"错误：未找到计划: {plan_id}"
        summary = plan.format_summary(show_evidence=True)
        if plan.approach.strip():
            return f"## 方案\n{plan.approach.strip()}\n\n## 步骤\n{summary}"
        return summary

    def _close(self, plan_id: str | None, new_status: str) -> str:
        if not plan_id:
            return "错误：需要 plan_id"
        plan = self._store.load(plan_id)
        if not plan:
            return f"错误：未找到计划: {plan_id}"
        # 完成闸：此前 complete 无条件接受，「完成」= 模型自称完成（dogfood 三轮都漏了计划里写明的判据）。
        # 放弃（abandon）不设闸。
        if new_status == "completed":
            problems = plan.closure_problems()
            if problems:
                return (
                    f"错误：计划 {plan_id} 不能标为完成：\n" + "\n".join(f"- {p}" for p in problems)
                    + "\n完成剩余步骤后再 complete；确实做不了的步骤标 skipped 并写理由。"
                )
        plan.status = new_status
        self._store.save(plan)
        if self._agent is not None and getattr(self._agent, "_active_plan_id", None) == plan.id:
            self._agent._active_plan_id = None
        done, total = plan.progress()
        return f"计划 {plan_id} 已标记为 {new_status} ({done}/{total} 步骤完成)"

    def _list(self) -> str:
        plans = self._store.list_plans()
        if not plans:
            return "没有计划"
        lines = []
        for p in plans:
            done, total = p.progress()
            lines.append(f"- [{p.status}] {p.id}: {p.title} ({done}/{total})")
        return "\n".join(lines)
