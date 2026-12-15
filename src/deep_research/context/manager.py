"""GSSC 横切上下文管理服务（ContextManager）。

设计理念（业务图 × 基础设施解耦）：
- 上下文管理属于横切关注点（Cross-Cutting Service），不占 LangGraph 独立节点，
  供 Planner / FastRAG / Writer / Reflector 在每次调用 LLM 前按需调用，避免大段 Prompt 污染 L1 Checkpointer。
- 严格落地完整 GSSC 四阶段闭环，并用「结构化槽位对象」解决“先 Structure 后 Compress 容易误截断安全边界”的暗坑：
  1. Gather（汇集）：统一汇集 L0 近期对话历史、L2 长期记忆、本轮检索笔记/上轮回复、最新反思意见；
  2. Select（筛选）：多轮历史拆分为「最近 2 轮原文（保指代连贯）」与「更早轮次」；对 L2 记忆与笔记去重；
  3. Structure（结构化）：为不可信外部文本套上 XML 沙箱，组装为带优先级的 4 槽位 `StructuredContext`（非死字符串）；
  4. Compress（预算驱动压缩）：检查总 Token 是否超预算——未超限则零额外开销直接 U 型渲染；
     超限时按优先级定向压缩（先将更早轮次压成滚动摘要，再按预算裁剪低优先级中间笔记），
     绝不破坏系统指令、XML 沙箱闭合标签与尾部高注意力约束。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal, Sequence

from deep_research.config import chat_complete_text
from deep_research.context.compressor import (
    ResearchNote,
    count_tokens,
    truncate_to_tokens,
)
from deep_research.memory.schemas import ConversationLogEntry, RecalledMemory
from deep_research.security.guard import (
    scan_and_sanitize_prompt_injection,
    wrap_untrusted_data,
)

logger = logging.getLogger("deep_research.context.manager")


@dataclass
class GatheredContext:
    """GSSC Step 1 (Gather) 产出：全量候选上下文原始集合。"""

    user_query: str
    raw_user_query: str = ""
    l0_history: list[ConversationLogEntry] = field(default_factory=list)
    l2_memories: list[RecalledMemory] = field(default_factory=list)
    notes: list[ResearchNote] = field(default_factory=list)
    last_assistant_reply: str = ""
    latest_critique: str = ""


@dataclass
class SelectedContext:
    """GSSC Step 2 (Select) 产出：完成去重、去噪与近/远端对话切分的有效上下文。"""

    user_query: str
    raw_user_query: str
    recent_turns: list[ConversationLogEntry] = field(default_factory=list)
    older_turns: list[ConversationLogEntry] = field(default_factory=list)
    memories: list[RecalledMemory] = field(default_factory=list)
    notes: list[ResearchNote] = field(default_factory=list)
    last_assistant_reply: str = ""
    latest_critique: str = ""


@dataclass
class StructuredContext:
    """GSSC Step 3 (Structure) 产出：带 XML 安全沙箱与优先级标记的 4 槽位对象（非平铺死字符串）。"""

    mode: Literal["research", "followup", "planner", "fast_rag"]
    # 槽位 1（头部高注意力区）：L2 长期记忆画像
    slot_l2_memory: str = ""
    # 槽位 2（中前段）：更早轮次对话（可压缩为滚动摘要）+ 最近 2 轮原文（尽量保留）
    older_history_lines: list[str] = field(default_factory=list)
    recent_history_block: str = ""
    # 槽位 3（中段）：U 型排布的研究笔记或上轮报告（middle_notes 可按预算裁剪）
    head_evidence: str = ""
    middle_evidence: list[str] = field(default_factory=list)
    tail_evidence: str = ""
    # 槽位 4（尾部高注意力区，受保护绝不截断）：当前目标 + 最新反思要求 + 硬约束
    goal_header: str = ""
    tail_constraints: str = ""


@dataclass
class ContextBudgetReport:
    """GSSC Step 4 (Compress) 预算审计报告，用于可观测性与量化指标记录。"""

    budget_tokens: int
    before_tokens: int
    final_tokens: int
    was_compressed: bool = False
    compressed_older_history: bool = False
    dropped_middle_notes: int = 0


class ContextManager:
    """横切 GSSC 上下文管理器：统一服务于 Planner / FastRAG / Writer / Reflector。"""

    def __init__(self, *, summarize_temperature: float = 0.1) -> None:
        self._summarize_temperature = summarize_temperature

    # ========================================================================
    # Step 1: Gather —— 统一汇集 L0 历史、L2 记忆、研究笔记与反思意见
    # ========================================================================

    def gather(
        self,
        *,
        user_query: str,
        raw_user_query: str = "",
        l0_history: Sequence[ConversationLogEntry] = (),
        l2_memories: Sequence[RecalledMemory] = (),
        notes: Sequence[ResearchNote] = (),
        last_assistant_reply: str = "",
        latest_critique: str = "",
    ) -> GatheredContext:
        return GatheredContext(
            user_query=user_query.strip(),
            raw_user_query=(raw_user_query or user_query).strip(),
            l0_history=list(l0_history),
            l2_memories=list(l2_memories),
            notes=list(notes),
            last_assistant_reply=(last_assistant_reply or "").strip(),
            latest_critique=(latest_critique or "").strip(),
        )

    # ========================================================================
    # Step 2: Select —— 近端保原文/远端待压缩 + L2 与笔记去重
    # ========================================================================

    def select(
        self,
        gathered: GatheredContext,
        *,
        recent_messages_keep: int = 4,
        max_memories: int = 4,
    ) -> SelectedContext:
        # 1. 多轮历史按时间局部性切分为「最近 2 轮（4 条消息）原文」与「更早轮次」
        hist = gathered.l0_history
        if recent_messages_keep > 0 and len(hist) > recent_messages_keep:
            older_turns = hist[:-recent_messages_keep]
            recent_turns = hist[-recent_messages_keep:]
        else:
            older_turns = []
            recent_turns = list(hist)

        # 2. L2 长期记忆按 ID 去重并按综合分截断
        seen_mem_ids: set[int] = set()
        selected_mems: list[RecalledMemory] = []
        for m in sorted(gathered.l2_memories, key=lambda x: x.final_score, reverse=True):
            if m.record.id in seen_mem_ids:
                continue
            seen_mem_ids.add(m.record.id)
            selected_mems.append(m)
            if len(selected_mems) >= max_memories:
                break

        # 3. 研究笔记按子问题去重（保留最新一轮提炼结果）
        dedup_notes: list[ResearchNote] = []
        seen_subq: set[str] = set()
        for note in reversed(gathered.notes):
            key = note.sub_question.strip().lower()
            if key in seen_subq:
                continue
            seen_subq.add(key)
            dedup_notes.append(note)
        dedup_notes.reverse()

        return SelectedContext(
            user_query=gathered.user_query,
            raw_user_query=gathered.raw_user_query,
            recent_turns=recent_turns,
            older_turns=older_turns,
            memories=selected_mems,
            notes=dedup_notes,
            last_assistant_reply=gathered.last_assistant_reply,
            latest_critique=gathered.latest_critique,
        )

    # ========================================================================
    # Step 3: Structure —— 构造带 XML 安全沙箱与 U 型优先级的 4 槽位对象
    # ========================================================================

    @staticmethod
    def _format_turn_line(entry: ConversationLogEntry, max_chars: int = 360) -> str:
        role_label = "用户" if entry.role == "user" else "助手"
        text = entry.content.strip().replace("\n", " ")
        if len(text) > max_chars:
            text = text[:max_chars] + "..."
        return f"- [{role_label}] {text}"

    def structure(
        self,
        selected: SelectedContext,
        *,
        mode: Literal["research", "followup", "planner", "fast_rag"] = "research",
    ) -> StructuredContext:
        # 槽位 1：L2 长期记忆（包裹在不可信记忆沙箱内）
        slot_l2 = ""
        if selected.memories:
            mem_lines = [
                f"- [Mem-{m.record.id}|{m.record.scope}/{m.record.memory_type}|分={m.final_score:.2f}] {m.record.content}"
                for m in selected.memories
            ]
            slot_l2 = wrap_untrusted_data("\n".join(mem_lines), tag="untrusted_memory")

        # 槽位 2：更早历史（列表，超预算时定向压成滚动摘要）+ 最近 2 轮原文（滑动窗口）
        older_lines = [self._format_turn_line(e, max_chars=260) for e in selected.older_turns]
        recent_block = ""
        if selected.recent_turns:
            recent_text = "\n".join(self._format_turn_line(e, max_chars=420) for e in selected.recent_turns)
            recent_block = wrap_untrusted_data(recent_text, tag="recent_conversation")

        # 槽位 3 & 4：按调用场景组织 U 型证据槽位与尾部硬约束
        head_ev = ""
        mid_ev: list[str] = []
        tail_ev = ""
        goal_header = f"# 当前研究目标\n{selected.user_query}"
        tail_parts: list[str] = []

        if mode == "research":
            if selected.notes:
                head_ev = selected.notes[0].to_markdown()
                if len(selected.notes) > 1:
                    tail_ev = selected.notes[-1].to_markdown()
                if len(selected.notes) > 2:
                    mid_ev = [n.to_markdown() for n in selected.notes[1:-1]]
            if selected.latest_critique:
                tail_parts.append(f"# 最新反思与补充要求（最高优先级）\n{selected.latest_critique}")
            tail_parts.append(
                "# 写作硬约束\n"
                "1. 仅基于上述笔记中的事实撰写回答，严禁凭空捏造；\n"
                "2. 关键论点必须保留方括号来源引用（如 [Doc-04]、[MCP-R1Q1]）；\n"
                "3. 若现有资料仍不足以回答某部分，请明确指出信息缺口。"
            )

        elif mode == "followup":
            goal_header = f"# 当前上下文指令\n{selected.raw_user_query}"
            if selected.last_assistant_reply:
                safe_prev = scan_and_sanitize_prompt_injection(
                    selected.last_assistant_reply, neutralize=True
                ).sanitized_text
                head_ev = wrap_untrusted_data(safe_prev, tag="previous_report")
            tail_parts.append(
                "# 上下文响应硬约束\n"
                "1. 若用户要求对 <previous_report> 进行精简、改写、表格化或翻译，严格忠实于原文事实与 [Doc-xx] 来源标签，严禁捏造新数字；\n"
                "2. 若属于非研究类轻寒暄或极度宽泛的模糊需求，简洁礼貌回应并引导用户补充具体技术主题、报错码或对比维度。"
            )

        elif mode == "planner":
            tail_parts.append(
                "# 规划提示\n"
                "结合上述长期偏好与最近对话背景，将当前研究目标拆解为 2-3 个互不重叠、可直接检索的子问题。"
            )

        elif mode == "fast_rag":
            tail_parts.append(
                "# 单跳检索写作硬约束\n"
                "1. 直击要点、层次清晰，严格保留 [Doc-xx] 来源标注；\n"
                "2. 若资料缺失目标实体/数据，必须诚实声明信息缺口，严禁编造。"
            )

        return StructuredContext(
            mode=mode,
            slot_l2_memory=slot_l2,
            older_history_lines=older_lines,
            recent_history_block=recent_block,
            head_evidence=head_ev,
            middle_evidence=mid_ev,
            tail_evidence=tail_ev,
            goal_header=goal_header,
            tail_constraints="\n\n".join(tail_parts),
        )

    # ========================================================================
    # Step 4: Compress —— 全局 Token 预算审计 + 按槽位优先级定向压缩
    # ========================================================================

    def _summarize_older_history(self, older_lines: list[str], max_tokens: int = 240) -> str:
        """将超预算的早期历史轮次压缩为紧凑滚动摘要（失败时降级截断）。"""
        joined = "\n".join(older_lines)
        if count_tokens(joined) <= max_tokens:
            return joined
        try:
            summary = chat_complete_text(
                [
                    {
                        "role": "system",
                        "content": (
                            "请将以下早期多轮对话压缩成 3-5 条极简事实摘要（<=120字），"
                            "保留关键技术实体、报错码与已达成的结论，剔除寒暄与重复表述。"
                        ),
                    },
                    {"role": "user", "content": joined[:2500]},
                ],
                temperature=self._summarize_temperature,
                reasoning_effort="low",
            )
            return truncate_to_tokens(summary.strip(), max_tokens)
        except Exception as exc:
            logger.warning("早期对话滚动摘要压缩失败，降级为预算截断: %s", exc)
            return truncate_to_tokens(joined, max_tokens)

    @staticmethod
    def _render_slots(
        *,
        slot_l2: str,
        older_history_block: str,
        recent_history_block: str,
        goal_header: str,
        evidence_blocks: list[str],
        tail_constraints: str,
    ) -> str:
        """按 U 型注意力布局渲染 4 槽位：头部(L2+目标) -> 中前(早期摘要) -> 中段(证据) -> 尾部(近期对话+硬约束)。"""
        parts: list[str] = []
        if slot_l2:
            parts.append(f"# 用户长期记忆（L2）\n{slot_l2}")
        if goal_header:
            parts.append(goal_header)
        if older_history_block:
            parts.append(f"# 早期对话滚动摘要（L0）\n{older_history_block}")
        if evidence_blocks:
            parts.append("# 结构化研究证据\n" + "\n\n".join(evidence_blocks))
        if recent_history_block:
            parts.append(f"# 当前窗口最近对话（L0 滑动窗口）\n{recent_history_block}")
        if tail_constraints:
            parts.append(tail_constraints)
        return "\n\n".join(p for p in parts if p)

    def compress(
        self,
        structured: StructuredContext,
        *,
        token_budget: int = 1800,
    ) -> tuple[str, ContextBudgetReport]:
        """对 StructuredContext 做预算检查：未超预算零开销渲染；超预算按槽位优先级定向压缩。"""
        older_raw = (
            wrap_untrusted_data("\n".join(structured.older_history_lines), tag="older_conversation")
            if structured.older_history_lines
            else ""
        )
        full_evidence = [
            b for b in [structured.head_evidence, *structured.middle_evidence, structured.tail_evidence] if b
        ]

        full_rendered = self._render_slots(
            slot_l2=structured.slot_l2_memory,
            older_history_block=older_raw,
            recent_history_block=structured.recent_history_block,
            goal_header=structured.goal_header,
            evidence_blocks=full_evidence,
            tail_constraints=structured.tail_constraints,
        )
        before_tokens = count_tokens(full_rendered)

        # 未超预算：直接原样输出，零额外压缩开销！
        if before_tokens <= token_budget:
            return (
                full_rendered,
                ContextBudgetReport(
                    budget_tokens=token_budget,
                    before_tokens=before_tokens,
                    final_tokens=before_tokens,
                    was_compressed=False,
                ),
            )

        # 超预算策略 1：优先将「更早轮次对话」压成紧凑滚动摘要
        compressed_older = False
        older_block = older_raw
        if structured.older_history_lines:
            summary_text = self._summarize_older_history(structured.older_history_lines, max_tokens=220)
            older_block = wrap_untrusted_data(summary_text, tag="older_conversation_summary")
            compressed_older = True

        # 超预算策略 2：若固定壳层（含近期对话）仍逼近或超过预算，先在 XML 沙箱内部安全收紧近期对话块
        recent_block = structured.recent_history_block
        if recent_block:
            max_recent_tok = max(120, int(token_budget * 0.28))
            if count_tokens(recent_block) > max_recent_tok:
                inner = recent_block.replace("<recent_conversation>\n", "").replace("\n</recent_conversation>", "")
                recent_block = wrap_untrusted_data(
                    truncate_to_tokens(inner, max_recent_tok - 16),
                    tag="recent_conversation",
                )

        # 超预算策略 3：绝不触碰头部 L2 / XML 边界与尾部反思约束，按剩余预算装配 U 型证据槽位
        fixed_shell = self._render_slots(
            slot_l2=structured.slot_l2_memory,
            older_history_block=older_block,
            recent_history_block=recent_block,
            goal_header=structured.goal_header,
            evidence_blocks=[],
            tail_constraints=structured.tail_constraints,
        )
        remaining = max(0, token_budget - count_tokens(fixed_shell))

        kept_head = ""
        kept_tail = ""
        kept_middle: list[str] = []
        dropped = 0

        if structured.head_evidence:
            cost = count_tokens(structured.head_evidence)
            if cost <= remaining:
                kept_head = structured.head_evidence
                remaining -= cost
            elif remaining >= 120:
                kept_head = truncate_to_tokens(structured.head_evidence, remaining)
                remaining = 0
            else:
                dropped += 1

        if structured.tail_evidence:
            cost = count_tokens(structured.tail_evidence)
            if cost <= remaining:
                kept_tail = structured.tail_evidence
                remaining -= cost
            else:
                dropped += 1

        for m_ev in structured.middle_evidence:
            cost = count_tokens(m_ev)
            if cost <= remaining:
                kept_middle.append(m_ev)
                remaining -= cost
            else:
                dropped += 1

        final_evidence = [b for b in [kept_head, *kept_middle, kept_tail] if b]
        final_prompt = self._render_slots(
            slot_l2=structured.slot_l2_memory,
            older_history_block=older_block,
            recent_history_block=recent_block,
            goal_header=structured.goal_header,
            evidence_blocks=final_evidence,
            tail_constraints=structured.tail_constraints,
        )
        final_tokens = count_tokens(final_prompt)

        return (
            final_prompt,
            ContextBudgetReport(
                budget_tokens=token_budget,
                before_tokens=before_tokens,
                final_tokens=final_tokens,
                was_compressed=True,
                compressed_older_history=compressed_older,
                dropped_middle_notes=dropped,
            ),
        )

    # ========================================================================
    # 便捷一站式入口：供各 LLM 节点按场景调用完整 GSSC 闭环
    # ========================================================================

    def build_context(
        self,
        *,
        mode: Literal["research", "followup", "planner", "fast_rag"],
        user_query: str,
        raw_user_query: str = "",
        l0_history: Sequence[ConversationLogEntry] = (),
        l2_memories: Sequence[RecalledMemory] = (),
        notes: Sequence[ResearchNote] = (),
        last_assistant_reply: str = "",
        latest_critique: str = "",
        token_budget: int = 1800,
    ) -> tuple[str, ContextBudgetReport]:
        """一键执行 Gather -> Select -> Structure -> Compress 并返回最终 Prompt 与预算审计报告。"""
        gathered = self.gather(
            user_query=user_query,
            raw_user_query=raw_user_query,
            l0_history=l0_history,
            l2_memories=l2_memories,
            notes=notes,
            last_assistant_reply=last_assistant_reply,
            latest_critique=latest_critique,
        )
        selected = self.select(gathered)
        structured = self.structure(selected, mode=mode)
        return self.compress(structured, token_budget=token_budget)
