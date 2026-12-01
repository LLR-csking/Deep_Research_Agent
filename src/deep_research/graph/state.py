"""DeepResearch Agent 全局状态定义（贯穿 Day 1 ~ Day 6 完整项目）。

设计要点：
1. 使用 total=False 让 Day 1 / Day 3 仅传 messages 时保持 100% 向后兼容；
2. 需要「跨节点累积追加」的字段（messages / notes / structured_notes）必须用 Annotated + Reducer；
3. 需要「每轮覆盖更新」的字段（pending_queries / raw_findings / draft_report / revision_count）不加 Reducer；
4. 将 revision_count 与 max_revisions 放进 State，在条件边里实现「反思软熔断」，既防死循环又保底输出报告。
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class ResearchState(TypedDict, total=False):
    """DeepResearch 五节点状态图共享状态。"""

    # --- 基础对话消息（Day 1 / Day 3 复用）---
    messages: Annotated[list[BaseMessage], add_messages]

    # --- Planner（规划）阶段 ---
    topic: str
    plan: list[str]
    # 当前轮次待 Researcher 检索的子问题（第 1 轮 = plan；被打回反思时 = 缺口补查问题）
    pending_queries: list[str]

    # --- Researcher（检索）阶段 ---
    # 本轮原始检索候选（每轮覆盖，经 NoteKeeper 压缩后立即清空，避免原文污染上下文！）
    raw_findings: list[dict[str, Any]]

    # --- NoteKeeper（GSSC 压缩）阶段 ---
    # 跨轮累积的精炼笔记（文本版 + 结构化 ResearchNote 字典版）
    notes: Annotated[list[str], operator.add]
    structured_notes: Annotated[list[dict[str, Any]], operator.add]

    # --- Writer & Reflector（写作与反思闭环）阶段 ---
    draft_report: str
    critique: str
    is_approved: bool
    revision_count: int
    max_revisions: int

    # --- 产出落盘与量化评测指标（供 Day 5 SSE 展示 & Day 6 量化评测直接读取）---
    saved_report_path: str
    metrics: dict[str, Any]
