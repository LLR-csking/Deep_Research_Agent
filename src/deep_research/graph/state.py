"""DeepResearch Agent 全局状态定义。

设计要点：
1. 使用 total=False 兼顾轻量对话与完整五节点深度研究流程；
2. 跨节点累积追加字段（messages / notes / structured_notes）使用 Annotated + Reducer；
3. 按轮次覆盖更新字段（pending_queries / raw_findings / draft_report / revision_count）不加 Reducer；
4. 通过 revision_count 与 max_revisions 在条件边中实现反思软熔断，防死循环并保障优雅交付。
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class ResearchState(TypedDict, total=False):
    """DeepResearch 五节点状态图共享状态。"""

    # --- 基础对话消息与三层记忆上下文（v2.0） ---
    messages: Annotated[list[BaseMessage], add_messages]
    user_id: str
    team_id: str
    recalled_memories: list[dict[str, Any]]
    memory_context: str

    # --- 前置意图识别与复杂度路由（v2.0） ---
    force_mode: str
    route_decision: str
    route_reason: str
    clarifying_questions: list[str]

    # --- Planner（规划）阶段 ---
    topic: str
    plan: list[str]
    # 当前轮次待 Researcher 检索的子问题（第 1 轮 = plan；被打回反思时 = 缺口补查问题）
    pending_queries: list[str]

    # --- Researcher（检索）阶段 ---
    # 本轮原始检索候选（每轮覆盖，经 NoteKeeper 压缩后立即清空，避免原文污染上下文）
    raw_findings: list[dict[str, Any]]

    # --- NoteKeeper（GSSC 压缩）阶段 ---
    # 跨轮累积的精炼笔记（Markdown 文本版 + 结构化 ResearchNote 字典版）
    notes: Annotated[list[str], operator.add]
    structured_notes: Annotated[list[dict[str, Any]], operator.add]

    # --- Writer & Reflector（写作与反思闭环）阶段 ---
    draft_report: str
    critique: str
    is_approved: bool
    revision_count: int
    max_revisions: int

    # --- 产出落盘与运行指标（供 SSE 展示与自动化评测读取）---
    saved_report_path: str
    metrics: dict[str, Any]
