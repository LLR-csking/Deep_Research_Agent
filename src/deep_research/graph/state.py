"""DeepResearch Agent 全局状态定义（极简垂直 6 节点架构）。

设计要点：
1. 原始检索长文绝不进入 State（由 Researcher 节点内部直接提炼为精炼 ResearchNote），
   避免大体积原始网页反复序列化污染 L1 SQLite Checkpointer；
2. 跨节点累积追加字段（messages / notes / structured_notes）使用 Annotated + Reducer；
3. 按轮次覆盖更新字段（pending_queries / draft_report / revision_count）不加 Reducer；
4. 通过 revision_count 与 max_revisions 在条件边中实现反思软熔断，防死循环并保障优雅交付。
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class ResearchState(TypedDict, total=False):
    """DeepResearch 状态图共享状态（仅保留轻量结构化数据）。"""

    # --- 基础对话消息与记忆输入（供横切 ContextManager 统一 Gather） ---
    messages: Annotated[list[BaseMessage], add_messages]
    user_id: str
    team_id: str
    l0_history: list[dict[str, Any]]
    last_assistant_reply: str
    recalled_memories: list[dict[str, Any]]

    # --- 前置 3 路垂直路由（direct_context / simple_rag / deep_research） ---
    force_mode: str
    enable_hyde: bool
    raw_topic: str
    route_decision: str
    route_reason: str
    skipped_rag: bool

    # --- Planner（规划）阶段 ---
    topic: str
    plan: list[str]
    # 当前轮次待 Researcher 检索的子问题（第 1 轮 = plan；被打回反思时 = 缺口补查问题）
    pending_queries: list[str]

    # --- Researcher（并发检索 + 证据去噪提炼一体化）阶段 ---
    # 跨轮累积的精炼笔记（原始检索长文在节点内用完即弃，绝不滞留 State！）
    notes: Annotated[list[str], operator.add]
    structured_notes: Annotated[list[dict[str, Any]], operator.add]

    # --- Writer & Reflector（写作与反思闭环）阶段 ---
    draft_report: str
    critique: str
    is_approved: bool
    revision_count: int
    max_revisions: int

    # --- 产出落盘与运行指标 ---
    saved_report_path: str
    metrics: dict[str, Any]
