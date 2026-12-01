"""Day 4 核心引擎：DeepResearch 五节点有向状态图（串联 Day 1~3 全部积木）。

完整闭环：
    START -> planner -> researcher -> note_keeper -> writer -> reflector
                             ▲                                     │
                             └──── (不达标且未超 max_revisions) ─────┘
                                                                   ▼ (达标或触发软熔断 -> MCP 落盘)
                                                                  END

架构亮点（Day 5 FastAPI SSE & Day 6 自动化评测直接复用）：
1. 双路证据检索：Researcher 同时调用 Day 2 HybridRetriever（BM25+向量+RRF+Rerank）与 Day 3 MCP Server（web_search）；
2. GSSC 上下文工程：NoteKeeper 筛选去噪并压缩为带 [Doc-ID]/[MCP-ID] 溯源的 ResearchNote，原始长文用完即弃；
3. U 型注意力写作：Writer 调用 build_context_window 按 Token 预算与首尾高注意力布局生成报告；
4. 双层防死循环：State 维护 revision_count / max_revisions 软熔断（优雅落盘输出）+ LangGraph recursion_limit 硬熔断；
5. 原生流式支持：对外提供 stream_deep_research() 异步生成器，基于 graph.astream 逐节点推送进度事件。
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any, Literal, TypeVar

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, ValidationError

from deep_research.config import chat_complete_text
from deep_research.context.compressor import ContextCompressor, ResearchNote
from deep_research.graph.state import ResearchState
from deep_research.mcp_client.bridge import MCPToolBridge
from deep_research.rag.corpus import get_default_knowledge_corpus
from deep_research.rag.hybrid_retriever import (
    DocumentChunk,
    HybridRetriever,
    LLMReranker,
    RetrievalResult,
)

logger = logging.getLogger("deep_research.graph")

TModel = TypeVar("TModel", bound=BaseModel)


# ============================================================================
# 1. 结构化输出 Pydantic 模型（Planner 规划 + Reflector 审查）
# ============================================================================

class _ResearchPlan(BaseModel):
    sub_questions: list[str] = Field(
        ...,
        min_length=2,
        max_length=4,
        description="2~3 个互不重叠、可直接用于检索的子研究问题",
    )


class _ReflectionResult(BaseModel):
    approved: bool = Field(..., description="报告是否覆盖全部子问题且引用充分，True=通过，False=需补查")
    score: float = Field(..., ge=0.0, le=10.0, description="综合质量评分 0~10")
    critique: str = Field(..., description="具体的审查意见：指明缺失维度、引用缺口或改进建议")
    follow_up_queries: list[str] = Field(
        default_factory=list,
        description="若 approved=False，给出 1~2 个精准的补查检索问题；通过则为空列表",
    )


def _strip_json_fences(raw: str) -> str:
    return re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.DOTALL).strip()


async def _call_llm_text(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
    reasoning_effort: str = "low",
) -> str:
    """在独立线程中调用同步 OpenAI SDK，并通过 reasoning_effort 控制快慢思考耗时。"""
    return await asyncio.to_thread(
        chat_complete_text,
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        reasoning_effort=reasoning_effort,
    )


async def _call_llm_json(
    system_prompt: str,
    user_prompt: str,
    schema_cls: type[TModel],
    temperature: float = 0.1,
) -> TModel:
    raw = await _call_llm_text(system_prompt, user_prompt, temperature=temperature)
    cleaned = _strip_json_fences(raw)
    return schema_cls.model_validate(json.loads(cleaned))


def _serialize_hit(hit: RetrievalResult) -> dict[str, Any]:
    """将 RetrievalResult 转为纯 JSON 可序列化字典存入 LangGraph State（兼容 Checkpointer 存盘）。"""
    return {
        "doc_id": hit.chunk.doc_id,
        "title": hit.chunk.title,
        "content": hit.chunk.content,
        "source": hit.chunk.source,
        "bm25_rank": hit.bm25_rank,
        "vector_rank": hit.vector_rank,
        "rrf_score": hit.rrf_score,
        "rerank_score": hit.rerank_score,
        "rerank_reason": hit.rerank_reason,
    }


def _deserialize_hit(item: dict[str, Any]) -> RetrievalResult:
    chunk = DocumentChunk(
        doc_id=item["doc_id"],
        title=item["title"],
        content=item["content"],
        source=item.get("source", "unknown"),
    )
    return RetrievalResult(
        chunk=chunk,
        bm25_rank=item.get("bm25_rank"),
        vector_rank=item.get("vector_rank"),
        rrf_score=float(item.get("rrf_score", 0.0)),
        rerank_score=item.get("rerank_score"),
        rerank_reason=item.get("rerank_reason", ""),
    )


def _slugify_topic(topic: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9\u4e00-\u9fff]+", "_", topic).strip("_")
    return (safe[:36] or "deep_research_report") + "_report"


# ============================================================================
# 2. 组装五节点 DeepResearch LangGraph 状态图
# ============================================================================

def build_deep_research_graph(
    retriever: HybridRetriever,
    compressor: ContextCompressor,
    mcp_bridge: MCPToolBridge,
    *,
    writer_token_budget: int = 1800,
    enable_checkpointer: bool = True,
):
    """构建并编译五节点 DeepResearch 状态图。"""

    # ------------------------------------------------------------------
    # Node 1: Planner —— 将复杂课题拆解为 2~3 个结构化子问题
    # ------------------------------------------------------------------
    async def planner_node(state: ResearchState) -> dict[str, Any]:
        topic = state["topic"]
        system_prompt = (
            "你是资深 AI 研究规划师（Planner）。请把用户的复杂研究课题拆解为 2~3 个清晰、互不重叠、可直接用于检索的子问题。\n"
            "要求：\n"
            "1. 覆盖核心原理、工程架构/对比权衡、落地痛点或量化效果等不同侧面；\n"
            "2. 严格输出合法 JSON（不要 Markdown 代码块围栏）：\n"
            '{"sub_questions": ["子问题1", "子问题2", "子问题3"]}'
        )
        try:
            plan_obj = await _call_llm_json(
                system_prompt,
                f"研究课题：{topic}",
                _ResearchPlan,
                temperature=0.2,
            )
            sub_questions = plan_obj.sub_questions[:3]
        except (json.JSONDecodeError, ValidationError, Exception) as exc:
            logger.warning("Planner JSON 解析失败，使用保底拆分策略: %s", exc)
            sub_questions = [
                f"{topic} 的核心原理与架构机制是什么？",
                f"{topic} 在生产落地中的常见坑点、优化策略与量化效果是什么？",
            ]

        metrics = dict(state.get("metrics") or {})
        metrics.setdefault("raw_tokens", 0)
        metrics.setdefault("compressed_tokens", 0)
        metrics.setdefault("mcp_calls", 0)
        metrics.setdefault("mcp_successes", 0)
        metrics.setdefault("rag_hits", 0)

        return {
            "plan": sub_questions,
            "pending_queries": sub_questions,
            "revision_count": 0,
            "max_revisions": state.get("max_revisions", 1),
            "is_approved": False,
            "critique": "",
            "metrics": metrics,
        }

    # ------------------------------------------------------------------
    # Node 2: Researcher —— 双路并发取证（Day 2 混合 RAG + Day 3 MCP 搜索）
    # ------------------------------------------------------------------
    async def researcher_node(state: ResearchState) -> dict[str, Any]:
        queries = state.get("pending_queries") or state.get("plan") or [state["topic"]]
        metrics = dict(state.get("metrics") or {})
        round_idx = state.get("revision_count", 0) + 1

        async def _research_one(q_idx: int, query: str) -> tuple[dict[str, Any], int, int, int]:
            # 通道 A：Day 2 两阶段混合检索（BM25 + 向量 + RRF + Rerank）
            rag_results = await asyncio.to_thread(
                retriever.search,
                query,
                3,   # top_k
                6,   # recall_k
                True,  # use_rerank
            )
            serialized_hits = [_serialize_hit(h) for h in rag_results]
            rag_count = len(serialized_hits)

            # 通道 B：Day 3 官方 MCP Server（跨进程 Stdio 调用 web_search）
            mcp_calls = 1
            mcp_ok = 0
            try:
                mcp_res = await mcp_bridge._require_session().call_tool(
                    "web_search",
                    arguments={"query": query, "max_results": 2},
                )
                mcp_text = "\n".join(
                    getattr(block, "text", str(block)) for block in mcp_res.content
                ).strip()
                is_err = getattr(mcp_res, "is_error", getattr(mcp_res, "isError", False))
                if mcp_text and not is_err:
                    mcp_ok = 1
                    mcp_hit = RetrievalResult(
                        chunk=DocumentChunk(
                            doc_id=f"MCP-R{round_idx}Q{q_idx}",
                            title=f"MCP 外部检索补充：{query[:30]}",
                            content=mcp_text,
                            source="mcp://research_server/web_search",
                        ),
                        rerank_score=7.5,
                        rerank_reason="来自 MCP Server 的补充证据",
                    )
                    serialized_hits.append(_serialize_hit(mcp_hit))
            except Exception as exc:
                logger.warning("Researcher 调用 MCP web_search 失败（已优雅降级仅用混合 RAG）: %s", exc)

            return {"query": query, "hits": serialized_hits}, rag_count, mcp_calls, mcp_ok

        # 并发检索所有待查子问题（asyncio.gather 显著降低多跳检索总延迟！）
        batch_results = await asyncio.gather(
            *[_research_one(idx, q) for idx, q in enumerate(queries, start=1)]
        )

        findings: list[dict[str, Any]] = []
        for finding, rag_cnt, mcp_c, mcp_ok in batch_results:
            findings.append(finding)
            metrics["rag_hits"] = metrics.get("rag_hits", 0) + rag_cnt
            metrics["mcp_calls"] = metrics.get("mcp_calls", 0) + mcp_c
            metrics["mcp_successes"] = metrics.get("mcp_successes", 0) + mcp_ok

        return {
            "raw_findings": findings,
            "metrics": metrics,
        }

    # ------------------------------------------------------------------
    # Node 3: NoteKeeper —— Day 2 GSSC 筛选去噪 + asyncio.gather 并发压缩笔记
    # ------------------------------------------------------------------
    async def note_keeper_node(state: ResearchState) -> dict[str, Any]:
        findings = state.get("raw_findings") or []
        metrics = dict(state.get("metrics") or {})

        async def _compress_one(item: dict[str, Any]) -> ResearchNote:
            query = item["query"]
            hits = [_deserialize_hit(h) for h in item.get("hits", [])]
            # Step S (Select)：去重并丢弃低相关性噪声
            selected = compressor.select_hits(hits, min_rerank_score=4.5, max_items=4)
            if not selected and hits:
                selected = hits[:2]
            # Step C (Compress)：将冗长检索片段压成高密度 ResearchNote，保留 [Doc-xx]/[MCP-xx] 溯源
            return await asyncio.to_thread(compressor.compress_to_note, query, selected)

        # 并发压缩所有子问题笔记，显著缩短 NoteKeeper 节点延迟
        compressed_notes: list[ResearchNote] = await asyncio.gather(
            *[_compress_one(item) for item in findings]
        )

        new_notes_md: list[str] = []
        new_structured: list[dict[str, Any]] = []
        for note in compressed_notes:
            metrics["raw_tokens"] = metrics.get("raw_tokens", 0) + note.raw_tokens
            metrics["compressed_tokens"] = (
                metrics.get("compressed_tokens", 0) + note.compressed_tokens
            )
            new_notes_md.append(note.to_markdown())
            new_structured.append(note.model_dump())

        # 计算累计 Token 压缩率
        raw_t = metrics.get("raw_tokens", 0)
        comp_t = metrics.get("compressed_tokens", 0)
        metrics["token_saved_ratio"] = round(max(0.0, 1.0 - comp_t / raw_t), 4) if raw_t > 0 else 0.0

        # 关键上下文工程动作：清空 raw_findings，绝不让冗长原文滞留在 State 里！
        return {
            "raw_findings": [],
            "notes": new_notes_md,
            "structured_notes": new_structured,
            "metrics": metrics,
        }

    # ------------------------------------------------------------------
    # Node 4: Writer —— U 型注意力编排 + 生成带引用溯源的结构化深度报告
    # ------------------------------------------------------------------
    async def writer_node(state: ResearchState) -> dict[str, Any]:
        note_objs = [ResearchNote.model_validate(d) for d in state.get("structured_notes") or []]
        critique = state.get("critique", "")

        # Step S (Structure)：U 型注意力编排 + 严格 Token 预算保护
        context_text, used_tokens, dropped = compressor.build_context_window(
            research_goal=state["topic"],
            notes=note_objs,
            token_budget=writer_token_budget,
            latest_critique=critique,
        )

        system_prompt = (
            "你是资深 AI 架构研究员（Writer）。请严格基于提供的结构化研究笔记，撰写一份专业、精炼的 Markdown 深度研究报告。\n"
            "写作规范：\n"
            "1. 紧扣课题核心直击要点，控制篇幅精炼（单跳明确问题控制在 400~700 字，复杂多跳课题控制在 900~1500 字），严禁无意义注水或过度发散；\n"
            "2. 所有关键论点和数据必须保留原文方括号引用标签（例如 `[Doc-02]`、`[MCP-R1Q1]`），严禁凭空编造未出现在笔记中的数字；\n"
            "3. 若现有资料完全不包含课题所问实体/数据（无资料边界场景），请直接简明声明信息缺口并给出核查建议，切勿强行引用无关干扰文档；\n"
            "4. 优先使用对比表格与要点列表；如果有最新反思修改要求，逐条精准回应补全。"
        )
        draft = await _call_llm_text(system_prompt, context_text, temperature=0.25)

        metrics = dict(state.get("metrics") or {})
        metrics["writer_context_tokens"] = used_tokens
        metrics["writer_dropped_notes"] = dropped

        return {
            "draft_report": draft,
            "metrics": metrics,
        }

    # ------------------------------------------------------------------
    # Node 5: Reflector —— 质量把关 + 反思打回路由 + 达标/熔断后调用 MCP 落盘
    # ------------------------------------------------------------------
    async def reflector_node(state: ResearchState) -> dict[str, Any]:
        topic = state["topic"]
        plan = state.get("plan") or []
        draft = state.get("draft_report") or ""
        rev = state.get("revision_count", 0)
        max_rev = state.get("max_revisions", 1)
        metrics = dict(state.get("metrics") or {})

        system_prompt = (
            "你是严格的研究质量评审官（Reflector）。请检查研究报告草稿是否满足交付标准：\n"
            "检查清单：\n"
            "1. 是否完整回答了研究规划中的所有子问题？\n"
            "2. 关键事实与数据是否带有方括号引用溯源（如 [Doc-07]、[MCP-R1Q1]）？\n"
            "3. 是否存在明显信息缺口需要针对性补查？\n"
            "如果综合质量 >= 8.0 分且覆盖完整，设 approved=true；否则设 approved=false 并给出 1~2 个精准补查问题。\n"
            "严格输出合法 JSON（不要 Markdown 围栏）：\n"
            '{"approved": true, "score": 8.8, "critique": "简评", "follow_up_queries": []}'
        )
        user_prompt = (
            f"研究总课题：{topic}\n"
            f"规划子问题：{json.dumps(plan, ensure_ascii=False)}\n"
            f"当前第 {rev + 1} 轮报告草稿：\n{draft[:3000]}"
        )

        try:
            review = await _call_llm_json(
                system_prompt,
                user_prompt,
                _ReflectionResult,
                temperature=0.1,
            )
        except (json.JSONDecodeError, ValidationError, Exception) as exc:
            logger.warning("Reflector JSON 解析失败，默认放行通过: %s", exc)
            review = _ReflectionResult(
                approved=True,
                score=8.0,
                critique="评审 JSON 解析异常，已按降级策略放行输出当前报告。",
                follow_up_queries=[],
            )

        metrics["reflector_score"] = review.score

        # 判断是否需要打回 Researcher 补查（受 max_revisions 软熔断保护！）
        need_revision = (
            (not review.approved)
            and (rev < max_rev)
            and bool(review.follow_up_queries)
        )

        if need_revision:
            return {
                "is_approved": False,
                "critique": review.critique,
                "pending_queries": review.follow_up_queries[:2],
                "revision_count": rev + 1,
                "metrics": metrics,
            }

        # 通过审批或触发 max_revisions 软熔断 -> 调用 Day 3 MCP Server 持久化落盘报告！
        saved_path = ""
        filename = _slugify_topic(topic)
        metrics["mcp_calls"] = metrics.get("mcp_calls", 0) + 1
        try:
            save_res = await mcp_bridge._require_session().call_tool(
                "save_research_note",
                arguments={
                    "filename": filename,
                    "title": f"DeepResearch 报告：{topic}",
                    "content": draft,
                },
            )
            save_msg = "\n".join(getattr(b, "text", str(b)) for b in save_res.content).strip()
            is_err = getattr(save_res, "is_error", getattr(save_res, "isError", False))
            if not is_err:
                metrics["mcp_successes"] = metrics.get("mcp_successes", 0) + 1
                saved_path = f"outputs/notes/{filename}.md"
                logger.info("MCP 落盘成功: %s", save_msg)
        except Exception as exc:
            logger.warning("Reflector 调用 MCP save_research_note 落盘失败: %s", exc)

        final_critique = review.critique
        if not review.approved and rev >= max_rev:
            final_critique += f"（已达最大反思轮次 max_revisions={max_rev}，触发软熔断优雅交付）"

        return {
            "is_approved": True,
            "critique": final_critique,
            "saved_report_path": saved_path,
            "metrics": metrics,
        }

    # ------------------------------------------------------------------
    # Conditional Edge：决定打回 Researcher 补查，还是优雅结束（END）
    # ------------------------------------------------------------------
    def route_after_reflection(state: ResearchState) -> Literal["researcher", "__end__"]:
        if state.get("is_approved", True):
            return END
        return "researcher"

    # 组装五节点有向状态图
    builder = StateGraph(ResearchState)
    builder.add_node("planner", planner_node)
    builder.add_node("researcher", researcher_node)
    builder.add_node("note_keeper", note_keeper_node)
    builder.add_node("writer", writer_node)
    builder.add_node("reflector", reflector_node)

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "researcher")
    builder.add_edge("researcher", "note_keeper")
    builder.add_edge("note_keeper", "writer")
    builder.add_edge("writer", "reflector")
    builder.add_conditional_edges(
        "reflector",
        route_after_reflection,
        {"researcher": "researcher", END: END},
    )

    checkpointer = MemorySaver() if enable_checkpointer else None
    return builder.compile(checkpointer=checkpointer)


# ============================================================================
# 3. 统一高层入口：流式生成器（供 Day 4 CLI 与 Day 5 FastAPI SSE 复用）
# ============================================================================

def create_default_retriever() -> HybridRetriever:
    """构建并索引默认混合检索器（BM25 + Dense 向量 + RRF + LLMReranker）。"""
    retriever = HybridRetriever(reranker=LLMReranker(temperature=0.0), rrf_k=60, embed_batch_size=8)
    retriever.index(get_default_knowledge_corpus())
    return retriever


async def stream_deep_research(
    topic: str,
    *,
    max_revisions: int = 1,
    thread_id: str | None = None,
    retriever: HybridRetriever | None = None,
) -> AsyncIterator[dict[str, Any]]:
    """端到端流式执行 DeepResearch，每完成一个节点实时产出结构化进度事件。"""
    t0 = time.perf_counter()
    active_thread_id = thread_id or f"dr-{uuid.uuid4().hex[:8]}"

    yield {
        "event": "init",
        "node": "system",
        "message": "正在初始化混合检索索引与 MCP Server 连接...",
        "thread_id": active_thread_id,
    }

    if retriever is None:
        retriever = await asyncio.to_thread(create_default_retriever)
    compressor = ContextCompressor(temperature=0.1)

    async with MCPToolBridge() as mcp_bridge:
        graph = build_deep_research_graph(
            retriever=retriever,
            compressor=compressor,
            mcp_bridge=mcp_bridge,
        )
        config = {
            "configurable": {"thread_id": active_thread_id},
            "recursion_limit": 20,  # 硬熔断兜底
        }
        initial_state: ResearchState = {
            "topic": topic,
            "max_revisions": max_revisions,
            "messages": [],
            "notes": [],
            "structured_notes": [],
        }

        yield {
            "event": "graph_ready",
            "node": "system",
            "mermaid": graph.get_graph().draw_mermaid(),
        }

        async for update in graph.astream(initial_state, config=config, stream_mode="updates"):
            for node_name, delta in update.items():
                yield {
                    "event": "node_done",
                    "node": node_name,
                    "delta": delta,
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                }

        snapshot = await graph.aget_state(config)
        final_state = dict(snapshot.values)
        metrics = dict(final_state.get("metrics") or {})
        metrics["elapsed_sec"] = round(time.perf_counter() - t0, 2)
        final_state["metrics"] = metrics

        yield {
            "event": "complete",
            "node": "end",
            "result": final_state,
        }


async def run_deep_research(
    topic: str,
    *,
    max_revisions: int = 1,
    thread_id: str | None = None,
    retriever: HybridRetriever | None = None,
) -> dict[str, Any]:
    """非流式便捷入口：跑完完整流程直接返回最终状态字典（供 Day 6 评测脚本直接调用）。"""
    final_result: dict[str, Any] = {}
    async for evt in stream_deep_research(
        topic,
        max_revisions=max_revisions,
        thread_id=thread_id,
        retriever=retriever,
    ):
        if evt["event"] == "complete":
            final_result = evt["result"]
    return final_result
