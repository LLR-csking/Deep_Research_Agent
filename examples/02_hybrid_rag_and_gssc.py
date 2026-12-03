"""示例 02：两阶段混合检索（BM25 + 向量 + RRF + Rerank）与 GSSC 上下文压缩对比实验。

运行方式：
    uv run python examples/02_hybrid_rag_and_gssc.py
"""

from __future__ import annotations

from deep_research.config import settings
from deep_research.context.compressor import ContextCompressor, ResearchNote
from deep_research.rag.corpus import get_default_knowledge_corpus
from deep_research.rag.hybrid_retriever import HybridRetriever, LLMReranker


def print_stage_comparison(retriever: HybridRetriever, query: str) -> list:
    """并排对比纯 BM25、纯向量与混合 RRF + Rerank 的 Top-3 召回结果。"""
    print(f"\n>>> 查询 Query：{query}")

    bm25_hits = retriever.search_bm25(query, top_k=3)
    vec_hits = retriever.search_vector(query, top_k=3)
    hybrid_hits = retriever.search(query, top_k=3, recall_k=6, use_rerank=True)

    print("  [1] 纯 BM25 Top-3：")
    if not bm25_hits:
        print("      （无任何词面命中）")
    for rank, (doc_id, score) in enumerate(bm25_hits, start=1):
        title = retriever._chunk_map[doc_id].title
        print(f"      #{rank} [{doc_id}] (BM25={score:.2f}) {title}")

    print("  [2] 纯向量检索 Top-3：")
    for rank, (doc_id, score) in enumerate(vec_hits, start=1):
        title = retriever._chunk_map[doc_id].title
        print(f"      #{rank} [{doc_id}] (Cosine={score:.4f}) {title}")

    print("  [3] 混合召回 (BM25+向量+RRF) + Rerank 精排 Top-3：")
    for rank, hit in enumerate(hybrid_hits, start=1):
        print(
            f"      #{rank} [{hit.chunk.doc_id}] "
            f"(BM25排名={hit.bm25_rank}, 向量排名={hit.vector_rank}, "
            f"RRF={hit.rrf_score:.4f}, Rerank={hit.rerank_score}) "
            f"{hit.chunk.title}"
        )
        if hit.rerank_reason:
            print(f"          └─ 精排理由：{hit.rerank_reason}")

    return hybrid_hits


def run_hybrid_rag_and_gssc_demo() -> None:
    print("=" * 76)
    print(f"混合 RAG 与 GSSC 上下文工程示例 | Chat={settings.model_name} | Embedding={settings.embedding_model}")
    print("=" * 76)

    corpus = get_default_knowledge_corpus()
    retriever = HybridRetriever(reranker=LLMReranker(temperature=0.0), rrf_k=60, embed_batch_size=8)
    retriever.index(corpus)

    print_stage_comparison(
        retriever,
        "代号 GSSC-2025 出现异常码 ERR-4092 时，标准处置步骤是什么？",
    )
    print_stage_comparison(
        retriever,
        "大模型读很长的输入材料时，为什么经常把夹在正中间的关键事实给忽略掉？",
    )

    print("\n" + "=" * 76)
    print("GSSC 上下文工程（Select 去噪 -> Compress 压缩笔记 -> Structure 预算编排）")
    print("=" * 76)

    sub_q = "长程 DeepResearch Agent 为什么会遇到上下文腐烂？外部笔记机制带来了什么量化收益？"
    raw_hits = retriever.search(sub_q, top_k=5, recall_k=8, use_rerank=True)
    compressor = ContextCompressor(temperature=0.1)

    selected_hits = compressor.select_hits(raw_hits, min_rerank_score=5.0, max_items=3)
    print(f"\n[Select] 精排返回 {len(raw_hits)} 篇 -> 过滤噪声后保留 {len(selected_hits)} 篇")

    note_1: ResearchNote = compressor.compress_to_note(sub_question=sub_q, hits=selected_hits)
    print(
        f"[Compress] 原始 Token: {note_1.raw_tokens} -> 压缩后: {note_1.compressed_tokens} "
        f"（节省 {note_1.saved_ratio * 100:.1f}%）"
    )
    print("\n" + note_1.to_markdown())

    hits_2 = retriever.search("RRF 为什么不用分数直接相加？", top_k=2, recall_k=5, use_rerank=True)
    note_2 = compressor.compress_to_note(
        sub_question="多路召回中为什么要用 RRF 而不是分数直接相加？",
        hits=compressor.select_hits(hits_2, min_rerank_score=4.0, max_items=2),
    )

    budget = 650
    final_context, used_tokens, dropped = compressor.build_context_window(
        research_goal="系统梳理工业级 RAG 与长程 Agent 上下文工程的核心优化方法",
        notes=[note_1, note_2],
        token_budget=budget,
        latest_critique="请保留具体量化数据及方括号引用来源。",
    )
    print(f"\n[Structure] 预算={budget} tokens | 实际使用={used_tokens} tokens | 裁剪笔记数={dropped}")
    print("-" * 76)
    print(final_context)


if __name__ == "__main__":
    run_hybrid_rag_and_gssc_demo()
