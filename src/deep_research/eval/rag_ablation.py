"""RAG 检索层客观消融评测基准（Hit@3 / Recall@3 / MRR@5 / 平均耗时）。

设计目的：
不依赖 LLM 主观打分，纯粹使用信息检索经典客观指标（Hit@k、Recall@k、MRR@k）
在 12 道覆盖「精确代号 / 口语语义鸿沟 / 多跳关联 / 多轮指代省略」的查询上，
对 4 组策略执行控制变量消融实验：
  1. Dense Only（纯向量基线）
  2. Hybrid (BM25 + Dense + RRF)
  3. Hybrid + Query Rewrite（含 L0 指代消解 + 精确 BM25 改写）
  4. Hybrid + Query Rewrite + HyDE（三路 RRF：BM25 + Dense-Query + Dense-HyDE）

运行方式：
    uv run python -m deep_research.eval.rag_ablation
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from deep_research.config import settings
from deep_research.rag.corpus import get_default_knowledge_corpus
from deep_research.rag.hybrid_retriever import HybridRetriever
from deep_research.rag.query_transformer import QueryTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EVAL_OUT_DIR = PROJECT_ROOT / "outputs" / "eval"
EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class RetrievalEvalCase:
    case_id: str
    category: str
    query: str
    relevant_docs: tuple[str, ...]
    history_context: str = ""


RETRIEVAL_EVAL_SET: list[RetrievalEvalCase] = [
    # 1. 精确代号与技术参数（考验 BM25 精确匹配）
    RetrievalEvalCase(
        case_id="R01",
        category="精确代号",
        query="gssc_err_4092_total 监控指标与 per_chunk_token_cap=1200 对应的排障步骤",
        relevant_docs=("Doc-04",),
    ),
    RetrievalEvalCase(
        case_id="R02",
        category="精确代号",
        query="RRF 公式里默认常数 k=60 的作用以及 BM25 和余弦相似度量纲问题",
        relevant_docs=("Doc-03",),
    ),
    RetrievalEvalCase(
        case_id="R03",
        category="精确代号",
        query="connect=5s read=30s 超时重试以及 HTTP 502 Bad Gateway 怎么处理",
        relevant_docs=("Doc-05",),
    ),
    # 2. 口语/间接描述（存在问句-文档风格鸿沟，专门考验 Rewrite & HyDE）
    RetrievalEvalCase(
        case_id="R04",
        category="口语语义鸿沟",
        query="提示词塞太长以后，放在正中间的重要信息模型老是视而不见怎么办？",
        relevant_docs=("Doc-02",),
    ),
    RetrievalEvalCase(
        case_id="R05",
        category="口语语义鸿沟",
        query="搜了很多轮网页之后模型越聊越糊涂、账单翻了好几倍，原文该怎么处理？",
        relevant_docs=("Doc-07",),
    ),
    RetrievalEvalCase(
        case_id="R06",
        category="口语语义鸿沟",
        query="研究任务动不动跑一分钟，不想让用户一直白屏干等超时，接口怎么改？",
        relevant_docs=("Doc-14",),
    ),
    RetrievalEvalCase(
        case_id="R07",
        category="口语语义鸿沟",
        query="让大模型当裁判给开放报告打分，怎么防止它偏心排在前面的注水长文？",
        relevant_docs=("Doc-13",),
    ),
    # 3. 跨文档多跳关联（同时考察双文档召回 Recall@3）
    RetrievalEvalCase(
        case_id="R08",
        category="多跳关联",
        query="工具接入的三大原语是什么，工具超过一百个且防反思死循环怎么设计？",
        relevant_docs=("Doc-09", "Doc-10"),
    ),
    RetrievalEvalCase(
        case_id="R09",
        category="多跳关联",
        query="双塔粗筛和交叉精排如何配合，多路召回结果分数范围不同怎么合并？",
        relevant_docs=("Doc-06", "Doc-03"),
    ),
    RetrievalEvalCase(
        case_id="R10",
        category="多跳关联",
        query="固定流水线和自主循环如何结合，任务中途崩溃后怎么从节点断点续传？",
        relevant_docs=("Doc-12", "Doc-08"),
    ),
    # 4. 多轮指代省略（带 L0 滑动窗口历史，专门考验指代消解）
    RetrievalEvalCase(
        case_id="R11",
        category="多轮指代省略",
        query="它频繁抛 4092 异常的根因是什么，为什么不能只调大 max_tokens？",
        relevant_docs=("Doc-04",),
        history_context="[用户] 介绍一下公司内部代号 GSSC-2025 上下文压缩网关。\n[助手] GSSC-2025 是 2025 年升级的上下文压缩网关。",
    ),
    RetrievalEvalCase(
        case_id="R12",
        category="多轮指代省略",
        query="刚才提到的第三种方案是怎么通过按需加载来省上下文 Token 的？",
        relevant_docs=("Doc-11",),
        history_context="[用户] 2026 年 Agent 生态里有哪三个互补协议或规范？\n[助手] 分别是 1) MCP；2) A2A；3) Agent Skills。",
    ),
]


def _calc_metrics(retrieved_ids: list[str], relevant: tuple[str, ...]) -> tuple[float, float, float]:
    """计算单题 Hit@3、Recall@3 与 MRR@5。"""
    rel_set = set(relevant)
    top3 = retrieved_ids[:3]
    top5 = retrieved_ids[:5]

    hit_at_3 = 1.0 if any(d in rel_set for d in top3) else 0.0
    recall_at_3 = len(set(top3) & rel_set) / max(1, len(rel_set))

    mrr_at_5 = 0.0
    for rank, doc_id in enumerate(top5, start=1):
        if doc_id in rel_set:
            mrr_at_5 = 1.0 / rank
            break
    return hit_at_3, recall_at_3, mrr_at_5


def run_rag_ablation() -> dict[str, Any]:
    print("=" * 78)
    print(f"DeepResearch v3.0 RAG 客观消融评测（12 题 × 4 组对照）| Embedding={settings.embedding_model}")
    print("=" * 78)

    retriever = HybridRetriever(reranker=None, rrf_k=60, embed_batch_size=8)
    retriever.index(get_default_knowledge_corpus())
    transformer = QueryTransformer(temperature=0.1)

    arms = [
        "1_dense_only",
        "2_hybrid_rrf",
        "3_hybrid_rewrite",
        "4_hybrid_rewrite_hyde",
    ]
    arm_labels = {
        "1_dense_only": "Dense Only（纯向量基线）",
        "2_hybrid_rrf": "BM25 + Dense + RRF（两路混合）",
        "3_hybrid_rewrite": "Hybrid + Query Rewrite（指代消解+关键词改写）",
        "4_hybrid_rewrite_hyde": "Hybrid + Rewrite + HyDE（三路 RRF 融合）",
    }

    stats: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}

    for idx, case in enumerate(RETRIEVAL_EVAL_SET, start=1):
        print(f"  [{idx:02d}/{len(RETRIEVAL_EVAL_SET)}] {case.case_id} ({case.category}): {case.query[:42]}...")

        # Arm 1: 纯向量（直接用原始 query，无历史消解）
        t0 = time.perf_counter()
        v_hits = [doc_id for doc_id, _ in retriever.search_vector(case.query, top_k=5)]
        ms1 = (time.perf_counter() - t0) * 1000.0
        h, r, m = _calc_metrics(v_hits, case.relevant_docs)
        stats["1_dense_only"].append({"case_id": case.case_id, "category": case.category, "hit3": h, "recall3": r, "mrr5": m, "latency_ms": ms1, "top3": v_hits[:3]})

        # Arm 2: BM25 + Dense + RRF（直接用原始 query）
        t0 = time.perf_counter()
        hyb_hits = [res.chunk.doc_id for res in retriever.search(case.query, top_k=5, recall_k=8, use_rerank=False)]
        ms2 = (time.perf_counter() - t0) * 1000.0
        h, r, m = _calc_metrics(hyb_hits, case.relevant_docs)
        stats["2_hybrid_rrf"].append({"case_id": case.case_id, "category": case.category, "hit3": h, "recall3": r, "mrr5": m, "latency_ms": ms2, "top3": hyb_hits[:3]})

        # Arm 3: Hybrid + Query Rewrite（含 L0 滑动窗口指代消解 + 精确 BM25 改写，不开启 HyDE）
        t0 = time.perf_counter()
        tq_no_hyde = transformer.transform_for_retrieval(
            case.query, history_text=case.history_context, enable_hyde=False
        )
        rw_hits = [
            res.chunk.doc_id
            for res in retriever.search(
                tq_no_hyde.standalone_query,
                top_k=5,
                recall_k=8,
                use_rerank=False,
                bm25_query=tq_no_hyde.bm25_query,
            )
        ]
        ms3 = (time.perf_counter() - t0) * 1000.0
        h, r, m = _calc_metrics(rw_hits, case.relevant_docs)
        stats["3_hybrid_rewrite"].append({"case_id": case.case_id, "category": case.category, "hit3": h, "recall3": r, "mrr5": m, "latency_ms": ms3, "top3": rw_hits[:3], "rewritten": tq_no_hyde.standalone_query})

        # Arm 4: Hybrid + Query Rewrite + HyDE（三路 RRF：BM25 + Dense-Query + Dense-HyDE）
        t0 = time.perf_counter()
        tq_hyde = transformer.transform_for_retrieval(
            case.query, history_text=case.history_context, enable_hyde=True
        )
        hyde_hits = [
            res.chunk.doc_id
            for res in retriever.search(
                tq_hyde.standalone_query,
                top_k=5,
                recall_k=8,
                use_rerank=False,
                bm25_query=tq_hyde.bm25_query,
                hyde_passage=tq_hyde.hyde_passage,
                hyde_weight=0.7,
            )
        ]
        ms4 = (time.perf_counter() - t0) * 1000.0
        h, r, m = _calc_metrics(hyde_hits, case.relevant_docs)
        stats["4_hybrid_rewrite_hyde"].append({"case_id": case.case_id, "category": case.category, "hit3": h, "recall3": r, "mrr5": m, "latency_ms": ms4, "top3": hyde_hits[:3]})

    # 汇总生成 Markdown 报告
    summary: dict[str, dict[str, float]] = {}
    lines = [
        "# 📈 DeepResearch v3.0 检索层客观消融评测报告（RAG Ablation Study）",
        "",
        f"> **评测集**：12 道客观标注题（精确代号 3 / 口语语义鸿沟 4 / 多跳关联 3 / 多轮指代省略 2）  ",
        f"> **模型配置**：Chat=`{settings.model_name}` | Embedding=`{settings.embedding_model}`  ",
        "> **指标说明**：纯客观信息检索指标（零 LLM 裁判主观性）：**Hit@3**（Top-3 至少命中 1 篇目标文档）、**Recall@3**（Top-3 召回率）、**MRR@5**（首个命中文档倒数排名均值）、**平均检索延迟（ms）**。",
        "",
        "## 一、四组消融实验总表",
        "",
        "| 检索策略 | Hit@3 | Recall@3 | MRR@5 | 平均延迟 (ms) | 多轮指代 Recall@3 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]

    for arm in arms:
        rows = stats[arm]
        n = len(rows)
        hit3 = sum(x["hit3"] for x in rows) / n
        rec3 = sum(x["recall3"] for x in rows) / n
        mrr5 = sum(x["mrr5"] for x in rows) / n
        avg_ms = sum(x["latency_ms"] for x in rows) / n
        coref_rows = [x for x in rows if x["category"] == "多轮指代省略"]
        coref_rec = sum(x["recall3"] for x in coref_rows) / max(1, len(coref_rows))
        summary[arm] = {
            "hit3": round(hit3, 4),
            "recall3": round(rec3, 4),
            "mrr5": round(mrr5, 4),
            "avg_ms": round(avg_ms, 1),
            "coref_recall3": round(coref_rec, 4),
        }
        lines.append(
            f"| **{arm_labels[arm]}** | {hit3 * 100:.1f}% | **{rec3 * 100:.1f}%** | **{mrr5:.3f}** | {avg_ms:.0f} ms | {coref_rec * 100:.1f}% |"
        )

    lines.extend([
        "",
        "## 二、逐题 Top-3 命中明细",
        "",
        "| 题号 | 类别 | 标准答案 | Dense Top-3 | Hybrid Top-3 | +Rewrite Top-3 | +HyDE Top-3 |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for i, case in enumerate(RETRIEVAL_EVAL_SET):
        gt = ",".join(case.relevant_docs)
        d_top = ",".join(stats["1_dense_only"][i]["top3"])
        h_top = ",".join(stats["2_hybrid_rrf"][i]["top3"])
        r_top = ",".join(stats["3_hybrid_rewrite"][i]["top3"])
        y_top = ",".join(stats["4_hybrid_rewrite_hyde"][i]["top3"])
        lines.append(f"| {case.case_id} | {case.category} | `{gt}` | {d_top} | {h_top} | {r_top} | {y_top} |")

    report_md = "\n".join(lines) + "\n"
    md_path = EVAL_OUT_DIR / "rag_ablation_report.md"
    json_path = EVAL_OUT_DIR / "rag_ablation_results.json"
    md_path.write_text(report_md, encoding="utf-8")
    json_path.write_text(json.dumps({"summary": summary, "details": stats}, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + report_md)
    print(f"📄 消融报告已导出: {md_path}")
    return {"summary": summary, "details": stats}


if __name__ == "__main__":
    run_rag_ablation()
