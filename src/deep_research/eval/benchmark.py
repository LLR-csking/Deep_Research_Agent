"""Baseline vs Ours 自动化对比评测脚本（自动导出 Markdown 评测报告与 JSON 明细）。

对照组设计：
- Baseline（纯向量单轮 RAG）：仅用纯向量检索 Top-5 -> 原文全量塞入 Prompt 一次性生成，
  无任务拆解、无混合检索/精排、无 GSSC 上下文压缩、无 MCP 补充、无质量反思。
- Ours（五节点 DeepResearch Agent）：完整五节点闭环 + 混合 RAG + GSSC 笔记压缩 + 官方 MCP + 反思熔断。

运行方式：
    # 快速 4 题版（覆盖全部 4 类场景）
    uv run python -m deep_research.eval.benchmark

    # 完整 10 题基准版
    uv run python -m deep_research.eval.benchmark --limit 10
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from deep_research.config import chat_complete_text, settings
from deep_research.context.compressor import count_tokens
from deep_research.eval.dataset import EvalCase, get_eval_cases
from deep_research.eval.judge import count_valid_citations, evaluate_pair_cross_blind
from deep_research.graph.deep_research_graph import create_default_retriever, run_deep_research
from deep_research.rag.hybrid_retriever import HybridRetriever

PROJECT_ROOT = Path(__file__).resolve().parents[3]
EVAL_OUT_DIR = PROJECT_ROOT / "outputs" / "eval"
EVAL_OUT_DIR.mkdir(parents=True, exist_ok=True)


async def run_baseline_agent(question: str, retriever: HybridRetriever) -> dict[str, Any]:
    """对照组 Baseline：纯向量 Top-5 粗排 + 原文全量直塞 Prompt（无混合检索/压缩/反思）。"""
    t0 = time.perf_counter()

    # 1. 仅使用纯向量检索（无 BM25、无 RRF、无 Rerank）
    vec_hits = await asyncio.to_thread(retriever.search_vector, question, 5)
    raw_passages = "\n\n".join(
        f"[{doc_id}] {retriever._chunk_map[doc_id].title}\n{retriever._chunk_map[doc_id].content}"
        for doc_id, _score in vec_hits
    )
    context_tokens = count_tokens(raw_passages)

    # 2. 原文直接塞进单轮对话生成（无 Planner、无 GSSC 笔记压缩、无 Reflector）
    system_prompt = "你是技术问答助手。请根据给定的参考资料回答用户问题。"
    user_prompt = f"参考资料：\n{raw_passages}\n\n问题：{question}"
    answer = await asyncio.to_thread(
        chat_complete_text,
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        reasoning_effort="low",
    )

    return {
        "answer": answer,
        "context_tokens": context_tokens,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "citations": count_valid_citations(answer),
    }


def _pct_delta(new_val: float, old_val: float) -> str:
    if old_val <= 0:
        return "N/A"
    diff = (new_val - old_val) / old_val * 100.0
    sign = "+" if diff >= 0 else ""
    return f"{sign}{diff:.1f}%"


def build_markdown_report(records: list[dict[str, Any]], max_revisions: int) -> str:
    """汇总全部评测题结果，生成可直接粘贴进 GitHub README 和简历的 Markdown 量化报告。"""
    n = len(records)
    avg = lambda key: round(sum(r[key] for r in records) / n, 2) if n else 0.0

    b_overall = avg("baseline_overall")
    o_overall = avg("ours_overall")
    b_faith = avg("baseline_faithfulness")
    o_faith = avg("ours_faithfulness")
    b_cov = avg("baseline_coverage")
    o_cov = avg("ours_coverage")
    b_clar = avg("baseline_clarity")
    o_clar = avg("ours_clarity")
    b_cites = avg("baseline_citations")
    o_cites = avg("ours_citations")
    b_ctx_tok = avg("baseline_context_tokens")
    o_elapsed = avg("ours_elapsed_sec")
    b_elapsed = avg("baseline_elapsed_sec")

    deep_records = [r for r in records if r.get("ours_route") == "deep_research"]
    fast_records = [r for r in records if r.get("ours_route") == "simple_rag"]
    gssc_pool = deep_records if deep_records else records
    o_raw_tok = round(sum(r["ours_raw_tokens"] for r in gssc_pool) / len(gssc_pool), 0) if gssc_pool else 0
    o_comp_tok = round(sum(r["ours_compressed_tokens"] for r in gssc_pool) / len(gssc_pool), 0) if gssc_pool else 0
    avg_saved_pct = (
        round(sum(r["ours_token_saved_pct"] for r in gssc_pool) / len(gssc_pool), 1) if gssc_pool else 0.0
    )

    total_mcp_calls = sum(r["ours_mcp_calls"] for r in records)
    total_mcp_ok = sum(r["ours_mcp_successes"] for r in records)
    mcp_rate = (total_mcp_ok / total_mcp_calls * 100.0) if total_mcp_calls > 0 else 0.0

    wins = sum(1 for r in records if r["winner"] == "ours")
    ties = sum(1 for r in records if r["winner"] == "tie")
    losses = sum(1 for r in records if r["winner"] == "baseline")
    consistent_cnt = sum(1 for r in records if r["position_consistent"])

    lines = [
        "# 📊 DeepResearch Agent 自动化量化对比评测报告",
        "",
        f"> **评测模型**：Chat=`{settings.model_name}` | Embedding=`{settings.embedding_model}`  ",
        f"> **评测方法**：AB 交换位置交叉盲评（Swap-Position LLM-as-a-Judge，消除位置偏见）+ 客观正则引用/Token 统计  ",
        f"> **评测规模**：共 `{n}` 道测试题（覆盖精确代号、跨文档多跳、架构权衡、边界抗幻觉拒答 4 类场景）| `max_revisions={max_revisions}`",
        "",
        "## 一、核心量化对比总表（可直接贴进 GitHub README）",
        "",
        "| 评测指标 | Baseline（纯向量单轮直塞） | Ours（DeepResearch v2.0 智能路由） | 提升 / 变化 |",
        "| :--- | :---: | :---: | :---: |",
        f"| **综合加权评分（0~10）** | {b_overall:.2f} | **{o_overall:.2f}** | **{_pct_delta(o_overall, b_overall)}** |",
        f"| **引用忠实度 & 抗幻觉（0~10）** | {b_faith:.2f} | **{o_faith:.2f}** | **{_pct_delta(o_faith, b_faith)}** |",
        f"| **问题覆盖度（0~10）** | {b_cov:.2f} | **{o_cov:.2f}** | **{_pct_delta(o_cov, b_cov)}** |",
        f"| **结构清晰度（0~10）** | {b_clar:.2f} | **{o_clar:.2f}** | **{_pct_delta(o_clar, b_clar)}** |",
        f"| **平均规范引用数（客观正则）** | {b_cites:.1f} | **{o_cites:.1f}** | **{_pct_delta(o_cites, b_cites)}** |",
        f"| **平均单题耗时（Router 分流）** | {b_elapsed:.1f}s | **{o_elapsed:.1f}s**（FastRAG {len(fast_records)} 题 / Deep {len(deep_records)} 题） | 简单题免走重型五节点 |",
        f"| **GSSC 上下文压缩率（深度研究均值）** | 无压缩（基线均值 {b_ctx_tok:.0f} tok） | **{o_raw_tok:.0f} → {o_comp_tok:.0f} tok** | **平均节省 {avg_saved_pct:.1f}% Token** |",
        f"| **MCP 工具调用成功率** | N/A | **{total_mcp_ok} / {total_mcp_calls} ({mcp_rate:.1f}%)** | 稳定跨进程解耦 |",
        f"| **AB 交叉盲评胜率（Ours 胜/平/负）** | — | **{wins} 胜 / {ties} 平 / {losses} 负** | 裁判换位一致性：{consistent_cnt}/{n} |",
        "",
        "## 二、逐题明细记录",
        "",
        "| 题号 | 场景类别 | 路由通道 | Baseline 总分 | Ours 总分 | 忠实度 (B→O) | 规范引用 (B→O) | 耗时 (O) | 盲评胜者 | 换位一致 |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in records:
        lines.append(
            f"| {r['case_id']} | {r['category']} | `{r.get('ours_route', '-')}` | {r['baseline_overall']:.2f} | **{r['ours_overall']:.2f}** | "
            f"{r['baseline_faithfulness']:.1f} → **{r['ours_faithfulness']:.1f}** | "
            f"{r['baseline_citations']} → **{r['ours_citations']}** | "
            f"{r['ours_elapsed_sec']:.1f}s | {r['winner']} | {'✅' if r['position_consistent'] else '⚠️'} |"
        )

    lines.append("")
    lines.append("## 三、裁判逐题评语摘录")
    lines.append("")
    for r in records:
        lines.append(f"- **{r['case_id']}（{r['category']}）**：{r['judge_reason']}")

    return "\n".join(lines) + "\n"


async def run_benchmark(limit: int = 4, max_revisions: int = 1) -> None:
    cases: list[EvalCase] = get_eval_cases(limit=limit)
    print("=" * 78)
    print(f"DeepResearch 自动化量化对比评测启动 | 题数={len(cases)} | max_revisions={max_revisions}")
    print(f"Chat={settings.model_name} | Embedding={settings.embedding_model}")
    print("=" * 78)

    print("\n正在构建共享检索索引（仅初始化一次，Baseline 与 Ours 共享同一知识库）...")
    retriever = await asyncio.to_thread(create_default_retriever, prefer_persisted_kb=False)
    print("索引就绪！开始逐题运行 A/B 对照实验...\n")

    records: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    for idx, case in enumerate(cases, start=1):
        print(f"--- [{idx}/{len(cases)}] {case.case_id} ({case.category}) ---")
        print(f"问题：{case.question}")

        # 1. 跑对照组 Baseline
        print("  [1/3] 运行 Baseline（纯向量 Top-5 单轮直塞）...")
        base_res = await run_baseline_agent(case.question, retriever)
        print(
            f"        完成 ({base_res['elapsed_sec']}s | 上下文={base_res['context_tokens']} tok | 规范引用={base_res['citations']})"
        )

        # 2. 跑实验组 Ours（五节点 DeepResearch）
        print("  [2/3] 运行 Ours（五节点 DeepResearch + 混合 RAG + GSSC + MCP）...")
        ours_state = await run_deep_research(
            case.question,
            max_revisions=max_revisions,
            thread_id=f"eval-{case.case_id}",
            retriever=retriever,
            enable_memory=False,
            use_sqlite_checkpointer=False,
        )
        ours_answer = ours_state.get("draft_report", "")
        ours_metrics = ours_state.get("metrics", {})
        ours_cites = count_valid_citations(ours_answer)
        ours_saved_pct = round(float(ours_metrics.get("token_saved_ratio", 0.0)) * 100.0, 1)
        ours_route = ours_state.get("route_decision", "deep_research")
        print(
            f"        完成 (路由={ours_route} | {ours_metrics.get('elapsed_sec', 0)}s | "
            f"Token 压缩={ours_metrics.get('raw_tokens', 0)}->{ours_metrics.get('compressed_tokens', 0)} "
            f"省 {ours_saved_pct}% | 规范引用={ours_cites})"
        )

        # 3. 跑 AB 交换位置交叉盲评
        print("  [3/3] 执行 AB 换位交叉盲评（正序 + 换位双轮防位置偏见）...")
        judge_res = await asyncio.to_thread(
            evaluate_pair_cross_blind,
            case,
            base_res["answer"],
            ours_answer,
        )
        print(
            f"        盲评结果: Baseline={judge_res.baseline_overall:.2f} vs "
            f"Ours={judge_res.ours_overall:.2f} | 胜者={judge_res.final_winner} | "
            f"换位一致={'是' if judge_res.position_consistent else '否'}\n"
        )

        records.append(
            {
                "case_id": case.case_id,
                "category": case.category,
                "question": case.question,
                "is_out_of_kb": case.is_out_of_kb,
                "baseline_overall": judge_res.baseline_overall,
                "baseline_coverage": judge_res.baseline_coverage,
                "baseline_faithfulness": judge_res.baseline_faithfulness,
                "baseline_clarity": judge_res.baseline_clarity,
                "baseline_citations": base_res["citations"],
                "baseline_context_tokens": base_res["context_tokens"],
                "baseline_elapsed_sec": base_res["elapsed_sec"],
                "ours_route": ours_route,
                "ours_overall": judge_res.ours_overall,
                "ours_coverage": judge_res.ours_coverage,
                "ours_faithfulness": judge_res.ours_faithfulness,
                "ours_clarity": judge_res.ours_clarity,
                "ours_citations": ours_cites,
                "ours_raw_tokens": ours_metrics.get("raw_tokens", 0),
                "ours_compressed_tokens": ours_metrics.get("compressed_tokens", 0),
                "ours_token_saved_pct": ours_saved_pct,
                "ours_mcp_calls": ours_metrics.get("mcp_calls", 0),
                "ours_mcp_successes": ours_metrics.get("mcp_successes", 0),
                "ours_elapsed_sec": ours_metrics.get("elapsed_sec", 0),
                "winner": judge_res.final_winner,
                "position_consistent": judge_res.position_consistent,
                "judge_reason": judge_res.reason,
            }
        )

    report_md = build_markdown_report(records, max_revisions=max_revisions)
    md_path = EVAL_OUT_DIR / "eval_report.md"
    json_path = EVAL_OUT_DIR / "eval_results.json"

    md_path.write_text(report_md, encoding="utf-8")
    json_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 78)
    print(f"🎉 评测全部完成！总耗时 {time.perf_counter() - t_all:.1f} s")
    print(f"📄 Markdown 报告已导出: {md_path}")
    print(f"📄 原始 JSON 数据已导出: {json_path}")
    print("=" * 78)
    print("\n" + report_md)


def main() -> None:
    parser = argparse.ArgumentParser(description="DeepResearch Baseline vs Ours 自动化量化评测")
    parser.add_argument("--limit", type=int, default=4, help="评测题目数量（默认 4 题覆盖全部 4 大类，最大 10 题）")
    parser.add_argument("--max-revisions", type=int, default=1, help="Ours 的 Reflector 最大补查轮次（默认 1）")
    args = parser.parse_args()
    asyncio.run(run_benchmark(limit=args.limit, max_revisions=args.max_revisions))


if __name__ == "__main__":
    main()
