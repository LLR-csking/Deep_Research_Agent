"""Day 4 实战演练：命令行端到端运行完整的五节点 DeepResearch Agent！

运行方式（使用默认复杂研究课题）：
    uv run python -m deep_research.day4_demo

也可以传入自定义研究课题：
    uv run python -m deep_research.day4_demo "对比 MCP、A2A 与 Agent Skills，并设计生产级多智能体架构"
"""

from __future__ import annotations

import asyncio
import sys

from deep_research.config import settings
from deep_research.graph.deep_research_graph import stream_deep_research

DEFAULT_TOPIC = (
    "如何结合混合 RAG、上下文工程（GSSC）与 MCP 协议，"
    "构建一个高可靠、低 Token 消耗的生产级 DeepResearch Agent？"
)


async def run_cli(topic: str) -> None:
    print("=" * 78)
    print(f"Day 4 王牌项目启动：DeepResearch 五节点闭环")
    print(f"Chat 模型: {settings.model_name} | Embedding 模型: {settings.embedding_model}")
    print(f"研究课题: {topic}")
    print("=" * 78)

    async for event in stream_deep_research(topic, max_revisions=1):
        etype = event["event"]

        if etype == "init":
            print(f"\n[System] {event['message']} (thread_id={event['thread_id']})")

        elif etype == "graph_ready":
            print("\n[LangGraph 五节点状态图 Mermaid（可直接贴进 GitHub README）]")
            print(event["mermaid"])

        elif etype == "node_done":
            node = event["node"]
            delta = event["delta"]
            sec = event["elapsed_sec"]
            print(f"\n--- [{sec:5.1f}s] 节点完成: {node.upper()} ---")

            if node == "planner":
                for idx, q in enumerate(delta.get("plan", []), start=1):
                    print(f"  子问题 {idx}: {q}")

            elif node == "researcher":
                findings = delta.get("raw_findings", [])
                metrics = delta.get("metrics", {})
                print(
                    f"  本轮检索子问题数={len(findings)} | "
                    f"累计 RAG 命中={metrics.get('rag_hits', 0)} | "
                    f"MCP 调用={metrics.get('mcp_successes', 0)}/{metrics.get('mcp_calls', 0)}"
                )

            elif node == "note_keeper":
                metrics = delta.get("metrics", {})
                saved_pct = metrics.get("token_saved_ratio", 0.0) * 100
                print(
                    f"  本轮新增结构化笔记={len(delta.get('structured_notes', []))} 条 | "
                    f"累计 Token 压缩: {metrics.get('raw_tokens', 0)} -> {metrics.get('compressed_tokens', 0)} "
                    f"（节省 {saved_pct:.1f}%）"
                )

            elif node == "writer":
                draft = delta.get("draft_report", "")
                metrics = delta.get("metrics", {})
                print(
                    f"  报告草稿生成完毕（共 {len(draft)} 字符 | "
                    f"送入 Writer 上下文={metrics.get('writer_context_tokens', 0)} tokens | "
                    f"裁剪笔记={metrics.get('writer_dropped_notes', 0)}）"
                )

            elif node == "reflector":
                metrics = delta.get("metrics", {})
                approved = delta.get("is_approved", False)
                status_text = "✅ 审查通过 / 优雅交付" if approved else "🔁 发现缺口，打回 Researcher 补查！"
                print(f"  {status_text} | Reflector 评分={metrics.get('reflector_score', '-')}/10")
                print(f"  审查意见: {delta.get('critique', '')}")
                if not approved:
                    print(f"  补查问题: {delta.get('pending_queries', [])}")
                elif delta.get("saved_report_path"):
                    print(f"  MCP 已自动落盘至: {delta['saved_report_path']}")

        elif etype == "complete":
            result = event["result"]
            metrics = result.get("metrics", {})
            print("\n" + "=" * 78)
            print("🎉 DeepResearch 最终报告")
            print("=" * 78)
            print(result.get("draft_report", ""))
            print("\n" + "=" * 78)
            print("📊 本次运行量化仪表盘（Day 6 自动化评测与简历数据底座）")
            print("=" * 78)
            print(f"  总耗时              : {metrics.get('elapsed_sec', 0)} s")
            print(f"  反思补查轮次        : {result.get('revision_count', 0)} / {result.get('max_revisions', 1)}")
            print(f"  Reflector 最终评分  : {metrics.get('reflector_score', '-')} / 10")
            print(f"  MCP 工具成功率      : {metrics.get('mcp_successes', 0)} / {metrics.get('mcp_calls', 0)}")
            print(
                f"  GSSC Token 压缩     : {metrics.get('raw_tokens', 0)} -> "
                f"{metrics.get('compressed_tokens', 0)} "
                f"（节省 {metrics.get('token_saved_ratio', 0.0) * 100:.1f}%）"
            )
            print(f"  本地落盘文件        : {result.get('saved_report_path') or '未落盘'}")


if __name__ == "__main__":
    user_topic = " ".join(sys.argv[1:]).strip() if len(sys.argv) > 1 else DEFAULT_TOPIC
    asyncio.run(run_cli(user_topic))
