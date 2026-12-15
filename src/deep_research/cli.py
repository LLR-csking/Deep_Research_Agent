"""DeepResearch Agent 命令行入口（端到端流式执行五节点深度研究闭环）。

运行方式（使用默认课题）：
    uv run python -m deep_research.cli

传入自定义课题：
    uv run python -m deep_research.cli "对比 MCP、A2A 与 Agent Skills，并设计生产级多智能体架构"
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
    print("DeepResearch Agent — 五节点自动化深度研究")
    print(f"Chat 模型: {settings.model_name} | Embedding 模型: {settings.embedding_model}")
    print(f"研究课题: {topic}")
    print("=" * 78)

    async for event in stream_deep_research(topic, max_revisions=1):
        etype = event["event"]

        if etype == "init":
            print(f"\n[System] {event['message']} (thread_id={event['thread_id']})")

        elif etype == "graph_ready":
            print("\n[StateGraph 拓扑结构（Mermaid）]")
            print(event["mermaid"])

        elif etype == "node_done":
            node = event["node"]
            delta = event["delta"]
            sec = event["elapsed_sec"]
            print(f"\n--- [{sec:5.1f}s] 节点完成: {node.upper()} ---")

            if node == "router":
                print(
                    f"  路由决策={delta.get('route_decision')} | 依据={delta.get('route_reason', '')}"
                )

            elif node == "fast_rag":
                print(f"  单跳混合 RAG 极速直出完成（{len(delta.get('draft_report', ''))} 字符）")

            elif node == "planner":
                for idx, q in enumerate(delta.get("plan", []), start=1):
                    print(f"  子问题 {idx}: {q}")

            elif node == "researcher":
                metrics = delta.get("metrics", {})
                saved_pct = metrics.get("token_saved_ratio", 0.0) * 100
                print(
                    f"  并发取证并提炼结构化笔记={len(delta.get('structured_notes', []))} 条 | "
                    f"RAG 命中={metrics.get('rag_hits', 0)} | "
                    f"MCP 调用={metrics.get('mcp_successes', 0)}/{metrics.get('mcp_calls', 0)} | "
                    f"Token 压缩: {metrics.get('raw_tokens', 0)} -> {metrics.get('compressed_tokens', 0)} "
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
                status_text = "审查通过 / 优雅交付" if approved else "发现信息缺口，打回 Researcher 定向补查"
                print(f"  {status_text} | Reflector 评分={metrics.get('reflector_score', '-')}/10")
                print(f"  审查意见: {delta.get('critique', '')}")
                if not approved:
                    print(f"  补查问题: {delta.get('pending_queries', [])}")
                elif delta.get("saved_report_path"):
                    print(f"  MCP 已持久化落盘至: {delta['saved_report_path']}")

        elif etype == "complete":
            result = event["result"]
            metrics = result.get("metrics", {})
            print("\n" + "=" * 78)
            print("DeepResearch 最终报告")
            print("=" * 78)
            print(result.get("draft_report", ""))
            print("\n" + "=" * 78)
            print("运行指标汇总")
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
