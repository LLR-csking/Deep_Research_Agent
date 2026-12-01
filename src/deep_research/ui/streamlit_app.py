"""Day 5 核心模块 B：极简 Streamlit 实时演示页（消费 FastAPI SSE 接口）。

启动方式（确保终端 1 已启动 FastAPI 后端）：
    uv run streamlit run src/deep_research/ui/streamlit_app.py
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import streamlit as st

st.set_page_config(
    page_title="DeepResearch Agent",
    page_icon="🔬",
    layout="wide",
)

PRESET_TOPICS = [
    "如何结合混合 RAG、上下文工程（GSSC）与 MCP 协议，构建高可靠、低 Token 消耗的生产级 DeepResearch Agent？",
    "对比 MCP、A2A 与 Agent Skills 的核心区别，并分析为什么不能只靠纯向量 RAG",
    "生产级 Agent 如何设计双层防死循环熔断与 LLM-as-a-Judge 自动化评测体系？",
]

NODE_LABELS = {
    "planner": "🧭 Planner（拆解研究规划）",
    "researcher": "🔍 Researcher（混合 RAG + MCP 并发取证）",
    "note_keeper": "📝 NoteKeeper（GSSC 筛选去噪 + 笔记压缩）",
    "writer": "✍️ Writer（U 型注意力编排 + 生成报告）",
    "reflector": "⚖️ Reflector（质量审查 + 反思打回/MCP 落盘）",
}


def render_node_summary(node: str, delta: dict[str, Any], elapsed_sec: float) -> None:
    """将后端 SSE 推送的单个节点更新渲染为清晰的可视化步骤条。"""
    title = NODE_LABELS.get(node, node)
    st.markdown(f"**`[{elapsed_sec:.1f}s]` {title}**")

    if node == "planner":
        for idx, q in enumerate(delta.get("plan", []), start=1):
            st.markdown(f"- 子问题 {idx}：{q}")

    elif node == "researcher":
        m = delta.get("metrics", {})
        st.caption(
            f"本轮检索 {len(delta.get('raw_findings', []))} 个子问题 | "
            f"累计 RAG 命中 {m.get('rag_hits', 0)} 篇 | "
            f"MCP 调用成功 {m.get('mcp_successes', 0)}/{m.get('mcp_calls', 0)}"
        )

    elif node == "note_keeper":
        m = delta.get("metrics", {})
        saved_pct = m.get("token_saved_ratio", 0.0) * 100
        st.caption(
            f"新增结构化笔记 {len(delta.get('structured_notes', []))} 条 | "
            f"累计 Token 压缩：{m.get('raw_tokens', 0)} → {m.get('compressed_tokens', 0)}（节省 {saved_pct:.1f}%）"
        )

    elif node == "writer":
        m = delta.get("metrics", {})
        draft_len = len(delta.get("draft_report", ""))
        st.caption(
            f"草稿生成完成（{draft_len} 字符）| "
            f"送入上下文 {m.get('writer_context_tokens', 0)} tokens | "
            f"预算裁剪笔记 {m.get('writer_dropped_notes', 0)} 条"
        )

    elif node == "reflector":
        m = delta.get("metrics", {})
        approved = delta.get("is_approved", False)
        badge = "✅ 审查通过 / 优雅交付" if approved else "🔁 发现缺口，打回 Researcher 补查"
        st.caption(f"{badge} | 评分：{m.get('reflector_score', '-')}/10")
        if delta.get("critique"):
            st.info(delta["critique"])
        if not approved and delta.get("pending_queries"):
            st.markdown("补查清单：" + "；".join(delta["pending_queries"]))


# ============================================================================
# 侧边栏：后端状态检查、参数调节与历史报告
# ============================================================================

with st.sidebar:
    st.header("⚙️ 服务配置")
    api_base = st.text_input("FastAPI 后端地址", value="http://127.0.0.1:8000").rstrip("/")
    max_revisions = st.slider("Reflector 最大补查轮次（软熔断）", min_value=0, max_value=2, value=1)

    try:
        health = httpx.get(f"{api_base}/health", timeout=3.0).json()
        st.success(
            f"后端在线 | Chat: `{health['chat_model']}`\n\n"
            f"Embedding: `{health['embedding_model']}` | "
            f"检索索引就绪: `{health['retriever_ready']}`"
        )
    except Exception:
        st.error("未检测到 FastAPI 后端，请先在终端 1 运行：\n`uv run uvicorn deep_research.api.server:app --reload`")

    st.divider()
    st.subheader("📚 历史已落盘报告")
    try:
        notes = httpx.get(f"{api_base}/api/notes", timeout=3.0).json()
        if notes:
            for item in notes[:8]:
                st.caption(f"📄 {item['filename']} ({item['size_bytes']} B)")
        else:
            st.caption("暂无落盘报告")
    except Exception:
        st.caption("后端未启动")


# ============================================================================
# 主页面：课题输入 + 实时 SSE 进度面板 + 量化指标卡 + Markdown 报告展示
# ============================================================================

st.title("🔬 DeepResearch Agent — 自动化深度研究智能体")
st.caption("LangGraph 五节点状态图 × 混合 RAG（BM25+向量+RRF+Rerank）× GSSC 上下文压缩 × 官方 MCP v2 × FastAPI SSE")

preset_choice = st.selectbox("快捷填充示例课题（可选）：", options=["（自定义输入）", *PRESET_TOPICS])
default_text = PRESET_TOPICS[0] if preset_choice == "（自定义输入）" else preset_choice
topic = st.text_area("请输入你的研究课题：", value=default_text, height=85)

run_btn = st.button("🚀 开始深度研究（实时 SSE 流式推送）", type="primary", use_container_width=True)

if run_btn:
    if len(topic.strip()) < 4:
        st.warning("课题描述太短啦，请至少输入 4 个字符。")
        st.stop()

    final_result: dict[str, Any] | None = None

    with st.status("正在连接 FastAPI SSE 后端并执行五节点深度研究...", expanded=True) as status_box:
        try:
            with httpx.Client(timeout=None) as client:
                with client.stream(
                    "POST",
                    f"{api_base}/api/research/stream",
                    json={"topic": topic.strip(), "max_revisions": max_revisions},
                ) as response:
                    response.raise_for_status()
                    for raw_line in response.iter_lines():
                        if not raw_line or not raw_line.startswith("data:"):
                            continue
                        payload = json.loads(raw_line[len("data:") :].strip())
                        etype = payload.get("event")

                        if etype == "init":
                            st.caption(f"⚡ {payload.get('message')} (`thread_id={payload.get('thread_id')}`)")

                        elif etype == "node_done":
                            render_node_summary(
                                payload["node"],
                                payload.get("delta", {}),
                                float(payload.get("elapsed_sec", 0.0)),
                            )

                        elif etype == "complete":
                            final_result = payload.get("result")
                            status_box.update(label="✅ 深度研究完成！", state="complete", expanded=False)

                        elif etype == "error":
                            status_box.update(label="❌ 执行出错", state="error", expanded=True)
                            st.error(payload.get("message", "未知错误"))
        except Exception as exc:
            status_box.update(label="❌ 连接后端失败", state="error", expanded=True)
            st.error(f"请求 FastAPI SSE 失败：{exc}")

    if final_result:
        metrics = final_result.get("metrics", {})
        st.subheader("📊 本次研究量化仪表盘")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("总耗时", f"{metrics.get('elapsed_sec', 0)} s")
        c2.metric(
            "GSSC Token 节省",
            f"{metrics.get('token_saved_ratio', 0.0) * 100:.1f}%",
            delta=f"{metrics.get('raw_tokens', 0)} → {metrics.get('compressed_tokens', 0)}",
        )
        c3.metric(
            "MCP 工具成功率",
            f"{metrics.get('mcp_successes', 0)} / {metrics.get('mcp_calls', 0)}",
        )
        c4.metric(
            "Reflector 评分",
            f"{metrics.get('reflector_score', '-')} / 10",
            delta=f"反思补查 {final_result.get('revision_count', 0)} 次",
        )

        if final_result.get("saved_report_path"):
            st.success(f"📁 已通过 MCP Server 自动持久化落盘：`{final_result['saved_report_path']}`")

        st.divider()
        report_md = final_result.get("draft_report", "")
        st.markdown(report_md)
        st.download_button(
            label="📥 下载 Markdown 研究报告",
            data=report_md.encode("utf-8"),
            file_name="deep_research_report.md",
            mime="text/markdown",
        )
